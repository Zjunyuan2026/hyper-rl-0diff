# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Single NPU, in-process vLLM raw logprob comparison across one real GRPO update."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu
from safetensors.torch import save_file
from vllm import LLM, ModelRegistry, SamplingParams

from hyper_parallel.components.ops import ops
from hyper_rl.algorithm import GRPOAlgorithm, GRPOConfig
from hyper_rl.unified_execution.batch_invariant import verify_batch_invariant
from hyper_rl.unified_execution.models.deepseek_v41.builder import build_deepseek_v41
from hyper_rl.unified_execution.models.deepseek_v41.engram import publication_state
from hyper_rl.unified_execution.models.deepseek_v41.rollout import register_replay, replay_config
from hyper_rl.unified_execution.models.deepseek_v41.training import response_log_probs
from tests.support.deepseek_v41 import tiny_recipe


def _accept(response, model, prompt):
    sampled = list(response.token_ids)
    if not sampled or not response.logprobs:
        raise AssertionError("Missing independent vLLM actions or logprobs")
    raw = [entry[token].logprob for entry, token in zip(response.logprobs, sampled, strict=True)]
    rollout = torch.tensor(raw, dtype=torch.float32)
    tokens = torch.tensor(prompt + sampled, device="npu", dtype=torch.long)
    with torch.no_grad():
        old = response_log_probs(model, tokens, len(prompt))
    current = response_log_probs(model, tokens, len(prompt))
    if not torch.isfinite(rollout).all() or not current.requires_grad or old.requires_grad:
        raise AssertionError("Invalid rollout values or Actor gradient mode")
    for role, values in (("O", old), ("T", current)):
        actual = values.detach().cpu()
        if actual.shape != rollout.shape or actual.dtype != torch.float32:
            raise AssertionError(f"{role} did not return one FP32 logprob per action")
        diff = actual.view(torch.int32) != rollout.view(torch.int32)
        if diff.any():
            row = int(diff.nonzero()[0, 0])
            raise AssertionError(f"{role} at {row}, token={sampled[row]}, R={raw[row]}, actor={float(actual[row])}")
    print("prompt", len(prompt), "actions", sampled, "R", raw, "O-R/T-R bit mismatches 0/0")
    return old, current, float(sum(sampled))


def _update(model, samples):
    old, current, rewards, groups = zip(*samples, strict=True)
    objective = GRPOAlgorithm(GRPOConfig(kl_coef=0.0))
    actions = torch.stack(current)
    mask = torch.ones_like(actions, dtype=torch.bool)
    targets = objective.build_targets(torch.tensor(rewards, device="npu"), mask, group_ids=groups)
    loss = objective.compute_actor_loss(actions, torch.stack(old), None, targets.advantages, mask)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.02, foreach=False)
    optimizer.zero_grad(set_to_none=True)
    (loss.total_loss_sum / loss.valid_token_count).backward()
    norm = torch.cat([p.grad.float().flatten() for p in model.parameters() if p.grad is not None]).norm()
    if not torch.isfinite(norm) or norm <= 0:
        raise AssertionError(f"Invalid gradient norm {norm}")
    previous = model.lm_head.weight.detach().clone()
    optimizer.step()
    if torch.equal(previous, model.lm_head.weight):
        raise AssertionError("GRPO did not update the output head")
    print("GRPO synthetic rewards", rewards, "grad norm", float(norm))


def _publish(engine, actor):
    state = publication_state(actor.state_dict())

    def reload_and_check(worker):
        loaded = worker.load_weights(state.items())
        actual = worker.hp.state_dict()
        for key, tensor in state.items():
            if tensor.data_ptr() == actual[key].data_ptr() or not torch.equal(tensor, actual[key]):
                raise AssertionError(f"Invalid replica after publication at {key}")
        return len(loaded)

    counts = engine.apply_model(reload_and_check)
    if counts != [len(state)]:
        raise AssertionError(f"Publication incomplete {counts}")
    print("published and verified", counts)


def run(directory: Path) -> None:
    """Cold-load independent HP instances and publish mutable tensors between requests."""
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 before importing vLLM")
    torch_npu.npu.set_device(0)
    torch.manual_seed(41)
    recipe = tiny_recipe(directory, depth=25)
    actor = build_deepseek_v41(**recipe, device="npu")
    register_replay(ModelRegistry)
    (directory / "config.json").write_text(json.dumps(replay_config(recipe)), encoding="utf-8")
    save_file({k: v.cpu().contiguous().clone() for k, v in actor.state_dict().items()}, directory / "model.safetensors")
    engine = LLM(model=str(directory), skip_tokenizer_init=True, dtype="bfloat16", enforce_eager=True,
                 max_model_len=recipe["capacity"], tensor_parallel_size=1, max_num_seqs=1,
                 max_num_batched_tokens=recipe["capacity"], enable_prefix_caching=False, enable_chunked_prefill=False,
                 gpu_memory_utilization=0.25, async_scheduling=False, seed=41)
    params = SamplingParams(max_tokens=5, temperature=1.0, top_k=-1, top_p=1.0,
                            logprobs=0, ignore_eos=True, detokenize=False)
    prompts = [torch.randint(4, 64, (length,)).tolist() for length in (127, 16, 31)]
    for version in range(2):
        print("policy version", version)
        samples = []
        for index, prompt in enumerate(prompts):
            for _ in range(2):
                output = engine.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0]
                if list(output.prompt_token_ids) != prompt or len(output.outputs[0].token_ids) != params.max_tokens:
                    raise AssertionError("Prompt changed or response truncated")
                values = _accept(output.outputs[0], actor, prompt)
                if version == 0:
                    samples.append((*values, str(index)))
        if version == 0:
            _update(actor, samples)
            _publish(engine, actor)
    print("policy", verify_batch_invariant({}))
    selected = ops.used_backends()
    if not selected or any(backend != "native" for _, _, backend in selected):
        raise AssertionError(f"Unexpected HP operator selection {selected}")
    print("backends", selected)
    print("PASS DS4.1 BF16 single-device GRPO")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
