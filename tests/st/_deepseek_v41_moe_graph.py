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
"""Single-node graph replay, dynamic routes, reload and sampled action checks for HP DeepSeek-V4.1."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from vllm import LLM, ModelRegistry, SamplingParams

from hyper_rl.unified_execution.batch_invariant import initialize_batch_invariant
from hyper_rl.unified_execution.models.deepseek_v41.builder import build_deepseek_v41
from hyper_rl.unified_execution.models.deepseek_v41.rollout import (
    incremental_config, register_replay, reload_incremental_weights,
)
from hyper_rl.unified_execution.models.deepseek_v41.training import response_log_probs
from tests.support.deepseek_v41 import full_decode_config, fused_recipe, generate_full_decode


def _stats(worker):
    return worker.moe_graph_stats()


@torch.inference_mode()
def _compare_routes(worker):
    graph = worker._moe_graphs[0]
    mlp = worker.hp.model.layers[0].mlp
    before = graph.stats.copy()
    generator = torch.Generator(device="cpu").manual_seed(53)
    inputs = torch.randn(129, worker.hp.config.hidden_size, generator=generator, device="cpu")
    inputs = inputs.to(dtype=torch.bfloat16, device="npu")[None]
    for size in (1, 2, 3, 4, 7, 17, 32, 33, 128, 129):
        rows = inputs[:, :size]
        for x in (rows, rows.flip(1), rows[:, :1].expand_as(rows).contiguous()):
            out = mlp(x)
            # The worker's pre-hook has prepared the live-row mask for this input.
            ref = graph._original(x)
            if not out.isfinite().all() or not torch.equal(out.cpu().view(torch.int16), ref.cpu().view(torch.int16)):
                raise AssertionError(f"Graph MoE output differs for {size} tokens")
    counts = graph.stats - before
    if counts["eager"] != 3 or counts["replays"] != 27 or counts["padded"] != 12:
        raise AssertionError(f"Unexpected graph and eager calls {counts}")
    return dict(counts)


def _make_cpu_fixture(recipe):
    from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import model_factory

    cfg = build_config(recipe["config"], recipe["engram_assets_path"])
    return model_factory(dict(use_mega_gate=True, use_mega_mhc=True, use_mega_moe=False))(cfg).bfloat16()


def _check_actions(actor, prompts, outputs, steps: int, version: int) -> int:
    """Compare sampled logprobs against a complete single-device HP forward."""
    count = 0
    for prompt, item in zip(prompts, outputs, strict=True):
        reply = item.outputs[0]
        actions = list(reply.token_ids)
        if len(actions) != steps or list(item.prompt_token_ids) != prompt:
            raise AssertionError("Incomplete rollout")
        raw = [entry[t].logprob for t, entry in zip(actions, reply.logprobs, strict=True)]
        with torch.no_grad():
            tokens = torch.tensor(prompt + actions, device="npu")
            actual = response_log_probs(actor, tokens, len(prompt)).cpu()
        expected = torch.tensor(raw, dtype=torch.float32, device="cpu")
        if not actual.isfinite().all() or not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
            raise AssertionError(f"MoE graph scores differ for version {version}, prompt length {len(prompt)}")
        count += len(actions)
    return count


def _check_full_decode(engine, actor, prompts: list, params: SamplingParams, steps: int, version: int,
                       rank: int, generator: torch.Generator) -> None:
    live_rows = set()

    def generate(batch, sampling):
        requests = [{"prompt_token_ids": p} for p in batch]
        return generate_full_decode(engine, requests, sampling, live_rows=live_rows)

    # Short queues finish during peer prefill and must still receive expert traffic during Decode.
    results = generate(prompts, params)
    if any(item.num_cached_tokens for item in results):
        raise AssertionError("Unexpected cached prefix after publication")
    checked = _check_actions(actor, prompts, results, steps, version)
    # Replay with uneven real row counts on both sides, including C2 selection beyond TopK.
    warm = list(reversed(prompts))
    if rank % 2:
        warm = [torch.randint(4, 64, (1057,), generator=generator).tolist()]
    sampling = params.clone()
    sampling.max_tokens = 7
    results = generate(warm, sampling)
    cached = sum(item.num_cached_tokens or 0 for item in results)
    if rank % 2 == 0 and cached < 128:
        raise AssertionError("Expected a prefix hit on the repeated prompt")
    checked += _check_actions(actor, warm, results, 7, version)
    if 0 not in live_rows or (1 if rank % 2 else 3) not in live_rows:
        raise AssertionError(f"Expected both idle and active graph replays on rank {rank}, got {live_rows}")
    print(f"FULL_CHECK rank={rank} version={version} actions={checked} cached={cached}", flush=True)


def run(folder: Path, backend: str = "local", *, dp: bool = False, full_decode: bool = False) -> None:
    """Check a real worker before and after publishing changed expert weights."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    parallel = backend != "local" or dp
    if full_decode and (not dp or backend == "local"):
        raise ValueError("The distributed Decode test requires DP=EP>1")
    if parallel:
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        initialize_batch_invariant({})
    torch.manual_seed(41)
    recipe = fused_recipe(folder, capacity=1152 if full_decode else 384)
    if backend == "cann_megamoe" and not dp:
        # Cover the native input-major path without the small-model padding adapter.
        recipe["config"].update(hidden_size=2048, moe_intermediate_size=1280)
    recipe.update(attention_backend="ascend_paged_bf16", swa_backend="aligned")
    if full_decode:
        recipe["indexer_backend"] = "cann"
    # Initialize the distributed worker before the standalone paged Actor in each torchrun process.
    actor = _make_cpu_fixture(recipe) if parallel else build_deepseek_v41(**recipe, device="npu").eval()
    register_replay(ModelRegistry)
    sizes = () if full_decode else (1, 2, 4, 8, 32, 128)
    config = incremental_config(recipe, moe_graph_sizes=sizes, moe_graph_pad=bool(sizes), moe_backend=backend)
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weights = {name: x.detach().cpu().contiguous().clone() for name, x in actor.state_dict().items()}
    save_file(weights, folder / "model.safetensors")
    options = dict(tensor_parallel_size=1 if dp else world, data_parallel_size=world if dp else 1,
                   enable_expert_parallel=backend != "local",
                   distributed_executor_backend="external_launcher",
                   additional_config={"enable_cpu_binding": False}) if parallel else {}
    # A 257-row prefill crosses the 256-row expert collective boundary.
    budget = 257 if dp and backend != "local" else 129
    if full_decode:
        options["compilation_config"] = full_decode_config()
    engine = LLM(**options, model=str(folder), skip_tokenizer_init=True, dtype="bfloat16", enforce_eager=not full_decode,
                 block_size=128, max_model_len=recipe["capacity"], max_num_seqs=4, max_num_batched_tokens=budget,
                 enable_prefix_caching=True, enable_chunked_prefill=True,
                 gpu_memory_utilization=0.49 if parallel else 0.25,
                 async_scheduling=False, seed=41)
    if parallel:
        actor = build_deepseek_v41(**recipe, device="npu").eval()
        actor.load_state_dict(weights, strict=True)
        torch.manual_seed(52)
    steps = 1 if dp and rank % 2 else 5
    params = SamplingParams(max_tokens=steps, temperature=1., top_k=-1, top_p=1., logprobs=0,
                            ignore_eos=True, detokenize=False)
    lengths = (17 + rank,) if dp and rank % 2 else (261, 139, 65)
    generator = torch.Generator().manual_seed(43 + (rank if dp else 0))
    prompts = [torch.randint(4, 64, (n,), generator=generator).tolist() for n in lengths]
    for version in (0, 1):
        if version:
            with torch.no_grad():
                for layer in actor.model.layers:
                    layer.mlp.experts.down_proj.neg_()
            reload_incremental_weights(engine, actor)
        if not dp:
            print("ROUTES", version, engine.apply_model(_compare_routes))
        if full_decode:
            _check_full_decode(engine, actor, prompts, params, steps, version, rank, generator)
            continue
        before = engine.apply_model(_stats)[0]
        outputs = engine.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        after = engine.apply_model(_stats)[0]
        if len(after) != len(actor.model.layers):
            raise AssertionError("Missing local MoE graphs")
        for old, new in zip(before, after, strict=True):
            if dp and backend != "local" and new.get("eager", 0) <= old.get("eager", 0):
                raise AssertionError("Missing common DP eager fallback")
            if new["captures"] != len(sizes) or new.get("replays", 0) <= old.get("replays", 0):
                raise AssertionError(f"Unexpected capture or replay counts {old} -> {new}")
        checked = _check_actions(actor, prompts, outputs, steps, version)
        if dp:
            if any(item.num_cached_tokens for item in outputs):
                raise AssertionError("Unexpected prefix reuse in a fresh policy")
            # Reverse the request order and give formerly idle workers a long prefill.
            warm = list(reversed(prompts))
            if rank % 2:
                warm.append(torch.randint(4, 64, (181,), generator=generator).tolist())
            outputs = engine.generate([{"prompt_token_ids": p} for p in warm], params, use_tqdm=False)
            cached = sum(item.num_cached_tokens or 0 for item in outputs)
            if rank % 2 == 0 and cached < 128:
                raise AssertionError("Expected a prefix hit for the repeated long prompt")
            checked += _check_actions(actor, warm, outputs, steps, version)
            print(f"DP_CHECK {backend} rank={rank} version={version} actions={checked} cached={cached}", flush=True)
        print("GRAPH_STATS", rank, version, after[0], flush=True)
    if parallel:
        engine.apply_model(lambda model: model.close_moe())
    print(f"PASS DS4.1 rank={rank} DP={world if dp else 1} EP={world if backend != 'local' else 1}", backend)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp), os.environ.get("DS41_TEST_MOE_BACKEND", "local"), dp=os.environ.get("DS41_TEST_DP") == "1",
            full_decode=os.environ.get("DS41_TEST_FULL_DECODE") == "1")
