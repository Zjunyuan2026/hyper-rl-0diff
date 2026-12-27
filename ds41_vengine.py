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
"""Independent in-process vLLM engines with rank-local publication and synchronous EP replay."""
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
from torch import nn

_FACTORY = None
_SOURCE = None


def topology(host, port, rank, world, *, timeout_minutes=12):
    """Keep vLLM's singleton default world separate from the multi-node training and MoE groups."""
    import torch.distributed.distributed_c10d as c10d

    timeout = timedelta(minutes=timeout_minutes)
    store = dist.TCPStore(host, port, world, rank == 0, timeout)

    def build(size, index, name):
        pg, _ = c10d._new_process_group_helper(
            size, index, [], dist.Backend("hccl"), store, name, timeout=timeout)
        c10d._world.pg_group_ranks[pg] = {i: i for i in range(size)}
        return pg

    all_ranks = build(world, rank, "flash_world")
    half = world // 2
    ep = build(half, rank % half, f"flash_ep_{rank // half}")
    pair = build(2, rank // half, f"flash_pair_{rank % half}")
    for pg in (all_ranks, ep, pair):
        value = torch.ones(1, device="npu")
        dist.all_reduce(value, group=pg)
        if value.item() != pg.size():
            raise RuntimeError("HCCL group size mismatch")
    return all_ranks, ep, pair


class FlashWorker(nn.Module):
    """One independent inference shard. vLLM owns request scheduling and raw action sampling."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.width = self.config.hp_recipe["capacity"]
        self.tokens = None
        self.hp = None
        self.version = -1
        self.prefix_experts = None

    def load_weights(self, weights):
        # The local manifest bootstraps the loader. All real tensors arrive from the Actor.
        if [k for k, _ in weights] != ["manifest"]:
            raise RuntimeError("Unexpected bootstrap checkpoint")
        self.publish(_SOURCE, 0)
        return {"hp." + name for name, _ in self.hp.named_parameters()}

    def embed_input_ids(self, input_ids):
        if self.hp is None:
            raise RuntimeError("Input embeddings unavailable outside a published version")
        return self.hp.model.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if self.hp is None:
            raise RuntimeError("No published policy")
        start = int(positions[0])
        end = start + input_ids.numel()
        if start == 0:
            self.tokens = torch.full((1, self.width), 2, device=input_ids.device, dtype=torch.long)
            self.cursor = 0
        if start != self.cursor or end > self.width:
            raise RuntimeError(f"Non-contiguous request {start}, {end}")
        self.tokens[0, start:end].copy_(input_ids)
        self.cursor = end
        if self.prefix_experts is not None:
            self.prefix_experts.advance(start, end)
        hidden = self.hp.model(input_ids=self.tokens, use_cache=False).last_hidden_state
        return hidden[0, start:end].contiguous()

    def select_width(self, width: int) -> int:
        """Choose the same replay width as HP between independent requests."""
        if (self.prefix_experts is None or width not in (384, 512)
                or width > self.config.hp_recipe["capacity"]):
            raise ValueError("Invalid strict request width")
        self.tokens = None
        self.cursor = 0
        self.width = self.prefix_experts.width = width
        self.prefix_experts.rows.clear()
        return width

    def compute_logits(self, hidden_states):
        return self.hp.lm_head(hidden_states)

    # HP materialization checks tensor version counters, including during vLLM bootstrap.
    @torch.inference_mode(False)
    @torch.no_grad()
    def publish(self, actor, version):
        if self.hp is not None or version != self.version + 1:
            raise RuntimeError("Invalid policy handover")
        self.hp = _FACTORY().eval().requires_grad_(False)
        src, dst = actor.state_dict(), self.hp.state_dict()
        if src.keys() != dst.keys() or not src:
            raise RuntimeError("Worker schema mismatch")
        for name, x in src.items():
            y = dst[name]
            if x.shape != y.shape or x.dtype != y.dtype or x.data_ptr() == y.data_ptr():
                raise RuntimeError("Invalid independent tensor " + name)
            y.copy_(x)
        for name, x in src.items():
            y = dst[name]
            for a, b in zip(x.reshape(-1).split(8388608), y.reshape(-1).split(8388608)):
                if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                    raise RuntimeError("Publication mismatch " + name)
        if self.config.hp_recipe.get("strict256"):
            from ds41_strict import PrefixExperts
            self.prefix_experts = PrefixExperts(self.hp, self.width)
        self.version = version
        return len(src)


@torch.no_grad()
def _drop(worker):
    """Retire the inference-only storage even when a runtime still references a submodule."""
    if worker.hp is None:
        raise RuntimeError("No replica to release")
    for param in worker.hp.parameters():
        if param.requires_grad:
            raise RuntimeError("Cannot retire a trainable parameter")
        param.data = param.new_empty(0)
    worker.hp = None
    worker.tokens = None
    worker.prefix_experts = None
    return worker.version


class Engine:
    def __init__(self, config, width, factory, actor, rank, *, strict256=False):
        global _FACTORY, _SOURCE
        from safetensors.torch import save_file
        from vllm import LLM, ModelRegistry
        from hyper_rl.unified_execution.models.deepseek_v41.configuration import register_checkpoint
        from hyper_rl.unified_execution.models.deepseek_v41.rollout import replay_config

        _FACTORY = factory
        _SOURCE = actor
        register_checkpoint(ModelRegistry, FlashWorker)
        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name)
        spec = replay_config(dict(config=config, capacity=width))
        if strict256:
            if width not in (384, 512):
                raise ValueError("Strict decoding requires width 384 or 512")
            spec["hp_recipe"]["strict256"] = True
        (folder / "config.json").write_text(json.dumps(spec), encoding="utf-8")
        save_file({"manifest": torch.tensor([0])}, str(folder / "model.safetensors"), metadata={"format": "pt"})
        self.llm = LLM(model=str(folder), skip_tokenizer_init=True, dtype="bfloat16", enforce_eager=True,
                       max_model_len=width, tensor_parallel_size=1, max_num_seqs=1,
                       max_num_batched_tokens=width, enable_prefix_caching=False, enable_chunked_prefill=False,
                       gpu_memory_utilization=0.45, async_scheduling=False, seed=4800 + rank,
                       logprobs_mode="raw_logprobs")
        _SOURCE = None
        if self.llm.apply_model(lambda m: m.version) != [0]:
            raise RuntimeError("vLLM bootstrap did not receive HP weights")
        self.version = 0

    def publish(self, actor, version):
        with torch.no_grad():
            counts = self.llm.apply_model(lambda worker: worker.publish(actor, version))
        if counts != [len(actor.state_dict())]:
            raise RuntimeError(f"Publication failed {counts}")
        self.version = version
        return counts[0]

    def release(self):
        torch.npu.synchronize()
        if self.llm.apply_model(_drop) != [self.version]:
            raise RuntimeError("vLLM release failed")
        import gc
        gc.collect()
        torch.npu.empty_cache()

    def select_width(self, width: int) -> None:
        """Reset inference state before a strict microbatch."""
        if self.llm.apply_model(lambda worker: worker.select_width(width)) != [width]:
            raise RuntimeError("Failed to set strict replay width")

    def generate(self, prompt, count, seed):
        from vllm import SamplingParams
        params = SamplingParams(max_tokens=count, temperature=1.0, top_p=1.0, top_k=-1, seed=seed,
                                ignore_eos=True, logprobs=0, detokenize=False)
        result = self.llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0]
        seq = result.outputs[0]
        ids = list(seq.token_ids)
        if list(result.prompt_token_ids) != prompt or len(ids) != count:
            raise RuntimeError("vLLM request accounting mismatch")
        raw = [entry[token].logprob for entry, token in zip(seq.logprobs, ids, strict=True)]
        return ids, torch.tensor(raw, dtype=torch.float32)
