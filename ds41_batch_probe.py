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
"""Development-only checks for four native requests and one accumulated HP policy update."""

import gc
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from ds41_vrun import configure_native_opp, initialize

if __name__ == "__main__":
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["LOCAL_RANK"]
    configure_native_opp(moe_graph=True)

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from ds41_native import LocalExperts, NativeEngine, Rows, _read_pages, _single_query, synthetic_actor
from ds41_update import ShardedAdam


class BatchRows(Rows):
    """Use the synchronous scheduler's current request order and per-request token histories."""

    width = 4
    runner = None
    active = False

    def begin(self, prompts: list) -> None:
        """Start a fixed-width rollout with one prefill followed by lockstep decoding."""
        self.prompts = sorted(prompts)
        self.sequences = {}
        self.calls = 0
        self.active = True

    def prepare(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs) -> tuple:
        """Check packed input boundaries before constructing independent Engram windows."""
        if not self.active:
            return super().prepare(input_ids, positions)
        batch = self.runner.input_batch
        keys = batch.req_ids
        if len(keys) != len(self.prompts) or len(set(keys)) != len(keys) or None in keys:
            raise RuntimeError(f"Unexpected scheduler batch {keys}")
        bounds = self.runner.query_start_loc.cpu[:len(keys) + 1].tolist()
        ids = input_ids.flatten().tolist()
        pos = positions.flatten().tolist()
        if bounds[0] != 0 or bounds[-1] != len(ids) or len(ids) != len(pos):
            raise RuntimeError(f"Unexpected scheduler offsets {bounds} for {len(ids)} tokens")
        histories = []
        for i, key in enumerate(keys):
            left, right = bounds[i:i+2]
            n = right - left
            if (self.calls and (key not in self.sequences or n != 1)) or (not self.calls and n < 2):
                raise RuntimeError("Partial prefill, preemption or inconsistent decode width")
            sequence = self.sequences.setdefault(key, [])
            if pos[left:right] != list(range(len(sequence), len(sequence) + n)):
                raise RuntimeError("Non-contiguous request positions")
            sequence.extend(ids[left:right])
            if batch.token_ids_cpu[i, :len(sequence)].tolist() != sequence:
                raise RuntimeError("Token history differs from the scheduled request")
            histories.append(self._history(sequence, n))
        if not self.calls and sorted(self.sequences.values()) != self.prompts:
            raise RuntimeError("Scheduled prompts differ from submitted prompts")
        self.calls += 1
        return self._lookup(np.concatenate(histories), input_ids.device)


def _actions(results, prompts, count, rows):
    if rows.calls != count or len(results) != len(prompts):
        raise RuntimeError(f"Incomplete batch calls={rows.calls} outputs={len(results)}")
    actions = []
    for request, prompt in zip(results, prompts, strict=True):
        output, = request.outputs
        ids = list(output.token_ids)
        if list(request.prompt_token_ids) != prompt or len(ids) != count:
            raise RuntimeError("Native output length or request order mismatch")
        raw = torch.tensor([p[t].logprob for t, p in zip(ids, output.logprobs, strict=True)], dtype=torch.float32)
        if not torch.isfinite(raw).all() or (raw > 0).any():
            raise RuntimeError("Invalid sampled LogP")
        actions.append((ids, raw))
    histories = sorted(p + ids[:-1] for p, (ids, _) in zip(prompts, actions, strict=True))
    if sorted(rows.sequences.values()) != histories:
        raise RuntimeError("Decode histories differ from returned actions")
    return actions


def _generate(engine, rows, prompts, seeds, count):
    from vllm import SamplingParams
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    if len(prompts) not in (1, 4) or len(seeds) != len(prompts) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected independent seeds per request")
    if not 1 <= count <= 256 or any(not 2 <= len(p) <= 256 for p in prompts):
        raise ValueError("Request outside the 512-token development bucket")
    original = NPUModelRunner._model_forward

    def forward(runner, *args, **kwargs):
        rows.runner = runner
        try:
            return original(runner, *args, **kwargs)
        finally:
            rows.runner = None

    params = [SamplingParams(max_tokens=count, temperature=1.0, top_p=1.0, top_k=-1, seed=seed,
                             ignore_eos=True, logprobs=0, detokenize=False) for seed in seeds]
    rows.begin(prompts)
    try:
        with patch.object(NPUModelRunner, "_model_forward", forward):
            results = engine.llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        return _actions(results, prompts, count, rows)
    finally:
        rows.active = False


def _checkpoints(lengths: list[int], count: int) -> set[int]:
    """Include both sides of each cache page transition and the final decode position."""
    points = {1, 2, count - 1}
    for length in lengths:
        for page in (128, 256, 384):
            points.update((page - length, page + 1 - length))
    return {p for p in points if 0 < p < count}


def _check_attention(engine, rows, prompts, seeds, rank, count=4):
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl

    original = AscendDSAV41Impl._forward_attention
    scores = []
    lengths = [len(p) for p in prompts]
    points = _checkpoints(lengths, count)
    checked = set()

    def compare(impl, attn, q, metadata, compressed_indices, *, source_cache=None):
        out = original(impl, attn, q, metadata, compressed_indices, source_cache=source_cache)
        if ".layers.2." not in impl.prefix or len(q) != 4:
            return out
        step = rows.calls - 1
        if step not in points:
            return out
        checked.add(step)
        ratio = impl.role.compress_ratio
        current = metadata.swa.seq_lens[:4].tolist()
        if sorted(current) != sorted(n + step for n in lengths):
            raise RuntimeError(f"Wrong native sequence lengths at decode position {step}: {current}")
        for i, length in enumerate(current):
            raw = _read_pages(attn.dsa_attn.swa_cache_layer.kv_cache[0], metadata.swa.block_table[i:i+1],
                              length, max(0, length - attn.window_size))
            cmp = _read_pages(attn.long_kv_cache.kv_cache[0], metadata.attention.block_table[i:i+1], length // ratio)
            selected = sorted(k for k in compressed_indices[i].flatten().tolist() if k >= 0)
            if selected != list(range(len(cmp))):
                raise RuntimeError(f"Unexpected compressed key coverage for request {i}")
            ref = _single_query(q[i:i+1].cpu().reshape(1, -1, 512), raw, cmp,
                                attn.attn_sink.cpu(), attn.softmax_scale)
            scores.append(F.cosine_similarity(ref.flatten().float(), out[i].flatten().float().cpu(), dim=0).item())
        return out

    with patch.object(AscendDSAV41Impl, "_forward_attention", compare):
        _generate(engine, rows, prompts, seeds, count)
    if checked != points or len(scores) != len(points) * 4 or not all(0.999 <= s <= 1.0001 for s in scores):
        raise RuntimeError(f"Four-request CSA reference failed {scores}")
    print(f"PASS BATCH native CSA rank={rank} checks={len(scores)} min_cos={min(scores):.6f}", flush=True)


def _width(model, width):
    layers = [m for m in model.modules() if isinstance(m, LocalExperts)]
    if len(layers) != 40 or any(m.decode_graph.graph is not None for m in layers):
        raise RuntimeError("Change graph width only before capture")
    for layer in layers:
        layer.decode_rows = width
    return width


@torch.no_grad()
def _native(meta, rank, device, *, long_decode=False):
    actor = synthetic_actor(meta, device)
    torch.manual_seed(41)
    for name, param in actor.named_parameters():
        if "norm" in name and name.endswith(".weight"):
            param.fill_(1)
        elif ("embed_tokens.weight" in name or name.endswith(("lm_head.weight", ".mlp.gate.weight"))
              or (".self_attn." in name and param.ndim == 2)):
            param.normal_(0, 0.01)
        else:
            param.zero_()
    rows = BatchRows(meta, None)
    engine = NativeEngine(meta, None, None, actor, rank, capacity=512, moe_graph=True, probe_rows=rows)
    prompts = [[0] + list(range(start, start + n - 1)) for start, n in zip((50, 350, 650, 950), (75, 127, 127, 233))]
    seeds = [82000 + rank + 256 * i for i in range(4)]
    if long_decode:
        print(f"BATCH long start rank={rank} lengths={[len(p) for p in prompts]}", flush=True)
        _check_attention(engine, rows, prompts, seeds, rank, count=256)
        stats = engine.graph_stats()
        if stats["batch_replays"] != 255:
            raise RuntimeError(f"Missing full-length replays {stats}")
        engine.release()
        torch.npu.synchronize()
        print(f"PASS BATCH long rank={rank} tokens=1024 {stats} "
              f"after_release_gib={torch.npu.memory_allocated()/2**30:.3f}", flush=True)
        return
    durations = []
    for width in (4, 1):
        if width == 4:
            _check_attention(engine, rows, prompts, seeds, rank)
        else:
            engine.publish(actor, 1)
            if engine.llm.apply_model(lambda m: _width(m, 1)) != [1]:
                raise RuntimeError("Missing serial graph configuration")
            _generate(engine, rows, prompts[:1], seeds[:1], 4)
        stats = engine.graph_stats()
        if stats["batch_replays"] != 3:
            raise RuntimeError(f"Unexpected warmup graph replay count {stats}")
        torch.npu.synchronize()
        start = time.monotonic()
        for offset in range(0, 4, width):
            _generate(engine, rows, prompts[offset:offset+width], seeds[offset:offset+width], 16)
        torch.npu.synchronize()
        elapsed = time.monotonic() - start
        durations.append(elapsed)
        stats = engine.graph_stats()
        if stats["batch_replays"] != 15 * (4 // width):
            raise RuntimeError(f"Unexpected timed graph replay count {stats}")
        print(f"BATCH native rank={rank} width={width} seconds={elapsed:.4f} tokens=64 {stats}", flush=True)
        engine.release()
    print(f"PASS BATCH native rank={rank} synthetic_speedup={durations[1]/durations[0]:.3f}", flush=True)


def _check_shards(optimizer, totals, report, world, device):
    """Form the reference by summing before communication, independently of reduce-scatter."""
    expected = []
    norm2 = 0.0
    for expert, batch in optimizer.parts:
        values = torch.cat([totals[p].view(-1)[start:start+n] for _, p, start, n in batch])
        if not expert:
            dist.all_reduce(values, group=world)
        values.div_(world.size())
        owners = optimizer.replica_group if expert else world
        width = ((len(values) + owners.size() * 16 - 1) // (owners.size() * 16)) * 16
        shard = torch.zeros(width)
        part = values[owners.rank()*width:(owners.rank()+1)*width].cpu()
        shard[:len(part)] = part
        expected.append(shard)
        norm2 += shard.norm().item() ** 2
    total = torch.tensor([norm2], device=device)
    dist.all_reduce(total, group=world)
    norm = total.item() ** 0.5
    torch.testing.assert_close(report["norm"], norm, rtol=2e-5, atol=1e-7)
    clip = min(1., 1. / (norm + 1e-6))
    for i, grad in enumerate(expected):
        master, first, second = optimizer.state[i]
        grad.mul_(clip)
        torch.testing.assert_close(first, grad * .1, rtol=3e-5, atol=1e-8)
        torch.testing.assert_close(second, grad.square() * .001, rtol=6e-5, atol=1e-11)
        if not torch.isfinite(master).all():
            raise RuntimeError(f"Nonfinite master weights in shard {i}")


def _hp(rank, device, backends, world, singleton):
    from ds41_hp_probe import fixture

    model = fixture(device, backends, world, compact=True).train()
    optimizer = ShardedAdam(model, singleton, world_group=world, lr=1e-4)
    totals = {p: torch.zeros_like(p, dtype=torch.float32) for p in model.parameters() if p.requires_grad}
    lengths = [5, 7, 13, 19]
    count = torch.tensor([sum(lengths) + rank * len(lengths)], device=device, dtype=torch.int32)
    dist.all_reduce(count, group=world)
    scale = world.size() / count.item()
    rewards = torch.tensor([0., 1., 0., 0., 1., 1., 0., 1.])
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
    rng = torch.Generator().manual_seed(411 + rank)
    for lane, length in enumerate(lengths):
        n = length + rank
        tokens = torch.randint(3, 64, (1, 384), generator=rng)
        tokens[0, :75] = torch.arange(75) % 51 + 3
        tokens[0, 75+n:] = 0
        logits = model(input_ids=tokens.to(device), use_cache=False, logits_to_keep=slice(74, 74+n)).logits[0]
        scores = logits.float().log_softmax(-1).cpu().gather(1, tokens[0, 75:75+n, None]).flatten()
        saved = scores.detach() + torch.linspace(-.3, .3, n)
        ratio = (scores - saved).exp()
        advantage = advantages[rank * 4 + lane]
        loss = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).sum() * scale
        loss.backward()
        for p, gradient in totals.items():
            if p.grad is not None:
                gradient.add_(p.grad.detach().float())
        if lane < 3:
            optimizer.accumulate()
            if optimizer.version or optimizer.state or any(p.grad is not None for p in totals):
                raise RuntimeError("Premature optimizer update or retained device gradient")
    report = optimizer.step(microbatches=4)
    _check_shards(optimizer, totals, report, world, device)
    dist.barrier(group=world)
    print(f"PASS BATCH HP rank={rank} tokens={count.item()} four backwards one update {report}", flush=True)


def _main(meta):
    if int(os.environ["WORLD_SIZE"]) != 2:
        raise ValueError("The development probe requires exactly two ranks")
    rank, device, backends, world, singleton, _ = initialize()
    long_decode = "--long-decode" in sys.argv[2:]
    if not long_decode:
        _hp(rank, device, backends, world, singleton)
        gc.collect()
        torch.npu.empty_cache()
    _native(meta, rank, device, long_decode=long_decode)
    dist.barrier(group=world)
    if not rank:
        print("PASS BATCH development checks", flush=True)


if __name__ == "__main__":
    _main(Path(sys.argv[1]))
