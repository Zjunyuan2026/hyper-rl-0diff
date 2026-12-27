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

from contextlib import contextmanager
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

import torch
import torch.distributed as dist
from torch.nn import functional as F

from ds41_native import LocalExperts, NativeEngine, _read_pages, _single_query, synthetic_actor
from ds41_batch_native import BatchRows, _generate
from ds41_batch_step import train_four
from ds41_update import ShardedAdam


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


def _hp(rank, device, backends, world, singleton, *, difficulty=False):
    from ds41_hp_probe import fixture

    model = fixture(device, backends, world, compact=True, grpo=True).train()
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
    if difficulty:
        _difficulty(model, optimizer, rank)


def _difficulty(model, optimizer, rank):
    """Exercise uniform rewards between real updates, including short EOS and a 512-token HP pass."""
    lengths = (1, 8, 16, 256)
    prompts = [[3 + j % 53 for j in range(n)] for n in (75, 77, 127, 233)]
    samples = []
    for i, n in enumerate(lengths):
        ids = [3 + (rank * 11 + j) % 53 for j in range(n)]
        if i < 3:
            ids[-1] = 1
        samples.append(dict(row=i, ids=ids, sampled=torch.full((n,), -4.0), advantage=0.0))
    weights = [p.detach().cpu().clone() for p in model.parameters()]
    state = {i: [x.clone() for x in values] for i, values in optimizer.state.items()}
    options = dict(widths=[384, 384, 384, 512], total=sum(lengths)*2, synchronize=torch.npu.synchronize)

    @contextmanager
    def check_zero(width):
        yield
        # Check before each reduction so cancellations cannot hide an auxiliary loss.
        grads = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
        peaks = torch.stack([g.detach().abs().amax().float() for _, g in grads]).cpu().tolist()
        bad = [(name, peak) for (name, _), peak in zip(grads, peaks, strict=True) if peak != 0]
        if bad:
            print(f"BATCH unexpected gradients rank={rank} width={width} count={len(bad)} first={bad[:3]}",
                  flush=True)
        flag = torch.tensor([int(bool(bad))], device=optimizer.device, dtype=torch.int32)
        dist.all_reduce(flag, group=optimizer.world)
        if flag.item():
            raise RuntimeError("Zero advantages produced nonzero or nonfinite HP gradients")

    blank = train_four(model, optimizer, samples, prompts, mixed=0, context=check_zero, **options)
    if blank["updated"] or blank["version"] != 1 or any(not torch.equal(p.detach().cpu(), x)
                                                        for p, x in zip(model.parameters(), weights, strict=True)):
        raise RuntimeError("Zero-advantage batch changed weights")
    for i, values in optimizer.state.items():
        for actual, expected in zip(values, state[i], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for s in samples:
        s["advantage"] = 1.0 if rank else -1.0
        s["sampled"] = s["rescored"].clone()
    following = train_four(model, optimizer, samples, prompts, mixed=1, **options)
    if not following["updated"] or following["version"] != 2:
        raise RuntimeError("Failed to resume after a uniform-reward batch")
    print(f"PASS BATCH difficulty rank={rank} versions=1,1,2 widths=384,512 lengths={lengths} "
          f"accumulate_s={following['accumulate_s']}", flush=True)


def _main(meta):
    if int(os.environ["WORLD_SIZE"]) != 2:
        raise ValueError("The development probe requires exactly two ranks")
    rank, device, backends, world, singleton, _ = initialize()
    if "--check-rewards" in sys.argv[2:]:
        _hp(rank, device, backends, world, singleton, difficulty=True)
        dist.barrier(group=world)
        if not rank:
            print("PASS BATCH reward checks", flush=True)
        return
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
