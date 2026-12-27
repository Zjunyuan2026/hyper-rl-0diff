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
"""Sharded AdamW for two synchronous HP policy steps. All mutable parameters stay on their owners."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import os
import time

import torch
import torch.distributed as dist


def buckets(model, limit=16 * 1024 * 1024):
    """Partition contiguous gradients by ownership and dtype, including oversized projections."""
    groups = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            if not param.is_contiguous():
                raise ValueError(f"Expected contiguous parameter {name}")
            key = (".mlp.experts." in "." + name, param.dtype)
            groups.setdefault(key, []).append((name, param))
    for (expert, _), items in groups.items():
        batch, used = [], 0
        for name, p in items:
            start = 0
            while start < p.numel():
                size = min(limit - used, p.numel() - start)
                batch.append((name, p, start, size))
                used += size
                start += size
                if used == limit:
                    yield expert, batch
                    batch, used = [], 0
        if used:
            yield expert, batch


def _reduce(batch, group, world, *, compact=False, weights=True, destination=None):
    device = batch[0][1].device
    size = dist.get_world_size(group)
    rank = group.rank() if group is not None else dist.get_rank()
    n = sum(length for _, _, _, length in batch)
    # Align each collective shard for both BF16 and float32 transfers.
    width = math.ceil(n / (size * 16)) * 16
    send = torch.zeros(width * size, dtype=torch.float32, device=device)
    dtype = batch[0][1].dtype if compact else torch.float32
    local = torch.zeros(width, dtype=dtype, device=device) if weights else None
    decay = torch.zeros(width, dtype=torch.bool)
    offset = 0
    for name, p, start, length in batch:
        if p.grad is not None:
            send[offset:offset + length].copy_(p.grad.reshape(-1)[start:start + length])
        lo = max(rank * width, offset)
        hi = min((rank + 1) * width, offset + length)
        if lo < hi:
            target = slice(lo - rank * width, hi - rank * width)
            begin = start + lo - offset
            if local is not None:
                local[target].copy_(p.view(-1)[begin:begin + hi - lo])
            decay[target] = p.grad is not None and p.ndim > 1 and not name.endswith(".bias")
        if start + length == p.numel():
            p.grad = None
        offset += length
    gradient = send.new_empty(width)
    dist.reduce_scatter_tensor(gradient, send, group=group)
    # Expert dispatch already summed gradients from the source ranks within an EP group.
    gradient.div_(world)
    if destination is None:
        host = gradient.cpu()
    else:
        if destination.numel() < width or destination.dtype != torch.float32 or destination.device.type != "cpu":
            raise ValueError("Invalid CPU gradient buffer")
        host = destination[:width]
        host.copy_(gradient)
    return local.cpu() if local is not None else None, host, decay


@torch.no_grad()
def _cpu_update(state, grad, decay, dtype, clip, lr, step, index):
    """Consume a CPU gradient once, after the global clipping decision."""
    started = time.monotonic()
    master, first, second = state
    if clip != 1.0:
        grad.mul_(clip)
    first.lerp_(grad, 0.1)
    second.mul_(0.999).addcmul_(grad, grad, value=0.001)
    denominator = second.sqrt().div_(math.sqrt(1.0 - 0.999 ** step)).add_(1e-8)
    before = master.to(dtype, copy=True)
    master.addcmul_(master, decay.float(), value=-lr * 0.01)
    master.addcdiv_(first, denominator, value=-lr / (1.0 - 0.9 ** step))
    after = master.to(dtype)
    if not torch.isfinite(after).all():
        raise RuntimeError(f"Nonfinite optimizer output in bucket {index}")
    changed = ((before != after) & (grad != 0)).sum().item()
    return after, changed, time.monotonic() - started


def _gather(batch, shard, group):
    merged = shard.new_empty(shard.numel() * dist.get_world_size(group))
    dist.all_gather_into_tensor(merged, shard, group=group)
    offset = 0
    for _, target, start, length in batch:
        target.view(-1)[start:start + length].copy_(merged[offset:offset + length])
        offset += length


class ShardedAdam:
    """FP32 master and moments on CPU. Each reduction shard is owned and updated exactly once."""

    def __init__(self, model, replica_group, lr=1e-6, limit=16 * 1024 * 1024, *, world_group=None, pipeline=False):
        self.parts = list(buckets(model, limit))
        self.world = world_group if world_group is not None else dist.group.WORLD
        self.replica_group = replica_group
        self.lr = lr
        self.state = {}
        self.version = 0
        self.device = next(model.parameters()).device
        self.pipeline = pipeline
        self.timing = {}
        self._pending = []
        self._microbatches = 0
        self._buffers = {}
        self._scratch = None

    def _destination(self, index):
        """Reuse the first microbatch's FP32 shard and one blocking transfer buffer."""
        if self._microbatches == 0:
            return self._buffers.get(index)
        width = self._pending[index][0].numel()
        if self._scratch is None or self._scratch.numel() < width:
            self._scratch = torch.empty(width, dtype=torch.float32, device="cpu")
        return self._scratch

    @torch.no_grad()
    def accumulate(self) -> None:
        """Free device gradients after adding one globally normalized microbatch to CPU shards."""
        world = dist.get_world_size(self.world)
        for i, (expert, batch) in enumerate(self.parts):
            group = self.replica_group if expert else self.world
            _, grad, decay = _reduce(batch, group, world, weights=False,
                                     destination=self._destination(i))
            if self._microbatches:
                previous, mask = self._pending[i]
                previous.add_(grad)
                mask.logical_or_(decay)
            else:
                self._buffers[i] = grad
                self._pending.append((grad, decay))
        self._microbatches += 1

    @torch.no_grad()
    def step(self, *, microbatches: int = 1, zero_advantage: bool = False) -> dict:
        """Reduce, clip, update and restore parameters in the original collective order."""
        if self._microbatches + 1 != microbatches:
            raise RuntimeError("Incomplete gradient accumulation before final backward update")
        world = dist.get_world_size(self.world)
        grads = []
        norms = [0.0, 0.0]
        started = time.monotonic()
        reduce_s = 0.0
        slowest_s = 0.0
        for i, (expert, batch) in enumerate(self.parts):
            group = self.replica_group if expert else self.world
            before = time.monotonic()
            target = self._destination(i) if self._microbatches else None
            weights, grad, decay = _reduce(batch, group, world, compact=self.pipeline or bool(self._microbatches),
                                          weights=not zero_advantage, destination=target)
            if self._microbatches:
                previous, mask = self._pending[i]
                grad = previous.add_(grad)
                decay.logical_or_(mask)
                self._pending[i] = None
            elapsed = time.monotonic() - before
            reduce_s += elapsed
            slowest_s = max(slowest_s, elapsed)
            if zero_advantage:
                norms[int(expert)] += float(torch.count_nonzero(grad).item())
                continue
            if i not in self.state:
                master = weights.float()
                self.state[i] = (master, torch.zeros_like(master), torch.zeros_like(master))
            elif not torch.equal(weights, self.state[i][0].to(batch[0][1].dtype).to(weights.dtype)):
                raise RuntimeError(f"Sharded master mismatch before update of bucket {i}")
            grads.append((grad, decay))
            norms[int(expert)] += grad.norm().item() ** 2
        self._pending.clear()
        self._microbatches = 0
        reduced = time.monotonic()
        total = torch.tensor(norms, dtype=torch.float32, device=self.device)
        dist.all_reduce(total, group=self.world)
        dense, routed = total.tolist()
        if zero_advantage:
            if dense or routed:
                raise RuntimeError("Unexpected nonzero or nonfinite gradient with zero advantages")
            self.timing = dict(reduce_d2h=reduce_s, max_bucket=slowest_s)
            return dict(version=self.version, norm=0.0, clip=1.0, changed_dense=0, changed_expert=0)
        norm = math.sqrt(dense + routed)
        if not math.isfinite(norm) or min(dense, routed) <= 0:
            raise RuntimeError(f"Invalid gradient dense={dense} expert={routed}")
        clip = min(1.0, 1.0 / (norm + 1e-6))
        step = self.version + 1
        changed = [0, 0]
        clipped = time.monotonic()
        cpu_s = wait_s = gather_s = 0.0

        def arguments(index):
            dtype = self.parts[index][1][0][1].dtype
            return self.state[index], *grads[index], dtype, clip, self.lr, step, index

        # Only CPU tensors reach the worker. Keep one bucket ahead and all HCCL work on the caller.
        executor = ThreadPoolExecutor(max_workers=1) if self.pipeline else nullcontext()
        with executor as pool:
            pending = pool.submit(_cpu_update, *arguments(0)) if pool else None
            for i, (expert, batch) in enumerate(self.parts):
                before = time.monotonic()
                after, count, elapsed = pending.result() if pending else _cpu_update(*arguments(i))
                wait_s += time.monotonic() - before
                cpu_s += elapsed
                grads[i] = None
                if pool and i + 1 < len(self.parts):
                    pending = pool.submit(_cpu_update, *arguments(i + 1))
                changed[int(expert)] += count
                before = time.monotonic()
                _gather(batch, after.to(self.device), self.replica_group if expert else self.world)
                gather_s += time.monotonic() - before
        gathered = time.monotonic()
        counts = torch.tensor(changed, dtype=torch.int64, device=self.device)
        dist.all_reduce(counts, group=self.world)
        if min(counts.tolist()) <= 0:
            raise RuntimeError("No active parameter changes in dense or expert storage")
        self.version = step
        self.timing = dict(reduce_d2h=reduce_s, max_bucket=slowest_s, state_norm=reduced-started-reduce_s,
                           clip_sync=clipped-reduced, cpu_math=cpu_s, cpu_wait=wait_s, gather_h2d=gather_s,
                           count_sync=time.monotonic()-gathered)
        return dict(version=step, norm=norm, clip=clip, changed_dense=counts[0].item(),
                    changed_expert=counts[1].item())


def groups():
    """Two independent EP groups, each owning a complete set of experts, paired for updates."""
    rank = dist.get_rank()
    size = dist.get_world_size() // 2
    if size < 1 or dist.get_world_size() != size * 2:
        raise ValueError("Expected an even number of ranks")
    start = rank // size * size
    ep = dist.new_group(list(range(start, start + size)), use_local_synchronization=True)
    dist.barrier()
    owner = rank % size
    replicas = dist.new_group([owner, owner + size], use_local_synchronization=True)
    dist.barrier()
    return ep, replicas


def probe(device, *, pipeline=False):
    """Compare two sharded AdamW updates with directly computed global gradients."""
    ep, replicas = groups()
    world = dist.get_world_size()
    rank = dist.get_rank()
    index = dist.get_rank(ep)
    model = torch.nn.Module()
    model.dense = torch.nn.Linear(128, 128, bias=False)
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Linear(128, 128, bias=False)
    with torch.no_grad():
        model.dense.weight.fill_(0.005)
        model.mlp.experts.weight.fill_(0.002 + index * 0.001)
    model.to(device=device, dtype=torch.bfloat16)
    reference = [p.detach().float().cpu().clone().requires_grad_() for p in model.parameters()]
    opt = torch.optim.AdamW(reference, lr=1e-4, foreach=False)
    shard = ShardedAdam(model, replicas, lr=1e-4, limit=8192, pipeline=pipeline)
    for step in range(2):
        # After clipping, exact sign reversal nearly cancels momentum and rounds the dense BF16 update away.
        direction = 1 if not step else 0.5
        for p in model.parameters():
            p.grad = torch.full_like(p, (rank + 1) * direction)
        # Dense gradients average over the world, routed gradients sum over each replica pair.
        dense = (world + 1) * 0.5 * direction
        routed = [(2 * j + 2 + world // 2) * direction / world for j in range(world // 2)]
        norm = math.sqrt((dense ** 2 + sum(g ** 2 for g in routed)) * reference[0].numel())
        for p, value in zip(reference, (dense, routed[index])):
            p.grad = torch.full_like(p, value / (norm + 1e-6))
        opt.step()
        report = shard.step()
        for p, q in zip(model.parameters(), reference):
            torch.testing.assert_close(p.detach().cpu(), q.detach().bfloat16(), atol=0, rtol=0)
        if not rank:
            print("AdamW reference matched", report, flush=True)
    dist.barrier()
    if not rank:
        print("PASS two sharded AdamW updates against PyTorch", flush=True)


def _check_pinned(device):
    from ds41_train import PinnedSpill, offload

    pool = PinnedSpill(capacity=64 << 20)
    model = torch.nn.ReLU()
    for step in range(2):
        pool.reset()
        x = torch.linspace(-1, 1, 1024 * 1024).add_(step / 4).to(device).requires_grad_()
        with offload(model, device, pool=pool):
            result = model(x).square().sum()
        torch.npu.synchronize()
        result.backward()
        torch.testing.assert_close(x.grad.cpu(), x.detach().cpu().relu() * 2, atol=0, rtol=0)
        if not pool.bytes or not pool.slabs[0].is_pinned():
            raise RuntimeError("No pinned activations transferred")
    dist.barrier()
    if not dist.get_rank():
        print("PASS pinned activation gradients and slab reuse", flush=True)


def _compare_buckets(device):
    """Time full-size local optimizer buckets on two development ranks, excluding setup."""
    if dist.get_world_size() != 2:
        raise ValueError("The bucket comparison requires two ranks")
    model = torch.nn.Module()
    model.dense = torch.nn.Linear(4096, 8192, bias=False, device=device, dtype=torch.bfloat16)
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Linear(4096, 16384, bias=False, device=device, dtype=torch.bfloat16)
    reference = []
    for pipeline in (False, True):
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(0.005)
        optimizer = ShardedAdam(model, dist.group.WORLD, lr=1e-4, pipeline=pipeline)
        for step in range(3):
            for param in model.parameters():
                param.grad = torch.full_like(param, (dist.get_rank() + 1) / (step + 1))
            torch.npu.synchronize()
            dist.barrier()
            start = time.monotonic()
            report = optimizer.step()
            torch.npu.synchronize()
            elapsed = time.monotonic() - start
            if not dist.get_rank():
                print("AdamW buckets", pipeline, step + 1, round(elapsed, 4),
                      {k: round(v, 4) for k, v in optimizer.timing.items()}, flush=True)
            if pipeline:
                expected, weights = reference[step]
                if report != expected or any(not torch.equal(p.detach().cpu(), w)
                                             for p, w in zip(model.parameters(), weights)):
                    raise RuntimeError("Pipelined parameter or update mismatch")
            else:
                reference.append((report, [p.detach().cpu() for p in model.parameters()]))
    dist.barrier()
    if not dist.get_rank():
        print("PASS serial and pipelined bucket updates", flush=True)


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    target = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(target)
    dist.init_process_group("hccl")
    try:
        if os.environ.get("DS41_PINNED_SPILL") == "1":
            _check_pinned(target)
        probe(target, pipeline=os.environ.get("DS41_PIPELINE_ADAM") == "1")
        if os.environ.get("DS41_COMPARE_BUCKETS") == "1":
            _compare_buckets(target)
    finally:
        dist.destroy_process_group()
