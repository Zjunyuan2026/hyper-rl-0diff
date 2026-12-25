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

import math
import os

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


def _reduce(batch, group, world):
    device = batch[0][1].device
    size = dist.get_world_size(group)
    rank = group.rank() if group is not None else dist.get_rank()
    n = sum(length for _, _, _, length in batch)
    # Align each collective shard for both BF16 and float32 transfers.
    width = math.ceil(n / (size * 16)) * 16
    send = torch.zeros(width * size, dtype=torch.float32, device=device)
    local = torch.zeros(width, dtype=torch.float32, device=device)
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
            local[target].copy_(p.view(-1)[begin:begin + hi - lo])
            decay[target] = p.grad is not None and p.ndim > 1 and not name.endswith(".bias")
        if start + length == p.numel():
            p.grad = None
        offset += length
    gradient = torch.empty_like(local)
    dist.reduce_scatter_tensor(gradient, send, group=group)
    # Expert dispatch already summed gradients from the source ranks within an EP group.
    gradient.div_(world)
    return local.cpu(), gradient.cpu(), decay


class ShardedAdam:
    """FP32 master and moments on CPU. Each reduction shard is owned and updated exactly once."""

    def __init__(self, model, replica_group, lr=1e-6, limit=16 * 1024 * 1024, *, world_group=None):
        self.parts = list(buckets(model, limit))
        self.world = world_group if world_group is not None else dist.group.WORLD
        self.replica_group = replica_group
        self.lr = lr
        self.state = {}
        self.version = 0
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def step(self) -> dict:
        world = dist.get_world_size(self.world)
        grads = []
        norms = [0.0, 0.0]
        for i, (expert, batch) in enumerate(self.parts):
            group = self.replica_group if expert else self.world
            weights, grad, decay = _reduce(batch, group, world)
            if i not in self.state:
                self.state[i] = (weights, torch.zeros_like(weights), torch.zeros_like(weights))
            elif not torch.equal(weights, self.state[i][0].to(batch[0][1].dtype).float()):
                raise RuntimeError(f"Sharded master mismatch before update of bucket {i}")
            grads.append((grad, decay))
            norms[int(expert)] += grad.norm().item() ** 2
        total = torch.tensor(norms, dtype=torch.float32, device=self.device)
        dist.all_reduce(total, group=self.world)
        dense, routed = total.tolist()
        norm = math.sqrt(dense + routed)
        if not math.isfinite(norm) or min(dense, routed) <= 0:
            raise RuntimeError(f"Invalid gradient dense={dense} expert={routed}")
        clip = min(1.0, 1.0 / (norm + 1e-6))
        step = self.version + 1
        changed = [0, 0]
        for i, (expert, batch) in enumerate(self.parts):
            group = self.replica_group if expert else self.world
            p = batch[0][1]
            master, first, second = self.state[i]
            grad, decay = grads[i]
            grad.mul_(clip)
            first.lerp_(grad, 0.1)
            second.mul_(0.999).addcmul_(grad, grad, value=0.001)
            denominator = second.sqrt().div_(math.sqrt(1.0 - 0.999 ** step)).add_(1e-8)
            before = master.to(p.dtype, copy=True)
            master.addcmul_(master, decay.float(), value=-self.lr * 0.01)
            master.addcdiv_(first, denominator, value=-self.lr / (1.0 - 0.9 ** step))
            after = master.to(p.dtype)
            if not torch.isfinite(after).all():
                raise RuntimeError(f"Nonfinite optimizer output in bucket {i}")
            changed[int(expert)] += ((before != after) & (grad != 0)).sum().item()
            shard = after.to(self.device)
            merged = shard.new_empty(shard.numel() * dist.get_world_size(group))
            dist.all_gather_into_tensor(merged, shard, group=group)
            offset = 0
            for _, target, start, length in batch:
                target.view(-1)[start:start + length].copy_(merged[offset:offset + length])
                offset += length
        counts = torch.tensor(changed, dtype=torch.int64, device=self.device)
        dist.all_reduce(counts, group=self.world)
        if min(counts.tolist()) <= 0:
            raise RuntimeError("No active parameter changes in dense or expert storage")
        self.version = step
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


def probe(device):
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
    shard = ShardedAdam(model, replicas, lr=1e-4, limit=8192)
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


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    target = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(target)
    dist.init_process_group("hccl")
    try:
        probe(target)
    finally:
        dist.destroy_process_group()
