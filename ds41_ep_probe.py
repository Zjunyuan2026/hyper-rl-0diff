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
"""Compare the two EP transports on development Dies with full-size local expert projections."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from ds41_experts import _device_order, compact_route, route
from ds41_hp_probe import start
from ds41_model import skeleton
from ds41_native import LocalExperts, _warmup_slots


def _equal(label, actual, expected):
    if not torch.isfinite(actual).all().item() or not torch.equal(actual, expected):
        raise RuntimeError(f"EP mismatch in {label}: {(actual != expected).sum().item()} entries")


def _check(device, meta):
    group = dist.group.WORLD
    rank, peers = group.rank(), group.size()
    if peers < 2:
        raise ValueError("Need two or more development Dies")
    keys = torch.arange(128 * 384 + 384, dtype=torch.int32).mul_(131).remainder_(384)
    order, undo = _device_order(keys.to(device), 384)
    _equal("hot owner", order.cpu(), keys.argsort(stable=True))
    _equal("inverse", order.index_select(0, undo).cpu(), torch.arange(len(keys)))
    if not rank:
        print("PASS EP128 hot owner device sort", flush=True)
    expert = skeleton(meta, meta / "engram_released.json").model.layers[0].mlp.experts
    rng = torch.Generator().manual_seed(41 + rank)

    def tensor(*shape):
        return torch.randn(*shape, generator=rng).mul_(0.01).to(device, torch.bfloat16).requires_grad_()

    up = tensor(3, 4608, 5120)
    down = tensor(3, 5120, 2304)
    local = SimpleNamespace(gate_up_proj=up, down_proj=down, limit=10.0)

    def native(rows, counts):
        return LocalExperts.compute(local, rows, counts)

    for n in (1, 17, 384):
        # Exercise zero remote splits, a single overloaded destination and mixed Top-6 traffic.
        count = n + (rank if n == 17 else 0)
        if n == 1:
            ids = torch.tensor([[2, 0, 1]]) + 3 * rank
        elif n == 17:
            ids = torch.tensor([[1, 0]]).repeat(count, 1)
        else:
            ids = torch.rand(count, 3 * peers, generator=rng).argsort(1)[:, :6]
        ids = ids.contiguous().to(device)
        x = tensor(count, 5120)
        weights = torch.rand(ids.shape, generator=rng).to(device).requires_grad_()
        upstream = torch.randn(x.shape, generator=rng).to(device)
        snapshots = []

        def compute(rows, counts):
            snapshots.append((rows.detach().clone(), counts.clone()))
            return expert.compute_experts(rows, counts, up, down)

        def train(dispatch):
            y = dispatch(x, ids, 3, group, compute)
            terms = (y.float() * weights[..., None]).unbind(1)
            combined = terms[0]
            for term in terms[1:]:
                combined = combined + term
            loss = (combined * upstream).sum()
            return (y.detach(), *torch.autograd.grad(loss, (x, weights, up, down)))

        expected = train(route)
        actual = train(compact_route)
        for name, a, b in zip(("rows", "counts"), snapshots[0], snapshots[1], strict=True):
            _equal(name, a, b)
        for name, a, b in zip(("slots", "hidden", "router", "gate_up", "down"), actual, expected, strict=True):
            _equal(name, a, b)
        del expected, actual
        with torch.no_grad():
            ref = route(x, ids, 3, group, native)
            result = compact_route(x, ids, 3, group, native, native=True)
            _equal("native slots", result, ref)
        dist.barrier()
        if not rank:
            print(f"PASS EP rows={n} HP layout, slots, hidden/router/gate_up/down gradients and native slots",
                  flush=True)

    with torch.no_grad():
        # Match the four-request startup profile with the same hot owners on both development ranks.
        hot = tensor(1024, 5120)
        indices = torch.tensor([[0, 1, 2, 3, 4, 5]], device=device).repeat(1024, 1)
        expected = compact_route(hot, indices, 3, group, native, native=True)
        _equal("warmup slots", _warmup_slots(hot, indices, group, native), expected)
        del hot, indices, expected
        if not rank:
            print("PASS EP warmup 1024 rows in eight chunks", flush=True)
        x = tensor(1, 5120)
        ids = torch.tensor([[5, 1, 3, 4, 2, 0]], device=device)
        _equal("decode", compact_route(x, ids, 3, group, native, native=True), route(x, ids, 3, group, native))
        for name, run in (("baseline", lambda: route(x, ids, 3, group, native)),
                          ("compact", lambda: compact_route(x, ids, 3, group, native, native=True))):
            for _ in range(5):
                run()
            dist.barrier()
            torch.npu.synchronize()
            started = time.monotonic()
            for _ in range(40):
                run()
            torch.npu.synchronize()
            elapsed = torch.tensor([(time.monotonic() - started) * 25], device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if not rank:
                print(f"EP decode {name} EP{peers} max_ms={elapsed.item():.4f}", flush=True)
    dist.barrier()
    if not rank:
        print("PASS compact EP comparison", flush=True)


if __name__ == "__main__":
    target, _ = start()
    try:
        _check(target, Path(sys.argv[1]))
    finally:
        dist.destroy_process_group()
