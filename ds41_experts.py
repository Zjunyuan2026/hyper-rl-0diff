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
"""Contiguous expert shards with differentiable variable-size routing for the HP two-step run."""

import os
from types import MethodType

import numpy as np
import torch
import torch.distributed as dist


class Exchange(torch.autograd.Function):
    """Reverse the exact split vector in backward. No expert weights are exchanged."""

    @staticmethod
    def forward(ctx, values, send, receive, group):
        ctx.layout = (receive, send, group)
        result = values.new_empty((sum(receive), values.shape[1]))
        dist.all_to_all_single(result, values.contiguous(), receive, send, group=group)
        return result

    @staticmethod
    def backward(ctx, grad):
        send, receive, group = ctx.layout
        result = grad.new_empty((sum(receive), grad.shape[1]))
        dist.all_to_all_single(result, grad.contiguous(), receive, send, group=group)
        return result, None, None, None


class Permutation(torch.autograd.Function):
    """A permutation needs no scatter additions, including during gradient computation."""

    @staticmethod
    def forward(ctx, values, order, inverse):
        ctx.save_for_backward(inverse)
        return values.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(0, ctx.saved_tensors[0]), None, None


def permutation(indices: np.ndarray, device: torch.device) -> tuple:
    """Compute a stable permutation and inverse for the short routing vectors."""
    order = np.argsort(indices, kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return torch.from_numpy(order).to(device), torch.from_numpy(inverse).to(device)


def route(values: torch.Tensor, ids: torch.Tensor, local: int, group, compute) -> torch.Tensor:
    """Send token slots to owners and return outputs in the input token and top-k order."""
    peers = dist.get_world_size(group)
    total = peers * local
    width = values.shape[-1]
    flat = ids.detach().reshape(-1).long().cpu().numpy()
    if flat.size == 0 or flat.min() < 0 or flat.max() >= total:
        raise ValueError("Router produced invalid expert indices")
    # One zero slot per expert from every sender avoids empty peer transfers and empty GMM groups.
    flat = np.concatenate((flat, np.arange(total)))
    order, undo = permutation(flat, values.device)
    slots = values[:, None, :].expand(-1, ids.shape[-1], -1).reshape(-1, width)
    padded = torch.cat((slots, values.new_zeros((total, width))))
    packed = Permutation.apply(padded, order, undo)
    counts = torch.from_numpy(np.bincount(flat, minlength=total).astype(np.int32)).to(values.device)
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts, group=group)
    sizes = received.cpu().numpy().reshape(peers, local)
    send = np.bincount(flat // local, minlength=peers).tolist()
    receive = sizes.sum(1).tolist()
    incoming = Exchange.apply(packed, send, receive, group)
    owners = np.repeat(np.tile(np.arange(local), peers), sizes.reshape(-1))
    sort, unsort = permutation(owners, values.device)
    grouped = Permutation.apply(incoming, sort, unsort)
    result = compute(grouped, torch.from_numpy(sizes.sum(0)).to(values.device))
    result = Permutation.apply(result, unsort, sort)
    outgoing = Exchange.apply(result, receive, send, group)
    return Permutation.apply(outgoing, undo, order)[:slots.shape[0]].view(*ids.shape, width)


def _device_order(keys, groups):
    # Encode the original row as a tie-breaker even on unstable device sort implementations.
    n = keys.numel()
    radix = 2**24 // max(n, 1)
    if not n or groups > radix * radix:
        raise ValueError("Expert routing key exceeds the exact device sort range")
    positions = torch.arange(n, dtype=torch.int32, device=keys.device)
    keys = keys.int()
    if groups <= radix:
        order = torch.sort(keys * n + positions).indices
    else:
        # A hot owner can receive over 43k rows at EP128. Sort low then high digits
        # without exceeding exact integer precision on either pass.
        low = torch.sort(keys.remainder(radix) * n + positions).indices
        high = keys.index_select(0, low).div(radix, rounding_mode="floor")
        order = low.index_select(0, torch.sort(high * n + positions).indices)
    return order, torch.sort(order.int()).indices


def _training_layout(incoming, received, peers, local, rank):
    # Recreate the old per-source zero positions locally. Removing those positions can change
    # the grouped GEMM reduction tree for BF16 weight gradients even if the sums are equivalent.
    groups = peers * local
    indices = torch.arange(groups, device=incoming.device, dtype=torch.int32)
    missing = torch.cat((indices[:rank * local], indices[(rank + 1) * local:]))
    origins = torch.repeat_interleave(indices, received.long(), output_size=len(incoming))
    origins = torch.cat((origins, missing))
    keys = origins.remainder(local) * peers + origins.div(local, rounding_mode="floor")
    order, inverse = _device_order(keys, groups)
    padded = torch.cat((incoming, incoming.new_zeros((len(missing), incoming.shape[1]))))
    lengths = received.view(peers, local).long().sum(0) + peers - 1
    return padded, order, inverse, lengths


def compact_route(values: torch.Tensor, ids: torch.Tensor, local: int, group, compute, *,
                  native: bool = False) -> torch.Tensor:
    """Route real slots across peers, keeping one zero row per expert on its own rank."""
    peers = dist.get_world_size(group)
    rank = group.rank()
    total = peers * local
    if (values.ndim != 2 or ids.ndim != 2 or len(values) != len(ids) or not ids.numel()
            or ids.device != values.device or ids.dtype not in (torch.int32, torch.int64) or local < 1):
        raise ValueError("Invalid expert routing inputs")
    width = values.shape[1]
    local_ids = torch.arange(local, device=values.device, dtype=torch.int32)
    flat = torch.cat((ids.detach().reshape(-1), local_ids + rank * local))
    counts = torch.histc(flat.float(), bins=total, min=0, max=total - 1).int()
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts, group=group)
    order, undo = _device_order(flat, total)
    slots = values[:, None, :].expand(-1, ids.shape[1], -1).reshape(-1, width)
    packed = Permutation.apply(torch.cat((slots, values.new_zeros((local, width)))), order, undo)
    # HCCL variable splits need host lists. Transfer both count vectors together, never the route IDs.
    sent, sizes = torch.stack((counts, received)).cpu().view(2, peers, local)
    send = sent.sum(1).tolist()
    receive = sizes.sum(1).tolist()
    if sum(send) != flat.numel() or receive[rank] < local:
        raise ValueError("Invalid expert indices or missing local expert rows")
    incoming = Exchange.apply(packed, send, receive, group)
    if native:
        owners = torch.repeat_interleave(local_ids.repeat(peers), received.long(), output_size=sum(receive))
        sort, unsort = _device_order(owners, local)
        rows, lengths = incoming, sizes.sum(0)
    else:
        rows, sort, unsort, lengths = _training_layout(incoming, received, peers, local, rank)
    grouped = Permutation.apply(rows, sort, unsort)
    result = compute(grouped, lengths)
    restored = Permutation.apply(result, unsort, sort)[:len(incoming)]
    outgoing = Exchange.apply(restored, receive, send, group)
    return Permutation.apply(outgoing, undo, order)[:ids.numel()].view(*ids.shape, width)


def _forward(module, hidden, ids, weights):
    def compute(x, counts):
        return module.compute_experts(x, counts, module.gate_up_proj, module.down_proj)

    dispatch = compact_route if module.compact_ep else route
    values = dispatch(hidden, ids, module.gate_up_proj.shape[0], module.group, compute)
    # Accumulate in the original router order, independently of expert placement.
    terms = (values.float() * weights.float().unsqueeze(-1)).unbind(dim=1)
    output = terms[0]
    for term in terms[1:]:
        output = output + term
    return output.to(hidden.dtype)


def shard_experts(model: torch.nn.Module, group, *, compact_ep: bool = False) -> None:
    """Replace the meta expert storage before materialization, leaving HP's compute implementation intact."""
    for layer in model.model.layers:
        module = layer.mlp.experts
        for key in ("gate_up_proj", "down_proj"):
            param = getattr(module, key)
            size = dist.get_world_size(group)
            if not param.is_meta or param.shape[0] % size:
                raise ValueError("Expected evenly shardable meta experts")
            local = param.new_empty((param.shape[0] // size, *param.shape[1:]))
            setattr(module, key, torch.nn.Parameter(local))
        module.group = group
        module.compact_ep = compact_ep
        module.forward = MethodType(_forward, module)


def probe() -> None:
    """Exercise asymmetric dispatch, reverse transport and both gradient directions."""
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        local = 3
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        x = torch.ones((rank + 3, 128), device=device, requires_grad=True)
        ids = (torch.arange(len(x) * 2).reshape(-1, 2) + rank) % (world * local)
        coeff = torch.arange(local, device=device).float().add_(1 + rank * local).requires_grad_()

        def compute(values, counts):
            index = torch.repeat_interleave(torch.arange(local), counts.cpu()).to(device)
            return values * coeff.index_select(0, index)[:, None]

        result = route(x, ids.to(device), local, dist.group.WORLD, compute)
        result.sum().backward()
        expected = ids + 1
        hits = torch.bincount(ids.flatten(), minlength=world * local).float().to(device)
        dist.all_reduce(hits)
        torch.testing.assert_close(result.cpu(), expected[:, :, None].float().expand(-1, -1, 128), rtol=0, atol=0)
        torch.testing.assert_close(x.grad.cpu(), expected.sum(1)[:, None].float().expand(-1, 128), rtol=0, atol=0)
        torch.testing.assert_close(coeff.grad, 128 * hits.view(world, local)[rank], rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            print(f"PASS EP{world} dispatch and backward")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    probe()
