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
"""Collectives on unweighted router slots for replicated or sharded input rows."""

from math import gcd

import torch
import torch.distributed as dist


def expert_source_ranks(owners: list[int], domain: list[int], tp_size: int, sp: bool,
                        rank: int) -> list[int]:
    """Find the EP ranks holding distinct token rows for this TP lane.

    HP flattens DP × PCP × TP into consecutive expert groups. Only ranks in
    the same TP plane may replicate rows. SP makes every TP lane a source.
    Each row of this grid has identical tokens and each column covers every
    source. Non-contiguous placements can always treat every rank as a source.
    """
    if rank not in owners or not set(owners).issubset(domain):
        raise ValueError("Published expert shard is outside the native worker domain")
    width = 1 if sp else gcd(len(owners), tp_size)
    start = domain.index(owners[0])
    if start % width or owners != domain[start:start + len(owners)]:
        width = 1
    index = owners.index(rank)
    return owners[index % width::width]


def check_replica_group(owners: list[int], sources: list[int], replicas: list[int], rank: int) -> None:
    """Require EP order [source, TP lane] with exactly one replica group per source."""
    width = len(replicas)
    if (width <= 1 or len(sources) <= 1 or len(owners) != width * len(sources)
            or rank not in sources or rank not in replicas
            or owners[replicas.index(rank)::width] != sources):
        raise ValueError("all_gather_rs requires complete TP groups in HP expert order")
    first = sources.index(rank) * width
    if owners[first:first + width] != replicas:
        raise ValueError("TP replicas are out of order in the HP expert group")


def return_slots(slots: torch.Tensor, bucket: int, source_index: int, group: dist.ProcessGroup,
                 *, sharded: bool, replicas: dist.ProcessGroup | None = None) -> torch.Tensor:
    """Return this source's [bucket, K, H] rows, including padding, without floating-point addition.

    Each unweighted slot has exactly one contributing expert. Summing its BF16 bits as an
    equal-width integer with zeros preserves negative zero. With complete TP replicas, a
    contiguous EP ReduceScatter shard goes to each lane of the destination source. Only
    those lanes need to gather the shards back into the complete TopK rows.
    """
    if slots.dtype != torch.bfloat16 or slots.ndim != 3 or not slots.is_contiguous():
        raise ValueError("Expert slot transport requires contiguous BF16 [rows, top_k, hidden]")
    payload = slots.view(torch.int16)
    shape = (bucket, *slots.shape[1:])
    if sharded:
        local = payload.new_empty(shape)
        dist.reduce_scatter_tensor(local, payload, group=group)
    elif replicas is not None:
        local = payload.new_empty(shape)
        width = replicas.size()
        if local.numel() % width:
            raise ValueError("Cannot partition the expert return buffer evenly across TP")
        shard = payload.new_empty(local.numel() // width)
        dist.reduce_scatter_tensor(shard, payload.flatten(), group=group)
        # Gathering the original BF16 payload is a copy, with no floating-point reduction.
        dist.all_gather_into_tensor(local.view(slots.dtype).flatten(), shard.view(slots.dtype), group=replicas)
    else:
        dist.all_reduce(payload, group=group)
        local = payload.narrow(0, source_index * bucket, bucket)
    return local.view(slots.dtype)
