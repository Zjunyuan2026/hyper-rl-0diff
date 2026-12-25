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
"""Ascend BF16 Qwen3 MoE stages with slot-ordered output on each source rank."""

from collections.abc import Callable
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from torch.nn import functional as F

from hyper_parallel.components.ops import moe_token_unpermute
from hyper_rl.unified_execution.ops.moe.routing import ExpertLayout
from hyper_rl.unified_execution.vllm.moe.collectives import check_replica_group, expert_source_ranks, return_slots


def _row_group(ranks, available):
    if len(ranks) == 1:
        return None
    for group in available:
        if ranks == dist.get_process_group_ranks(group):
            return group
    # Different source lanes form disjoint groups in the published EP domain.
    return dist.new_group(ranks, use_local_synchronization=True)


class ExpertWeights(NamedTuple):
    """HP logical weight views with contiguous input-major storage for GMM."""

    gate_up_proj: torch.Tensor
    down_proj: torch.Tensor


class AllGather(torch.nn.Module):
    """Share EP communication resources and Ascend expert kernels across the worker's layers.

    The Qwen3 router is shared with training. Each call reads the active HP
    layer's [E,2I,H] and [E,H,I] logical projections.
    """

    def __init__(self, config: Any, group: Any, topology: Any, backend_name: str, compute_experts: Callable) -> None:
        """Initialize the optional vLLM backend inside its inference worker."""
        # pylint: disable=import-outside-toplevel
        from vllm.distributed import get_dp_group, get_ep_group, get_pcp_group, get_tp_group

        super().__init__()
        hf = config.model_config.hf_text_config
        self.group = group
        size, rank = topology.ep_size, topology.ep_rank
        self.layout = ExpertLayout(hf.num_experts, hf.num_experts_per_tok, hf.hidden_size,
                                   hf.moe_intermediate_size, size, rank)
        self.layout.check_group(group)
        self.limit = None
        self.local_count = self.layout.local_count
        self.first = self.layout.first
        owners = dist.get_process_group_ranks(self.group)
        sources = expert_source_ranks(owners, get_ep_group().ranks, topology.tp_size,
                                      topology.sequence_parallel, owners[rank])
        tp = get_tp_group()
        self.replica_group = None
        if backend_name == "all_gather_rs":
            check_replica_group(owners, sources, tp.ranks, owners[rank])
            self.replica_group = tp.device_group
        elif backend_name != "all_gather":
            raise ValueError(f"Unknown AllGather backend {backend_name}")
        available = [self.group, tp.device_group]
        if topology.dp_size > 1:
            available.append(get_dp_group().device_group)
        if topology.pcp_size > 1:
            available.append(get_pcp_group().device_group)
        self.source_group = _row_group(sources, available)
        self.source_index = sources.index(owners[rank])
        self.sharded_rows = len(sources) == size
        self.source_count = len(sources)
        self.sp_size = topology.tp_size if topology.sequence_parallel else 1
        self.common_source_rows = set(sources).issubset(tp.ranks)
        self.dp_size = topology.dp_size

        # Reuse HP's GMM and activation including its intermediate BF16 rounding.
        # The graph supplies the current layer's weights on every invocation.
        self.compute_experts = compute_experts

    def forward(self, layer: ExpertWeights, x: torch.Tensor, ids: torch.Tensor,
                w: torch.Tensor, active: torch.Tensor | None) -> torch.Tensor:
        """Gather source rows, execute local experts and weight slots in HP router order."""
        if active is not None:
            raise ValueError("AllGather uses the vLLM scheduler's source extents")
        rows = x.size(0)
        if not rows and self.source_group is None:
            return torch.empty_like(x)
        packed, counts, routes, inverse, bucket = self.token_dispatch(x, ids)
        values = self.compute_experts(packed, counts, layer.gate_up_proj, layer.down_proj)
        slots = self.token_combine(values, routes, inverse, rows, bucket)
        # An empty source still participates when its peers have tokens for this rank.
        if not rows:
            return slots.new_empty((0, x.size(1)))
        inverse = torch.arange(ids.numel(), dtype=torch.int32, device=slots.device)
        return moe_token_unpermute(slots.flatten(0, 1), inverse, w.contiguous())

    def _gather_source_rows(self, states, ids, context):
        """Collect distinct sources at the common physical row count used by vLLM."""
        local_rows = states.shape[0]
        bucket = max(1, local_rows)
        if not self.common_source_rows:
            # DP schedules independently. PCP within one replica shares a
            # padded physical lane extent. The scheduler reports pre-SP rows.
            if context.dp_metadata is not None:
                counts = context.dp_metadata.num_tokens_across_dp_cpu
                if counts.device.type != "cpu":
                    raise ValueError("Expected host scheduling metadata for MoE source rows")
                scheduled = int(counts.max())
            elif self.dp_size > 1:
                raise ValueError("MoE requires synchronized DP schedule metadata")
            elif context.batch_descriptor is not None:
                scheduled = context.batch_descriptor.num_tokens
            else:
                scheduled = local_rows * self.sp_size
            bucket = max(1, (scheduled + self.sp_size - 1) // self.sp_size)
        if bucket < local_rows:
            raise ValueError(f"MoE source extent {bucket} is smaller than {local_rows} local rows")

        if bucket > local_rows:
            states = F.pad(states, (0, 0, 0, bucket - local_rows))
            ids = F.pad(ids, (0, 0, 0, bucket - local_rows), value=self.layout.num_experts)

        # Send the raw int32 IDs in the same HCCL message as BF16 activations.
        # Reinterpreting preserves every ID bit, including the padding sentinel.
        packet = torch.cat((states, ids.contiguous().view(states.dtype)), dim=1)
        received = packet.new_empty((self.source_count * bucket, packet.shape[1]))
        dist.all_gather_into_tensor(received, packet, group=self.source_group)
        hidden = states.shape[1]
        values, routes = received.split((hidden, packet.shape[1] - hidden), dim=1)
        return values.contiguous(), routes.contiguous().view(torch.int32), bucket

    def token_dispatch(self, states, indices):
        """Gather distinct source rows and pack them by local expert; router weights stay at the source."""
        # Load worker-only dependencies when the native backend is actually used.
        # pylint: disable=import-outside-toplevel
        from vllm.forward_context import get_forward_context
        from vllm_ascend.device.device_op import DeviceOperator

        ids = indices
        bucket = states.shape[0]
        if self.source_group is not None:
            states, ids, bucket = self._gather_source_rows(states, ids, get_forward_context())

        packed, inverse, counts, _ = DeviceOperator.npu_moe_init_routing(
            states, ids, active_num=ids.numel(), expert_num=self.layout.num_experts + 1,
            active_expert_range=[self.first, self.first + self.local_count],
        )
        return packed, counts.long(), ids, inverse, bucket

    def token_combine(self, values, ids, inverse, local_rows, bucket):
        """Restore [T,K,H] unweighted slots and return them to the ranks owning their token rows."""
        # Triton is optional until the accelerator backend executes.
        from hyper_rl.unified_execution.ops.moe.restore_slots import restore_slots  # pylint: disable=C0415

        slots = restore_slots(values, ids, inverse, self.first, self.local_count)

        local = return_slots(slots, bucket, self.source_index, self.group, sharded=self.sharded_rows,
                             replicas=self.replica_group)
        return local[:local_rows]
