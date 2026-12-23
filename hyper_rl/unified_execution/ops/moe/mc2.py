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
"""FullMesh communication around the selected HP expert module."""

import os
from typing import Any

import torch
from torch import nn

from hyper_rl.unified_execution.ops.moe.routing import ExpertLayout


class MC2:
    """FullMesh dispatch/combine around HP's existing grouped matmuls and clamped SwiGLU."""

    def __init__(self, group: Any, layout: ExpertLayout, limit: int) -> None:
        # The operator package is optional in configuration and CPU processes.
        import torch_npu

        layout.check_group(group)
        self.layout = layout
        size, rank = layout.ep_size, layout.ep_rank
        experts, width = layout.num_experts, layout.hidden_size
        if not 0 < width <= 10240 or width % 32:
            raise ValueError("Unsupported A2 MC2 hidden width")
        available = (int(os.getenv("HCCL_BUFFSIZE", "200")) - 4) * 1024**2
        self.limit = min(256, limit, available // (size * min(layout.local_count, layout.top_k) * width * 4))
        if self.limit < 1:
            raise ValueError("Insufficient HCCL_BUFFSIZE for A2 MC2")
        comm = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        self._common = dict(group_ep=comm, ep_world_size=size, ep_rank_id=rank, moe_expert_num=experts,
                            comm_alg="fullmesh", expert_shard_type=0, shared_expert_rank_num=0, global_bs=0)
        self._dispatch = torch_npu.npu_moe_distribute_dispatch_v2
        self._combine = torch_npu.npu_moe_distribute_combine_v2

    @staticmethod
    def close() -> None:
        """vLLM owns the MC2 group and will release it with the worker."""

    @staticmethod
    def bind(layer: nn.Module) -> None:
        """Use HP's original checkpoint layout directly."""
        if layer.config.routing_weight_mode != "output" or layer.config.activation_dtype != "float32":
            raise ValueError("Unexpected HP expert computation")

    @staticmethod
    def refresh(layer: nn.Module) -> None:
        """MC2 reads the original parameters and needs no derived state."""

    def __call__(self, layer: nn.Module, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor,
                 active: torch.Tensor) -> torch.Tensor:
        rows, _, aux, counts, recv, _, scales = self._dispatch(
            x=x, expert_ids=ids, scales=None, x_active_mask=active, quant_mode=0, expert_token_nums_type=1,
            **self._common,
        )[:7]
        result = layer.compute_experts(rows, counts.long(), layer.gate_up_proj, layer.down_proj)
        return self._combine(expand_x=result, expert_ids=ids, assist_info_for_combine=aux, ep_send_counts=recv,
                             expert_scales=w, expand_scales=scales, x_active_mask=active, comm_quant_mode=0,
                             **self._common)
