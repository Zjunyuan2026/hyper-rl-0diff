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
"""Common expert ownership and routed-token boundary for BF16 inference."""

from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import torch


@dataclass(frozen=True)
class ExpertLayout:
    """Logical HP dimensions and contiguous global expert ownership for one worker."""

    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    ep_size: int
    ep_rank: int
    swiglu_limit: float | None = None

    def __post_init__(self) -> None:
        if (not 0 <= self.ep_rank < self.ep_size or self.num_experts % self.ep_size
                or not 1 <= self.top_k <= self.num_experts or min(self.hidden_size, self.intermediate_size) <= 0):
            raise ValueError(f"Invalid expert layout {self}")

    @property
    def local_count(self) -> int:
        """Number of complete experts on the current rank."""
        return self.num_experts // self.ep_size

    @property
    def first(self) -> int:
        """Global ID of the first locally owned expert."""
        return self.local_count * self.ep_rank

    def shard(self, name: str, table: torch.Tensor) -> torch.Tensor:
        """Select local rows from a global [E,O,I] projection without copying."""
        if table.ndim != 3 or table.size(0) != self.num_experts:
            raise ValueError(f"Expected full HP expert table for {name}")
        return table.narrow(0, self.first, self.local_count)

    def check_group(self, group: Any) -> None:
        """Reject a communication group with different rank ownership."""
        if group.size() != self.ep_size or group.rank() != self.ep_rank:
            raise ValueError("Expert group differs from the published HP shard")


_Layer = TypeVar("_Layer", contravariant=True)


class ExpertKernel(Protocol[_Layer]):
    """Execute one physical batch and return weighted [T,H] rows to their sources."""

    layout: ExpertLayout
    limit: int | None

    def __call__(self, layer: _Layer, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor,
                 active: torch.Tensor | None) -> torch.Tensor:
        """Consume a backend-specific layer binding and the original HP routing decisions."""
        ...


def run_experts(kernel: ExpertKernel[_Layer], layer: _Layer, states: torch.Tensor, ids: torch.Tensor,
                weights: torch.Tensor, active: torch.Tensor | None = None) -> torch.Tensor:
    """Normalize router shapes and tile synchronized collectives without changing the TopK order.

    An independent source schedule may have zero rows and still owe its peers a collective.
    A bounded kernel instead uses equal physical extents with a per-source live mask.
    """
    rows = states.size(0)
    top_k = kernel.layout.top_k
    if states.ndim != 2 or states.size(1) != kernel.layout.hidden_size:
        raise ValueError("Expert input must have shape [tokens, hidden_size]")
    ids = ids.reshape(rows, top_k).int().contiguous()
    weights = weights.reshape(rows, top_k)
    limit = kernel.limit
    if limit is None:
        if active is not None:
            raise ValueError("An independent source schedule cannot consume a physical row mask")
        return kernel(layer, states, ids, weights, None)
    if (limit <= 0 or not rows or active is None or active.shape != (rows,)
            or active.dtype != torch.bool or active.device != states.device):
        raise ValueError("Bounded expert communication requires a device boolean mask per physical row")
    weights = weights.float().contiguous()
    parts = []
    for start in range(0, rows, limit):
        tile = slice(start, min(start + limit, rows))
        parts.append(kernel(layer, states[tile], ids[tile], weights[tile], active[tile]))
    return parts[0] if len(parts) == 1 else torch.cat(parts)
