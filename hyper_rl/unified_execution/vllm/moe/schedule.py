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
"""Physical token extents and live rows for bounded vLLM expert collectives."""

from functools import cached_property

import torch


class DPSchedule:
    """Use vLLM's step maximum for collective shapes, keeping local ownership of tokens."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.active = torch.ones(capacity, device=device, dtype=torch.bool)
        # Before the first step, capture each graph with its own physical extent.
        self.extent = 0

    @cached_property
    def slots(self) -> torch.Tensor:
        """Create constant row IDs outside the discardable weight pool on first use."""
        return torch.arange(self.active.numel(), device=self.active.device, dtype=torch.int32)

    def prepare(self, rows: int, extent: int) -> None:
        """Set the device mask once per step, outside all layer graphs."""
        if not 0 <= rows <= extent <= self.slots.numel() or not extent:
            raise ValueError("Invalid DP live rows or cross-rank token budget")
        self.extent = extent
        torch.lt(self.slots, rows, out=self.active)

    def prepare_decode(self, live: torch.Tensor) -> None:
        """Capture a fixed collective size and refresh the local mask on every graph replay."""
        size = live.numel()
        if live.ndim != 1 or live.dtype != torch.bool or not 0 < size <= self.active.numel():
            raise ValueError("Invalid Decode bucket mask")
        self.extent = size
        self.active[:size].copy_(live)
