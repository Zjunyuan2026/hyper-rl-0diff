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
"""Request-local expert output reuse for the independent strict HP inference replica."""
from typing import Callable

import torch


class PrefixExperts:
    """Keep fixed-width HP attention. Run the token-local MoE only on new positions."""

    def __init__(self, replica: torch.nn.Module, width: int) -> None:
        if replica.training or any(p.requires_grad for p in replica.parameters()):
            raise ValueError("Prefix reuse requires a frozen inference replica")
        self.width = width
        self.enabled = True
        self.end = 0
        self.start = 0
        self.rows = {}
        self.layers = len(replica.model.layers)
        for index, layer in enumerate(replica.model.layers):
            experts = layer.mlp.experts
            if not experts.compact_ep:
                raise ValueError("Strict decoding requires compact EP")
            layer.mlp.forward = self._bind(index, layer.mlp.forward)
            if hasattr(layer, "engram"):
                from ds41_storage import FrozenRows
                if isinstance(layer.engram.embed, FrozenRows):
                    layer.engram.embed = _FrozenLookup(layer.engram.embed, self)

    def enable(self, enabled: bool) -> bool:
        """Switch between full replay and prefix reuse between development requests."""
        self.enabled = enabled
        self.rows.clear()
        self.end = 0
        return enabled

    def advance(self, start: int, end: int) -> None:
        """A new prefill always invalidates the previous request, including profile runs."""
        if not self.enabled:
            return
        if start == 0:
            self.rows.clear()
        elif start != self.end or len(self.rows) != self.layers or end != start + 1:
            raise RuntimeError("Invalid strict decode cursor")
        if not 0 <= start < end <= self.width:
            raise ValueError("Invalid strict decode span")
        self.start, self.end = start, end

    def _bind(self, index: int, forward: Callable) -> Callable:
        def execute(hidden: torch.Tensor, **kwargs) -> torch.Tensor:
            if not self.enabled:
                return forward(hidden, **kwargs)
            if torch.is_grad_enabled() or hidden.ndim != 3 or hidden.shape[:2] != (1, self.width):
                raise RuntimeError("Expected a single fixed-width inference request")
            start, end = self.start, self.end
            if start == 0:
                self.rows[index] = torch.zeros_like(hidden)
            result = self.rows[index]
            # At width 512, peers may have both short and long prompts. All must enter
            # two EP rounds during prefill. Padding is overwritten before becoming visible.
            if start == 0 and self.width == 512:
                end = max(end, 256)
            # Bound the hot owner's transient working set during vLLM profiling.
            for left in range(start, end, 128):
                span = slice(left, min(end, left + 128))
                local = {}
                for name, value in kwargs.items():
                    if isinstance(value, torch.Tensor) and value.numel() == self.width:
                        value = value.reshape(-1)[span].reshape(*value.shape[:-1], -1)
                    local[name] = value
                result[:, span].copy_(forward(hidden[:, span], **local))
            # Keep cached rows independent of HP's residual additions and downstream views.
            return result.clone()

        return execute


class _FrozenLookup:
    """Only decode changed immutable Engram row IDs. Keep at most one call's worth of rows."""

    def __init__(self, lookup: Callable, cache: PrefixExperts) -> None:
        self.lookup = lookup
        self.cache = cache
        self.previous = None
        self.values = None

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        if not self.cache.enabled:
            return self.lookup(ids)
        flat = ids.detach().cpu().reshape(-1)
        if self.cache.start == 0 or self.previous is None or self.previous.shape != flat.shape:
            self.values = self.lookup(flat)
        else:
            changed = self.previous != flat
            if changed.any():
                self.values[changed] = self.lookup(flat[changed])
        self.previous = flat.clone()
        return self.values.view(*ids.shape, 256).to(ids.device, copy=True)
