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
"""Align local token rows at HP's shifted mHC boundary."""

from functools import wraps

from torch.nn import functional as F

from hyper_parallel.components.modules.mhc.pipelined_mhc import ShiftedPipelinedMhcModule


def bind_mhc_tiles(module: ShiftedPipelinedMhcModule) -> None:
    """Pad token-local inputs to complete HP tiles and discard unused output rows."""
    if type(module) is not ShiftedPipelinedMhcModule:
        raise ValueError("Shared mHC requires HP's unfused shifted implementation")
    if hasattr(module, "unified_token_tile"):
        return
    advance = module.advance
    tile = module.token_tile

    @wraps(advance)
    def aligned(previous_output, residual, previous_pre_mix, previous_post_mix, previous_residual_mix, norm_weight):
        rows = previous_output.size(1)
        tail = -rows % tile
        values = (previous_output, residual, previous_pre_mix, previous_post_mix, previous_residual_mix)
        if not tail:
            return advance(*values, norm_weight)
        padded = (F.pad(value, (0, 0) * (value.ndim - 2) + (0, tail)) for value in values)
        return tuple(value[:, :rows] for value in advance(*padded, norm_weight))

    module.advance = aligned
    module.unified_token_tile = tile
