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
"""Align HP's shifted mHC and select its optional decode schedule."""

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from functools import update_wrapper, wraps
from importlib import import_module
import logging
from types import FunctionType, MethodType

import torch
from torch import nn

from torch.nn import functional as F

from hyper_parallel.components.modules.mhc.pipelined_mhc import ShiftedPipelinedMhcModule


def prepare_mhc_decode(capture_sizes: Iterable[int], hidden_size: int,
                       device: torch.device) -> Callable[[], AbstractContextManager]:
    """Keep the optional Hyper-Multicore runtime tensors alive across graph replays.

    Args:
        capture_sizes: Full decode graph buckets on the local worker.
        hidden_size: Width of a single mHC stream.
        device: Device of the local HP decoder.

    Returns:
        A context manager factory for the full decode forward only.
    """
    # Hyper-Multicore is optional for other recipes, including CPU tests.
    mhc = import_module("hyper_multicore.modules.mega_mhc.function")
    prepare = getattr(mhc, "prepare_mega_mhc_decode", None)
    if prepare is None:
        logging.getLogger(__name__).warning("Hyper-Multicore lacks mhc-decode. Using the default MegaMHC schedule.")
        return nullcontext
    return prepare(capture_sizes, hidden_size, device)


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


def ordered_hc_pre(hidden_states: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse HP streams in FP32, in the order used by its long training rows.

    On 910B, sum(dim=2) can change its reduction tree when only the number
    of tokens changes, even under Level 3. Round to BF16 once, after all adds.
    """
    terms = (pre_mix.unsqueeze(-1) * hidden_states.float()).unbind(dim=2)
    result = terms[0]
    for term in terms[1:]:
        result = result + term
    return result.to(hidden_states.dtype)


def bind_final_mhc(decoder: nn.Module) -> None:
    """Specialize the last stream reduction on this decoder only.

    HP calls the module-level _hc_pre directly at the output boundary. Keep
    the exact HP forward and all of its parameters, hooks and autograd paths.
    A private namespace prevents changing other HP models in the same process.
    """
    forward = decoder.forward.__func__
    if "_hc_pre" not in forward.__code__.co_names:
        raise RuntimeError("HP DS4.1 decoder no longer calls _hc_pre directly")
    if forward.__globals__.get("_hc_pre") is ordered_hc_pre:
        return
    namespace = dict(forward.__globals__, _hc_pre=ordered_hc_pre)
    bound = FunctionType(forward.__code__, namespace, forward.__name__, forward.__defaults__, forward.__closure__)
    bound.__kwdefaults__ = forward.__kwdefaults__
    decoder.forward = MethodType(update_wrapper(bound, forward), decoder)
