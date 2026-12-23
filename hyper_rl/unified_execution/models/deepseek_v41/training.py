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
"""Single-document action scoring on the native HP decoder."""

import torch
from torch import nn


def response_log_probs(model: nn.Module, tokens: torch.Tensor, prompt_length: int) -> torch.Tensor:
    """Score actual sampled tokens using the previous row of a full causal forward.

    Args:
        model: Single-device HP model from build_deepseek_v41.
        tokens: Unpadded one-dimensional prompt followed by the sampled response.
        prompt_length: Positive count of context tokens before the first action.

    Returns:
        FP32 action log probabilities, differentiable unless called under no_grad.
    """
    if tokens.ndim != 1 or tokens.dtype != torch.long or tokens.numel() > model.unified_capacity:
        raise ValueError("Expected an unpadded int64 document within the DS4.1 capacity")
    if type(prompt_length) is not int or not 0 < prompt_length < tokens.numel():
        raise ValueError("Expected a nonempty prompt and response")
    rows = slice(prompt_length - 1, -1)
    logits = model(input_ids=tokens[None], use_cache=False, logits_to_keep=rows).logits[0]
    return logits.float().log_softmax(-1).gather(1, tokens[prompt_length:, None]).flatten()
