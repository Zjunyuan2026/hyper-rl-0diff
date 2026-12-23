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
"""Adapt the dense and routed Qwen3 attention source layouts before HP parallelization."""

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules import GroupedQueryAttention
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.models.replacement import module_replacement


@module_replacement
def dense_attention(*, module: nn.Module, module_fqn: str, context: dict[str, Any]) -> nn.Module:
    """Use HP's GQA family and apply its checkpoint transforms for already materialized HF projections."""
    replacement = GroupedQueryAttention(module=module, module_fqn=module_fqn, context=context)
    if not module.q_proj.weight.is_meta:
        source = {name: parameter.detach() for name, parameter in module.named_parameters()}
        for transform in replacement.make_transforms():
            operation, = transform.operations
            converted = operation.convert(source, transform.source_patterns, transform.target_patterns)
            with torch.no_grad():
                for name, value in converted.items():
                    replacement.get_parameter(name).copy_(value)
    return replacement


def moe_attention(*, module: nn.Module, module_fqn: str, context: dict[str, Any]) -> nn.Module:
    """Keep Q/K norm parameters under the enclosing Qwen3-MoE attention module."""
    del module_fqn, context
    local = GroupedQueryAttentionModule(module=module)
    for name in ("q_norm", "k_norm"):
        setattr(local, name, RMSNormModule(module=getattr(local, name)))
    return local
