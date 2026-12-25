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
"""Bind a built HP role to the same execution contract as its rollout worker."""

from torch import nn

from hyper_rl.unified_execution.batch_invariant import guard_training_numerics
from hyper_rl.unified_execution.models import get_model_family
from hyper_rl.unified_execution.models.structure import capture_training_structure
from hyper_rl.unified_execution.training.grouped_experts import bind_native_unpermute
from hyper_rl.unified_execution.training.grouped_query_attention import bind_gqa_v4_backend


def bind_training_role(model: nn.Module, plan: dict, *, actor: bool = False) -> None:
    """Publish the realized Actor structure before binding role-specific compute hooks."""
    family = get_model_family(plan["model_family"])
    if not family.uses_hp_checkpoint:
        if actor:
            plan["training_structure"] = capture_training_structure(model, plan)
        if family.moe:
            bind_native_unpermute(model)
    if plan["attention_backend"] == "flash_attention_npu_v4":
        bind_gqa_v4_backend(model)
    if "batch_invariant" in plan:
        guard_training_numerics(model, plan["batch_invariant"])
