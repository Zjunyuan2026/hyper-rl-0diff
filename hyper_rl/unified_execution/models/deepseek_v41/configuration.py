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
"""HP checkpoint identity for direct engines and vLLM worker plugins."""

from typing import Any

from transformers import AutoConfig, PretrainedConfig

from .registration import DEEPSEEK_V41


class DeepseekV41ReplayConfig(PretrainedConfig):
    """Scheduler metadata with HP-specific sparse attention settings nested in hp_recipe."""

    model_type = "hp_deepseek_v41"


def register_checkpoint(registry: Any, worker: type | None = None) -> None:
    """Expose the HP checkpoint without loading the model runtime in the API process."""
    AutoConfig.register(DeepseekV41ReplayConfig.model_type, DeepseekV41ReplayConfig, exist_ok=True)
    architecture = DEEPSEEK_V41.vllm_architecture
    registry.register_model(architecture, worker or f"{DEEPSEEK_V41.rollout_module}:{architecture}")
