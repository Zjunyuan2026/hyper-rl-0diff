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
"""Qwen3 family structure; all implementation choices remain explicit in RL YAML."""

from collections.abc import Iterator
from typing import Any

from ..registry import ModelFamily


def _expert_paths(config: Any) -> Iterator[str]:
    for index in range(config.num_hidden_layers):
        if index not in config.mlp_only_layers and (index + 1) % config.decoder_sparse_step == 0:
            yield f"model.layers.{index}.mlp.experts"


_ROLLOUT = "hyper_rl.unified_execution.models.qwen3.entrypoints"
_ATTENTION = "hyper_rl.unified_execution.models.qwen3.attention"

FAMILIES = (
    ModelFamily(
        rollout_module=_ROLLOUT,
        attention_backend="flash_attention_npu_v4",
        model_type="qwen3",
        vllm_architecture="HyperParallelQwen3ForCausalLM",
        execution_targets={
            "causal_lm": "transformers.models.qwen3.modeling_qwen3.Qwen3ForCausalLM",
            "decoder": "transformers.models.qwen3.modeling_qwen3.Qwen3Model",
            "layer": "transformers.models.qwen3.modeling_qwen3.Qwen3DecoderLayer",
            "attention": "transformers.models.qwen3.modeling_qwen3.Qwen3Attention",
            "rotary": "transformers.models.qwen3.modeling_qwen3.Qwen3RotaryEmbedding",
        },
        builder_target="hyper_rl.workers.adapters.qwen3.Qwen3AutoModel",
        gqa_factory=f"{_ATTENTION}.dense_attention",
        row_projections=("*.self_attn.o_proj", "*.mlp.down_proj"),
    ),
    ModelFamily(
        rollout_module=_ROLLOUT,
        attention_backend="flash_attention_npu_v4",
        model_type="qwen3_moe",
        ep_backends=("all_gather", "all_gather_rs"),
        vllm_architecture="HyperParallelQwen3MoeForCausalLM",
        execution_targets={
            "causal_lm": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeForCausalLM",
            "decoder": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeModel",
            "layer": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeDecoderLayer",
            "attention": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeAttention",
            "rotary": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeRotaryEmbedding",
            "router": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeTopKRouter",
            "moe_block": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock",
        },
        builder_target="hyper_rl.workers.adapters.qwen3.Qwen3AutoModel",
        gqa_factory=f"{_ATTENTION}.moe_attention",
        expert_paths=_expert_paths,
        expert_weight_suffix=".mlp.experts",
        row_projections=("*.self_attn.o_proj",),
    ),
)
