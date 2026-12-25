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
"""Metadata for HP checkpoint workers in vLLM and the distributed Trainer."""

from ..registry import ModelFamily


_DS = "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41"
DEEPSEEK_V41 = ModelFamily(
    rollout_module="hyper_rl.unified_execution.models.deepseek_v41.rollout",
    model_type="deepseek_v41",
    attention_backend="sparse_flash_mla",
    ep_backends=("mc2", "cann_megamoe"),
    vllm_architecture="HyperParallelDeepseekV41ForCausalLM",
    execution_targets={
        "causal_lm": f"{_DS}.DeepseekV41ForCausalLM",
        "decoder": f"{_DS}.DeepseekV41Model",
        "layer": f"{_DS}.DeepseekV41DecoderLayer",
        "attention": ("hyper_parallel.components.modules.attention.compressed_sparse_attention2."
                      "QuantizedCompressedSparseAttention2Module"),
        "router": f"{_DS}.DeepseekV41GateModule",
        "moe_block": f"{_DS}.DeepseekV41MoE",
    },
    builder_target="hyper_rl.unified_execution.models.deepseek_v41.builder.build_deepseek_v41",
    gqa_factory=None,
    row_projections=(),
    attention_output="o_b_proj",
    checkpoint_registration="hyper_rl.unified_execution.models.deepseek_v41.configuration.register_checkpoint",
)

FAMILIES = (DEEPSEEK_V41,)
