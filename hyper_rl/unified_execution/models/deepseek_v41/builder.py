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
"""Shared BF16 HP DeepSeek-V4.1 model and execution policy."""

from functools import partial
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.mhc.pipelined_mhc import MegaShiftedPipelinedMhcModule
from hyper_parallel.components.modules.moe.router import MegaGateModule
from hyper_parallel.components.ops import ops
from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import model_factory

from hyper_rl.unified_execution.batch_invariant import guard_training_numerics, initialize_batch_invariant
from hyper_rl.unified_execution.models.deepseek_v41.engram import with_frozen_engram
from hyper_rl.unified_execution.models.deepseek_v41.host_lookup import shared_factory
from hyper_rl.unified_execution.models.deepseek_v41.shared_engram import SharedTables
from hyper_rl.unified_execution.modules.compressed_sparse_attention import bind_csa2_layout
from hyper_rl.unified_execution.ops.attention.paged_indexer import verify_indexer_order
from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import PagedSparseMLA
from hyper_rl.unified_execution.modules.shifted_mhc import bind_final_mhc, bind_mhc_tiles


_NATIVE = dict.fromkeys((
    "dsa_indexer", "deepseek_sparse_attention", "sinkhorn", "mhc_post", "rms_norm",
    "swiglu", "grouped_matmul", "moe_token_permute", "moe_token_unpermute", "moe_router",
), "native")
_ASCEND_BF16 = {
    "moe_router": "megagate",
    "rms_norm": "torch_npu",
    # Match BF16 MegaMoE Push rounding before FC2, including the gate=5.9375 boundary.
    "swiglu": "native",
    "grouped_matmul": "torch_npu",
    "moe_token_permute": "torch_npu",
    "moe_token_unpermute": "torch_npu",
}


def check_fused_layer(layer: nn.Module) -> None:
    """Require the same HP Gate and shifted mHC implementations on both roles."""
    if not isinstance(layer.mlp.gate, MegaGateModule):
        raise RuntimeError("Expected HP MegaGate for the DS4.1 ascend_bf16 backend")
    if not all(isinstance(mhc, MegaShiftedPipelinedMhcModule) for mhc in (layer.attn_hc, layer.ffn_hc)):
        raise RuntimeError("Expected HP MegaMHC for the DS4.1 ascend_bf16 backend")


def select_backends(*, fused: bool, indexer: str, attention: str) -> dict[str, str]:
    """Install the role's HP operators before model construction and retain the expected selection."""
    expected = dict(_NATIVE, dsa_indexer=indexer, deepseek_sparse_attention=attention)
    if fused:
        expected.update(_ASCEND_BF16)
    ops.set_backends({**ops.get_backends(), **expected})
    return expected


def guard_backends(model: nn.Module, expected: dict[str, str], device: torch.device) -> None:
    """Fail on process-wide numerical policy changes, including calls directly into the decoder."""
    model.model.register_forward_pre_hook(partial(_check_backends, expected=expected))
    if device.type == "npu":
        bind_final_mhc(model.model)
        guard_training_numerics(model.model, {})


def _check_backends(_module: nn.Module, _args: tuple, *, expected: dict[str, str]) -> None:
    selected = ops.get_backends()
    if any(selected.get(name) != value for name, value in expected.items()):
        raise RuntimeError("HP operator selection changed after DeepSeek-V4.1 setup")


def build_deepseek_v41(config: dict[str, Any], engram_assets_path: str | Path, *, capacity: int,
                       device: str | torch.device, attention_backend: str = "native",
                       indexer_backend: str = "native", fusion_backend: str = "native",
                       swa_backend: str = "explicit", rollout_experts: Any = None,
                       shared_tables: SharedTables | None = None) -> nn.Module:
    """Build one independent role from the same HP recipe, preserving HP parameter names.

    Args:
        config: The model.config mapping in HP's text recipe, with auxiliary objectives disabled.
        engram_assets_path: Matching HP Engram metadata for the vocabulary and layer layout.
        capacity: Maximum document length shared by all roles, including generated tokens.
        device: A selected single NPU, or CPU for reference tests.
        attention_backend: Shared choice for both roles, native or ascend_paged_bf16.
        indexer_backend: HP dsa_indexer backend shared by both roles, native or cann.
        fusion_backend: Use native HP or the shared ascend_bf16 MegaGate, MegaMHC and NPU ops.
        swa_backend: For paged BF16, use explicit indices or aligned implicit windows matching HP training.
        shared_tables: External frozen tables for the unified vLLM worker.
        rollout_experts: Optional worker-side factory for a sharded checkpoint load.
    """
    device = torch.device(device)
    if fusion_backend not in ("native", "ascend_bf16"):
        raise ValueError(f"Unknown DS4.1 fusion backend {fusion_backend}")
    fused = fusion_backend == "ascend_bf16"
    if fused and device.type != "npu":
        raise ValueError("DS4.1 ascend_bf16 fusion requires NPU")
    if attention_backend not in ("native", "ascend_paged_bf16"):
        raise ValueError(f"Unknown DS4.1 attention backend {attention_backend}")
    if swa_backend not in ("explicit", "aligned") or (swa_backend == "aligned" and attention_backend == "native"):
        raise ValueError("DS4.1 SWA requires explicit or aligned, with aligned restricted to ascend_paged_bf16")
    if indexer_backend not in ("native", "cann"):
        raise ValueError(f"Unknown DS4.1 indexer backend {indexer_backend}")
    if indexer_backend == "cann" and (
            attention_backend != "ascend_paged_bf16" or config["index_head_dim"] != 128
            or config["index_n_heads"] not in (8, 32)):
        raise ValueError("CANN Indexer requires ascend_paged_bf16 and 8 or 32 index heads of dimension 128")
    if attention_backend == "ascend_paged_bf16" and (
            device.type != "npu" or config["head_dim"] != 512 or config["sliding_window"] != 128
            or config["index_topk"] != 512 or config["num_key_value_heads"] != 1):
        raise ValueError("Paged DS4.1 requires NPU, head_dim=512, window=128, TopK=512 and one KV head")
    if device.type not in ("cpu", "npu"):
        raise ValueError("The shared DS4.1 baseline supports CPU and Ascend")
    if type(capacity) is not int or not 1 <= capacity <= config["max_position_embeddings"]:
        raise ValueError("Invalid DS4.1 document capacity")
    for key in ("v41_vision_enabled", "v41_dspark_depth", "v41_dspark_target_layer_ids", "v41_candidate_topk_blocks",
                "moe_router_force_load_balancing", "v41_indexer_loss_coeff", "moe_aux_loss_coeff",
                "moe_router_bias_update_rate", "quantization_config"):
        if config.get(key):
            raise ValueError(f"Disable {key} for the DS4.1 BF16 policy")
    if config.get("engram_storage_backend", "device") != "device":
        raise ValueError("The DS4.1 baseline needs device-resident Engram weights")
    recipe = dict(config, v41_indexer_loss_coeff=0.0)
    hp_config = build_config(recipe, str(engram_assets_path))
    if fused and hp_config.scoring_func != "sqrtsoftplus":
        raise ValueError("DS4.1 MegaGate requires sqrtsoftplus routing")
    if fused and find_spec("hyper_multicore") is None:
        raise RuntimeError("Install hyper_multicore for DS4.1 ascend_bf16 fusion")
    if device.type == "npu":
        initialize_batch_invariant({})
    core = None
    if attention_backend == "ascend_paged_bf16":
        core = PagedSparseMLA(device, config["num_attention_heads"], tuple(config["v41_compress_ratios"]),
                              swa_backend=swa_backend)
    if indexer_backend == "cann":
        if "910B" not in torch.npu.get_device_name(device):
            raise ValueError("Paged Lightning Indexer currently supports Ascend 910B only")
        verify_indexer_order(device, config["index_n_heads"])
    expected = select_backends(fused=fused, indexer=indexer_backend, attention="native")
    # Rollout EP reuses the HP gate and shared expert, with a different routed expert transport.
    builder = model_factory(dict(use_mega_moe=False, use_mega_mhc=fused, use_mega_gate=fused))
    if shared_tables is not None:
        builder = shared_factory(builder, shared_tables, rollout=True)
    else:
        builder = with_frozen_engram(builder)
    if rollout_experts is not None:
        model = rollout_experts.build(builder, hp_config)
    elif shared_tables is not None:
        from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state

        with torch.device("meta"):
            model = builder(hp_config)
        model.to(dtype=torch.bfloat16).to_empty(device=device)
        rebuild_materialized_state(model, MaterializationContext(reason="checkpoint_load", device=device))
        model.to(dtype=torch.bfloat16)
    else:
        model = builder(hp_config).to(device=device, dtype=torch.bfloat16)
    for layer in model.model.layers:
        bind_csa2_layout(layer.self_attn, capacity, core=core, indexer_backend=indexer_backend)
        if fused:
            check_fused_layer(layer)
        else:
            bind_mhc_tiles(layer.attn_hc)
            bind_mhc_tiles(layer.ffn_hc)
    model.unified_capacity = capacity
    model.unified_attention_backend = attention_backend
    model.unified_swa_backend = swa_backend
    model.unified_indexer_backend = indexer_backend
    model.unified_fusion_backend = fusion_backend
    guard_backends(model, expected, device)
    return model
