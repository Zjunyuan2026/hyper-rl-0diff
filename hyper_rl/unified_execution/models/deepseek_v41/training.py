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
"""HP training roles with continuous KV and differentiable action scoring."""

from collections.abc import Mapping
from math import lcm
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_mega_grouped_experts import EPMegaGroupedExperts
from hyper_parallel.components.ops import ops
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import model_factory

from hyper_rl.unified_execution.batch_invariant import initialize_batch_invariant
from hyper_rl.unified_execution.models.deepseek_v41.builder import check_fused_layer, guard_backends, select_backends
from hyper_rl.unified_execution.models.deepseek_v41.engram import publication_state, with_frozen_engram
from hyper_rl.unified_execution.models.deepseek_v41.host_lookup import SHARED_MODEL_SPEC, shared_factory
from hyper_rl.unified_execution.models.deepseek_v41.shared_engram import SharedTables
from hyper_rl.unified_execution.ops.attention.paged_indexer import verify_indexer_order
from hyper_rl.weight_sync.layout import local_tensor


def cp_query_alignment(heads: int) -> int:
    """Keep each CP slice on an Arch22 SWA query tile and a complete C2 pair."""
    if not 1 <= heads <= 256:
        raise ValueError("Invalid query head count for Arch22 SparseFlashMLA")
    return lcm(256 // heads, 2)


def build_training_model(pretrained_model_name_or_path: str, *, torch_dtype: str,
                         indexer_backend: str = "native", engram_directory: str | None = None,
                         **kwargs: Any) -> nn.Module:
    """Build the HP Actor or reference through the Trainer's normal pretrained loader.

    The training process owns the ops-transformer vendor. HP retains CSA2's
    unpadded KV, autograd function, checkpointing and parameter materialization.
    """
    if indexer_backend not in ("native", "cann"):
        raise ValueError("Unknown DS4.1 training indexer backend")
    if torch_dtype != "bfloat16":
        raise ValueError("DeepSeek-V4.1 training requires bfloat16")
    if not hasattr(torch, "npu") or "910B" not in torch.npu.get_device_name():
        raise RuntimeError("DeepSeek-V4.1 ascend_bf16 training requires an Ascend 910B")
    initialize_batch_invariant({})
    setup = kwargs.get("distributed_setup")
    use_mega_moe = setup is not None and setup.mesh_context.ep_size > 1
    previous = ops.get_backends()
    expected = select_backends(fused=True, indexer=indexer_backend, attention="cann")
    try:
        factory = model_factory(dict(
            use_mega_gate=True, use_mega_mhc=True, use_mega_moe=use_mega_moe, expert_dispatch_mode="push",
        ))
        if engram_directory:
            kwargs["model_spec"] = SHARED_MODEL_SPEC
            factory = shared_factory(factory, SharedTables(engram_directory), mesh=getattr(setup, "mesh_context", None))
        else:
            factory = with_frozen_engram(factory)
        model = HyperAutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path,
            model_factory=factory,
            torch_dtype=torch_dtype,
            config_overrides={
                "use_cache": False, "v41_indexer_loss_coeff": 0.0, "moe_aux_loss_coeff": 0.0,
                "router_aux_loss_coef": 0.0, "moe_router_bias_update_rate": 0.0,
                "router_bias_update_rate": 0.0, "moe_router_force_load_balancing": False,
            },
            **kwargs,
        )
        for layer in model.model.layers:
            check_fused_layer(layer)
            if use_mega_moe and not isinstance(layer.mlp.experts, EPMegaGroupedExperts):
                raise RuntimeError("Expected HP MegaMoE Push on every DeepSeek-V4.1 EP layer")
        if setup is not None and setup.mesh_context.cp_size > 1:
            model.unified_cp_query_alignment = cp_query_alignment(model.config.num_attention_heads)
        device = next(model.parameters()).device
        if indexer_backend == "cann":
            # The Actor and vLLM run with independent operator installations.
            verify_indexer_order(device, model.config.index_n_heads)
        model.unified_indexer_backend = indexer_backend
        guard_backends(model, expected, device)
    except Exception:
        ops.set_backends(previous)
        raise
    return model


def snapshot_training_state(model: nn.Module, rollout_schema: Mapping[str, torch.dtype], *,
                            initial: bool = False) -> dict[str, torch.Tensor]:
    """Export single-rank policy weights. Only the initial checkpoint includes frozen tables.

    HSDP may store FP32 master weights even when the worker uses BF16. The
    schema comes from the initial HP replica and preserves its FP32 exceptions.
    """
    state = model.state_dict()
    if state.keys() != rollout_schema.keys():
        raise ValueError("Training and rollout HP state names differ")
    if not initial:
        state = publication_state(state)
    snapshot = {}
    for name, value in state.items():
        local = local_tensor(value)
        if local.shape != value.shape:
            raise ValueError(f"Cannot export an incomplete HP shard for {name}")
        dtype = rollout_schema[name]
        if dtype != local.dtype and (local.dtype, dtype) != (torch.float32, torch.bfloat16):
            raise ValueError(f"Unexpected HP publication dtype for {name}: {local.dtype} -> {dtype}")
        snapshot[name] = local.detach().to(device="cpu", dtype=dtype, copy=True).contiguous()
    return snapshot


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
