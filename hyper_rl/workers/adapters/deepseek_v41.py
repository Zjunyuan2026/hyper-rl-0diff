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
"""Adapt a single DeepSeek document to HyperParallel's packed and CP execution paths."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial, wraps
from typing import Any

import torch


def _bind_tp_indexer_selection(model: torch.nn.Module) -> None:
    """Keep CSA2's in-place mask off the TP collective's autograd leaf."""
    # pylint: disable=import-outside-toplevel
    from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import CSA2Indexer

    for module in model.modules():
        if isinstance(module, CSA2Indexer) and "_select_indices" not in vars(module):
            # Only selection returns integer IDs. The projections still feed the differentiable Indexer KL.
            module._select_indices = torch.no_grad()(module._select_indices)  # pylint: disable=protected-access


def bind_context_parallel(model: torch.nn.Module, mesh: Any) -> None:
    """Use the CP mesh already bound by HyperParallel to every CSA2 layer."""
    from hyper_parallel.models.deepseek_v41.data.processor import DeepseekV41Runtime  # pylint: disable=C0415

    contexts = [getattr(layer.self_attn, "cp_context", None) for layer in model.model.layers]
    cp_mesh = getattr(contexts[0], "mesh", None) if contexts else None
    if (cp_mesh is None or cp_mesh.size() != mesh.cp_size
            or any(getattr(ctx, "mesh", None) is not cp_mesh for ctx in contexts)):
        raise ValueError("DeepSeek-V4.1 requires all CSA2 layers to share the configured CP mesh")
    if mesh.tp_size > 1:
        _bind_tp_indexer_selection(model)
    model.unified_cp_mesh = cp_mesh
    # Align the global padded length before HP partitions the document. No padding is inserted between ranks.
    local_multiple = mesh.tp_size if mesh.sequence_parallel or mesh.ep_size > 1 else 1
    model.unified_sequence_multiple = mesh.cp_size * local_multiple * getattr(model, "unified_cp_query_alignment", 1)
    model.rl_prepare_cp_batch = partial(_prepare_cp_batch, DeepseekV41Runtime(include_image_sequence_start=False))
    indexers = (getattr(layer.self_attn, "indexer", None) for layer in model.model.layers)
    active = tuple(dict.fromkeys(module for module in indexers if getattr(module, "loss_coeff", 0)))
    if active:
        model.rl_aux_loss_scope = partial(_indexer_loss_scope, active, cp_mesh.get_local_rank())


@contextmanager
def _indexer_loss_scope(indexers, rank, attention_mask):
    """Match the compact CP1 Indexer KL on each right-padded Actor micro-batch."""
    valid = int(attention_mask.bool().sum().item())
    if attention_mask.shape[0] != 1 or valid == 0:
        raise ValueError("DeepSeek-V4.1 Indexer requires one nonempty document")

    def align(module, args, output, *, coefficient):
        del args  # The forward hook only needs the selected indices.
        # HP divides by local query count and injects KL independently of
        # Actor loss scaling. The sum over CP owners needs one document mean.
        indices = output.topk_indices
        width = indices.shape[1]
        module.loss_coeff = coefficient * width / valid
        keep = max(0, valid - rank * width)
        if keep >= width:
            return output
        # HP treats rows with no selected keys as zero KL, including dK.
        # Leave valid queries and the shared KV bank untouched.
        masked = indices.clone()
        masked[:, keep:] = -1
        return replace(output, topk_indices=masked)

    # Keep hooks installed for activation recomputation, then restore the
    # original model even when the micro-batch fails before backward.
    with ExitStack() as stack:
        for module in indexers:
            coefficient = module.loss_coeff
            stack.callback(setattr, module, "loss_coeff", coefficient)
            handle = module.register_forward_hook(partial(align, coefficient=coefficient))
            stack.callback(handle.remove)
        yield


def _prepare_cp_batch(runtime: Any, batch: dict[str, torch.Tensor], mask: torch.Tensor,
                      context: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Preserve the dense Actor's query coordinates through HP's single-document runtime."""
    from hyper_parallel.data.parallel.batch_parallel import CPBatchSharder  # pylint: disable=C0415

    if mask.shape[0] != 1 or not mask.shape[1]:
        raise ValueError("DeepSeek-V4.1 CP requires one global document per forward")
    valid = mask.bool()
    has_gap = (valid[:, 1:] & ~valid[:, :-1]).any()
    if not bool(valid[0, 0] & ~has_gap):
        raise ValueError("DeepSeek-V4.1 CP requires a nonempty right-padded sequence")
    # Keep the causal tail so even padding-only ranks enter all collectives.
    # HP requires boundaries covering the entire aligned stream. Router and
    # Actor loss masks exclude the tail without shifting any target coordinates.
    batch["router_token_mask"] = valid
    batch["cu_seq_lens"] = torch.tensor([0, mask.shape[1]], dtype=torch.long, device="cpu")
    fields = frozenset(("input_ids", "labels", "router_token_mask"))
    local = CPBatchSharder(context, token_fields=fields).shard(batch)
    inputs = runtime.build(batch=local, parallel_context=context)
    inputs["router_token_mask"] = local["router_token_mask"]
    return local, inputs


def _restore_logits(outputs: Any, keep: torch.Tensor, packed_shape: torch.Size, valid: int) -> None:
    """Scatter valid logits back into the original dense batch layout."""
    logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
    if logits.shape[:2] != packed_shape:
        raise RuntimeError(f"Expected complete DeepSeek logits for {packed_shape}, got {logits.shape}")
    if valid != keep.shape[1] or valid != packed_shape[1]:
        restored = logits.new_zeros((*keep.shape, logits.shape[-1]))
        restored[keep] = logits[0, :valid]
        if isinstance(outputs, dict):
            outputs["logits"] = restored
        else:
            outputs.logits = restored


def bind_dense_batch_forward(model: torch.nn.Module, *, sequence_multiple: int = 1) -> torch.nn.Module:
    """Accept dense ``[batch, sequence]`` inputs on the packed V4.1 forward.

    Rows are flattened into one stream (right padding dropped) and the stream
    is treated as a single document. Callers must keep one document per
    forward (``micro_batch_size=1``) to preserve per-document semantics.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    architectures = tuple(getattr(getattr(model, "config", None), "architectures", ()) or ())
    if model_type not in ("deepseek_v41", "deepseek_v4") or (
            "DeepseekV41ForCausalLM" not in architectures and "DeepseekV4ForCausalLM" not in architectures):
        raise ValueError("Dense batch adaptation requires the DeepSeek-V4(.1) training model")
    if getattr(model, "rl_dense_batch_forward", False):
        return model
    if getattr(model, "model", None) is None:
        raise ValueError("Dense batch adaptation requires a causal-LM backbone")
    if sequence_multiple > 1 and "DeepseekV41ForCausalLM" in architectures:
        _bind_tp_indexer_selection(model)
    original_forward = model.forward

    @wraps(original_forward)
    def dense_forward(
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        use_cache: bool = None,
        **kwargs: Any,
    ):
        if use_cache:
            raise ValueError("RL DeepSeek-V4.1 batches do not use a KV cache")
        if (input_ids is None or attention_mask is None
                or input_ids.dim() != 2 or input_ids.shape != attention_mask.shape):
            # Config-shaped or already packed calls pass through unchanged.
            return original_forward(
                input_ids=input_ids if input_ids is not None else kwargs.get("input_ids"),
                attention_mask=None if (
                    isinstance(attention_mask, torch.Tensor) and attention_mask.dim() != 2
                ) else attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        if input_ids.shape[0] != 1:
            raise ValueError("DeepSeek packed RL requires one document per forward (micro_batch_size=1)")
        keep = attention_mask.bool()
        packed_ids = input_ids[keep].unsqueeze(0)
        valid = packed_ids.shape[1]
        if not valid:
            raise ValueError("DeepSeek packed rows must contain at least one token")
        # TP-extend-EP splits tokens even without dense sequence parallelism.
        # Align after compaction, keeping all synthetic tokens strictly causal and trailing.
        padding = (-valid) % sequence_multiple
        if position_ids is not None:
            position_ids = position_ids.expand_as(input_ids)[keep].unsqueeze(0)
        mask = kwargs.get("router_token_mask")
        if mask is not None:
            mask = mask.expand_as(input_ids)[keep].unsqueeze(0)
            kwargs["router_token_mask"] = torch.nn.functional.pad(mask, (0, padding), value=False)
        if padding:
            pad_id = getattr(model.config, "pad_token_id", None) or 0
            packed_ids = torch.nn.functional.pad(packed_ids, (0, padding), value=pad_id)
            offsets = torch.arange(packed_ids.shape[1], device=packed_ids.device).unsqueeze(0)
            if mask is None:
                kwargs["router_token_mask"] = offsets < valid
            if position_ids is None:
                position_ids = offsets
            else:
                tail = position_ids[:, -1:] + offsets[:, :padding] + 1
                position_ids = torch.cat((position_ids, tail), dim=1)
        outputs = original_forward(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=position_ids,
            use_cache=False,
            **kwargs,
        )
        _restore_logits(outputs, keep, packed_ids.shape, valid)
        return outputs

    model.forward = dense_forward
    model.rl_dense_batch_forward = True
    return model


__all__ = ["bind_context_parallel", "bind_dense_batch_forward"]
