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
"""Per-instance layout adaptation for unsharded HP CSA2 and its native indexer."""

from functools import wraps

import torch
from torch.nn import functional as F

from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    CompressedSparseAttention2Module,
    QuantizedCompressedSparseAttention2Module,
)

from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import PagedSparseMLA


def _pad_bank(bank: torch.Tensor, width: int) -> torch.Tensor:
    remaining = width - bank.size(-2)
    if remaining < 0:
        raise ValueError(f"KV length {bank.size(-2)} exceeds the shared capacity {width}")
    return F.pad(bank, (0, 0, 0, remaining)) if remaining else bank


def bind_csa2_layout(attention: CompressedSparseAttention2Module, capacity: int,
                     *, core: PagedSparseMLA | None = None, indexer_backend: str = "native") -> None:
    """Bind fixed-width HP indexing and either the native or forward-only paged attention core.

    Args:
        attention: Local HP CSA2 layer with no cache quantization or context sharding.
        capacity: Common maximum document length used by Actor and rollout.
        core: Optional shared paged attention implementation.
        indexer_backend: Use the actual bank length for HP's CANN Lightning Indexer.
    """
    if type(attention) not in (CompressedSparseAttention2Module, QuantizedCompressedSparseAttention2Module):
        raise ValueError("Shared CSA2 requires the local unquantized HP implementation")
    if any(getattr(attention, attr, None) is not None for attr in ("_main_kv_qat_strategy", "_swa_kv_qat_strategy")):
        raise ValueError("Disable KV quantization before installing the BF16 layout")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("CSA2 capacity must be a positive integer")
    if hasattr(attention, "unified_capacity"):
        if (attention.unified_capacity != capacity or attention.unified_core is not core
                or attention.unified_indexer_backend != indexer_backend):
            raise ValueError("Cannot change CSA2 capacity or core after binding")
        return

    # HP constructs the banks inside forward. These two instance methods are the
    # narrowest boundaries before TopK and before HP offsets the compressed IDs.
    run = attention._run_sparse_attention
    compressed_width = capacity // max(1, attention.compress_ratio)

    @wraps(run)
    def attend(query, key_value, compressed_kv, topk_indices, query_offset, global_sequence_length,
               segment_starts, query_segments, raw_key_offset=0, main_key_offset=0, global_key_length=None):
        if query_offset or raw_key_offset or main_key_offset or key_value.size(-2) != global_sequence_length:
            raise ValueError("The shared CSA2 layout requires an unsharded raw bank")
        if core is not None:
            if (segment_starts is not None or query_segments is None or len(query_segments) != 1
                    or global_sequence_length > capacity):
                raise ValueError("Paged CSA2 requires one unpacked document within capacity")
            return core.full(query, key_value, compressed_kv, topk_indices, attention.sinks,
                             ratio=attention.compress_ratio, scale=attention.scaling)
        raw = _pad_bank(key_value, capacity)
        compressed = None if compressed_kv is None else _pad_bank(compressed_kv, compressed_width)
        return run(query, raw, compressed, topk_indices, query_offset, global_sequence_length,
                   segment_starts, query_segments, raw_key_offset, main_key_offset, global_key_length)

    indexer = getattr(attention, "indexer", None)
    if indexer is not None:
        if indexer.is_candidate_source or indexer.uses_candidates:
            raise ValueError("Candidate-pool indexing is outside the shared CSA2 layout")
        select = indexer._select_indices

        @wraps(select)
        def select_indices(query, key, *args, **kwargs):
            # Causal bounds still come from the actual query positions. A fixed
            # TopK width also stabilizes tie breaking at the selection boundary.
            return select(query, _pad_bank(key, compressed_width), *args, **kwargs)

        if indexer_backend == "native":
            indexer._select_indices = select_indices
    attention.unified_indexer_backend = indexer_backend
    attention._run_sparse_attention = attend
    attention.unified_core = core
    attention.unified_capacity = capacity
