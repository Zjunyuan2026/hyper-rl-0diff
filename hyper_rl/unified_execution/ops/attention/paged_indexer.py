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
"""BF16 CANN Lightning Indexer on the original vLLM Index K pages."""

import torch

from hyper_parallel.components.ops.impl.dsa._lightning_indexer import (
    _load_indexer_op,
    lightning_indexer,
    sort_key_indices,
)
from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import KVPages


class PagedIndexer:
    """Keep one ratio's TND boundaries for a scheduler step, including shared-key reindex layers."""

    def __init__(self, offsets: torch.Tensor, lengths: torch.Tensor, ratio: int, maximum: int) -> None:
        if (ratio not in (1, 2) or not lengths.numel() or offsets.numel() != lengths.numel() + 1
                or offsets.dtype != torch.int32 or lengths.dtype != torch.int32):
            raise ValueError("Invalid paged indexer geometry")
        self.offsets = offsets
        self.ratio = ratio
        self.maximum = maximum // ratio
        self.used = lengths if ratio == 1 else lengths // 2
        self.residual = lengths % 2 if ratio == 2 else None

    @torch.no_grad()
    def select(self, query: torch.Tensor, weights: torch.Tensor, bank: KVPages, topk: int) -> torch.Tensor:
        """Score scheduled queries directly against strided PA_BBND keys and return logical IDs."""
        if (query.ndim != 4 or query.size(0) != 1 or weights.shape != query.shape[:3] or topk != 512
                or query.size(2) not in (8, 32) or query.size(3) != 128
                or query.dtype != torch.bfloat16 or bank.data.dtype != query.dtype
                or bank.data.shape[1:] != (128 // self.ratio, 1, 128)
                or bank.table.ndim != 2 or bank.table.size(0) != self.used.numel()
                or bank.table.dtype != torch.int32 or bank.table.size(1) * bank.data.size(1) < self.maximum):
            raise ValueError("Expected BF16 Index K pages and one block table row per request")
        op = _load_indexer_op()
        with torch.autocast(device_type=query.device.type, enabled=False):
            indices, _ = op(
                query[0].contiguous(), bank.data, weights[0].float().contiguous(), topk,
                cu_seqlens_q=self.offsets, seqused_k=self.used, cmp_residual_k=self.residual,
                block_table=bank.table, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=self.ratio,
            )
        # Match HP's contiguous Lightning Indexer, including right padding before SparseFlashMLA.
        ids = indices[:, 0]
        ordered = sort_key_indices(ids.masked_fill(ids < 0, self.maximum), self.maximum)
        return ordered.masked_fill(ordered == self.maximum, -1).int().unsqueeze(0)


@torch.no_grad()
def verify_indexer_order(device: torch.device, heads: int) -> None:
    """Check paged K addressing and the tied TopK boundary before capturing a graph."""
    # All 642 keys have equal scores. Select the last 512, then restore HP's ascending attention order.
    keys, topk = 642, 512
    query = torch.ones(1, 1, heads, 128, dtype=torch.bfloat16, device=device)
    weights = query.new_ones(1, 1, heads)
    offsets = torch.tensor([0, 1], dtype=torch.int32, device=device)
    expected = torch.arange(keys - topk, keys, device="cpu", dtype=torch.int32)
    for ratio in (1, 2):
        page = 128 // ratio
        count = (keys + page - 1) // page
        # Match vLLM's long KV offset and C1 scale plane or C2 SWA padding. A compact
        # read through any gap scores higher than the zero keys and changes the winners.
        storage = query.new_ones(count, page * (641 if ratio == 1 else 1024))
        data = storage[:, page * 512:page * 640].view(count, page, 1, 128)
        data.zero_()
        table = torch.arange(count, dtype=torch.int32, device=device).flip(0)[None]
        length = keys * ratio
        plan = PagedIndexer(offsets, offsets.new_full((1,), length), ratio, length)
        paged = plan.select(query, weights, KVPages(data, table), topk)
        dense = lightning_indexer(query, query.new_zeros(1, keys, 128), weights, ratio, topk,
                                  ((0, 1, 0, keys, 0),))
        if not all(torch.equal(ids[0, 0].cpu(), expected) for ids in (dense, paged)):
            raise RuntimeError(f"Lightning Indexer C{ratio} failed the page stride or descending logical ID tie check. "
                               "Check indexer-topk.patch and the matching host and kernel for key-stride.patch")
