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
"""BF16 DS4.1 SparseFlashMLA on Ascend 910B/910C for contiguous and scheduled requests."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from hyper_rl.unified_execution.batch_invariant import verify_batch_invariant

_WINDOW = 128
_TOPK = 512
_DIM = 512


@dataclass(frozen=True)
class KVPages:
    """One original or compressed PA_BBND bank with one block table row per request."""

    data: torch.Tensor
    table: torch.Tensor

    @classmethod
    def from_bank(cls, bank: torch.Tensor, block_size: int) -> "KVPages":
        """Use a view of contiguous complete pages, padding only when the final page is short."""
        if bank.ndim != 2 or bank.size(1) != _DIM or not bank.size(0) or block_size not in (64, 128):
            raise ValueError("Expected a nonempty [tokens, 512] bank with block size 64 or 128")
        tail = -bank.size(0) % block_size
        if tail:
            bank = F.pad(bank, (0, 0, 0, tail))
        pages = bank.contiguous().view(-1, block_size, 1, _DIM)
        table = torch.arange(pages.size(0), device=bank.device, dtype=torch.int32).unsqueeze(0)
        return cls(pages, table)

    def validate(self, length: int, block_size: int, device: torch.device, requests: int = 1) -> None:
        """Check layout without reading device-owned table values during decode."""
        if (self.data.shape[1:] != (block_size, 1, _DIM) or self.data.dtype != torch.bfloat16
                or self.data.device != device or self.table.device != device):
            raise ValueError("Expected BF16 PA_BBND KV on the query device")
        blocks = (length + block_size - 1) // block_size
        if (self.table.ndim != 2 or self.table.size(0) != requests or self.table.size(1) < blocks
                or self.table.dtype != torch.int32):
            raise ValueError("Expected an int32 block table covering each logical bank")


def causal_window(length: int, queries: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ascending absolute positions for the causal suffix and valid counts before -1 padding."""
    if not 0 < queries <= length:
        raise ValueError("Query suffix must be nonempty and fit the logical sequence")
    return _window(torch.arange(length - queries, length, dtype=torch.int32, device=device))


def _window(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ends = positions.int()[:, None] + 1
    columns = torch.arange(_WINDOW, dtype=torch.int32, device=positions.device)
    indices = (ends - _WINDOW).clamp_min(0) + columns
    return indices.masked_fill(indices >= ends, -1).unsqueeze(1), ends.clamp_max(_WINDOW)


@dataclass(frozen=True)
class SparsePlan:
    """Query geometry and tiling for one compression ratio, shared by layers within one step."""

    ratio: int
    size: int
    max_length: int
    window: torch.Tensor | None
    metadata: torch.Tensor
    options: dict


class PagedSparseMLA:
    """One shared operator for HP's sequential pages and externally managed vLLM pages."""

    def __init__(self, device: torch.device, heads: int, ratios: tuple[int, ...], *,
                 swa_backend: str = "explicit") -> None:
        if device.type != "npu":
            raise ValueError("Paged BF16 SparseFlashMLA requires an Ascend 910B/910C")
        if heads not in (1, 2, 4, 8, 16, 32, 64, 128) or not set(ratios) <= {0, 1, 2}:
            raise ValueError("Unsupported DS4.1 head count or compression ratio")
        if swa_backend not in ("explicit", "aligned"):
            raise ValueError(f"Unknown DS4.1 SWA backend {swa_backend}")
        verify_batch_invariant({})
        # The CPU and native HP paths must not initialize vLLM or load its optional NPU extension.
        from vllm_ascend.device.device_config import (  # pylint: disable=C0415
            AscendDeviceType, check_ascend_device_type, get_ascend_device_type,
        )
        from vllm_ascend.utils import enable_custom_op  # pylint: disable=C0415

        check_ascend_device_type()
        if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
            raise ValueError("This BF16 page layout requires the A2/A3 vLLM-Ascend backend")
        if swa_backend == "aligned" and (heads not in (16, 64) or get_ascend_device_type() != AscendDeviceType.A2):
            raise ValueError("Aligned SWA requires the tested A2 geometry with 16 or 64 query heads")

        if not enable_custom_op():
            raise RuntimeError("Load the vLLM-Ascend custom OPP before NPU initialization")
        from vllm_ascend.attention.dsa_v41 import pad_sparse_indices  # pylint: disable=C0415

        self._pad_indices = pad_sparse_indices
        self._heads = heads
        self._aligned_swa = swa_backend == "aligned"
        self._ops = torch.ops._C_ascend
        self._plans: dict[int, tuple[tuple, SparsePlan]] = {}
        self._check_branches(device, set(ratios))
        if self._aligned_swa:
            self._check_alignment(device)

    @torch.no_grad()
    def _check_alignment(self, device: torch.device) -> None:
        # These suffixes expose an unpatched kernel even when page order is stable.
        length = 266
        rng = torch.Generator(device="cpu").manual_seed(71)
        q = torch.randn(self._heads, length, _DIM, generator=rng, device="cpu", dtype=torch.float32)
        query = q.transpose(0, 1).contiguous().to(device=device, dtype=torch.bfloat16)
        values = torch.randn(length, _DIM, generator=rng, device="cpu", dtype=torch.float32)
        bank = KVPages.from_bank(values.to(device=device, dtype=torch.bfloat16), _WINDOW)
        sinks = torch.randn(self._heads, generator=rng.manual_seed(42), device="cpu", dtype=torch.float32).to(device)

        def run(size: int) -> torch.Tensor:
            out = self.forward(query[-size:], bank, sinks, length=length, ratio=0, compressed=None,
                               indices=None, scale=_DIM ** -0.5)
            return out.cpu().contiguous().view(torch.int16)

        full = run(length)
        if any(not torch.equal(run(size), full[-size:]) for size in (1, 17)):
            raise RuntimeError("SWA suffix differs from full prefill. Load arch22-aligned-swa.patch")

    @torch.no_grad()
    def _check_branches(self, device: torch.device, ratios: set[int]) -> None:
        # An affected Level 3 planner can silently drop either bank on single-token decode.
        length = _WINDOW + 1
        query = torch.zeros(1, self._heads, _DIM, dtype=torch.bfloat16, device=device)
        sinks = torch.zeros(self._heads, device=device, dtype=torch.float32)
        raw = query.new_zeros(length, _DIM)
        raw[:, 0] = 1
        for ratio in sorted(ratios):
            count = length // ratio if ratio else 0
            values = query.new_zeros(count, _DIM)
            values[:, 1] = 1
            ids = torch.arange(count, device=device, dtype=torch.int32)[None] if ratio else None
            result = self.forward(query, KVPages.from_bank(raw, _WINDOW), sinks, length=length, ratio=ratio,
                                  compressed=KVPages.from_bank(values, _WINDOW // ratio) if ratio else None,
                                  indices=ids, scale=_DIM ** -0.5)
            expected = (torch.tensor([_WINDOW, count], device="cpu") / (_WINDOW + count + 1)).bfloat16()
            if not torch.equal(result[0, :, :2].cpu(), expected.expand(self._heads, 2)):
                raise RuntimeError(f"SparseFlashMLA Level 3 visibility check failed for ratio {ratio}. "
                                   "Check the installed Arch22 metadata kernel before running DS4.1")

    @torch.no_grad()
    def verify_page_order(self, device: torch.device) -> None:
        """Check sparse loads on the installed kernel before using engine-owned pages."""
        # At length 255 the first visible pair is (127, 128). This fixed BF16 input exposes a
        # rounding difference if the kernel sorts that pair by physical address. Keep policy RNG intact.
        generator = torch.Generator(device="cpu").manual_seed(109)
        values = torch.randn(2 * _WINDOW, _DIM, generator=generator, device="cpu", dtype=torch.float32).bfloat16()
        values[:, 1:].sign_()
        bank = KVPages.from_bank(values.to(device), _WINDOW)
        reverse = KVPages(bank.data.flip(0), bank.table.flip(1))
        query = bank.data.new_zeros((1, self._heads, _DIM))
        query[..., 0] = -101 / 2048
        sinks = torch.zeros(self._heads, dtype=torch.float32, device=device)

        def run(pages: KVPages) -> torch.Tensor:
            return self.forward(query, pages, sinks, length=2 * _WINDOW - 1, ratio=0,
                                compressed=None, indices=None, scale=1.0)

        ordered, reversed_pages = run(bank), run(reverse)
        if not torch.equal(ordered.cpu().view(torch.int16), reversed_pages.cpu().view(torch.int16)):
            raise RuntimeError("SparseFlashMLA changed output on reversed pages. "
                               "Rebuild the Arch22 kernel with arch22-ordered-kv.patch")

    def _plan(self, device: torch.device, length: int, size: int, ratio: int) -> SparsePlan:
        # These tensors depend only on logical geometry, never on weights, KV contents or page IDs.
        # Keep just the last shape per ratio for the sequential layers of this eager model.
        shape = (device, length, size)
        cached = self._plans.get(ratio)
        if cached is not None and cached[0] == shape:
            return cached[1]
        lengths = torch.tensor([0, size, length], device=device, dtype=torch.int32)
        positions = None
        if not ratio and not self._aligned_swa:
            positions = torch.arange(length - size, length, device=device, dtype=torch.int32)
        plan = self.batch_plan(lengths[:2], lengths[2:], positions, ratio, size, size, length)
        self._plans[ratio] = shape, plan
        return plan

    def batch_plan(self, offsets: torch.Tensor, lengths: torch.Tensor, positions: torch.Tensor | None,
                   ratio: int, size: int, max_query: int, max_length: int) -> SparsePlan:
        """Build a single TND plan for all live requests, using absolute positions for SWA."""
        explicit = not ratio and not self._aligned_swa
        if (ratio not in (0, 1, 2) or offsets.numel() != lengths.numel() + 1
                or not lengths.numel() or (explicit and (positions is None or positions.numel() != size))):
            raise ValueError("Invalid paged SparseFlashMLA batch geometry")
        window, valid = _window(positions) if explicit else (None, None)
        compressed = lengths // ratio if ratio else None
        options = dict(
            cu_seqlens_q=offsets, seqused_ori_kv=lengths, seqused_cmp_kv=compressed,
            cmp_residual_kv=lengths % 2 if ratio == 2 else None, cmp_ratio=ratio, ori_topk_length=valid,
            ori_mask_mode=0 if explicit else 4, cmp_mask_mode=3 if ratio else 0, ori_win_left=_WINDOW - 1,
            ori_win_right=0, layout_q="TND", layout_kv="PA_BBND",
        )
        metadata = self._ops.npu_sparse_flash_mla_metadata(
            self._heads, 1, _DIM, **options, batch_size=lengths.numel(), max_seqlen_q=max_query,
            max_seqlen_ori_kv=max_length, max_seqlen_cmp_kv=max_length // ratio if ratio else 0,
            ori_topk=_WINDOW if explicit else 0, cmp_topk=_TOPK if ratio else 0,
            has_ori_kv=True, has_cmp_kv=bool(ratio),
        )
        return SparsePlan(ratio, size, max_length, window, metadata, options)

    def forward(self, query: torch.Tensor, raw: KVPages, sinks: torch.Tensor, *, length: int, ratio: int,
                compressed: KVPages | None, indices: torch.Tensor | None, scale: float,
                plan: SparsePlan | None = None) -> torch.Tensor:
        """Attend the scheduled queries using already projected, rotated paged KV.

        Args:
            query: Contiguous BF16 [T, heads, 512] in absolute sequence order.
            raw: Original KV pages with 128 tokens per block.
            sinks: One attention sink per head.
            length: Longest logical sequence length including current queries.
            ratio: Zero for SWA, one or two for a compressed source or consumer.
            compressed: Completed compressed groups, with 128 / ratio rows per block.
            indices: Causal, ascending HP compressed indices [T, K], padded on the right with -1.
            scale: HP attention scale.
            plan: Per-step TND metadata. Omit for one contiguous document.

        Returns:
            BF16 [T, heads, 512] before inverse RoPE and output projection.
        """
        size = query.size(0)
        requests = plan.options["seqused_ori_kv"].numel() if plan is not None else 1
        if plan is not None and (plan.size, plan.max_length, plan.ratio) != (size, length, ratio):
            raise ValueError("Scheduled queries and SparseFlashMLA plan disagree")
        if (not 0 < size <= length * requests or query.shape[1:] != (self._heads, _DIM)
                or query.dtype != torch.bfloat16 or sinks.shape != (self._heads,) or sinks.device != query.device):
            raise ValueError("Invalid DS4.1 query suffix or sinks")
        if ratio not in (0, 1, 2) or bool(ratio) != (compressed is not None) or bool(ratio) != (indices is not None):
            raise ValueError("Compressed pages and HP indices must match the compression ratio")
        raw.validate(length, _WINDOW, query.device, requests)
        count = length // ratio if ratio else 0
        if ratio:
            compressed.validate(count, _WINDOW // ratio, query.device, requests)
            if (indices.ndim != 2 or indices.size(0) != size or indices.size(1) > _TOPK
                    or indices.device != query.device or indices.dtype not in (torch.int32, torch.int64)):
                raise ValueError("Expected HP compressed indices [queries, K] with K <= 512")
        inputs = (query, raw.data, sinks) if compressed is None else (query, raw.data, sinks, compressed.data)
        if torch.is_grad_enabled() and any(value.requires_grad for value in inputs):
            raise RuntimeError("Paged SparseFlashMLA forward has no deterministic fused backward")
        if plan is None:
            plan = self._plan(query.device, length, size, ratio)
        output, _ = self._ops.npu_sparse_flash_mla(
            query.contiguous(), ori_kv=raw.data, ori_block_table=raw.table, ori_sparse_indices=plan.window,
            cmp_kv=compressed.data if ratio else None, cmp_block_table=compressed.table if ratio else None,
            cmp_sparse_indices=self._pad_indices(indices, _TOPK) if ratio else None, sinks=sinks.float(),
            metadata=plan.metadata, softmax_scale=scale, topk_value_mode=1, return_softmax_lse=False, **plan.options,
        )
        return output

    def full(self, query: torch.Tensor, raw: torch.Tensor, compressed: torch.Tensor | None,
             indices: torch.Tensor | None, sinks: torch.Tensor, *, ratio: int, scale: float) -> torch.Tensor:
        """Adapt the contiguous HP banks to a sequential page table for one full forward."""
        if query.ndim != 4 or query.shape[0] != 1 or raw.shape != (1, 1, query.size(2), _DIM):
            raise ValueError("Paged DS4.1 expects one full document and one shared KV head")
        length = query.size(2)
        if ratio not in (0, 1, 2) or (not ratio and (compressed is not None or indices is not None)):
            raise ValueError("Invalid DS4.1 compressed attention inputs")
        if ratio and (indices is None or indices.ndim != 3 or indices.shape[:2] != (1, length)):
            raise ValueError("Expected HP TopK indices for every query")
        if ratio and (compressed is None or compressed.shape != (1, length // ratio, _DIM)):
            raise ValueError("Expected exactly the completed DS4.1 compressed groups")
        # C2 has no complete group for a one-token prefix.
        if ratio == 2 and length == 1:
            ratio, indices, compressed = 0, None, None
        return self.forward(
            query[0].transpose(0, 1), KVPages.from_bank(raw[0, 0], _WINDOW), sinks, length=length, ratio=ratio,
            compressed=KVPages.from_bank(compressed[0], _WINDOW // ratio) if ratio else None,
            indices=indices[0] if indices is not None else None, scale=scale,
        ).unsqueeze(0)
