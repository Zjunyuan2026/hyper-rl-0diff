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
"""Ascend vLLM cache ownership for the BF16 HP DS4.1 decoder."""

from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from functools import wraps
from typing import Any

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.kv_cache_interface import CircularBufferSpec
from vllm_ascend.attention.dsa_v41 import (
    AscendDSAV41MetadataBuilder,
    DeepseekV41CacheBackend,
    DeepseekV41CacheLayer,
    scatter_cache_sk,
)
from vllm_ascend.models.deepseek_v41.cache_config import (
    STATE_RING_ROWS,
    make_index_cache_spec,
    make_mla_cache_spec,
    make_swa_cache_spec,
)

from hyper_rl.unified_execution.models.deepseek_v41.incremental import DecodeBatch, PairState, QueryBatch
from hyper_rl.unified_execution.vllm.moe.schedule import DPSchedule
from hyper_rl.unified_execution.modules.shifted_mhc import prepare_mhc_decode
from hyper_rl.unified_execution.ops.attention.paged_indexer import PagedIndexer
from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import KVPages


class _MetadataBuilder(AscendDSAV41MetadataBuilder):
    """Use native scheduler coordinates without duplicating HP RoPE or running a quantized indexer."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        # Publishing index_topk globally selects the separate sparse SFA model runner.
        vllm_config = copy(vllm_config)
        vllm_config.model_config = copy(vllm_config.model_config)
        text = copy(vllm_config.model_config.hf_text_config)
        text.index_topk = text.hp_recipe["config"]["index_topk"]
        text.sliding_window = 128
        vllm_config.model_config.hf_text_config = text
        super().__init__(kv_cache_spec, layer_names, vllm_config, device,
                         build_query_metadata=False, build_compressor_metadata=False)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
        kwargs["rope_views"] = (None, None)
        return super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)


class _CacheBackend(DeepseekV41CacheBackend):
    @staticmethod
    def get_builder_cls():
        return _MetadataBuilder


class _CacheLayer(DeepseekV41CacheLayer):
    def get_attn_backend(self):
        return _CacheBackend


def register_caches(config: Any, layers: torch.nn.ModuleList) -> dict[str, DeepseekV41CacheLayer]:
    """Register the vLLM V4.1 cache bundle for each HP layer and its shared KV source."""
    block = config.cache_config.block_size
    if block != 128:
        raise ValueError("DS4.1 incremental BF16 requires block_size=128")
    sources = [layer.self_attn for layer in layers if layer.self_attn.is_kv_source]
    if not sources or len(layers) % len(sources) or not any(a.compress_ratio == 2 for a in sources):
        raise ValueError("vLLM V4.1 cache grouping requires equal SWA columns and at least one C2 source")
    specs = {}
    for layer in layers:
        attention = layer.self_attn
        prefix = f"model.layers.{attention.layer_idx}.self_attn"
        specs[prefix + ".swa_cache"] = make_swa_cache_spec(
            block_size=block, window_size=128, head_size=512, dtype=torch.bfloat16, cache_dtype="auto",
        )
        if not attention.is_kv_source:
            continue
        ratio = attention.compress_ratio
        specs[prefix + ".long_kv_cache"] = make_mla_cache_spec(
            block_size=block, head_size=512, compress_ratio=ratio,
        )
        # Keep the scale plane so the Ascend allocator offsets index K past long KV in each shared page.
        index = make_index_cache_spec(block_size=block, head_size=attention.indexer.head_dim, compress_ratio=ratio)
        specs[prefix + ".indexer.k_cache"] = replace(index, dtype=torch.bfloat16)
        if ratio == 2:
            specs[prefix + ".compressor.state_cache"] = CircularBufferSpec(
                block_size=STATE_RING_ROWS, num_kv_heads=1, head_size=1024, dtype=torch.float32, head_size_v=0,
            )
    return {name: _CacheLayer(config, name, spec) for name, spec in specs.items()}


def _name(layer: int, cache: str) -> str:
    return f"model.layers.{layer}.self_attn.{cache}"


class _Step:
    """One flattened HP forward. Metadata is shared across layers but never between scheduler steps."""

    def __init__(self, batch: QueryBatch | DecodeBatch, caches: dict, metadata: dict, anchor: Any,
                 state_slots: torch.Tensor, history: tuple) -> None:
        self.batch = batch
        self.caches = caches
        self.metadata = metadata
        self.anchor = anchor
        self.history = history
        self.state_slots = state_slots
        self._compression = None
        self._plans = {}
        self._index_plans = {}
        self._complete_slots = {}
        self._visible = {}

    def _bank(self, layer, kind):
        name = _name(layer, kind)
        data = self.caches[name].kv_cache[0]
        if kind == "indexer.k_cache":
            data, _ = data
        meta = self.metadata[name]
        return KVPages(data, meta.block_table[:self.batch.count]), meta.slot_mapping[:self.batch.size]

    def _slots(self, slots, ratio):
        # Compressed and index pages share the same scheduler group for all KV sources.
        if ratio not in self._complete_slots:
            if ratio == 2:
                slots = slots.index_select(0, self.batch.pairs.rows[1::2].contiguous())
            self._complete_slots[ratio] = slots
        return self._complete_slots[ratio]

    def compression(self, attention, original, document, embeddings, device):
        del original, document, device
        state = self.caches[_name(attention.layer_idx, "compressor.state_cache")].kv_cache[0]
        self._compression = PairState(self.batch, state, self.state_slots)
        return self.batch.pairs, self._compression.embeddings(embeddings["compress"])

    def exchange(self, attention, original, projected, block_plan):
        del attention, original, block_plan
        state, self._compression = self._compression, None
        return state.projections(projected)

    def index_key(self, attention, original, *args, **kwargs):
        new_keys = original(*args, **kwargs)
        bank, slots = self._bank(attention.layer_idx, "indexer.k_cache")
        if new_keys.size(1):
            scatter_cache_sk(bank.data, self._slots(slots, attention.compress_ratio), new_keys[0])
        return new_keys

    def select(self, attention, original, query, key, merge_weight, *args, **kwargs):
        del key, args, kwargs
        batch = self.batch
        ratio = attention.compress_ratio
        topk = attention.indexer.index_topk
        longest = batch.max_length // ratio
        if longest <= topk:
            # Every visible key is selected, in the same ascending order as the HP indexer.
            if ratio not in self._visible:
                rank = torch.arange(topk, device=query.device, dtype=torch.int32)
                upper = (batch.positions.int()[:, None] + 1) // ratio
                self._visible[ratio] = torch.where(rank < upper, rank, -1).unsqueeze(0)
            return self._visible[ratio], None
        bank, _ = self._bank(attention.kv_source_layer_idx, "indexer.k_cache")
        if attention.unified_indexer_backend == "cann":
            if ratio not in self._index_plans:
                self._index_plans[ratio] = PagedIndexer(
                    self.anchor.query_start_loc[:batch.count + 1], self.anchor.seq_lens[:batch.count],
                    ratio, batch.max_length,
                )
            return self._index_plans[ratio].select(query, merge_weight, bank, topk), None
        return batch.index_select(original, bank.data, bank.table, query, merge_weight, ratio, topk), None

    def attend(self, attention, original, query, key_value, compressed_kv, topk_indices,
               query_offset, global_sequence_length, segment_starts, query_segments,
               raw_key_offset=0, main_key_offset=0, global_key_length=None):
        del original, query_segments, global_key_length
        batch = self.batch
        if (segment_starts is not None or raw_key_offset or main_key_offset or query_offset
                or global_sequence_length != batch.size):
            raise ValueError("Expected one unsharded flattened DS4.1 batch")
        raw, slots = self._bank(attention.layer_idx, "swa_cache")
        scatter_cache_sk(raw.data, slots, key_value[0, 0])
        ratio = attention.compress_ratio
        compressed = indices = None
        if ratio and batch.max_length >= ratio:
            compressed, slots = self._bank(attention.kv_source_layer_idx, "long_kv_cache")
            if attention.is_kv_source and compressed_kv.size(1):
                scatter_cache_sk(compressed.data, self._slots(slots, ratio), compressed_kv[0])
            indices = topk_indices[0]
        else:
            ratio = 0
        if ratio not in self._plans:
            self._plans[ratio] = attention.unified_core.batch_plan(
                self.anchor.query_start_loc[:batch.count + 1], self.anchor.seq_lens[:batch.count], batch.positions,
                ratio, batch.size, batch.max_query, batch.max_length,
            )
        output = attention.unified_core.forward(
            query[0].transpose(0, 1), raw, attention.sinks, length=batch.max_length, ratio=ratio,
            compressed=compressed, indices=indices, scale=attention.scaling, plan=self._plans[ratio],
        )
        return output.unsqueeze(0)

    def hashes(self, attention, original, input_ids, segment_starts=None, token_mask=None):
        del attention, input_ids
        if segment_starts is not None or token_mask is not None:
            raise ValueError("Incremental Engram requires unmasked text")
        windows, valid = self.history
        return original(windows, token_mask=valid)[:, -1].unsqueeze(0)


class IncrementalDecoder:
    """Apply the existing HP model to scheduled suffixes with vLLM block tables."""

    def __init__(self, config: Any, hp: torch.nn.Module, schedule: DPSchedule | None = None) -> None:
        if hp.unified_attention_backend != "ascend_paged_bf16":
            raise ValueError("Expected the shared paged BF16 forward")
        self.schedule = schedule
        self.independent = config.parallel_config.data_parallel_size > 1
        self.full_decode = not config.model_config.enforce_eager
        self.model = hp.model
        self.capacity = hp.unified_capacity
        device = next(hp.parameters()).device
        self.model.layers[0].self_attn.unified_core.verify_page_order(device)
        self._capture_sizes = tuple(config.compilation_config.cudagraph_capture_sizes) if self.full_decode else ()
        self._mhc_decode = nullcontext
        self.caches = register_caches(config, self.model.layers)
        self._current = None
        self._token_pages = None
        self._history_depth = 0
        self._swa = next(name for name in self.caches if name.endswith(".swa_cache"))
        self._anchor = next(name for name in self.caches if name.endswith(".long_kv_cache"))
        self._state = next(name for name in self.caches if name.endswith(".compressor.state_cache"))
        for layer in self.model.layers:
            attention = layer.self_attn
            self._bind(attention, attention, "_run_sparse_attention", _Step.attend)
            if attention.is_index_source:
                self._bind(attention, attention.indexer, "_select_indices", _Step.select)
            if attention.is_kv_source:
                self._bind(attention, attention.indexer, "prepare_key", _Step.index_key)
                if attention.compress_ratio == 2:
                    self._bind(attention, attention, "prepare_compression", _Step.compression)
                    self._bind(attention, attention.compressor, "exchange_blocks", _Step.exchange)
            if hasattr(layer, "engram"):
                mapping = layer.engram.hash_mapping
                self._history_depth = max(self._history_depth, mapping.max_ngram_size - 1)
                self._bind(attention, mapping, "forward", _Step.hashes)

    def _bind(self, attention, owner, method, handler):
        original = getattr(owner, method)

        @wraps(original)
        def execute(*args, **kwargs):
            if self._current is None:
                return original(*args, **kwargs)
            return handler(self._current, attention, original, *args, **kwargs)

        setattr(owner, method, execute)

    @torch.inference_mode()
    def reset(self) -> None:
        """The engine evicts prefixes. Replays must retain their captured history address."""
        if self.full_decode and self._token_pages is not None:
            self._token_pages.zero_()
        else:
            self._token_pages = None

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Execute the live rows in scheduler order. Profiling has no assigned KV pages."""
        if torch.is_grad_enabled():
            raise RuntimeError("Incremental rollout requires inference mode")
        ctx = get_forward_context()
        md = ctx.attn_metadata
        if self.schedule is not None and ctx.dp_metadata is None:
            raise RuntimeError("Missing vLLM DP token counts for DS4.1 EP")
        if self.independent and md is None and not ctx.in_profile_run:
            # An idle queue owns no KV slots. It can still receive routes for its local experts.
            empty = self.model.embed_tokens.weight.new_zeros((1, 1, self.model.config.hidden_size))
            if self.schedule is not None:
                self.schedule.prepare(0, ctx.max_tokens_across_dp)
                for layer in self.model.layers:
                    layer.mlp(empty)
            return empty[0].expand(input_ids.size(0), -1).contiguous()
        if md is None:
            # Memory profiling can contain more rows than a single document.
            outputs = []
            for part in input_ids.split(self.capacity):
                if self.schedule is not None:
                    self.schedule.prepare(len(part), len(part))
                outputs.append(self.model(input_ids=part.long()[None], use_cache=False).last_hidden_state[0])
            return torch.cat(outputs)
        anchor = md[self._anchor]
        decode = self.full_decode and ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL
        if decode:
            size = count = input_ids.numel()
            positions = positions.long()
            slots = md[self._swa].flat_slot_mapping[:count] if self.schedule is not None else None
            batch = DecodeBatch(anchor.seq_lens[:count], positions, self.capacity, swa_slots=slots)
            if self.schedule is not None:
                self.schedule.prepare_decode(batch.live)
        else:
            count = anchor.num_actual_reqs
            offsets = anchor.query_start_loc_cpu[:count + 1]
            lengths = anchor.seq_lens_cpu if anchor.seq_lens_cpu is not None else anchor.seq_lens.cpu()
            size = int(offsets[-1])
            if self.schedule is not None:
                self.schedule.prepare(size, ctx.max_tokens_across_dp)
            positions = positions[:size].long()
            batch = QueryBatch(offsets, lengths[:count], positions, self.capacity)
        ids = input_ids[:size].long()
        if self._token_pages is None:
            if decode:
                raise RuntimeError("Warm up DS4.1 KV and Engram buffers before FULL capture")
            if batch.has_history:
                raise RuntimeError("Found a stale DS4.1 prefix after cache reset")
            # Level 2 discards everything allocated in vLLM's model-loading pool.
            # Build immutable task descriptors during warmup, before graph capture.
            if self.full_decode:
                self._mhc_decode = prepare_mhc_decode(self._capture_sizes, self.model.config.hidden_size, ids.device)
            blocks = self.caches[self._anchor].kv_cache[0].size(0)
            self._token_pages = torch.zeros(blocks, 128, device=ids.device, dtype=torch.int32)
        history = batch.engram(self._token_pages, anchor.block_table, ids, self._history_depth)
        state_slots = md[self._state].block_table[:count, 0]
        if decode:
            state_slots = torch.where(batch.live, state_slots, 0)
        state_slots = state_slots.long().contiguous()
        self._current = _Step(batch, self.caches, md, anchor, state_slots, history)
        try:
            with self._mhc_decode() if decode else nullcontext():
                result = self.model(input_ids=ids[None], position_ids=positions[None], use_cache=False)
            hidden = result.last_hidden_state[0]
        finally:
            self._current = None
        if size < input_ids.size(0):
            hidden = torch.nn.functional.pad(hidden, (0, 0, 0, input_ids.size(0) - size))
        return hidden
