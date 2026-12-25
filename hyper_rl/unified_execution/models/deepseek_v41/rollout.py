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
"""HP DS4.1 rollout with prefix replay, paged execution and optional vLLM Decode graphs."""

import os
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from hyper_rl.unified_execution.batch_invariant import normalize_policy, verify_batch_invariant
from hyper_rl.unified_execution.contract import parse_unified_payload
from hyper_rl.unified_execution.models import get_model_family, resolve_runtime_symbol
from hyper_rl.unified_execution.models.deepseek_v41.configuration import DeepseekV41ReplayConfig, register_checkpoint
from hyper_rl.unified_execution.models.deepseek_v41.engram import publication_state, retain_engram_tables
from hyper_rl.unified_execution.models.deepseek_v41.moe_graph import capture_moe_graphs, graph_sizes
from hyper_rl.unified_execution.models.deepseek_v41.moe import ExpertParallel, validate_backend
from hyper_rl.unified_execution.models.deepseek_v41.shared_engram import DIRECTORY_ENV, SharedTables


_FAMILY = get_model_family("deepseek_v41")


def register_replay(registry: Any) -> None:
    """Register the direct worker in each external-launcher process."""
    register_checkpoint(registry, HyperParallelDeepseekV41ForCausalLM)


def replay_config(recipe: dict[str, Any]) -> dict[str, Any]:
    """Describe a local HP checkpoint to vLLM without selecting Ascend's separate SFA backend."""
    fields = ("num_attention_heads", "num_key_value_heads", "hidden_size", "num_hidden_layers", "head_dim",
              "max_position_embeddings", "vocab_size", "bos_token_id", "eos_token_id", "pad_token_id")
    metadata = {key: recipe["config"][key] for key in fields if key in recipe["config"]}
    return dict(metadata, model_type=DeepseekV41ReplayConfig.model_type, architectures=[_FAMILY.vllm_architecture],
                hp_recipe=recipe, dtype="bfloat16", tie_word_embeddings=False)


def incremental_config(recipe: dict[str, Any], *, moe_graph_sizes: tuple[int, ...] = (),
                       moe_graph_pad: bool = False, moe_backend: str = "local") -> dict[str, Any]:
    """Enable paged scheduling and optionally capture MoE for selected token counts."""
    if recipe.get("attention_backend") != "ascend_paged_bf16":
        raise ValueError("Incremental DS4.1 requires the shared ascend_paged_bf16 backend")
    validate_backend(moe_backend, recipe)
    sizes = graph_sizes(moe_graph_sizes, moe_graph_pad)
    if sizes and recipe.get("fusion_backend") != "ascend_bf16":
        raise ValueError("MoE graph requires fusion_backend=ascend_bf16")
    metadata = replay_config(recipe)
    if moe_backend != "local":
        # vLLM initializes the EP group only when the top-level model advertises experts.
        for key in ("n_routed_experts", "num_experts_per_tok", "moe_intermediate_size"):
            metadata[key] = recipe["config"][key]
    return dict(metadata, unified_incremental=True, moe_graph_sizes=list(sizes),
                moe_graph_pad=moe_graph_pad, moe_backend=moe_backend)


def _evict_prefixes(engine: Any) -> None:
    if not engine.reset_prefix_cache():
        raise RuntimeError("Could not evict old DS4.1 prefixes before publication")


def reload_incremental_weights(engine: Any, actor: nn.Module) -> None:
    """Publish the mutable HP weights between requests, dropping old prefix pages first."""
    if actor.unified_attention_backend != "ascend_paged_bf16":
        raise ValueError("Expected the same paged BF16 backend on both roles")
    _evict_prefixes(engine)
    _load_state(engine, actor.state_dict(), actor.unified_indexer_backend, actor.unified_fusion_backend,
                actor.unified_swa_backend)


def reload_incremental_state(engine: Any, state: dict[str, torch.Tensor], *, indexer: str, fusion: str,
                             swa: str) -> None:
    """Install the mutable HP weights from a separate training process between rollout rounds."""
    _evict_prefixes(engine)
    _load_state(engine, state, indexer, fusion, swa)


def _load_state(engine: Any, state: dict[str, torch.Tensor], indexer: str, fusion: str, swa: str) -> None:

    state = publication_state(state)

    def load(worker):
        if worker.incremental is None:
            raise ValueError("Expected an incremental DS4.1 worker")
        if indexer != worker.hp.unified_indexer_backend:
            raise ValueError("Actor and rollout must use the same DS4.1 indexer backend")
        if fusion != worker.hp.unified_fusion_backend:
            raise ValueError("Actor and rollout must use the same DS4.1 fusion backend")
        if swa != worker.hp.unified_swa_backend:
            raise ValueError("Actor and rollout must use the same DS4.1 SWA backend")
        return len(worker.load_weights(state.items(), prefix_reset=True))

    results = engine.apply_model(load)
    if not results or any(count != len(state) for count in results):
        raise RuntimeError("Incomplete DS4.1 publication")


class HyperParallelDeepseekV41ForCausalLM(nn.Module):
    """vLLM model protocol for the HP BF16 baseline and incremental adapter."""

    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        super().__init__()
        model = vllm_config.model_config
        scheduler = vllm_config.scheduler_config
        parallel = vllm_config.parallel_config
        if model.dtype != torch.bfloat16 or vllm_config.quant_config is not None:
            raise ValueError("DS4.1 requires unquantized BF16 execution")
        incremental = getattr(model.hf_config, "unified_incremental", False)
        backend = getattr(model.hf_config, "moe_backend", "local")
        validate_backend(backend, model.hf_config.hp_recipe)
        dp = getattr(parallel, "data_parallel_size", 1)
        contract = getattr(model.hf_config, "hyper_rl_unified_execution", None)
        if contract is not None:
            plan = parse_unified_payload(contract)
            if (plan["model_family"] != _FAMILY.model_type or not incremental or plan["moe_backend"] != backend
                    or plan["expert_parallelism"]["inference"] != dp or parallel.tensor_parallel_size != 1):
                raise ValueError("DS4.1 worker checkpoint or EP layout differs from the unified contract")
        if backend == "local" and (
                parallel.world_size not in (1, dp) or getattr(parallel, "enable_expert_parallel", False)
                or any(getattr(parallel, key, 1) != 1 for key in (
                    "tensor_parallel_size", "pipeline_parallel_size", "decode_context_parallel_size",
                    "prefill_context_parallel_size"))):
            raise ValueError("DS4.1 local experts require replicated workers with TP=PP=CP=EP=1")
        if not incremental and (scheduler.max_num_seqs != 1 or backend != "local" or dp != 1):
            raise ValueError("DS4.1 prefix replay requires one device and one scheduled request")
        if vllm_config.speculative_config is not None:
            raise ValueError("DS4.1 does not support speculative decoding")
        if not incremental and vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("DS4.1 prefix replay cannot reuse cached prefixes")
        self.capacity = model.max_model_len
        recipe = model.hf_config.hp_recipe
        self._graph_pad = getattr(model.hf_config, "moe_graph_pad", False)
        self._graph_sizes = graph_sizes(getattr(model.hf_config, "moe_graph_sizes", ()), self._graph_pad)
        if self._graph_sizes and (not incremental or recipe.get("fusion_backend") != "ascend_bf16"
                                  or self._graph_sizes[-1] > scheduler.max_num_batched_tokens):
            raise ValueError("MoE graph requires incremental fused BF16 and sizes within the scheduler token budget")
        if not model.enforce_eager:
            # Own exactly one capture boundary. No nested local MoE graphs or
            # dense Index K materialization to the maximum context length.
            compilation = vllm_config.compilation_config
            if (not incremental or self._graph_sizes or getattr(parallel, "tensor_parallel_size", 1) != 1
                    or (backend == "local") != (dp == 1)
                    or recipe.get("fusion_backend") != "ascend_bf16"
                    or recipe.get("attention_backend") != "ascend_paged_bf16"
                    or recipe.get("indexer_backend") != "cann" or recipe.get("swa_backend") != "aligned"
                    or compilation.cudagraph_mode.name != "FULL_DECODE_ONLY"
                    or compilation.cudagraph_num_of_warmups < 1 or compilation.mode != 0):
                raise ValueError("DS4.1 FULL_DECODE_ONLY requires TP=1, DP=EP, fused BF16, aligned SWA, CANN "
                                 "Indexer, mode=0, warmup and no local MoE graphs")
        self._graph_config = vllm_config if self._graph_sizes else None
        self._moe_graphs = []
        if self.capacity != recipe["capacity"]:
            raise ValueError("vLLM max_model_len must match the Actor's DS4.1 capacity")
        builder = resolve_runtime_symbol(_FAMILY.builder_target)
        self.ep = None if backend == "local" else ExpertParallel(vllm_config, backend, recipe)
        directory = os.environ.get(DIRECTORY_ENV)
        self._tables = SharedTables(directory) if directory else None
        self.hp = builder(**recipe, device=vllm_config.device_config.device, rollout_experts=self.ep,
                          shared_tables=self._tables).eval()
        self.config = self.hp.config
        self._tokens = None
        self.incremental = None
        self._prefix_cache = vllm_config.cache_config.enable_prefix_caching
        self._pending: set[str] | None = None
        self._loaded = False
        self._retain_engram = self._tables is None and getattr(model, "enable_sleep_mode", False)
        self._closed = False
        if incremental:
            # The replay baseline and CPU tests do not depend on the vLLM-Ascend extension.
            from hyper_rl.unified_execution.models.deepseek_v41.attention import IncrementalDecoder

            self.incremental = IncrementalDecoder(vllm_config, self.hp, self.ep.schedule if self.ep else None)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Expose the embedding table for the text-only model interface."""
        return self.hp.model.embed_tokens(input_ids)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, intermediate_tensors: Any = None,
                inputs_embeds: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        """Append one contiguous scheduler segment and return just its hidden states."""
        if self._closed:
            raise RuntimeError("DS4.1 worker is closed")
        if intermediate_tensors is not None or inputs_embeds is not None:
            raise ValueError("DS4.1 accepts only token IDs")
        if input_ids is None or input_ids.ndim != 1 or input_ids.shape != positions.shape or not input_ids.numel():
            raise ValueError("Expected nonempty one-dimensional token IDs and positions")
        if self._retain_engram:
            # The first eager warmup runs outside the loader's disposable weights pool.
            retain_engram_tables(self.hp)
            self._retain_engram = False
        if self.incremental is not None:
            return self.incremental.forward(input_ids, positions)
        start = int(positions[0])
        end = start + input_ids.numel()
        if end > self.capacity or start < 0:
            raise ValueError("DS4.1 replay exceeded the configured context")
        if not torch.equal(positions, torch.arange(start, end, device=positions.device, dtype=positions.dtype)):
            raise ValueError("DS4.1 replay requires contiguous positions from one request")
        if start == 0:
            tokens = input_ids.long().clone()
        elif self._tokens is None or self._tokens.numel() != start:
            raise ValueError("DS4.1 replay is missing the current request's prefix")
        else:
            tokens = torch.cat((self._tokens, input_ids.long()))
        result = self.hp.model(input_ids=tokens[None], use_cache=False)
        self._tokens = tokens
        return result.last_hidden_state[0, start:end].contiguous()

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the same HP output projection after vLLM selects positions."""
        return self.hp.lm_head(hidden_states)

    def moe_graph_stats(self) -> list[dict[str, int]]:
        """Return per-layer capture, replay, padding and eager call counters."""
        return [dict(graph.stats) for graph in self._moe_graphs]

    def close_moe(self) -> None:
        """Release symmetric storage after the final request, before vLLM tears down its groups."""
        if self.ep is not None and not self._closed:
            self._closed = True
            self.ep.close()

    def verify_numerical_policy(self) -> dict[str, Any]:
        """Report the worker's actual Level 3 state to the Trainer."""
        policy = normalize_policy({})
        return {"policy": policy, "state": verify_batch_invariant(policy)}

    def begin_weight_update(self) -> None:
        """Start an in-place publication while vLLM is paused with the prefix cache cleared."""
        if self._closed or not self._loaded or self._pending is not None or self.incremental is None:
            raise RuntimeError("DS4.1 publication requires a loaded, idle incremental worker")
        self.verify_numerical_policy()
        self._pending = set()

    def finish_weight_update(self) -> None:
        """Refresh derived tensors only after every mutable HP tensor has arrived."""
        if self._pending is None or self._pending != publication_state(self.hp.state_dict()).keys():
            raise RuntimeError("Incomplete DS4.1 bucket publication")
        self._refresh()
        self.verify_numerical_policy()
        self._pending = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], *, prefix_reset: bool = False) -> set[str]:
        """Load a full initial HP checkpoint or a complete-parameter bucket while paused."""
        if self._closed:
            raise RuntimeError("DS4.1 worker is closed")
        streaming = self._pending is not None
        if self._loaded and self._prefix_cache and not (prefix_reset or streaming):
            raise RuntimeError("Use reload_incremental_weights to invalidate the vLLM prefix cache")
        state = {}
        expected = self.hp.state_dict()
        if self._loaded:
            expected = publication_state(expected)
        external = self._tables.files if self._tables is not None and not self._loaded else {}
        seen = set()
        for name, value in weights:
            if name in external:
                # The Trainer streamed these rows from the paired checkpoint before service startup.
                if name in seen or value.dtype != torch.bfloat16 or list(value.shape) != external[name]["shape"]:
                    raise ValueError(f"Invalid shared Engram checkpoint tensor {name}")
                seen.add(name)
                continue
            if name in state or name not in expected or (streaming and name in self._pending):
                raise ValueError(f"Duplicate or unexpected HP tensor {name}")
            if self.ep is not None:
                value = self.ep.shard(name, value)
            # A full-gather bucket can carry HSDP master weights. copy_ converts only the local shard.
            cast = streaming and value.dtype == torch.float32 and expected[name].dtype == torch.bfloat16
            if (value.dtype != expected[name].dtype and not cast) or value.shape != expected[name].shape:
                raise ValueError(f"DS4.1 dtype or shape mismatch for {name}")
            state[name] = value
        if seen != external.keys():
            raise ValueError("Incomplete initial Engram checkpoint")
        if not streaming and state.keys() != expected.keys():
            raise ValueError(f"Incomplete DS4.1 publication, missing {sorted(expected.keys() - state.keys())}")
        if self._loaded:
            # The packed receive buffer is released after this RPC. Keep only the names between buckets.
            with torch.no_grad():
                for name, value in state.items():
                    expected[name].copy_(value)
            if streaming:
                self._pending.update(state)
                return {f"hp.{name}" for name in state}
        else:
            self.hp.load_state_dict(state, strict=True)
        self._tokens = None
        self._refresh()
        self._loaded = True
        return {f"hp.{name}" for name in state}

    def _refresh(self) -> None:
        if self.ep is not None:
            self.ep.refresh()
        if self.incremental is not None:
            self.incremental.reset()
        if self._graph_sizes and not self._loaded:
            self._moe_graphs = capture_moe_graphs(
                self.hp, self._graph_config, self._graph_sizes, self._graph_pad, self.ep.schedule if self.ep else None,
            )
        for graph in self._moe_graphs:
            graph.validate_storage()
