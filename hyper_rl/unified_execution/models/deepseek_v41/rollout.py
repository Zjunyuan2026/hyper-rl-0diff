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
"""Eager DS4.1 rollout using HP with prefix replay or vLLM-owned paged KV."""

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from transformers import AutoConfig, PretrainedConfig

from hyper_rl.unified_execution.models import get_model_family, resolve_runtime_symbol
from hyper_rl.unified_execution.models.deepseek_v41.moe_graph import capture_moe_graphs, graph_sizes
from hyper_rl.unified_execution.models.deepseek_v41.moe import ExpertParallel, validate_backend


_FAMILY = get_model_family("deepseek_v41")


class DeepseekV41ReplayConfig(PretrainedConfig):
    """Scheduler metadata with HP-specific sparse attention settings nested in hp_recipe."""

    model_type = "hp_deepseek_v41"


def register_replay(registry: Any) -> None:
    """Register the in-process adapter without importing vLLM in the Actor."""
    AutoConfig.register(DeepseekV41ReplayConfig.model_type, DeepseekV41ReplayConfig, exist_ok=True)
    registry.register_model(_FAMILY.vllm_architecture, HyperParallelDeepseekV41ForCausalLM)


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


def reload_incremental_weights(engine: Any, actor: nn.Module) -> None:
    """Publish a full in-process HP snapshot between requests, dropping old prefix pages first."""
    if actor.unified_attention_backend != "ascend_paged_bf16":
        raise ValueError("Expected the same paged BF16 backend on both roles")
    if not engine.reset_prefix_cache():
        raise RuntimeError("Could not evict old DS4.1 prefixes before publication")
    state = actor.state_dict()
    indexer = actor.unified_indexer_backend
    fusion = actor.unified_fusion_backend
    swa = actor.unified_swa_backend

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
        if not model.enforce_eager or model.dtype != torch.bfloat16 or vllm_config.quant_config is not None:
            raise ValueError("DS4.1 requires eager, unquantized BF16 execution")
        incremental = getattr(model.hf_config, "unified_incremental", False)
        backend = getattr(model.hf_config, "moe_backend", "local")
        validate_backend(backend, model.hf_config.hp_recipe)
        if ((backend == "local" and (parallel.world_size != 1 or getattr(parallel, "data_parallel_size", 1) != 1))
                or (not incremental and (scheduler.max_num_seqs != 1 or backend != "local"))
                or vllm_config.speculative_config is not None):
            raise ValueError("DS4.1 requires one device or explicit incremental EP, supported requests, no speculation")
        if not incremental and vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("DS4.1 prefix replay cannot reuse cached prefixes")
        self.capacity = model.max_model_len
        recipe = model.hf_config.hp_recipe
        self._graph_pad = getattr(model.hf_config, "moe_graph_pad", False)
        self._graph_sizes = graph_sizes(getattr(model.hf_config, "moe_graph_sizes", ()), self._graph_pad)
        if self._graph_sizes and (not incremental or recipe.get("fusion_backend") != "ascend_bf16"
                                  or self._graph_sizes[-1] > scheduler.max_num_batched_tokens):
            raise ValueError("MoE graph requires incremental fused BF16 and sizes within the scheduler token budget")
        self._graph_config = vllm_config if self._graph_sizes else None
        self._moe_graphs = []
        if self.capacity != recipe["capacity"]:
            raise ValueError("vLLM max_model_len must match the Actor's DS4.1 capacity")
        builder = resolve_runtime_symbol(_FAMILY.builder_target)
        self.ep = None if backend == "local" else ExpertParallel(vllm_config, backend, recipe)
        self.hp = builder(**recipe, device=vllm_config.device_config.device, rollout_experts=self.ep).eval()
        self.config = self.hp.config
        self._tokens = None
        self.incremental = None
        self._prefix_cache = vllm_config.cache_config.enable_prefix_caching
        self._loaded = False
        self._closed = False
        if incremental:
            # The replay baseline and CPU tests do not depend on the vLLM-Ascend extension.
            from hyper_rl.unified_execution.models.deepseek_v41.attention import IncrementalDecoder

            self.incremental = IncrementalDecoder(vllm_config, self.hp)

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

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], *, prefix_reset: bool = False) -> set[str]:
        """Accept one complete unsharded HP state with the original training names."""
        if self._closed:
            raise RuntimeError("DS4.1 worker is closed")
        if self._loaded and self._prefix_cache and not prefix_reset:
            raise RuntimeError("Use reload_incremental_weights to invalidate the vLLM prefix cache")
        state = {}
        expected = self.hp.state_dict()
        for name, value in weights:
            if name in state or name not in expected:
                raise ValueError(f"Duplicate or unexpected HP tensor {name}")
            if self.ep is not None:
                value = self.ep.shard(name, value)
            if value.dtype != expected[name].dtype or value.shape != expected[name].shape:
                raise ValueError(f"DS4.1 dtype or shape mismatch for {name}")
            state[name] = value
        if state.keys() != expected.keys():
            raise ValueError(f"Incomplete DS4.1 publication, missing {sorted(expected.keys() - state.keys())}")
        self._tokens = None
        self.hp.load_state_dict(state, strict=True)
        if self.ep is not None:
            self.ep.refresh()
        if self.incremental is not None:
            self.incremental.reset()
        if self._graph_sizes and not self._loaded:
            self._moe_graphs = capture_moe_graphs(self.hp, self._graph_config, self._graph_sizes, self._graph_pad)
        for graph in self._moe_graphs:
            graph.validate_storage()
        self._loaded = True
        return {f"hp.{name}" for name in state}
