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
"""Check the synchronous V4.1 recipe before starting either distributed role."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from hyper_rl.rollout.topology import resolve_vllm_rollout_topology


def _is_integer(value: Any) -> bool:
    """Reject booleans even though they subclass int."""
    return isinstance(value, int) and not isinstance(value, bool)


def checkpoint_text(path: str | Path) -> dict[str, Any]:
    """Read flat Hyper-Parallel or nested vLLM text configuration."""
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    required = ("num_hidden_layers", "n_routed_experts", "num_experts_per_tok")
    for key in (*required, "hc_mult", "vocab_size"):
        if (key in required or key in text) and (not _is_integer(text.get(key)) or text[key] < 1):
            raise ValueError(f"Expected positive integer {key} in {path}/config.json")
    for key in ("compress_ratios", "engram_layer_ids", "engram_num_embeddings", "index_source_layer_ids"):
        if "v41_" + key in text:
            if key in text and text[key] != text["v41_" + key]:
                raise ValueError(f"Conflicting {key} and v41_{key} in {path}/config.json")
            text[key] = text["v41_" + key]
    return text


def engram_config(vllm: Mapping[str, Any]) -> dict[str, Any]:
    """Use the same Engram shard layout for preflight and native vLLM."""
    pcp = vllm.get("context_parallel_size", 1)
    shared = vllm.get("data_parallel_size", 1) > 1 or pcp > 1
    options = {"cpu_offload": True, "dp_shared_memory": shared, **(vllm.get("engram_config") or {})}
    if not shared and options["dp_shared_memory"]:
        raise ValueError("Engram dp_shared_memory requires rollout DP > 1 or PCP > 1")
    if pcp > 1 and options["cpu_offload"] and not options["dp_shared_memory"]:
        raise ValueError("Engram CPU offload with PCP > 1 requires dp_shared_memory=true")
    return options


def validate_deepseek_v41_parallel(
    config: Mapping[str, Any], weights_path: str, *, environment: Mapping[str, str] | None = None,
) -> None:
    """Validate the native CSA2, fused expert and dense-logit contracts."""
    train = config["train"]
    mesh = train["accelerator"]
    vllm = config["rollout"].get("vllm", {})
    _validate_mesh(train, vllm, environment or {})
    trainer = checkpoint_text(weights_path)
    rollout = checkpoint_text(vllm.get("model_path") or weights_path)
    _validate_checkpoints(trainer, rollout, mesh.get("ep", 1))
    _validate_attention(trainer, rollout, mesh.get("tp", 1), vllm["tensor_parallel_size"])
    _validate_engram(trainer, rollout, vllm)


def _validate_mesh(train: Mapping[str, Any], vllm: Mapping[str, Any], environment: Mapping[str, str]) -> None:
    """Check colocated device counts before expert sharding."""
    mesh = train["accelerator"]
    if vllm.get("deployment") != "colocated" or vllm.get("model_implementation", "native") != "native":
        raise ValueError("DeepSeek-V4.1 requires colocated native vLLM")
    for key in ("tp", "dp_shard", "ep", "edp_shard"):
        value = mesh.get(key, None if key == "dp_shard" else 1)
        if not _is_integer(value) or value < 1:
            raise ValueError(f"DeepSeek-V4.1 requires positive integer {key}, got {value!r}")
    tp, ep = mesh.get("tp", 1), mesh.get("ep", 1)
    if train["micro_batch_size"] != 1 or mesh.get("loss_parallel", False):
        raise ValueError("DeepSeek-V4.1 requires micro_batch_size=1 and loss_parallel=false")
    if tp > 1 and ep == 1:
        raise ValueError("DeepSeek-V4.1 fused gate/up requires ep>1 for TP with the native expert plan")
    cp = mesh.get("cp", 1)
    if not _is_integer(cp) or cp not in (1, 2, 4):
        raise ValueError("DeepSeek-V4.1 requires CP=1, 2 or 4")
    world = mesh["dp_shard"] * tp * cp
    if any(mesh.get(axis, 1) != 1 for axis in ("pp", "dp_replicate")):
        raise ValueError("DeepSeek-V4.1 packed GRPO requires PP=dp_replicate=1")
    resolve_vllm_rollout_topology(vllm, {**environment, "LOCAL_WORLD_SIZE": str(world)})
    if ep == 1 and mesh.get("edp_shard", 1) != 1:
        raise ValueError("edp_shard > 1 requires ep > 1")
    if world % (ep * mesh.get("edp_shard", 1)):
        raise ValueError("ep * edp_shard must divide training world size")


def _validate_checkpoints(trainer: dict, rollout: dict, ep: int) -> None:
    """Check paired checkpoint dimensions and expert placement."""
    for key in ("num_hidden_layers", "n_routed_experts", "num_experts_per_tok", "hidden_size", "vocab_size",
                "num_attention_heads", "index_n_heads", "o_groups", "moe_intermediate_size", "hc_mult",
                "v41_model_mode", "engram_n_heads", "engram_max_ngram_size", "engram_head_dim",
                "compress_ratios", "engram_layer_ids", "engram_num_embeddings", "index_source_layer_ids"):
        if key in trainer and key in rollout and trainer[key] != rollout[key]:
            raise ValueError(f"DeepSeek-V4.1 {key} mismatch: trainer={trainer[key]}, rollout={rollout[key]}")
    experts = trainer["n_routed_experts"]
    if trainer["num_experts_per_tok"] > experts:
        raise ValueError(f"num_experts_per_tok must be in [1, {experts}]")
    if experts % ep:
        raise ValueError(f"ep={ep} must divide n_routed_experts={experts}")


def _validate_attention(trainer: dict, rollout: dict, tp: int, rollout_tp: int) -> None:
    """Validate per-layer compression and attention head partitions."""
    ratios = trainer.get("compress_ratios", rollout.get("compress_ratios"))
    if ratios is not None and len(ratios) != trainer["num_hidden_layers"]:
        raise ValueError("Expected one v41_compress_ratios entry per retained layer")
    index_layers = trainer.get("index_source_layer_ids", rollout.get("index_source_layer_ids"))
    for role, degree in (("trainer", tp), ("rollout", rollout_tp)):
        for key in ("num_attention_heads", "o_groups", "index_n_heads"):
            if key == "index_n_heads" and index_layers == []:
                continue
            size = trainer.get(key, rollout.get(key))
            if size is not None and (not _is_integer(size) or size < 1 or size % degree):
                raise ValueError(f"DeepSeek-V4.1 {role} TP={degree} must divide {key}={size}")


def _validate_engram(trainer: dict, rollout: dict, vllm: Mapping[str, Any]) -> None:
    """Check Engram layer IDs and hash partitions."""
    # Each n-gram order contributes one column per hash head. Shared DP/PCP peers use the same TP shard.
    layers = rollout.get("engram_layer_ids", trainer.get("engram_layer_ids"))
    heads = rollout.get("engram_n_heads", trainer.get("engram_n_heads"))
    if layers and any(not _is_integer(i) or not 0 <= i < trainer["num_hidden_layers"] for i in layers):
        raise ValueError("Engram layer index outside the decoder")
    if layers or (layers is None and heads is not None):
        order = rollout.get("engram_max_ngram_size", trainer.get("engram_max_ngram_size", 2))
        if not _is_integer(heads) or heads < 1 or not _is_integer(order) or order < 2:
            raise ValueError("Expected positive engram_n_heads and engram_max_ngram_size >= 2")
        shards = vllm["tensor_parallel_size"]
        if not engram_config(vllm)["dp_shared_memory"]:
            shards *= vllm["data_parallel_size"]
        columns = heads * (order - 1)
        if columns % shards:
            raise ValueError(f"Engram has {columns} hash columns for {shards} rollout shards; use a divisor")
