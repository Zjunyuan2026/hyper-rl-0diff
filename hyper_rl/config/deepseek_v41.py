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

from hyper_rl.config.parallel import training_layout
from hyper_rl.rollout.topology import resolve_vllm_rollout_topology
from hyper_rl.unified_execution.models.deepseek_v41.engram import validate_engram_tables
from hyper_rl.unified_execution.models.deepseek_v41.registration import DEEPSEEK_V41

V41_TRAINING_BACKEND = "deepseek_v41_ascend_bf16"


def validate_unified_recipe(config: Mapping[str, Any], inference: Mapping[str, Any]) -> None:
    """Check the HP factory and the incremental worker before opening the checkpoint."""
    model, rollout = config["model"], config["rollout"]
    vllm = rollout.get("vllm", {})
    if (model.get("training_backend") != V41_TRAINING_BACKEND or model.get("indexer_backend") != "cann"
            or model.get("registry_name") != DEEPSEEK_V41.model_type or rollout.get("engine") != "vllm"
            or vllm.get("model_implementation", "unified") != "unified" or config["train"].get("plan_overrides") != []):
        raise ValueError("DS4.1 requires an HP checkpoint, ascend_bf16, CANN Indexer and unified vLLM")
    policy = config["consistency"]
    if (policy["mode"] != "batch_invariant" or policy["batch_invariant"]["fill_uninitialized_memory"] is not False):
        raise ValueError("DS4.1 requires sparse_flash_mla with the explicit TorchNPU Level 3 policy")
    if inference != dict(tp=1, cp=1, pp=1, sequence_parallel=False):
        raise ValueError("DS4.1 unified rollout requires TP=PP=CP=1 and no sequence parallelism")


def validate_training_backend(config: Mapping[str, Any], family: str) -> None:
    """Admit the explicit A2 training recipe independently of native rollout selection."""
    model = config.get("model", {})
    backend = model.get("training_backend")
    if "engram_storage" in model and (family != "deepseek_v41" or "consistency" not in config
                                      or backend != V41_TRAINING_BACKEND
                                      or model["engram_storage"] not in ("device", "shared_host")):
        raise ValueError("model.engram_storage requires unified DS4.1 and device or shared_host")
    if "indexer_backend" in model and (
            backend != V41_TRAINING_BACKEND or model["indexer_backend"] not in ("native", "cann")):
        raise ValueError("model.indexer_backend requires the DS4.1 ascend_bf16 recipe and native or cann")
    if backend is None:
        if family == "deepseek_v41" and config["train"]["accelerator"].get("vp_size", 1) != 1:
            raise ValueError("DeepSeek-V4.1 Engram VP requires the ascend_bf16 training backend")
        return
    if family != "deepseek_v41" or backend != V41_TRAINING_BACKEND:
        raise ValueError(f"Invalid model.training_backend={backend!r} for {family}")
    train = config["train"]
    mesh = train["accelerator"]
    if mesh.get("tp_size", 1) != 1:
        raise ValueError("DeepSeek-V4.1 ascend_bf16 fused CSA2 requires training TP=1")
    if train.get("fsdp_config", {}).get("edp_shard_size", 1) != 1:
        raise ValueError("DeepSeek-V4.1 ascend_bf16 training requires edp_shard_size=1")
    if train.get("plan_overrides"):
        raise ValueError("Use train.plan_overrides=[] with the DeepSeek-V4.1 HP model factory")
    mixed = train.get("fsdp_config", {}).get("mix_precision", {})
    if (not train.get("mixed_precision", {}).get("enabled", True)
            or str(mixed.get("param_dtype", "bfloat16")).lower() not in ("bfloat16", "bf16")):
        raise ValueError("DeepSeek-V4.1 ascend_bf16 training requires BF16 parameters")
    if train.get("token_log_probs_mode", "auto") not in ("dense", "auto"):
        raise ValueError("DeepSeek-V4.1 ascend_bf16 training requires dense action scoring")
    if config["rollout"].get("vllm", {}).get("batch_invariant", False):
        raise ValueError("DeepSeek-V4.1 uses TorchNPU Level 3. Disable rollout.vllm.batch_invariant")


def _is_integer(value: Any) -> bool:
    """Reject booleans even though they subclass int."""
    return isinstance(value, int) and not isinstance(value, bool)


def checkpoint_text(path: str | Path) -> dict[str, Any]:
    """Read flat Hyper-Parallel or nested vLLM text configuration."""
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    text = config["hp_recipe"]["config"] if "hp_recipe" in config else config.get("text_config", config)
    required = ("num_hidden_layers", "n_routed_experts", "num_experts_per_tok")
    for key in (*required, "hc_mult", "vocab_size"):
        if (key in required or key in text) and (not _is_integer(text.get(key)) or text[key] < 1):
            raise ValueError(f"Expected positive integer {key} in {path}/config.json")
    for key in ("compress_ratios", "engram_layer_ids", "engram_num_embeddings", "index_source_layer_ids",
                "kv_source_layer_ids", "engram_head_dim"):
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
    unified = "consistency" in config
    if not unified:
        _validate_mesh(train, vllm, environment or {})
    trainer = checkpoint_text(weights_path)
    rollout = checkpoint_text(vllm.get("model_path") or weights_path)
    if unified:
        _validate_hp_rollout(train, vllm, trainer, rollout, config["consistency"].get("moe_backend"))
    if config.get("model", {}).get("training_backend") == V41_TRAINING_BACKEND:
        if trainer.get("engram_storage_backend", "device") != "device":
            raise ValueError("DeepSeek-V4.1 ascend_bf16 training requires device Engram")
        if any(trainer.get(key) for key in ("quantization_config", "v41_vision_enabled", "v41_candidate_topk_blocks",
                                            "v41_dspark_depth", "v41_dspark_target_layer_ids")):
            raise ValueError("DeepSeek-V4.1 ascend_bf16 requires unquantized text without DSpark or candidate pools")
        required = {"head_dim": 512, "sliding_window": 128, "index_topk": 512,
                    "num_key_value_heads": 1, "scoring_func": "sqrtsoftplus"}
        for name, expected in required.items():
            if trainer.get(name) != expected:
                raise ValueError(f"DeepSeek-V4.1 ascend_bf16 training requires {name}={expected}")
        if config["model"].get("indexer_backend") == "cann" and (
                trainer.get("index_n_heads") not in (8, 32) or trainer.get("index_head_dim") != 128):
            raise ValueError("CANN Indexer requires 8 or 32 index heads of dimension 128")
        vp = mesh.get("vp_size", 1)
        # HP validates divisibility against the padded physical tables, not the logical hash counts.
        if vp > 1 and not trainer.get("engram_layer_ids"):
            raise ValueError("DeepSeek-V4.1 vp>1 requires Engram layers")
    _validate_checkpoints(trainer, rollout, mesh.get("ep_size", 1))
    _validate_attention(trainer, rollout, mesh.get("tp_size", 1), vllm["tensor_parallel_size"])
    if unified:
        validate_engram_tables(Path(weights_path), Path(vllm["model_path"]), trainer.get("engram_layer_ids") or ())
    else:
        _validate_engram(trainer, rollout, vllm)


def _validate_hp_rollout(train: Mapping[str, Any], vllm: Mapping[str, Any], source: dict, target: dict,
                         selection: str | None) -> None:
    """Keep the HP architecture separate from native model conversion and CPU Engram sharding."""
    if train["micro_batch_size"] != 1 or train["accelerator"].get("loss_parallel", False):
        raise ValueError("DeepSeek-V4.1 requires micro_batch_size=1 and loss_parallel=false")
    if not vllm.get("model_path"):
        raise ValueError("DS4.1 unified requires an HP rollout model_path")
    meta = json.loads((Path(vllm["model_path"]) / "config.json").read_text(encoding="utf-8"))
    recipe = meta.get("hp_recipe", {})
    if (meta.get("model_type") != "hp_deepseek_v41" or not meta.get("unified_incremental")
            or recipe.get("attention_backend") != "ascend_paged_bf16" or recipe.get("swa_backend") != "aligned"
            or recipe.get("indexer_backend") != "cann" or recipe.get("fusion_backend") != "ascend_bf16"
            or recipe.get("capacity") != vllm.get("max_model_len") or vllm.get("block_size") != 128):
        raise ValueError("DS4.1 requires matching HP incremental BF16, aligned SWA and CANN Indexer metadata")
    if source.get("tie_word_embeddings", False):
        raise ValueError("DS4.1 HP publication requires untied embeddings")
    for key in ("kv_source_layer_ids", "head_dim", "q_lora_rank", "o_lora_rank", "index_head_dim", "index_topk",
                "sliding_window", "swiglu_limit", "scoring_func", "routed_scaling_factor", "rms_norm_eps"):
        if key in source and key in target and source[key] != target[key]:
            raise ValueError(f"DS4.1 HP rollout {key} mismatch")
    assets = source.get("v41_engram_assets_path")
    if assets:
        other = recipe.get("engram_assets_path")
        if not other or (not Path(assets).samefile(other) and
                         json.loads(Path(assets).read_text("utf-8")) != json.loads(Path(other).read_text("utf-8"))):
            raise ValueError("DS4.1 requires matching Engram assets")
    size = vllm.get("data_parallel_size", 1)
    backend = meta.get("moe_backend", "local")
    if (not _is_integer(size) or size not in (1, 2, 4, 8) or vllm.get("enable_expert_parallel", False) != (size > 1)
            or vllm.get("expert_parallel_size", size) != size or vllm.get("decode_context_parallel_size", 1) != 1
            or backend != DEEPSEEK_V41.rollout_experts(size, selection)
            or target["n_routed_experts"] % size or vllm.get("enable_eplb", False)
            or vllm.get("async_scheduling", True) or "engram_config" in vllm):
        raise ValueError("DS4.1 unified requires DP=EP, matching moe_backend, no native Engram "
                         "and async_scheduling=false")
    graph = vllm.get("compilation_config") or {}
    if not vllm.get("enforce_eager", True) and (
            graph.get("mode") != 0 or graph.get("cudagraph_mode") != "FULL_DECODE_ONLY"
            or graph.get("cudagraph_num_of_warmups", 0) < 1 or meta.get("moe_graph_sizes")):
        raise ValueError("DS4.1 requires FULL_DECODE_ONLY without nested graphs")


def _validate_mesh(train: Mapping[str, Any], vllm: Mapping[str, Any], environment: Mapping[str, str]) -> None:
    """Check colocated device counts before expert sharding."""
    mesh = train["accelerator"]
    if vllm.get("deployment") != "colocated" or vllm.get("model_implementation", "native") != "native":
        raise ValueError("DeepSeek-V4.1 requires colocated native vLLM")
    tp, ep = mesh.get("tp_size", 1), mesh.get("ep_size", 1)
    if train["micro_batch_size"] != 1 or mesh.get("loss_parallel", False):
        raise ValueError("DeepSeek-V4.1 requires micro_batch_size=1 and loss_parallel=false")
    if tp > 1 and ep == 1:
        raise ValueError("DeepSeek-V4.1 fused gate/up requires ep>1 for TP with the native expert plan")
    layout = training_layout(train)
    resolve_vllm_rollout_topology(vllm, {**environment, "LOCAL_WORLD_SIZE": str(layout.world_size)})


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


def isolate_rollout_vendor(environment: dict[str, str]) -> None:
    """Keep the two SparseFlashMLA implementations out of each other's search paths."""
    train = environment.get("HYPER_RL_V41_TRAIN_VENDOR")
    rollout = environment.get("HYPER_RL_V41_ROLLOUT_VENDOR")
    if not train and not rollout:
        return
    if not train or not rollout or Path(train).resolve() == Path(rollout).resolve():
        raise ValueError("Specify distinct DS4.1 training and rollout vendor directories")
    for key, suffix in (("ASCEND_CUSTOM_OPP_PATH", ""), ("LD_LIBRARY_PATH", "op_api/lib")):
        remove = {(Path(path) / suffix).resolve() for path in (train, rollout)}
        keep = [path for path in environment.get(key, "").split(":") if path and Path(path).resolve() not in remove]
        environment[key] = ":".join([str(Path(rollout) / suffix), *keep])
    if "TORCH_EXTENSIONS_DIR" in environment:
        environment["TORCH_EXTENSIONS_DIR"] += "-rollout"
