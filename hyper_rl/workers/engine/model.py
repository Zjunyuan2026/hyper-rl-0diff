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
"""Model identity and role construction shared by training and rollout."""

__all__ = [
    "ModelRegistration",
    "NATIVE_MODEL_IMPLEMENTATION",
    "NATIVE_QWEN3_ARCHITECTURE",
    "NATIVE_QWEN3_MOE_ARCHITECTURE",
    "NATIVE_QWEN3_5_ARCHITECTURE",
    "NATIVE_DEEPSEEK_V41_ARCHITECTURE",
    "UNIFIED_DEEPSEEK_V41_ARCHITECTURE",
    "UNIFIED_QWEN3_ARCHITECTURE",
    "UNIFIED_QWEN3_MOE_ARCHITECTURE",
    "UNIFIED_MODEL_ARCHITECTURES",
    "SUPPORTED_MODEL_IMPLEMENTATIONS",
    "VLLMModelRegistration",
    "architecture_for_implementation",
    "build_role_model",
    "iter_hsdp_roots",
    "load_tokenizer",
    "normalize_model_implementation",
    "resolve_vllm_model",
]


import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import torch
from transformers import AutoTokenizer

from hyper_parallel import HSDPModule
from hyper_rl.unified_execution.models import get_model_family, model_families
from hyper_rl.unified_execution.models.deepseek_v41.engram import is_engram_table
from hyper_rl.workers.adapters import deepseek_v41
from hyper_rl.workers.adapters.moe_rotary import rebuild_qwen3_moe_rotary_state

_TRANSFORMERS_BUILTIN_ATTENTION = "transformers_builtin"

# Existing recipes and vLLM registrations depend on these public identifiers.
NATIVE_MODEL_IMPLEMENTATION = "native"
UNIFIED_QWEN3_ARCHITECTURE = get_model_family("qwen3").vllm_architecture
UNIFIED_QWEN3_MOE_ARCHITECTURE = get_model_family("qwen3_moe").vllm_architecture
UNIFIED_DEEPSEEK_V41_ARCHITECTURE = get_model_family("deepseek_v41").vllm_architecture
UNIFIED_MODEL_ARCHITECTURES = frozenset(family.vllm_architecture for family in model_families())
SUPPORTED_MODEL_IMPLEMENTATIONS = (
    NATIVE_MODEL_IMPLEMENTATION,
    "unified",
)
NATIVE_QWEN3_ARCHITECTURE = "Qwen3ForCausalLM"
NATIVE_QWEN3_MOE_ARCHITECTURE = "Qwen3MoeForCausalLM"
NATIVE_QWEN3_5_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
NATIVE_DEEPSEEK_V41_ARCHITECTURE = "DeepseekV41ForCausalLM"
NATIVE_DEEPSEEK_V4_ARCHITECTURE = "DeepseekV4ForCausalLM"


@dataclass(frozen=True)
class ModelRegistration:
    """Resolved logical model, HF identity, and local artifacts."""

    name: str
    builder_model_name: str
    weights_path: str
    tokenizer_path: str
    hf_architecture: str
    model_type: str
    text_model_type: str
    tie_word_embeddings: bool
    training_backend: str | None = None

    @property
    def family(self) -> str:
        """Return the checkpoint-derived supported model family."""
        if (
            self.hf_architecture == "Qwen3ForCausalLM"
            and self.model_type == "qwen3"
        ):
            return "qwen3"
        if self.hf_architecture == NATIVE_QWEN3_MOE_ARCHITECTURE and self.model_type == "qwen3_moe":
            return "qwen3_moe"
        if (self.hf_architecture == NATIVE_QWEN3_5_ARCHITECTURE
                and self.model_type == "qwen3_5" and self.text_model_type == "qwen3_5_text"):
            return "qwen3_5"
        if self.hf_architecture == NATIVE_DEEPSEEK_V41_ARCHITECTURE:
            return "deepseek_v41"
        if self.hf_architecture == NATIVE_DEEPSEEK_V4_ARCHITECTURE:
            return "deepseek_v4"
        raise ValueError(
            "Unsupported RL model identity: "
            f"architecture={self.hf_architecture!r}, model_type={self.model_type!r}, "
            f"text_model_type={self.text_model_type!r}"
        )


@dataclass(frozen=True)
class VLLMModelRegistration:
    """Resolved native or adapted model contract shared by all vLLM paths."""

    model: ModelRegistration
    implementation: str
    architecture: str

    @property
    def family(self) -> str:
        """Return the checkpoint-derived model family."""
        return self.model.family


    def actor_weight_name(self, name: str) -> Optional[str]:
        """Map one canonical Actor parameter name into the rollout namespace."""
        if self.architecture == UNIFIED_DEEPSEEK_V41_ARCHITECTURE:
            return None if is_engram_table(name) else name
        if name == "lm_head.weight" and self.model.tie_word_embeddings:
            return None
        if self.family == "qwen3_5":
            if name == "lm_head.weight":
                return name
            if name.startswith(("model.layers.", "model.embed_tokens.", "model.norm.")):
                return "model.language_model." + name.removeprefix("model.")
            raise ValueError(f"Expected a text-only Qwen3.5 Actor parameter, got {name!r}")
        if self.family in ("deepseek_v41", "deepseek_v4"):
            # Map HyperParallel parameter naming onto the vLLM-Ascend rollout
            # names that load_weights accepts: attention projections (wq_a/wq_b/
            # wkv/wo_a/wo_b, q_norm, attn_sink), the per-layer pipelined mHC
            # coefficients, the indexer projections and the routed experts.
            # Suffix matching covers both ``.weight`` parameters and bare ones
            # (sinks, fn, base, scale).
            renames = {
                "self_attn.q_a_proj.weight": "self_attn.wq_a.weight",
                "self_attn.q_b_proj.weight": "self_attn.wq_b.weight",
                "self_attn.kv_proj.weight": "self_attn.wkv.weight",
                "self_attn.o_a_proj.weight": "self_attn.wo_a.weight",
                "self_attn.o_b_proj.weight": "self_attn.wo_b.weight",
                "self_attn.q_a_norm.weight": "self_attn.q_norm.weight",
                "self_attn.kv_norm.weight": "self_attn.kv_norm.weight",
                "self_attn.sinks": "self_attn.attn_sink",
                "self_attn.indexer.q_b_proj.weight": "self_attn.indexer.wq_b.weight",
                "attn_hc.fn": "hc_attn_fn",
                "attn_hc.base": "hc_attn_base",
                "attn_hc.scale": "hc_attn_scale",
                "ffn_hc.fn": "hc_ffn_fn",
                "ffn_hc.base": "hc_ffn_base",
                "ffn_hc.scale": "hc_ffn_scale",
            }
            # Longest source first so indexer.q_b_proj shadows self_attn.q_b_proj.
            for source, target in sorted(renames.items(), key=lambda item: -len(item[0])):
                if name.endswith(source):
                    return name[: -len(source)] + target
            if ".mlp.experts." in name:
                # vLLM _load_model_weights also maps w1/w3/w2 itself, but the
                # canonical checkpoint names arrive before that normalization
                # matches parameters, so rename here explicitly.
                return (name
                        .replace(".w1.weight", ".gate_proj.weight")
                        .replace(".w3.weight", ".up_proj.weight")
                        .replace(".w2.weight", ".down_proj.weight"))
            if is_engram_table(name):
                # The rollout loads the Engram table from its own indexed
                # checkpoint regardless of what this publication transfers;
                # the table is a frozen cache, not an RL-trained parameter.
                return None
        return name


def normalize_model_implementation(value: Any) -> str:
    """Validate one rollout-side vLLM model implementation."""
    implementation = str(value or NATIVE_MODEL_IMPLEMENTATION).strip().lower()
    if implementation not in SUPPORTED_MODEL_IMPLEMENTATIONS:
        raise ValueError(
            "rollout.vllm.model_implementation supports 'native' or 'unified'; the 'hyper' implementation was removed, "
            f"got {value!r}"
        )
    return implementation


def architecture_for_implementation(
    implementation: str,
    model_family: str = "qwen3",
) -> str:
    """Return the available architecture for one rollout implementation."""
    normalized = normalize_model_implementation(implementation)
    architectures = {
        "qwen3": NATIVE_QWEN3_ARCHITECTURE,
        "qwen3_moe": NATIVE_QWEN3_MOE_ARCHITECTURE,
        "qwen3_5": NATIVE_QWEN3_5_ARCHITECTURE,
        "deepseek_v41": NATIVE_DEEPSEEK_V41_ARCHITECTURE,
        "deepseek_v4": NATIVE_DEEPSEEK_V4_ARCHITECTURE,
    }
    if normalized == "unified":
        return get_model_family(model_family).vllm_architecture
    try:
        return architectures[model_family]
    except KeyError as error:
        raise ValueError(f"Unsupported vLLM model family: {model_family!r}") from error


def resolve_vllm_model(
    model: ModelRegistration,
    implementation: Any,
) -> VLLMModelRegistration:
    """Resolve the single vLLM model contract used by engine and weight sync."""
    normalized = normalize_model_implementation(implementation)
    architecture = architecture_for_implementation(normalized, model.family)
    if (
        normalized == NATIVE_MODEL_IMPLEMENTATION
        and architecture != model.hf_architecture
    ):
        raise ValueError(
            "Native vLLM architecture does not match the checkpoint identity: "
            f"resolved={architecture!r}, checkpoint={model.hf_architecture!r}"
        )
    return VLLMModelRegistration(model, normalized, architecture)


def build_role_model(
    runtime_config: object, distributed_setup: object, *, frozen: bool, cpu_threads: Optional[int] = None,
    token_log_probs_mode: str = "auto", token_log_probs_chunk_size: int = 512,
) -> torch.nn.Module:
    """Build one finalized role, optionally changing intra-op threads only during model construction."""
    if token_log_probs_mode not in ("auto", "dense", "selected_chunked"):
        raise ValueError("Unknown token_log_probs_mode")
    if cpu_threads is not None and (
        not isinstance(cpu_threads, int) or isinstance(cpu_threads, bool) or cpu_threads <= 0
    ):
        raise ValueError("cpu_threads must be a positive integer or None")
    previous_threads = None if cpu_threads is None else torch.get_num_threads()
    try:
        if cpu_threads is not None:
            torch.set_num_threads(cpu_threads)
        model = runtime_config.model.build(
            distributed_setup=distributed_setup,
            activation_checkpoint=runtime_config.activation_checkpoint,
            peft_config=runtime_config.peft,
        )
    finally:
        if previous_threads is not None:
            torch.set_num_threads(previous_threads)
    _prepare_role_model(model, distributed_setup, token_log_probs_mode, token_log_probs_chunk_size)
    if frozen:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
    return model


def _bind_deepseek_forward(model: torch.nn.Module, mesh: object, is_v41: bool) -> None:
    """Select CP sharding or align packed tokens for the dense DeepSeek adapter."""
    if is_v41 and mesh.cp_size > 1:
        deepseek_v41.bind_context_parallel(model, mesh)
        return
    align = is_v41 and (mesh.sequence_parallel or mesh.ep_size > 1)
    deepseek_v41.bind_dense_batch_forward(model, sequence_multiple=mesh.tp_size if align else 1)


def _prepare_role_model(
    model: torch.nn.Module, distributed_setup: object, token_log_probs_mode: str, token_log_probs_chunk_size: int,
) -> None:
    """Apply model-specific setup before binding the optional chunked log-probability head."""
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    if model_type == "qwen3_moe" and not hasattr(model, "unified_sequence_multiple"):
        # Native TP-extend-EP also splits tokens; preserve unified models' existing declaration.
        # Model families import role construction during initialization.
        from hyper_rl.unified_execution.models.structure import training_sequence_multiple  # pylint: disable=C0415

        mesh = distributed_setup.mesh_context
        model.unified_sequence_multiple = training_sequence_multiple(
            model, tp_size=mesh.tp_size, cp_size=mesh.cp_size, sequence_parallel=mesh.sequence_parallel,
        )
    if model_type == "qwen3_moe" and not getattr(model, "_rl_rope_materialization_registered", False):
        rebuild_qwen3_moe_rotary_state(model)
    architectures = getattr(config, "architectures", None) or ()
    is_v41 = NATIVE_DEEPSEEK_V41_ARCHITECTURE in architectures
    if is_v41 or NATIVE_DEEPSEEK_V4_ARCHITECTURE in architectures:
        _bind_deepseek_forward(model, distributed_setup.mesh_context, is_v41)
    if token_log_probs_mode == "selected_chunked" or (token_log_probs_mode == "auto" and model_type == "qwen3_5_text"):
        # policy exports Actor, whose rollout imports this module during package initialization.
        from hyper_rl.workers.adapters.log_probs import bind_token_log_probs  # pylint: disable=C0415

        if model_type == "qwen3_5_text" and isinstance(model, HSDPModule):
            # The chunked head needs root weights resident; child layers keep their configured policy.
            model.set_reshard_after_forward(False, recurse=False)
        bind_token_log_probs(model, chunk_size=token_log_probs_chunk_size)


def iter_hsdp_roots(model: torch.nn.Module) -> Iterator[HSDPModule]:
    """Yield every distinct HSDP root reachable from one role model."""
    seen = set()
    for _, candidate in model.named_modules():
        if isinstance(candidate, HSDPModule) and id(candidate) not in seen:
            seen.add(id(candidate))
            yield candidate


def _model_boolean(model: Mapping[str, Any], name: str, default: bool) -> bool:
    """Return one validated Boolean model option."""
    value = model.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"model.{name} must be a boolean")
    return value


def model_trust_remote_code(model: Mapping[str, Any]) -> bool:
    """Return whether the Trainer model may load remote implementation code."""
    return _model_boolean(model, "trust_remote_code", True)


def tokenizer_trust_remote_code(model: Mapping[str, Any]) -> bool:
    """Return the tokenizer remote-code choice, independent of the model choice."""
    return _model_boolean(model, "tokenizer_trust_remote_code", True)


def trainer_attention_implementation(model: Mapping[str, Any]) -> str:
    """Translate the explicit model-family attention selection for Transformers."""
    selection = model.get("attention_implementation")
    if selection is None:
        return str(model.get("attn_implementation", "sdpa"))
    if "attn_implementation" in model:
        raise ValueError(
            "model.attention_implementation and model.attn_implementation are mutually exclusive"
        )
    if selection != _TRANSFORMERS_BUILTIN_ATTENTION:
        raise ValueError(
            "Unsupported model.attention_implementation "
            f"{selection!r}; supported value is {_TRANSFORMERS_BUILTIN_ATTENTION!r}"
        )
    return "sdpa"


def resolve_model(model: Mapping[str, Any]) -> ModelRegistration:
    """Resolve the configured model shared by training and rollout."""
    name = model.get("registry_name")
    if not isinstance(name, str) or not name:
        raise ValueError("model.registry_name must be a non-empty string")
    config_path = Path(str(model["weights_path"])) / "config.json"
    if not config_path.is_file():
        raise ValueError(f"Model config does not exist: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        hf_config = json.load(config_file)
    architectures = hf_config.get("architectures")
    if not isinstance(architectures, list) or len(architectures) != 1:
        raise ValueError(
            f"Model config must define exactly one architecture, got {architectures!r}"
        )
    text_config = hf_config.get("text_config", hf_config)
    if not isinstance(text_config, Mapping):
        raise ValueError("Model text_config must be a mapping when present")
    registration = ModelRegistration(
        name=name,
        builder_model_name=str(model["name"]),
        weights_path=str(model["weights_path"]),
        tokenizer_path=str(model["tokenizer_path"]),
        hf_architecture=str(architectures[0]),
        model_type=str(hf_config.get("model_type", "")),
        text_model_type=str(text_config.get("model_type", hf_config.get("model_type", ""))),
        tie_word_embeddings=bool(text_config.get("tie_word_embeddings", False)),
        training_backend=model.get("training_backend"),
    )
    # Validate checkpoint identity and loader options before runtime construction.
    _ = registration.family
    _ = model_trust_remote_code(model)
    _ = tokenizer_trust_remote_code(model)
    _ = trainer_attention_implementation(model)
    return registration


def load_tokenizer(model_config: Mapping[str, Any]) -> Any:
    """Load an independent tokenizer with the shared padding and terminal-token contract."""
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_config["tokenizer_path"]), local_files_only=True,
        trust_remote_code=tokenizer_trust_remote_code(model_config))
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define eos_token_id for response truncation")
    tokenizer.padding_side = "left"
    return tokenizer
