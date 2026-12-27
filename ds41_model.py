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
"""Resolve the full Miles text checkpoint against the pinned HP model, before allocating any weights."""

import argparse
import json
from pathlib import Path
import re

import torch
from hyper_parallel.models.deepseek_v41.checkpoint_mapping import _V41_RENAMES
from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import model_factory


# Keep the development GRPO actor and the checkpoint actor on the same objective.
GRPO_SETTINGS = dict(v41_indexer_loss_coeff=0.0, moe_aux_loss_coeff=0.0,
                     moe_router_bias_update_rate=0.0, attention_dropout=0.0)


def skeleton(root: Path, assets: Path) -> torch.nn.Module:
    """Create all forty layers on meta, preserving vocabulary, hidden sizes and routing."""
    config = json.loads((root / "config.json").read_bytes())
    tables = json.loads(assets.read_bytes())
    for key in ("layer_ids", "num_embeddings", "head_dim", "num_heads", "max_ngram_size", "pad_token_id"):
        if tables[key] != config["engram_" + key.replace("num_heads", "n_heads")]:
            raise ValueError(f"Engram metadata mismatch for {key}")
    if (config["num_hidden_layers"], config["n_routed_experts"], config["hidden_size"]) != (40, 384, 5120):
        raise ValueError("Expected DS4.1 Flash")
    for key in ("engram_layer_ids", "engram_head_dim", "kv_source_layer_ids", "index_source_layer_ids"):
        config["v41_" + key] = config.pop(key)
    config["v41_compress_ratios"] = config.pop("compress_ratios")[:40]
    config["v41_candidate_block_size"] = config.pop("candidate_block_size")
    config.pop("candidate_source_layer_id")
    config.pop("candidate_topk_blocks")
    # Keep dense candidate coverage for short requests, bounded below index_topk by the runner.
    config.update(v41_candidate_source_layer_id=-1, v41_candidate_topk_blocks=0,
                  partial_rotary_factor=config["qk_rope_head_dim"] / config["head_dim"],
                  rope_parameters=config.pop("rope_scaling"), **GRPO_SETTINGS)
    for key in ("model_type", "transformers_version", "qk_rope_head_dim"):
        config.pop(key, None)
    hp = build_config(config, str(assets))
    print("HP config", hp.num_hidden_layers, hp.num_local_experts, hp.rope_parameters, flush=True)
    with torch.device("meta"):
        model = model_factory(dict(use_mega_gate=True, use_mega_mhc=True, use_mega_moe=False))(hp)
    return model.to(dtype=torch.bfloat16)


def mapped(name: str) -> str:
    """Translate a non-expert weight using HP's native V4.1 rename sequence."""
    for pattern, replacement in _V41_RENAMES:
        name = re.sub(pattern, replacement, name)
    return name if name == "lm_head.weight" else "model." + name


def plan(model: torch.nn.Module, headers: dict) -> dict:
    """Check all source and target keys, including every packed expert projection."""
    mapping = {}
    pending = set(headers)
    for key in headers:
        if ".ffn.experts." not in key and not key.endswith(".engram.embed.scale"):
            target = mapped(key)
            if target in mapping:
                raise ValueError(f"Duplicate target {target}")
            mapping[target] = key
    errors = []
    state = model.state_dict()
    for name, tensor in state.items():
        match = re.fullmatch(r"model.layers.(\d+).mlp.experts.(gate_up_proj|down_proj)", name)
        if match:
            layer, kind = match.groups()
            gate = kind == "gate_up_proj"
            if tuple(tensor.shape) != ((384, 4608, 5120) if gate else (384, 5120, 2304)):
                errors.append((name, tuple(tensor.shape)))
            for expert in range(384):
                for proj in (1, 3) if gate else (2,):
                    key = f"layers.{layer}.ffn.experts.{expert}.w{proj}.weight"
                    info = headers[key]
                    if info["dtype"] != "BF16" or info["shape"] != ([2304, 5120] if gate else [5120, 2304]):
                        raise ValueError(f"Bad expert tensor {key}")
                    pending.remove(key)
            continue
        if name not in mapping:
            errors.append(("missing", name, list(tensor.shape)))
            continue
        key = mapping[name]
        pending.remove(key)
        info = headers[key]
        if info["shape"] != list(tensor.shape):
            errors.append((name, info["shape"], list(tensor.shape)))
        if name.endswith(".engram.embed.weight"):
            scale = key[:-6] + "scale"
            if (info["dtype"] != "F8_E4M3" or headers[scale]["dtype"] != "F8_E8M0"
                    or headers[scale]["shape"] != [tensor.shape[0], 8]):
                raise ValueError(f"Invalid MXFP8 pair {name}")
            pending.remove(scale)
        elif info["dtype"] not in ("F32", "BF16"):
            errors.append((name, info["dtype"]))
    print("Source", len(headers), "targets", len(state), "unmapped", len(pending), "errors", len(errors))
    print("Unmapped sample", sorted(pending)[:10], "errors sample", errors[:10])
    print("FP32 source", [key for key, item in headers.items() if item["dtype"] == "F32"][:12])
    if errors or pending:
        raise ValueError("Full checkpoint does not match HP")
    return mapping


def main() -> None:
    """Check the small header copy from the management host inside the existing runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    root = parser.parse_args().meta
    model = skeleton(root, root / "engram_released.json")
    plan(model, json.loads((root / "headers.json").read_bytes()))
    print("PASS full 40-layer HP mapping (metadata only)")


if __name__ == "__main__":
    main()
