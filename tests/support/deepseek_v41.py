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
"""Small text-only HP recipe with SWA, compression, reuse and synthetic Engram."""

import json
from pathlib import Path
from unittest.mock import patch


def tiny_recipe(directory: Path, *, depth: int = 4, capacity: int = 160) -> dict:
    """Create asset metadata and independent dimensions for CPU or single-device checks."""
    if depth not in (4, 25, 28):
        raise ValueError("Expected a 4-, 25- or 28-layer test model")
    layers = [1] if depth == 4 else [1, 14]
    assets = directory / "engram.json"
    primes = [[[17, 19], [23, 29]], [[31, 37], [41, 43]]][:len(layers)]
    assets.write_text(json.dumps({
        "source_model_type": "deepseek_v41", "num_hidden_layers": depth, "layer_ids": layers,
        "bucket_base": 16, "max_ngram_size": 3, "num_heads": 2, "head_dim": 8, "primes": primes,
        "num_embeddings": [sum(map(sum, groups)) for groups in primes],
        "multipliers": [[101, 103, 107] for _ in layers], "token_map": list(range(64)), "pad_token_id": 0,
    }), encoding="utf-8")
    config = {
        "vocab_size": 64, "hidden_size": 64, "moe_intermediate_size": 32, "num_hidden_layers": depth,
        "num_attention_heads": 8, "num_key_value_heads": 1, "head_dim": 64, "partial_rotary_factor": 0.5,
        "q_lora_rank": 32, "o_lora_rank": 32, "o_groups": 8, "rms_norm_eps": 1.0e-6,
        "max_position_embeddings": 4096, "n_routed_experts": 4, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "sliding_window": 128, "index_n_heads": 8, "index_head_dim": 64,
        "index_topk": 16, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "rope_parameters": None,
        "v41_compress_ratios": [0, 0] + [2] * (min(20, depth) - 2) + [1] * max(depth - 20, 0),
        "v41_kv_source_layer_ids": [2] if depth == 4 else [2, 8, 14, 20],
        "v41_index_source_layer_ids": [2] if depth == 4 else [2, 8, 14, 20, 24],
        "v41_candidate_source_layer_id": -1, "v41_candidate_topk_blocks": 0, "v41_candidate_block_size": 8,
        "v41_engram_layer_ids": layers, "v41_engram_head_dim": 8,
    }
    return dict(config=config, engram_assets_path=str(assets), capacity=capacity)


def fused_recipe(directory: Path, *, depth: int = 4, capacity: int = 384) -> dict:
    """Build an unquantized A2 fixture with the training recipe's router and mHC settings."""
    recipe = tiny_recipe(directory, depth=depth, capacity=capacity)
    recipe["config"].update(
        hidden_size=1280, moe_intermediate_size=576, n_routed_experts=16, num_experts_per_tok=6,
        scoring_func="sqrtsoftplus", routed_scaling_factor=1.5, swiglu_limit=10.0, rms_norm_eps=1.0e-20,
        head_dim=512, partial_rotary_factor=0.125, num_attention_heads=16, index_topk=512, index_head_dim=128,
    )
    recipe["fusion_backend"] = "ascend_bf16"
    return recipe


def full_decode_config() -> dict:
    """vLLM captures the same three buckets for local, external and plugin workers."""
    return dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4],
                cudagraph_num_of_warmups=1)


def generate_full_decode(engine, requests: list, sampling, *, live_rows: set[int] | None = None) -> list:
    """Require actual whole-model replay after capture and again after the policy update."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context
    from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

    original = ACLGraphWrapper.__call__
    replays = []

    def track(wrapper, *args, **kwargs):
        ctx = get_forward_context()
        full = ctx.cudagraph_runtime_mode == wrapper.runtime_mode == CUDAGraphMode.FULL
        if full:
            descriptor = ctx.batch_descriptor
            entry = wrapper.concrete_aclgraph_entries.get(descriptor)
            if entry is None or entry.aclgraph is None:
                raise AssertionError("Unexpected Decode graph recapture")
            replays.append(descriptor.num_tokens)
        result = original(wrapper, *args, **kwargs)
        if full and live_rows is not None:
            # Synchronize only in the distributed correctness test, outside the graph.
            size = descriptor.num_tokens
            active = wrapper.unwrap().ep.schedule.active[:size].cpu()
            swa = next(v for k, v in ctx.attn_metadata.items() if k.endswith(".swa_cache"))
            if not active.equal(swa.flat_slot_mapping[:size].cpu() >= 0):
                raise AssertionError("EP mask differs from the scheduler-owned Decode rows")
            live_rows.add(int(active.sum()))
        return result

    with patch.object(ACLGraphWrapper, "__call__", track):
        outputs = engine.generate(requests, sampling, use_tqdm=False)
    if not replays:
        raise AssertionError("No whole-model Decode replay")
    print("FULL_DECODE_REPLAYS", replays, flush=True)
    return outputs
