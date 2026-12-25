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
"""Verify a captured EP1 decoder, including the original four-stream mHC rounding case."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu
from safetensors.torch import save_file
from vllm import LLM, ModelRegistry, SamplingParams

from hyper_rl.unified_execution.batch_invariant import initialize_batch_invariant
from hyper_rl.unified_execution.models.deepseek_v41.builder import build_deepseek_v41
from hyper_rl.unified_execution.models.deepseek_v41.rollout import (
    incremental_config, register_replay, reload_incremental_weights,
)
from tests.st._deepseek_v41_moe_graph import _check_actions, _make_cpu_fixture
from tests.support.deepseek_v41 import full_decode_config, fused_recipe, generate_full_decode


def run(folder: Path, *, reuse: bool) -> None:
    """Compare real FULL replays with unchunked HP scoring before and after a policy change."""
    torch_npu.npu.set_device(0)
    torch.manual_seed(41)
    initialize_batch_invariant({})
    recipe = fused_recipe(folder, capacity=1152)
    if not reuse:
        recipe["config"].update(v41_compress_ratios=[0, 0, 2, 1], v41_kv_source_layer_ids=[2, 3],
                                v41_index_source_layer_ids=[2, 3])
    recipe.update(attention_backend="ascend_paged_bf16", fusion_backend="ascend_bf16",
                  swa_backend="aligned", indexer_backend="cann")
    register_replay(ModelRegistry)
    (folder / "config.json").write_text(json.dumps(incremental_config(recipe)), encoding="utf-8")
    weights = _make_cpu_fixture(recipe).state_dict()
    save_file(weights, folder / "model.safetensors")
    engine = LLM(model=str(folder), skip_tokenizer_init=True, dtype="bfloat16", enforce_eager=False,
                 max_model_len=1152, block_size=128, enable_chunked_prefill=True, enable_prefix_caching=True,
                 max_num_batched_tokens=129, max_num_seqs=4, async_scheduling=False, seed=41,
                 gpu_memory_utilization=0.33, compilation_config=full_decode_config())
    actor = build_deepseek_v41(**recipe, device="npu").eval()
    actor.load_state_dict(weights, strict=True)
    generator = torch.Generator().manual_seed(100)
    params = SamplingParams(max_tokens=5, temperature=0., logprobs=0, ignore_eos=True, detokenize=False)
    count = 0

    def check(prompts, version, *, cached=False):
        requests = [{"prompt_token_ids": p} for p in prompts]
        results = generate_full_decode(engine, requests, params)
        hit = sum(result.num_cached_tokens or 0 for result in results)
        if (cached and hit < 128) or (not cached and hit):
            raise AssertionError(f"Unexpected prefix hit count {hit} on version {version}")
        return _check_actions(actor, prompts, results, 5, version)

    # Preserve the sequence of RNG draws through the 130-token, fifth-action regression.
    for lengths in ((9,), (16,), (129, 130), (37, 131, 258), (517, 1025, 1057, 1024), (7, 8, 11), (257, 385, 514)):
        prompts = [torch.randint(4, 64, (n,), generator=generator).tolist() for n in lengths]
        count += check(prompts, 0)
    prompts.reverse()
    count += check(prompts, 0, cached=True)
    with torch.no_grad():
        for layer in actor.model.layers:
            layer.mlp.experts.down_proj.neg_()
    reload_incremental_weights(engine, actor)
    count += check(prompts, 1)
    print(f"PASS DS4.1 FULL_DECODE_ONLY reuse={reuse} actions={count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        run(Path(tmp), reuse=args.reuse)
