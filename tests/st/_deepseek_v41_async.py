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
"""Two vLLM EngineCore processes with the installed Hyper-RL worker plugin."""
import argparse
import asyncio
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

from hyper_rl.unified_execution.models.deepseek_v41.rollout import incremental_config
from tests.st._deepseek_v41_moe_graph import _make_cpu_fixture
from tests.support.deepseek_v41 import full_decode_config, fused_recipe


def _checkpoint(folder: Path, full_decode: bool) -> None:
    recipe = fused_recipe(folder, capacity=384)
    recipe.update(attention_backend="ascend_paged_bf16", swa_backend="aligned")
    if full_decode:
        recipe["indexer_backend"] = "cann"
    sizes = () if full_decode else (1, 2, 4, 8, 32, 128)
    cfg = incremental_config(recipe, moe_graph_sizes=sizes, moe_graph_pad=bool(sizes), moe_backend="mc2")
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(_make_cpu_fixture(recipe).state_dict(), folder / "model.safetensors")


async def _request(engine, rank: int, name: str, prompt: list[int], steps: int) -> tuple:
    params = SamplingParams(max_tokens=steps, temperature=0., logprobs=0, ignore_eos=True, detokenize=False)
    async for result in engine.generate({"prompt_token_ids": prompt}, params, name, data_parallel_rank=rank):
        if result.finished:
            reply = result.outputs[0]
            if len(reply.token_ids) != steps or list(result.prompt_token_ids) != prompt:
                raise AssertionError("Incomplete or misaligned response")
            scores = [sample[t].logprob for sample, t in zip(reply.logprobs, reply.token_ids, strict=True)]
            raw = torch.tensor(scores, dtype=torch.float32)
            if not raw.isfinite().all():
                raise AssertionError("Nonfinite sampled score")
            cached = result.num_cached_tokens or 0
            print(f"SERVED rank={rank} request={name} prompt={len(prompt)} cached={cached} actions={steps}", flush=True)
            if name == "repeat" and cached < 128:
                raise AssertionError("Expected a repeated request to reuse local prefixes")
            return list(reply.token_ids), raw.view(torch.int32).tolist()
    raise AssertionError("No final output")


async def _run(folder: Path, full_decode: bool) -> None:
    torch.manual_seed(41)
    _checkpoint(folder, full_decode)
    options = {}
    if full_decode:
        options["compilation_config"] = full_decode_config()
    # Leave AutoConfig and worker registration to the installed plugin in all processes.
    args = AsyncEngineArgs(**options, model=str(folder), dtype="bfloat16", enforce_eager=not full_decode,
                           max_model_len=384,
                           max_num_seqs=4, max_num_batched_tokens=129, block_size=128,
                           gpu_memory_utilization=0.40, enable_chunked_prefill=True, skip_tokenizer_init=True,
                           tensor_parallel_size=1, data_parallel_size=2, data_parallel_size_local=2,
                           enable_expert_parallel=True, enable_prefix_caching=True, async_scheduling=False,
                           additional_config={"enable_cpu_binding": False}, seed=41)
    engine = AsyncLLM.from_engine_args(args)
    try:
        long = torch.randint(4, 64, (261,)).tolist()
        short = torch.randint(4, 64, (32,)).tolist()
        first = await asyncio.gather(_request(engine, 0, "long0", long, 5), _request(engine, 1, "short1", short, 1))
        swap = await asyncio.gather(_request(engine, 1, "long1", long, 5), _request(engine, 0, "short0", short, 1))
        repeat = await _request(engine, 0, "repeat", long, 5)
        if first != swap or first[0] != repeat:
            raise AssertionError("DP request placement or prefix reuse changed the sampled token or FP32 score")
    finally:
        engine.shutdown(timeout=60)
    print(f"PASS AsyncLLM DP2 EP2 MC2 full_decode={full_decode}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-decode", action="store_true")
    cli = parser.parse_args()
    with TemporaryDirectory() as tmp:
        asyncio.run(_run(Path(tmp), cli.full_decode))
    gc.collect()
