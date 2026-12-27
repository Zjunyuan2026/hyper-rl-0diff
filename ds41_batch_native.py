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
"""Synchronized fixed-width native vLLM sampling with independent request histories."""

from unittest.mock import patch

import numpy as np
import torch

from ds41_native import Rows


class BatchRows(Rows):
    """Use the synchronous scheduler's current request order and per-request token histories."""

    width = 4
    runner = None
    active = False

    def begin(self, prompts: list) -> None:
        """Start a fixed-width rollout with one prefill followed by lockstep decoding."""
        self.prompts = sorted(prompts)
        self.sequences = {}
        self.calls = 0
        self.active = True

    def prepare(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs) -> tuple:
        """Check packed input boundaries before constructing independent Engram windows."""
        if not self.active:
            return super().prepare(input_ids, positions)
        batch = self.runner.input_batch
        keys = batch.req_ids
        if len(keys) != len(self.prompts) or len(set(keys)) != len(keys) or None in keys:
            raise RuntimeError(f"Unexpected scheduler batch {keys}")
        bounds = self.runner.query_start_loc.cpu[:len(keys) + 1].tolist()
        ids = input_ids.flatten().tolist()
        pos = positions.flatten().tolist()
        if bounds[0] != 0 or bounds[-1] != len(ids) or len(ids) != len(pos):
            raise RuntimeError(f"Unexpected scheduler offsets {bounds} for {len(ids)} tokens")
        histories = []
        for i, key in enumerate(keys):
            left, right = bounds[i:i+2]
            n = right - left
            if (self.calls and (key not in self.sequences or n != 1)) or (not self.calls and n < 2):
                raise RuntimeError("Partial prefill, preemption or inconsistent decode width")
            sequence = self.sequences.setdefault(key, [])
            if pos[left:right] != list(range(len(sequence), len(sequence) + n)):
                raise RuntimeError("Non-contiguous request positions")
            sequence.extend(ids[left:right])
            if batch.token_ids_cpu[i, :len(sequence)].tolist() != sequence:
                raise RuntimeError("Token history differs from the scheduled request")
            histories.append(self._history(sequence, n))
        if not self.calls and sorted(self.sequences.values()) != self.prompts:
            raise RuntimeError("Scheduled prompts differ from submitted prompts")
        self.calls += 1
        return self._lookup(np.concatenate(histories), input_ids.device)


def _actions(results, prompts, count, rows):
    if rows.calls != count or len(results) != len(prompts):
        raise RuntimeError(f"Incomplete batch calls={rows.calls} outputs={len(results)}")
    actions = []
    for request, prompt in zip(results, prompts, strict=True):
        output, = request.outputs
        ids = list(output.token_ids)
        if list(request.prompt_token_ids) != prompt or len(ids) != count:
            raise RuntimeError("Native output length or request order mismatch")
        raw = torch.tensor([p[t].logprob for t, p in zip(ids, output.logprobs, strict=True)], dtype=torch.float32)
        if not torch.isfinite(raw).all() or (raw > 0).any():
            raise RuntimeError("Invalid sampled LogP")
        actions.append((ids, raw))
    histories = sorted(p + ids[:-1] for p, (ids, _) in zip(prompts, actions, strict=True))
    if sorted(rows.sequences.values()) != histories:
        raise RuntimeError("Decode histories differ from returned actions")
    return actions


def _generate(engine, rows, prompts, seeds, count):
    from vllm import SamplingParams
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    if len(prompts) not in (1, 4) or len(seeds) != len(prompts) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected independent seeds per request")
    if not 1 <= count <= 256 or any(not 2 <= len(p) <= 256 for p in prompts):
        raise ValueError("Request outside the 512-token development bucket")
    original = NPUModelRunner._model_forward

    def forward(runner, *args, **kwargs):
        rows.runner = runner
        try:
            return original(runner, *args, **kwargs)
        finally:
            rows.runner = None

    params = [SamplingParams(max_tokens=count, temperature=1.0, top_p=1.0, top_k=-1, seed=seed,
                             ignore_eos=True, logprobs=0, detokenize=False) for seed in seeds]
    rows.begin(prompts)
    try:
        with patch.object(NPUModelRunner, "_model_forward", forward):
            results = engine.llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        return _actions(results, prompts, count, rows)
    finally:
        rows.active = False
