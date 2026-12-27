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
"""Fixed held-out GSM8K evaluation. No optimizer, backward, release or publication."""

import json
import math
import time

from ds41_batch_native import _generate
from ds41_batch_step import score_batch


def requests(rank):
    """Interleave 500 real questions and deterministic padding over the 256 EP participants."""
    if not 0 <= rank < 256:
        raise ValueError("Expected 256 ranks")
    slots = [rank + lane*256 for lane in range(4)]
    return [(slot % 500, 900000+slot) for slot in slots]


def audit_test(output, batch, version, dataset):
    """Only the first 500 distinct slots contribute to evaluation."""
    from hyper_rl.algorithm.reward import extract_answer

    tokenizer, _, targets = dataset
    correct = formatted = at_limit = tokens = 0
    seen = set()
    for rank in range(256):
        items = json.loads((output/f"test-{batch}-rank-{rank}.json").read_bytes())
        expected = [(r, seed) for r, seed in requests(rank) if seed < 900500]
        for s, (row, seed) in zip(items, expected, strict=True):
            ids = s["ids"]
            response = tokenizer.decode(ids, skip_special_tokens=True)
            answer = extract_answer(response)
            reward = int(answer == targets[row])
            if (row in seen or row != s["row"] or seed != s["seed"] or s["version"] != version
                    or response != s["response"] or reward != s["reward"] or not 1 <= len(ids) <= 256 or 1 in ids[:-1]
                    or (len(ids) < 256 and ids[-1] != 1) or s["at_limit"] != (ids[-1] != 1)
                    or len(s["sampled"]) != len(ids) or not all(math.isfinite(x) for x in s["sampled"])):
                raise ValueError(f"Invalid held-out response for row {row}")
            seen.add(row)
            tokens += len(ids)
            correct += reward
            formatted += int(answer is not None)
            at_limit += int(s["at_limit"])
    if seen != set(range(500)):
        raise ValueError("Missing held-out rows")
    return dict(batch=batch, version=version, correct=correct, questions=500, reward=correct/500,
                tokens=tokens, mean_length=tokens/500, format_rate=formatted/500, limit_rate=at_limit/500)


def evaluate(engine, rows, world, dataset, output, batch, history, status):
    import torch.distributed as dist
    from hyper_rl.algorithm.reward import extract_answer
    from ds41_report import write

    version = engine.version
    start = time.monotonic()
    status("eval_start", batch=batch, version=version)
    rank = world.rank()
    tokenizer, prompts, targets = dataset
    items = requests(rank)
    actions = _generate(engine, rows, [prompts[r] for r, _ in items], [s for _, s in items], 256)
    if engine.graph_stats()["batch_replays"] != 255 or engine.version != version:
        raise RuntimeError("Wrong evaluation replay count or policy version")
    samples = score_batch(actions, items, targets, tokenizer, extract_answer)
    records = [dict(s, version=version, sampled=s["sampled"].tolist()) for s in samples if s["seed"] < 900500]
    write(output/f"test-{batch}-rank-{rank}.json", json.dumps(records, allow_nan=False))
    dist.barrier(group=world)
    if not rank:
        report = audit_test(output, batch, version, dataset)
        report.update(seconds=time.monotonic()-start)
        history.append(report)
        write(output/"evaluation.json", json.dumps(history, allow_nan=False, indent=2))
        status("eval_complete", **report)
    dist.barrier(group=world)
