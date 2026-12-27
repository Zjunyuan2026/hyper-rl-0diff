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
"""Validate the 50-step, eight-response GSM8K schedule without submitting a training job."""

from collections import Counter
from pathlib import Path
import random
import sys

import torch


def schedule(lengths: list[int], seed: int = 41) -> list[list[list[int]]]:
    """Group long prompts in as few synchronized HP microbatches as possible."""
    if len(lengths) != 6400 or any(not 2 <= n <= 256 for n in lengths):
        raise ValueError("Expected 6400 prompts with space for 256 generated tokens")
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    order.sort(key=lambda row: lengths[row] > 128)
    lanes = [order[i:i+32] for i in range(0, len(order), 32)]
    rng.shuffle(lanes)
    return [lanes[i:i+4] for i in range(0, len(lanes), 4)]


def assignments(step: list[list[int]], version: int, rank: int) -> list[tuple[int, int]]:
    """Map a Die to four prompts and unique seeds, with eight adjacent ranks sharing each prompt."""
    if not 0 <= rank < 256 or not 0 <= version < 50 or len(step) != 4 or any(len(lane) != 32 for lane in step):
        raise ValueError("Expected a 256-rank batch with four lanes and 32 prompt groups per lane")
    return [(lane[rank // 8], 82000 + version * 1024 + offset * 256 + rank) for offset, lane in enumerate(step)]


def advantages(records: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Regroup rank-major [row, reward, valid tokens] records before GRPO normalization."""
    if records.shape != (256, 4, 3):
        raise ValueError("Incomplete rollout")
    rows, rewards, counts = records.reshape(32, 8, 4, 3).unbind(-1)
    if not (rows == rows[:, :1]).all() or rows.unique().numel() != 128:
        raise ValueError("Incorrect eight-way prompt grouping")
    if not ((rewards == 0) | (rewards == 1)).all() or not ((counts >= 1) & (counts <= 256)).all():
        raise ValueError("Invalid reward or response length")
    rewards = rewards.float()
    values = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-6)
    return values.reshape(256, 4), int(counts.sum())


def load_prompts(meta: Path, split: Path = None) -> tuple:
    """Read all train rows in dataset order, with no filtering on difficulty or length."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from ds41_train import miles_chat_ids
    from hyper_rl.algorithm.reward import extract_answer

    data = pq.read_table(split or meta / "train.parquet", columns=["question", "answer"]).to_pydict()
    tokenizer = Tokenizer.from_file(str(meta / "tokenizer.json"))
    targets = [extract_answer(answer) for answer in data["answer"]]
    if any(answer is None for answer in targets):
        raise ValueError("Missing numeric reward target")
    suffix = '\nSolve step by step. End with "#### NUMBER" on its own line.'
    prompts = [miles_chat_ids(tokenizer, q.strip() + suffix) for q in data["question"]]
    return tokenizer, prompts, targets


def _check(meta):
    _, prompts, _ = load_prompts(meta)
    lengths = list(map(len, prompts))
    steps = schedule(lengths)
    rows, seeds, widths = Counter(), set(), Counter()
    for version, step in enumerate(steps):
        for lane in step:
            widths[512 if max(lengths[i] for i in lane) > 128 else 384] += 1
        for rank in range(256):
            for row, seed in assignments(step, version, rank):
                rows[row] += 1
                seeds.add(seed)
    if rows != Counter({i: 8 for i in range(6400)}) or len(seeds) != 51200:
        raise RuntimeError("Incorrect coverage or duplicate sampling seeds")
    print(f"PASS BATCH schedule steps={len(steps)} rows={len(rows)} responses={len(seeds)} "
          f"max_prompt={max(lengths)} HP_widths={dict(widths)}", flush=True)


if __name__ == "__main__":
    _check(Path(sys.argv[1]))
