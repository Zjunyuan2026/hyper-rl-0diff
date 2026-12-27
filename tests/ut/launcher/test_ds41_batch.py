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
"""Check packed request isolation and complete CPU-shard accumulation."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ds41_batch_plan import advantages, assignments, schedule
from ds41_batch_probe import BatchRows, _actions, _checkpoints
from ds41_native import Rows
from ds41_update import ShardedAdam


class TestBatch(unittest.TestCase):
    def test_decode_page_boundaries(self):
        lengths = [75, 127, 127, 233]
        self.assertEqual(_checkpoints(lengths, 4), {1, 2, 3})
        points = _checkpoints(lengths, 256)
        self.assertEqual(points, {1, 2, 23, 24, 53, 54, 129, 130, 151, 152, 181, 182, 255})

    def test_all_rows_eight_times_and_no_mixed_groups(self):
        lengths = [233] * 160 + [128] * 6240
        steps = schedule(lengths)
        self.assertEqual(len(steps), 50)
        self.assertEqual(sum(any(lengths[i] > 128 for i in lane) for step in steps for lane in step), 5)
        all_rows, seeds = [], set()
        for version, step in enumerate(steps):
            for rank in range(256):
                for row, seed in assignments(step, version, rank):
                    all_rows.append(row)
                    seeds.add(seed)
        self.assertEqual(sorted(all_rows), sorted(list(range(6400)) * 8))
        self.assertEqual(len(seeds), 51200)
        records = torch.tensor([[[row, int(rank % 8 < lane), rank + 1]
                                 for lane, (row, _) in enumerate(assignments(steps[0], 0, rank))]
                                for rank in range(256)])
        actual, count = advantages(records)
        self.assertEqual(count, 4 * sum(range(1, 257)))
        self.assertTrue(torch.equal(actual[:, 0], torch.zeros(256)))
        for lane in range(4):
            rewards = records[:8, lane, 1].float()
            expected = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
            torch.testing.assert_close(actual[:, lane], expected.repeat(32))
        records[1, 0, 0] = records[1, 1, 0]
        with self.assertRaisesRegex(ValueError, "grouping"):
            advantages(records)
        with self.assertRaises(ValueError):
            schedule(lengths[:-1] + [257])

    def test_reordered_requests_and_logprobs(self):
        assets = dict(token_map=list(range(50)), pad_token_id=2, primes=[[[13] * 8] * 3],
                      multipliers=[[1, 3, 5, 7]], layer_ids=[1])

        def lookup(ids):
            return ids.unsqueeze(-1).expand(*ids.shape, 256)

        with tempfile.TemporaryDirectory() as tmp, patch("ds41_storage.FrozenRows", return_value=lookup):
            meta = Path(tmp)
            (meta / "engram_released.json").write_text(json.dumps(assets))
            rows, single = BatchRows(meta, meta), Rows(meta, meta)
        prompts = [[0, 3, 9], [0, 4], [0, 5, 9], [0, 6]]
        rows.begin(prompts)
        results = []
        for i, prompt in enumerate(prompts):
            ids = [10+i, 20+i]
            scores = [{t: SimpleNamespace(logprob=-float(t))} for t in ids]
            output = SimpleNamespace(token_ids=ids, logprobs=scores)
            results.append(SimpleNamespace(prompt_token_ids=prompt, outputs=[output]))
        for step, keys in enumerate(([1, 0, 3, 2], [2, 1, 0, 3])):
            lengths = [1 if step else len(prompts[i]) for i in keys]
            batch = SimpleNamespace(req_ids=keys, token_ids_cpu=np.zeros((4, 6), dtype=int))
            rows.runner = SimpleNamespace(input_batch=batch,
                                          query_start_loc=SimpleNamespace(cpu=np.cumsum([0]+lengths)))
            ids, pos, expected = [], [], []
            for index, key in enumerate(keys):
                tokens = prompts[key] + ([10+key] if step else [])
                batch.token_ids_cpu[index, :len(tokens)] = tokens
                n = lengths[index]
                ids.extend(tokens[-n:])
                pos.extend(range(len(tokens)-n, len(tokens)))
                expected.append(single.prepare(torch.tensor(tokens), torch.arange(len(tokens)))[0][1][-n:])
            actual = rows.prepare(torch.tensor(ids), torch.tensor(pos))[0][1]
            self.assertTrue(torch.equal(actual, torch.cat(expected)))
        actions = _actions(results, prompts, 2, rows)
        self.assertEqual(actions[2][1].tolist(), [-12., -22.])
        with self.assertRaisesRegex(RuntimeError, "order"):
            _actions(results[::-1], prompts, 2, rows)
        batch.req_ids = [1, 1, 2, 3]
        with self.assertRaisesRegex(RuntimeError, "scheduler"):
            rows.prepare(torch.tensor(ids), torch.tensor(pos))

    def test_four_gradients_one_clip_and_update(self):
        world = SimpleNamespace(rank=lambda: 0)
        model = torch.nn.Module()
        model.dense = torch.nn.Linear(13, 7)
        model.mlp = torch.nn.Module()
        model.mlp.experts = torch.nn.Linear(13, 7, bias=False)
        reference = deepcopy(model)
        opts = [ShardedAdam(m, world, limit=33, world_group=world, lr=.01) for m in (model, reference)]

        def transfer(out, value, group):
            out.copy_(value)

        with patch("ds41_update.dist.get_world_size", return_value=1), patch("ds41_update.dist.all_reduce"), \
                patch("ds41_update.dist.reduce_scatter_tensor", transfer), \
                patch("ds41_update.dist.all_gather_into_tensor", transfer):
            for scale in (1., 1/1024):
                for lane, factor in enumerate((2, -1, 0, 3)):
                    for p in model.parameters():
                        p.grad = torch.full_like(p, factor*scale)
                    if lane < 3:
                        opts[0].accumulate()
                        self.assertTrue(all(p.grad is None for p in model.parameters()))
                        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                            opts[0].step()
                for p in reference.parameters():
                    p.grad = torch.full_like(p, 4*scale)
                self.assertEqual(opts[0].step(microbatches=4), opts[1].step())
                for p, q in zip(model.parameters(), reference.parameters()):
                    self.assertTrue(torch.equal(p, q))
                for key, state in opts[0].state.items():
                    for a, b in zip(state, opts[1].state[key]):
                        self.assertTrue(torch.equal(a, b))
