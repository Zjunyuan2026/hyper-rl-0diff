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
from ds41_batch_native import BatchRows, _actions
from ds41_batch_probe import _checkpoints
from ds41_batch_step import score_batch, train_four
from ds41_batch_trial import _audit, estimate, trial_indices
from ds41_native import Rows
from ds41_update import ShardedAdam


class TestBatch(unittest.TestCase):
    def test_trial_replays_all_rewards_and_tracks_versions(self):
        lengths = [120]*6240 + [180]*159 + [233]
        plan = schedule(lengths)
        indices = trial_indices(plan, lengths)
        self.assertIn(6399, sum(plan[indices[2]], []))
        dataset = (SimpleNamespace(decode=lambda ids, **kw: f"#### {ids[0]}"), None, ["3"]*6400)
        reports = []
        version = 0
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            for i, index in enumerate(indices):
                mixed = i != 1
                for rank in range(256):
                    reward = rank % 2 if mixed else 1
                    items = [dict(row=r, seed=seed, ids=[reward+2, 1], sampled=[-1., -1.], rescored=[-1., -1.],
                                  reward=reward, response=f"#### {reward+2}", version=version,
                                  advantage=(reward-.5)/((2/7)**.5+1e-6) if mixed else 0.)
                             for r, seed in assignments(plan[index], index, rank)]
                    path = output / f"batch-{index+1}-rank-{rank}.json"
                    path.write_text(json.dumps(items))
                version += int(mixed)
                widths = [512 if max(lengths[r] for r in lane) > 128 else 384 for lane in plan[index]]
                reports.append(dict(batch=index+1, updated=mixed, version=version, mixed_groups=128*int(mixed),
                                    correct=512 if mixed else 1024, tokens=2048, responses=1024, widths=widths,
                                    norm=float(mixed), changed_dense=int(mixed), changed_expert=int(mixed),
                                    batch_s=[700, 400, 400+50*widths.count(512)][i]))
            _audit(output, plan, indices, dataset, reports)
            times = estimate(reports, 900+sum(r["batch_s"] for r in reports))
            self.assertEqual(times["extra_long_lane_s"], 50)
            self.assertEqual(times["margin_s"], 25200-(900+700+49*400+250))
            items[1]["reward"] = 0
            path.write_text(json.dumps(items))
            with self.assertRaisesRegex(ValueError, "Invalid action"):
                _audit(output, plan, indices, dataset, reports)

    def test_uniform_easy_hard_and_truncated_groups(self):
        records = torch.empty(256, 4, 3, dtype=torch.int32)
        for rank in range(256):
            for lane in range(4):
                records[rank, lane] = torch.tensor([rank // 8 * 4 + lane, int(lane % 2), (1, 7, 255, 256)[lane]])
        values, count = advantages(records)
        self.assertEqual(count, 256 * 519)
        self.assertEqual(values.count_nonzero(), 0)
        records[0, 2, 1] = 1
        values, count = advantages(records)
        self.assertEqual(values.count_nonzero(), 8)
        self.assertGreater(values[0, 2], 0.)
        self.assertTrue((values[1:8, 2] < 0).all())
        tokenizer = SimpleNamespace(decode=lambda ids, **kw: str(len(ids)))
        actions = [([7] * n + [1] + [8] * (255-n), torch.full((256,), -1.0)) for n in (0, 6, 254)]
        actions.append(([3] * 256, torch.full((256,), -1.0)))
        samples = score_batch(actions, list(enumerate(range(4))), ["1", "7", "255", "none"], tokenizer, str)
        self.assertEqual([s["at_limit"] for s in samples], [False, False, False, True])
        self.assertEqual([len(s["sampled"]) for s in samples], [1, 7, 255, 256])
        self.assertEqual([s["reward"] for s in samples], [1, 1, 1, 0])

    def test_no_signal_preserves_momentum_then_resumes(self):
        class Actor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dense = torch.nn.Embedding(16, 4)
                self.mlp = torch.nn.Module()
                self.mlp.experts = torch.nn.Linear(4, 16)
                self.calls = 0

            def forward(self, input_ids, use_cache, logits_to_keep):
                self.calls += 1
                logits = self.mlp.experts(self.dense(input_ids[:, logits_to_keep]))
                return SimpleNamespace(logits=logits)

        actor = Actor()
        world = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
        opt = ShardedAdam(actor, world, world_group=world, lr=.01, limit=32)
        prompts = [[0, i + 2] for i in range(4)]
        samples = [dict(row=i, ids=[i+3, 1], sampled=torch.zeros(2), advantage=0.) for i in range(4)]

        def transfer(out, value, group):
            out.copy_(value)

        with patch("ds41_update.dist.get_world_size", return_value=1), patch("ds41_update.dist.all_reduce"), \
                patch("ds41_update.dist.reduce_scatter_tensor", transfer), \
                patch("ds41_update.dist.all_gather_into_tensor", transfer):
            for index, mixed in enumerate((0, 1, 0, 1)):
                weights, state = deepcopy(actor.state_dict()), deepcopy(opt.state)
                for s in samples:
                    s["advantage"] = float(mixed)
                result = train_four(actor, opt, samples, prompts, [384, 384, 384, 512], 8, mixed)
                self.assertEqual(result["version"], (index+1)//2)
                self.assertEqual(actor.calls, 4*(index+1))
                if not mixed:
                    self.assertEqual(result["norm"], 0.)
                    torch.testing.assert_close(actor.state_dict(), weights, rtol=0, atol=0)
                    torch.testing.assert_close(opt.state, state, rtol=0, atol=0)
            for p in actor.parameters():
                p.grad = torch.ones_like(p)
            with self.assertRaisesRegex(RuntimeError, "Unexpected nonzero"):
                opt.step(zero_advantage=True)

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
