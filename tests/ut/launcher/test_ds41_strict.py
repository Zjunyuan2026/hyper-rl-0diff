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
"""Verify strict rollout isolation, prefix lifetime and 256-token audit coverage."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from ds41_strict import PrefixExperts, _FrozenLookup
from ds41_strict_batch import CheckedUpdate
from ds41_batch_step import train_four
from scripts.ds41_audit import audit_publications, audit_step


class TestStrictRollout(unittest.TestCase):
    @torch.no_grad()
    def test_prefix_lifetime(self):
        calls = []

        def forward(hidden, input_ids):
            calls.append(hidden.size(1))
            return hidden + input_ids.unsqueeze(-1)

        mlp = SimpleNamespace(forward=forward, experts=SimpleNamespace(compact_ep=True))
        model = SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)])
        replica = SimpleNamespace(training=True, parameters=lambda: [], model=model)
        with self.assertRaises(ValueError):
            PrefixExperts(replica, 384)
        replica.training = False
        cache = PrefixExperts(replica, 384)
        hidden = torch.randn(1, 384, 8)
        ids = torch.arange(384).view(1, -1)
        for start, end in [(0, 128), (128, 129), (129, 130), (0, 384)]:
            cache.advance(start, end)
            value = mlp.forward(hidden, input_ids=ids)
            self.assertTrue(torch.equal(value[:, :end], (hidden + ids.unsqueeze(-1))[:, :end]))
            value.fill_(42)
        self.assertEqual(calls, [128, 1, 1, 128, 128, 128])
        with self.assertRaises(RuntimeError):
            cache.advance(130, 131)
        cache.enable(False)
        self.assertTrue(torch.equal(mlp.forward(hidden, input_ids=ids), hidden + ids.unsqueeze(-1)))

    @torch.no_grad()
    def test_long_prefill_equal_ep_calls(self):
        calls = []

        def forward(hidden):
            calls.append(hidden.size(1))
            return hidden + 1

        mlp = SimpleNamespace(forward=forward, experts=SimpleNamespace(compact_ep=True))
        model = SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)])
        replica = SimpleNamespace(training=False, parameters=lambda: [], model=model)
        cache = PrefixExperts(replica, 512)
        for length in (40, 128, 233, 256):
            hidden = torch.zeros(1, 512, 4)
            calls.clear()
            cache.advance(0, length)
            mlp.forward(hidden)
            hidden[:, length] = 3
            cache.advance(length, length+1)
            result = mlp.forward(hidden)
            self.assertEqual(calls, [128, 128, 1])
            self.assertTrue((result[:, length] == 4).all())

    def test_strict_four_backwards_and_one_update(self):
        for mismatch in (False, True):
            optimizer = Mock(device="cpu", version=0)
            optimizer.world.size.return_value = 256
            optimizer.step.return_value = {"version": 1}
            samples = [dict(row=i, ids=[2, 1], forward_loss_s=0., sampled=torch.tensor([-1., -2.])) for i in range(4)]
            check = CheckedUpdate(optimizer, samples, 2048, Mock())
            scores = [s["sampled"].clone() for s in samples]
            if mismatch:
                scores[-1][-1] = -2.000000238418579
            with patch("ds41_batch_step.backward_action", side_effect=scores) as backward, patch(
                    "ds41_strict_batch.dist.all_reduce", side_effect=lambda x, group: x.mul_(256)):
                args = (Mock(), check, samples, [None]*4, [384, 384, 384, 512], 2048, 3)
                if mismatch:
                    with self.assertRaisesRegex(RuntimeError, "before optimizer update"):
                        train_four(*args)
                    optimizer.step.assert_not_called()
                else:
                    self.assertEqual(train_four(*args)["bitdiff"], 0)
                    optimizer.step.assert_called_once_with(microbatches=4)
                self.assertEqual(optimizer.accumulate.call_count, 3)
                self.assertEqual(backward.call_count, 4)
                self.assertTrue(all(call.args[4] == 256/2048 for call in backward.call_args_list))

    def test_frozen_lookup(self):
        counts = []

        def lookup(ids):
            counts.append(ids.numel())
            return ids[:, None].expand(-1, 256).clone()

        cache = SimpleNamespace(enabled=True, start=0)
        read = _FrozenLookup(lookup, cache)
        for start, values in [(0, [4, 5, 5]), (1, [4, 6, 5]), (2, [4, 6, 5]), (0, [4, 6, 5])]:
            cache.start = start
            ids = torch.tensor([values])
            out = read(ids)
            self.assertTrue(torch.equal(out[..., 0], ids))
            out.zero_()
        self.assertEqual(counts, [3, 1, 3])

    def test_ten_publications(self):
        reports = []
        events = [("published", dict(version=0, tensors=964, ranks=256))]
        for version in range(1, 11):
            reports.append(dict(engine="vllm", version=version, tokens=1234+version, tensors_per_rank=964,
                                post_publish_bitdiff=0))
            events.extend([
                ("0diff", dict(version=version-1, tokens=1234+version, bitdiff=0, nonfinite=0)),
                ("published", dict(version=version, tensors=964, ranks=256)),
                ("step_complete", reports[-1]),
            ])
        events.append(("PASS", dict(engine="vllm", steps=10, world_size=256)))
        lines = [f"FLASH {name} {json.dumps(data)}\n" for name, data in events]
        audit_publications("".join(lines), reports, steps=10)
        for i in range(len(lines)):
            with self.subTest(missing=i), self.assertRaises(ValueError):
                audit_publications("".join(lines[:i] + lines[i+1:]), reports, steps=10)
        with self.assertRaises(ValueError):
            audit_publications("".join(lines), reports[:2], steps=10)

    def test_long_audit(self):
        report = dict(engine="vllm", strict256=True, version=1, norm=1, changed_dense=1, changed_expert=1,
                      changed_first_action=2, tokens=258, correct=1, mixed_groups=1, bitdiff=0, clip=1,
                      post_publish_bitdiff=0, tensors_per_rank=964)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for rank, ids in enumerate(([2, 1], [3] * 256)):
                record = dict(version=0, engine="vllm", row=0, seed=rank, strict256=True, prompt_format="miles_chat",
                              tokens=[0, 128803, 128804, 128822] + ids, prompt_length=4,
                              sampled=[-1.0] * len(ids), rescored=[-1.0] * len(ids), reward=rank,
                              advantage=(rank-0.5) / (0.5**0.5 + 1e-6))
                path = folder / f"step-1-rank-{rank}.json"
                path.write_text(json.dumps(record), encoding="utf-8")
            args = dict(world=2, group=2, strict=True, prompt_format="miles_chat")
            self.assertEqual(audit_step(folder, report, 1, **args), {0})
            with self.assertRaises(ValueError):
                audit_step(folder, dict(report, post_publish_bitdiff=1), 1, **args)
            record["rescored"][-1] = -1.0000001192092896
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "action 255"):
                audit_step(folder, report, 1, **args)
