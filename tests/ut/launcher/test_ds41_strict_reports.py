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

"""Check held-out slot coverage and strict report completion without NPU workers."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from ds41_report import make_report
from ds41_strict_metrics import evaluate


class TestStrictReport(unittest.TestCase):
    def test_two_rounds_and_padding(self):
        policy = Mock(version=10)
        policy.generate.return_value = ([3, 1] + [2]*254, torch.zeros(256))
        world = Mock()
        world.size.return_value = 256
        tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: "#### 3")
        data = (tokenizer, [[0, i] for i in range(500)], ["3"]*500)
        history = []
        with tempfile.TemporaryDirectory() as tmp, patch("ds41_strict_metrics.dist.barrier"):
            output = Path(tmp)
            for rank in reversed(range(256)):
                world.rank.return_value = rank
                evaluate(policy, world, data, output, 10, history, Mock())
            self.assertEqual(policy.generate.call_count, 512)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["correct"], 500)
            self.assertEqual(history[0]["tokens"], 1000)
            self.assertEqual(len(json.loads((output/"test-10-rank-255.json").read_bytes())), 1)
            with self.assertRaises(RuntimeError):
                evaluate(policy, world, data, output, 0, history, Mock())

    def test_strict_snapshots_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output/"probe.json").write_text(json.dumps(dict(strict256=True, eval_batches=[0, 10])))
            tests = [dict(batch=i, version=i, questions=500, reward=0.9, seconds=10) for i in (0, 10)]
            (output/"evaluation.json").write_text(json.dumps(tests[:1]))
            self.assertEqual(make_report(output, interrupted=True)["state"], "interrupted")
            rows = []
            for i in range(1, 11):
                rows.append(dict(batch=i, version=i, hp_s=[1]*4, accumulate_s=[1]*3, widths=[384]*4, tokens=3000,
                                 batch_s=24, responses=1024, correct=900, optimizer_s=2, rollout_s=12,
                                 updated=True, strict256=True, bitdiff=0, post_publish_bitdiff=0, publish_sync_s=1,
                                 max_abs_logp=0, mean_abs_logp=0, logp_rmse=0, max_peak_gib=48, paired_tokens=3000))
                (output/f"adam_profile-{i}.json").write_text(json.dumps([dict(cpu_math=1)]*256))
            (output/"steps.json").write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                make_report(output, wall_s=400)
            (output/"evaluation.json").write_text(json.dumps(tests))
            summary = make_report(output, wall_s=400)
            self.assertEqual(summary["state"], "complete")
            self.assertEqual(summary["responses"], 10240)
            page = (output/"report.html").read_text(encoding="utf-8")
            self.assertEqual(page.count('plot("'), 18)
            self.assertIn(" / 10 ", page)
            self.assertIn(" / 2 ", page)
            self.assertNotIn(" / 50 ", page)
            self.assertTrue((output/"test_rewards.csv").is_file())
            self.assertTrue((output/"metrics.csv").is_file())
            (output/"evaluation.json").write_text(json.dumps(tests + tests[1:]))
            with self.assertRaises(ValueError):
                make_report(output, wall_s=400)
