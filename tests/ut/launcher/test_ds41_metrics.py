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
"""Check held-out coverage, paired raw LogP accounting and offline exports."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ds41_batch_trial import _host_sample, validate_reports
from ds41_eval import audit_test, requests
from ds41_metrics import action_metrics
from ds41_report import make_report


def _report(i):
    return dict(batch=i, version=i, updated=True, tokens=2048, responses=1024, correct=768, mixed_groups=2,
                batch_s=120, hp_s=[10]*4, accumulate_s=[2]*3, rollout_s=45, optimizer_s=20, publish_sync_s=.5,
                widths=[384]*4, max_peak_gib=51, norm=.2, changed_dense=1, changed_expert=1,
                paired_tokens=2048, mean_abs_logp=.125, max_abs_logp=1., logp_rmse=.25)


class TestMetrics(unittest.TestCase):
    def test_host_samples_scoped_to_one_process_per_node(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(Path, "read_text", side_effect=["compact_stall 23\ncompact_fail 4\n",
                                                            "full avg10=0.0 total=920\n"]), \
                    patch.object(Path, "is_file", return_value=True):
                _host_sample(root, 17, 9, "end")
                _host_sample(root, 16, 9, "end")
            row = json.loads((root/"host-1.jsonl").read_text())
            self.assertEqual((row["batch"], row["compact_stall"], row["full_us"]), (9, 23, 920))

    def test_paired_errors(self):
        sample = dict(row=7, seed=41, ids=[3, 4, 1], sampled=[-2., -3., -4.],
                      rescored=[-2., -3.25, -3.5], advantage=1.)
        metrics = action_metrics([sample])
        self.assertEqual(metrics["mean_abs_logp"], .25)
        self.assertAlmostEqual(metrics["logp_rmse"], (.3125/3)**.5)
        self.assertEqual(metrics["max_token_offset"], 2)
        self.assertEqual(metrics["logp_p95"], .5)
        self.assertEqual(metrics["ratio_outside"], 2/3)
        sample["rescored"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            action_metrics([sample])

    def test_eval_padding_and_invalid_records(self):
        tok = SimpleNamespace(decode=lambda ids, **kw: f"#### {ids[0]}")
        dataset = (tok, [], ["3"]*500)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for rank in range(256):
                selected = [dict(row=r, seed=s, ids=[3 if r % 2 else 2, 1], sampled=[-1., -1.], reward=r % 2,
                                 version=0, at_limit=False, response=f"#### {3 if r % 2 else 2}")
                            for r, s in requests(rank) if s < 900500]
                (root/f"test-0-rank-{rank}.json").write_text(json.dumps(selected))
            result = audit_test(root, 0, 0, dataset)
            self.assertEqual((result["questions"], result["reward"], result["tokens"]), (500, .5, 1000))
            (root/"test-0-rank-0.json").write_text("[]")
            with self.assertRaises(ValueError):
                audit_test(root, 0, 0, dataset)

    def test_epoch_and_export(self):
        rows = [_report(i) for i in range(1, 51)]
        validate_reports(rows, epoch=True)
        with self.assertRaises(ValueError):
            validate_reports(rows[:-1], epoch=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"steps.json").write_text(json.dumps(rows[:2]))
            for i in (1, 2):
                (root/f"adam_profile-{i}.json").write_text(json.dumps([{"cpu_math": j} for j in range(256)]))
            (root/"evaluation.json").write_text(json.dumps([dict(batch=0, seconds=20, reward=.7)]))
            report = make_report(root, 300)
            self.assertEqual(report["tokens"], 4096)
            self.assertEqual(report["mean_abs_logp"], .125)
            self.assertEqual(report["job_tokens_s"], 4096/300)
            self.assertEqual(report["test_reward"], .7)
            with (root/"metrics.csv").open(encoding="utf-8-sig") as stream:
                values = list(csv.DictReader(stream))
            self.assertEqual(values[0]["cpu_math_slow_rank"], "255")
            self.assertNotIn("@@DATA@@", (root/"report.html").read_text(encoding="utf-8"))

    def test_interrupted_before_and_after_first_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "No completed"):
                make_report(root, interrupted=True)
            (root/"evaluation.json").write_text(json.dumps([dict(batch=0, seconds=90, reward=.71)]))
            snapshot = make_report(root)
            self.assertEqual(snapshot["state"], "snapshot")
            result = make_report(root, 130, interrupted=True)
            self.assertEqual((result["batches"], result["evaluations"], result["state"]), (0, 1, "interrupted"))
            self.assertIsNone(result["mean_abs_logp"])
            self.assertIsNone(result["train_reward"])
            self.assertFalse((root/"metrics.csv").exists())
            self.assertTrue((root/"report.html").is_file())
            (root/"steps.json").write_text(json.dumps([_report(1)]))
            (root/"adam_profile-1.json").write_text(json.dumps([dict(cpu_math=3)]*256))
            result = make_report(root, 320, interrupted=True)
            self.assertEqual((result["batches"], result["responses"], result["state"]), (1, 1024, "interrupted"))
            self.assertEqual(result["test_reward"], .71)
            self.assertTrue((root/"metrics.csv").is_file())
