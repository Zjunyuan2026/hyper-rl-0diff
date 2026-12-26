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
"""Check strict HP action accounting on a synthetic two-response group."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.ds41_audit import audit_publications, audit_step, verify_response


class TestAudit(unittest.TestCase):
    def test_full_rollout(self):
        def encode(text, **kwargs):
            self.assertIn("Solve step by step", text)
            return SimpleNamespace(ids=[8, 10])

        tokenizer = SimpleNamespace(encode=encode, decode=lambda ids, **kw: f"#### {ids[0]}")
        inputs = (dict(question=["Find the sum"], answer=["#### 31"]), tokenizer)
        report = dict(engine="native", version=2, norm=1, changed_dense=1, changed_expert=1,
                      changed_first_action=2, tokens=512, correct=1, mixed_groups=1, bitdiff=0, clip=1,
                      post_publish_bitdiff=1, tensors_per_rank=964)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for rank in (0, 1):
                ids = [30 + rank] * 256
                data = dict(version=1, engine="native", row=0, seed=rank, tokens=[0, 8, 10] + ids,
                            prompt_length=3, full_rollout=True, sampled=[-1] * 256, rescored=[-1] * 256,
                            response=tokenizer.decode(ids), reward=rank, advantage=(rank-0.5) / (0.5**0.5 + 1e-6))
                (folder / f"step-2-rank-{rank}.json").write_text(json.dumps(data), encoding="utf-8")
                post = dict(version=2, row=0, seed=rank, tokens=[32, 1], sampled=[-1, -2], response="#### 32")
                path = folder / f"post-2-rank-{rank}.json"
                path.write_text(json.dumps(post), encoding="utf-8")
            with patch("builtins.print") as emit:
                self.assertEqual(audit_step(folder, report, 2, 2, 2, inputs, full=True), {0})
                emit.assert_any_call("Step 2 paired responses n=2 train_formatted=2 train_correct=1 "
                                     "post_formatted=2 post_correct=0")
            with self.assertRaisesRegex(ValueError, "wrong activation offload mode"):
                audit_step(folder, dict(report, activation_offload=False), 2, 2, 2, inputs, full=True)
            with self.assertRaisesRegex(ValueError, "wrong offload layer count"):
                audit_step(folder, dict(report, offload_layers=12), 2, 2, 2, inputs, full=True)
            for change in (dict(version=1), dict(tokens=[1, 32]), dict(tokens=[32, 33]), dict(tokens=[-1, 1]),
                           dict(response="#### 31"), dict(sampled=[-1]), dict(seed=0)):
                path.write_text(json.dumps({**post, **change}), encoding="utf-8")
                with self.subTest(change=change), self.assertRaises(ValueError):
                    audit_step(folder, report, 2, 2, 2, inputs, full=True)

    def test_native_requires_provenance(self):
        reports = [dict(engine="native", version=i, tokens=800+i, tensors_per_rank=964, bitdiff=i,
                        post_publish_bitdiff=42) for i in (1, 2)]
        events = [("native_decoder", dict(implementation="AscendDeepseekV41LLMForCausalLM", layers=40, experts=384)),
                  ("published", dict(version=0, tensors=964, ranks=256))]
        for step in (1, 2):
            events.extend([("drift", dict(version=step-1, tokens=800+step, bitdiff=step, nonfinite=0)),
                           ("published", dict(version=step, tensors=964, ranks=256)),
                           ("step_complete", reports[step-1])])
        events.append(("PASS", dict(engine="native", steps=2, world_size=256)))
        log = "".join(f"FLASH {key} {json.dumps(value)}\n" for key, value in events)
        audit_publications(log, reports, native=True)
        for bad in ("FlashWorker", "DeepseekV41Model"):
            with self.assertRaises(ValueError):
                audit_publications(log.replace("AscendDeepseekV41LLMForCausalLM", bad), reports, native=True)
        with self.assertRaises(ValueError):
            audit_publications(log, reports)

    def test_publications(self):
        reports = [dict(engine="vllm", version=i, tokens=800+i, tensors_per_rank=964, post_publish_bitdiff=0)
                   for i in (1, 2)]
        events = [
            ("published", dict(version=0, tensors=964, ranks=256)),
            ("0diff", dict(version=0, tokens=801, bitdiff=0, nonfinite=0)),
            ("published", dict(version=1, tensors=964, ranks=256)),
            ("step_complete", reports[0]),
            ("0diff", dict(version=1, tokens=802, bitdiff=0, nonfinite=0)),
            ("published", dict(version=2, tensors=964, ranks=256)),
            ("step_complete", reports[1]),
            ("PASS", dict(engine="vllm", steps=2, world_size=256)),
        ]
        lines = [f"FLASH {name} {json.dumps(data)}\n" for name, data in events]
        audit_publications("".join(lines), reports)
        for i in range(len(lines)):
            with self.subTest(missing=i), self.assertRaises(ValueError):
                audit_publications("".join(lines[:i] + lines[i+1:]), reports)
        for key, value in (("engine", "shared"), ("tensors_per_rank", 963), ("post_publish_bitdiff", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit_publications("".join(lines), [reports[0], dict(reports[1], **{key: value})])

    def test_reward(self):
        table = dict(question=["Find the sum"], answer=["#### 1250"])
        tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[8, 10]),
                                    decode=lambda ids, **kw: "#### 1,250" if ids == [30, 1] else "#### 2")
        record = dict(row=0, tokens=[0, 8, 10, 30, 1], prompt_length=3, reward=1)
        verify_response(record, table, tokenizer)
        for tokens in ([0, 7, 10, 30, 1], [0, 8, 10, 31, 1]):
            with self.assertRaises(ValueError):
                verify_response(dict(record, tokens=tokens), table, tokenizer)
        tokenizer.encode = lambda text, **kw: SimpleNamespace(ids=[128803, 8, 128804])
        chat = dict(record, prompt_format="miles_chat", full_rollout=True, response="#### 1,250",
                    tokens=[0, 128803, 8, 128804, 128822, 30, 1], prompt_length=5)
        verify_response(chat, table, tokenizer)
        with self.assertRaisesRegex(ValueError, "prompt mismatch"):
            verify_response(dict(chat, tokens=[0, 128803, 8, 128804, 30, 1], prompt_length=4), table, tokenizer)

    def test_records(self):
        report = dict(version=1, norm=1, changed_dense=1, changed_expert=1, changed_first_action=1,
                      tokens=4, correct=1, mixed_groups=1, bitdiff=0, clip=1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for rank in (0, 1):
                record = dict(version=0, prompt_length=2, tokens=[0, 50, 26 + rank, 1], sampled=[-1, -0.0],
                              rescored=[-1, -0.0], reward=rank, row=61, advantage=(rank - 0.5) / (0.5**0.5 + 1e-6))
                path = folder / f"step-1-rank-{rank}.json"
                path.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(audit_step(folder, report, 1, 2, 2), {61})
            for change in (dict(rescored=[-1, 0.0]), dict(sampled=[-1]), dict(advantage=0),
                           dict(version=1), dict(tokens=[0, 51, 27, 1]), dict(rescored=[-1.00000012, -0.0])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    path.write_text(json.dumps({**record, **change}), encoding="utf-8")
                    audit_step(folder, report, 1, 2, 2)
            native = dict(report, engine="native", post_publish_bitdiff=1, tensors_per_rank=964, bitdiff=1)
            for rank in (0, 1):
                path = folder / f"step-1-rank-{rank}.json"
                data = dict(record, engine="native", reward=rank, advantage=(rank-0.5) / (0.5**0.5 + 1e-6),
                            rescored=[-1.0 - 0.01 * rank, -0.0])
                path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(audit_step(folder, native, 1, 2, 2), {61})
            with self.assertRaisesRegex(ValueError, "Action totals"):
                audit_step(folder, dict(native, bitdiff=0), 1, 2, 2)
