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
"""End-to-end consistency verdict and portable checkpoint cropping."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from examples.consistency.scripts import prepare_checkpoint as crop
from examples.consistency.scripts import run_consistency as acceptance
from hyper_rl.unified_execution.training.audit import action_counts, install_action_audit, validate_audit_recipe


def _metrics():
    return {f"training/{key}": value for key, value in {
        "rollout_probs_diff_valid": 1, "log_probs_valid_tokens": 16,
        "rollout_log_probs_diff_max": 0, "rollout_log_probs_diff_mean": 0,
        "actor_log_probs_mean": -2, "rollout_log_probs_mean": -2,
    }.items()}


class TestConsistencyExample(unittest.TestCase):
    """Prevent empty or nonfinite comparisons and incomplete RL runs from passing."""

    def test_report_requires_completed_updates_and_retained_rollout(self):
        """Write success only after both verified updates and publications complete."""
        config = {"train": {"max_steps": 2, "accelerator": {}},
                  "logging": {"log_steps": 1}, "rollout": {"vllm": {}}}
        for complete, retained in ((True, True), (False, True), (True, False)):
            trainer = SimpleNamespace(state=SimpleNamespace(global_step=0),
                                      targets=SimpleNamespace(prepare=lambda *_: (None, _metrics())))

            def _train(complete=complete, retained=retained, trainer=trainer):
                for step in range(1, 3):
                    rollout = SimpleNamespace(rollout_log_probs=object() if retained else None)
                    trainer.targets.prepare(rollout, True, {})
                    trainer.state.global_step = step
                if not complete:
                    raise RuntimeError("Publication failed")

            trainer.train = _train
            with self.subTest(complete=complete, retained=retained), TemporaryDirectory() as directory:
                report = Path(directory) / "consistency.json"
                report.write_text("stale pass")
                with patch.dict("os.environ", {"RANK": "0"}), patch(
                    "hyper_rl.trainer.distributed.dist.get_world_size", return_value=1,
                ), patch(
                    "examples.consistency.scripts.run_consistency.build_trainer",
                    return_value=trainer,
                ):
                    if complete and retained:
                        recipe = Path(directory) / "recipe.yaml"
                        recipe.write_text(json.dumps({**config, "train": {**config["train"], "max_steps": 50}}))
                        with patch("sys.argv", ["run_consistency.py", str(recipe), "--report", str(report),
                                                "--train.max_steps=2"]):
                            acceptance.main()
                        verdict = json.loads(report.read_text())
                        self.assertTrue(verdict["passed"])
                        self.assertEqual([item["step"] for item in verdict["checks"]], [1, 2])
                    else:
                        with self.assertRaises(RuntimeError):
                            acceptance.run(config, report)
                        self.assertFalse(report.exists(), "A failed run must not leave a success report")

    def test_root_validation_failure_is_synchronized_before_update(self):
        """Rank zero publishes its validation error through the existing collective."""
        with patch.dict("os.environ", {"RANK": "0"}), patch("hyper_rl.trainer.distributed.dist") as distributed:
            distributed.get_world_size.return_value = 2

            def _gather(records, local_error):
                records[:] = [local_error, None]

            distributed.all_gather_object.side_effect = _gather
            metrics = _metrics()
            metrics["training/rollout_log_probs_diff_max"] = 1e-6
            with self.assertRaisesRegex(RuntimeError, "consistency failed"):
                acceptance.check_metrics_on_all_ranks(metrics)
            distributed.all_gather_object.assert_called_once()


class TestActionAudit(unittest.TestCase):
    """The optional acceptance path compares actual loss inputs before a mutable update."""

    def test_mask_and_bit_patterns(self) -> None:
        """Padding can contain nonfinite entries. Equal signed-zero magnitudes can still differ."""
        sampled = torch.tensor([[0., -1., float("nan"), -3.]])
        anchor = torch.tensor([[-0., -1., float("nan"), -3.]])
        train = torch.tensor([[0., -1., float("nan"), -4.]], requires_grad=True)
        for mask, expected in (([0, 0, 0, 0], [0, 0]), ([1, 1, 0, 1], [3, 2]), ([0, 1, 1, 0], [2, 1])):
            actual = action_counts(sampled, anchor, train, torch.tensor([mask]))
            self.assertEqual(actual.tolist(), expected)
        with self.assertRaisesRegex(ValueError, "differentiable"):
            action_counts(sampled, anchor, train.detach(), torch.ones_like(sampled))

    def test_collective_rejects_stale_missing_and_changed_scores(self) -> None:
        """All TP replicas count mismatches. The report counts actions only once."""
        for version, score, target, success in ((2, 1., 1, True), (1, 1., 1, False),
                                                (2, 1., 2, False), (2, -1., 1, False)):
            step = Mock(return_value=0.5)
            actor = SimpleNamespace(_optimizer_step=step, _micro_batch_loss=Mock(), _local_targets=lambda x: x[:, 1:])
            trainer = SimpleNamespace(actor=actor, device="cpu", parallel_dims=SimpleNamespace(tp_size=2),
                                      state=SimpleNamespace(global_step=2))
            checks = [{"log_probs_valid_tokens": target}]
            install_action_audit(trainer, checks)
            batch = SimpleNamespace(loss_action_mask=torch.ones(1, 2), rollout_log_probs=torch.tensor([[0., 1.]]),
                                    worker_policy_version=version)
            train = torch.tensor([[score]], requires_grad=True)
            actor._micro_batch_loss(batch, train, torch.ones(1, 1), 0, 1)
            with patch("torch.distributed.get_rank", return_value=0), patch(
                "torch.distributed.all_reduce", side_effect=lambda x: x[:3].mul_(2)
            ):
                if success:
                    self.assertEqual(actor._optimizer_step(), 0.5)
                    self.assertEqual(checks[0]["audited_actions"], 1)
                    self.assertEqual(checks[0]["sampled_version"], 2)
                    self.assertEqual(checks[0]["bit_mismatches"], 0)
                else:
                    with self.assertRaisesRegex(RuntimeError, "audit failed"):
                        actor._optimizer_step()
                    step.assert_not_called()

    def test_independent_old_policy_required(self) -> None:
        """The rollout column cannot stand in for Actor recomputation."""
        cfg = dict(train=dict(old_log_prob_source="rollout"), rollout={}, algorithm=dict(name="grpo"),
                   consistency=dict(mode="batch_invariant"))
        with self.assertRaisesRegex(ValueError, "old_log_prob_source"):
            validate_audit_recipe(cfg)


class TestConsistencyCheckpoint(unittest.TestCase):
    """Only decoder depth changes; original checkpoints and expert counts remain intact."""

    def test_crop_preserves_tensors_and_refuses_overwrite(self) -> None:
        """Export indexed shards without renumbering layers or dropping global weights."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "cropped"
            source.mkdir()
            config = {"model_type": "qwen3_moe", "num_hidden_layers": 3, "max_window_layers": 3,
                      "num_experts": 128, "num_experts_per_tok": 8, "mlp_only_layers": [2],
                      "layer_types": ["full_attention"] * 3}
            (source / "config.json").write_text(json.dumps(config))
            (source / "tokenizer.json").write_text('{"version":"1.0"}')
            weights = {name: torch.arange(8, dtype=torch.float32).reshape(2, 4) + index
                       for index, name in enumerate(("model.embed_tokens.weight", "model.layers.0.test.weight",
                                                     "model.layers.1.test.weight", "model.layers.2.test.weight",
                                                     "model.norm.weight", "lm_head.weight"))}
            save_file(weights, source / "source.safetensors")
            (source / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": dict.fromkeys(weights, "source.safetensors"),
            }))
            before = {path.name: path.read_bytes() for path in source.iterdir()}
            argv = ["prepare_checkpoint.py", "--source", str(source), "--output", str(output),
                    "--layers", "1", "--reuse"]
            with patch("sys.argv", argv):
                crop.main()
                crop.main()
            manifest = json.loads((output / "crop_manifest.json").read_text())
            self.assertEqual(manifest["layers"], 1)
            exported = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
            expected = set(weights) - {"model.layers.1.test.weight", "model.layers.2.test.weight"}
            self.assertEqual(set(exported), expected)
            for name, filename in exported.items():
                with safe_open(output / filename, framework="pt", device="cpu") as checkpoint:
                    torch.testing.assert_close(checkpoint.get_tensor(name), weights[name], atol=0, rtol=0)
            actual_config = json.loads((output / "config.json").read_text())
            self.assertEqual(actual_config["num_experts"], 128)
            self.assertEqual(actual_config["num_experts_per_tok"], 8)
            self.assertEqual(actual_config["mlp_only_layers"], [])
            self.assertEqual(actual_config["layer_types"], ["full_attention"])
            self.assertEqual((output / "tokenizer.json").read_bytes(), before["tokenizer.json"])
            self.assertEqual(before, {path.name: path.read_bytes() for path in source.iterdir()})
            with self.assertRaises(FileExistsError):
                crop.prepare_checkpoint(source, output, 1)
            with self.assertRaises(ValueError):
                crop.prepare_checkpoint(source, root / "invalid", 0)
            self.assertFalse((root / "invalid").exists())
            with self.assertRaisesRegex(ValueError, "decoder depth"):
                crop.verify_checkpoint(source, output, 2)
            config_path = output / "config.json"
            original_config = config_path.read_bytes()
            config_path.write_text("{}")
            with patch("sys.argv", argv), self.assertRaisesRegex(ValueError, "metadata differs"):
                crop.main()
            config_path.write_bytes(original_config)
            shard = output / manifest["shards"][0]["output_file"]
            shard.write_bytes(shard.read_bytes() + b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                crop.verify_checkpoint(source, output, 1)
