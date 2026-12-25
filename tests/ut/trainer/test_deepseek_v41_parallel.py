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
"""CPU checks for independent V4.1 meshes and single-document TP alignment."""
from contextlib import ExitStack
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from examples.gsm8k.scripts.deepseek_v41_compat import topk_hash_softplus_sqrt
from examples.gsm8k.scripts.deepseek_v41_runtime import prepare
from hyper_rl.config.deepseek_v41 import engram_config, validate_deepseek_v41_parallel
from hyper_rl.config.loader import load_config
from hyper_rl.weight_sync.deepseek_v41_reload import is_restored_layer, verify_sink_reload
from hyper_rl.workers.adapters.deepseek_v41 import bind_dense_batch_forward
from tests.support.repo_paths import repo_root


class TestDeepSeekV41Parallel(unittest.TestCase):
    """Exercise the shipped recipe with local checkpoint metadata."""

    def test_tiny_router(self):
        """Check bias selection, normalization and padding."""
        logits = torch.tensor([[0., 1., 2.], [0., 1., 2.]])
        weights = torch.empty(2, 2)
        indices = torch.empty(2, 2, dtype=torch.int32)
        topk_hash_softplus_sqrt(weights, indices, None, logits, True, 2., torch.tensor([8., 0., 0.]),
                                is_padding=torch.tensor([False, True]))
        self.assertEqual(indices.tolist(), [[0, 2], [-1, -1]])
        selected = torch.nn.functional.softplus(logits[0, [0, 2]]).sqrt()
        torch.testing.assert_close(weights[0], 2 * selected / selected.sum())
        self.assertEqual(weights[1].sum().item(), 0)

    def test_sink_reload(self):
        """Verify sink aliases and reject non-finite shards."""
        model = torch.nn.Module()
        model.language_model = torch.nn.Module()
        model.language_model.model = torch.nn.Module()
        attention = torch.nn.Module()
        model.language_model.model.self_attn = attention
        attention.kernel = type("AscendDeepseekSparseAttention", (torch.nn.Module,), {})()
        cache = type("ComplexExpRotaryEmbedding", (torch.nn.Module,), {})()
        torch.nn.Module.register_buffer(cache, "full_rope_cos", torch.ones(1))
        source = {"model.self_attn.attn_sink": torch.arange(8.0)}
        tp = SimpleNamespace(get_tp_group=lambda: SimpleNamespace(rank_in_group=1, world_size=2))
        with patch.dict(sys.modules, {"vllm.distributed": tp}):
            with self.assertRaisesRegex(RuntimeError, "No V4.1 attention sinks"):
                with verify_sink_reload(model, {}, version=1):
                    pass
            with patch("builtins.print") as output, verify_sink_reload(model, source, version=1):
                for layer in attention.modules():
                    layer.attn_sink = torch.nn.Parameter(torch.zeros(4))
                    self.assertTrue(is_restored_layer(layer))
                self.assertTrue(is_restored_layer(cache))
                cache.weight = torch.nn.Parameter(torch.ones(1))
                self.assertFalse(is_restored_layer(cache))
            self.assertIn("sinks=1 version=1", output.call_args.args[0])
            self.assertIn("checked=2 refreshed=2", output.call_args.args[0])
            for layer in attention.modules():
                torch.testing.assert_close(layer.attn_sink, torch.arange(4.0, 8.0))
                self.assertFalse(is_restored_layer(layer))
            source["model.self_attn.attn_sink"][4] = float("nan")
            with self.assertRaisesRegex(RuntimeError, "Non-finite"):
                with verify_sink_reload(model.language_model, source, version=2):
                    pass

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.model = {
            "num_hidden_layers": 4, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "num_attention_heads": 16, "o_groups": 8, "index_n_heads": 8,
        }
        (self.root / "config.json").write_text(json.dumps(self.model), encoding="utf-8")
        recipe = repo_root(__file__) / "examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml"
        self.config = load_config(str(recipe), [
            "--train.accelerator.ep_size=4", "--train.fsdp_config.edp_shard_size=2",
        ])
        self.mesh = self.config["train"]["accelerator"]
        self.vllm = self.config["rollout"]["vllm"]
        self.vllm["model_path"] = str(self.root)

    def test_independent_degrees(self):
        """Validate the Cartesian product of trainer and rollout TP degrees."""
        for trainer in (1, 2, 4, 8):
            for rollout in (1, 2, 4, 8):
                with self.subTest(trainer=trainer, rollout=rollout):
                    self.mesh.update(tp_size=trainer)
                    self.config["train"]["fsdp_config"]["dp_shard_size"] = 8 // trainer
                    self.vllm.update(tensor_parallel_size=rollout, data_parallel_size=8 // rollout)
                    validate_deepseek_v41_parallel(self.config, str(self.root))

    def test_fused_experts_and_heads(self):
        """Reject incompatible expert and attention splits."""
        self.mesh.update(tp_size=2, ep_size=1)
        with self.assertRaisesRegex(ValueError, "ep>1"):
            validate_deepseek_v41_parallel(self.config, str(self.root))
        self.mesh.update(tp_size=1, ep_size=1)
        self.config["train"]["world_size"] = 6
        self.config["train"]["fsdp_config"].update(dp_shard_size=6, edp_shard_size=1)
        self.vllm.update(tensor_parallel_size=3, data_parallel_size=2)
        with self.assertRaisesRegex(ValueError, "rollout TP=3"):
            validate_deepseek_v41_parallel(self.config, str(self.root))

    def test_engram_shards(self):
        """Check hash column divisibility with and without shared memory."""
        self.model.update(engram_n_heads=2, engram_layer_ids=[1, 3], engram_max_ngram_size=2)
        self.vllm.update(tensor_parallel_size=4, data_parallel_size=2)
        path = self.root / "config.json"
        path.write_text(json.dumps(self.model))
        with self.assertRaisesRegex(ValueError, "Engram"):
            validate_deepseek_v41_parallel(self.config, str(self.root))
        self.model.update(engram_max_ngram_size=3)
        path.write_text(json.dumps(self.model))
        validate_deepseek_v41_parallel(self.config, str(self.root))
        self.vllm["engram_config"] = {"dp_shared_memory": False}
        with self.assertRaisesRegex(ValueError, "8 rollout shards"):
            validate_deepseek_v41_parallel(self.config, str(self.root))
        self.assertFalse(engram_config({"data_parallel_size": 1})["dp_shared_memory"])
        self.vllm.update(data_parallel_size=1, context_parallel_size=2)
        with self.assertRaisesRegex(ValueError, "dp_shared_memory=true"):
            validate_deepseek_v41_parallel(self.config, str(self.root))
        del self.vllm["engram_config"]
        self.assertTrue(engram_config(self.vllm)["dp_shared_memory"])
        validate_deepseek_v41_parallel(self.config, str(self.root))

    def test_native_launch_uses_checkpoint_dimensions(self):
        """Derive the native launch plan from a non-default checkpoint."""
        self.model.update(num_hidden_layers=6, n_routed_experts=6, hc_mult=2, vocab_size=128)
        (self.root / "config.json").write_text(json.dumps(self.model))
        self.config["model"]["weights_path"] = str(self.root)
        self.config["data"]["train_path"] = str(self.root / "train.parquet")
        for name in ("train.parquet", "tokenizer.json", "model.safetensors"):
            (self.root / name).touch()
        self.mesh.update(tp_size=2)
        self.config["train"]["fsdp_config"]["dp_shard_size"] = 4
        module = "examples.gsm8k.scripts.deepseek_v41_runtime"
        with (
            patch.dict(os.environ, clear=True),
            patch(module + "._plugin_metadata"),
            patch(module + "._prepare_models") as models,
            patch("examples.gsm8k.scripts.deepseek_v41_compat.stage_compat") as compat,
        ):
            prepare(self.root, self.config)
        compat.assert_not_called()
        models.assert_called_once_with(self.root, self.root.resolve(), self.root.resolve(), crop=False)
        resolved = load_config(str(self.root / "launch.yaml"), [])
        self.assertEqual(resolved["train"]["accelerator"]["ep_size"], 2)
        self.assertEqual(resolved["train"]["fsdp_config"]["edp_shard_size"], 4)
        self.assertNotIn("lm_head", [rule["match"] for rule in resolved["train"]["plan_overrides"]])

    def test_training_cp_launch(self):
        """Count CP in the world but keep request ownership and prompts on logical DP."""
        self.config["model"]["weights_path"] = str(self.root)
        self.config["data"]["train_path"] = str(self.root / "train.parquet")
        for name in ("train.parquet", "tokenizer.json", "model.safetensors"):
            (self.root / name).touch()
        self.mesh.update(tp_size=1, cp_size=2)
        self.config["train"]["fsdp_config"]["dp_shard_size"] = 4
        self.config["train"]["prompt_batch_size"] = 2
        module = "examples.gsm8k.scripts.deepseek_v41_runtime"
        with (
            patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}, clear=True),
            patch(module + "._plugin_metadata"),
            patch(module + "._prepare_models"),
        ):
            prepare(self.root, self.config)
        resolved = load_config(str(self.root / "launch.yaml"), [])
        self.assertEqual(resolved["train"]["accelerator"]["cp_size"], 2)
        self.assertEqual(resolved["train"]["response_mini_batch_size"], 8)
        self.assertEqual(resolved["rollout"]["vllm"]["data_parallel_size"], 8)
        self.mesh.update(cp_size=3)
        with self.assertRaisesRegex(ValueError, "CP=1, 2 or 4"):
            validate_deepseek_v41_parallel(self.config, str(self.root))

    def test_topology_and_router_constraints(self):
        """Reject inconsistent mesh sizes and routing parameters."""
        self.config["train"]["world_size"] = 4
        self.config["train"]["fsdp_config"].update(dp_shard_size=4, edp_shard_size=1)
        with self.assertRaisesRegex(ValueError, "devices must match"):
            validate_deepseek_v41_parallel(self.config, str(self.root))
        self.config["train"]["world_size"] = 8
        self.config["train"]["fsdp_config"].update(dp_shard_size=8, edp_shard_size=4)
        with self.assertRaisesRegex(ValueError, "edp_shard_size"):
            validate_deepseek_v41_parallel(self.config, str(self.root))
        self.config["train"]["fsdp_config"]["edp_shard_size"] = 2
        self.model.update(num_experts_per_tok=6)
        (self.root / "config.json").write_text(json.dumps(self.model), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "num_experts_per_tok"):
            validate_deepseek_v41_parallel(self.config, str(self.root))

    def test_mismatched_models(self):
        """Reject different trainer and rollout dimensions."""
        path = self.root / "rollout"
        path.mkdir()
        text = dict(self.model, num_hidden_layers=5)
        (path / "config.json").write_text(json.dumps({"text_config": text}), encoding="utf-8")
        self.vllm["model_path"] = str(path)
        with self.assertRaisesRegex(ValueError, "num_hidden_layers mismatch"):
            validate_deepseek_v41_parallel(self.config, str(self.root))

    def test_packed_alignment_and_backward(self):
        """Check TP padding, router masks and gradients on the restored logits."""
        model = torch.nn.Module()
        model.model = torch.nn.Embedding(10, 3)
        model.config = SimpleNamespace(model_type="deepseek_v4", architectures=["DeepseekV41ForCausalLM"],
                                       pad_token_id=0)
        calls = {}

        def forward(**kwargs):
            calls.update(kwargs)
            return {"logits": model.model(kwargs["input_ids"])}

        model.forward = forward
        bind_dense_batch_forward(model, sequence_multiple=4)
        ids = torch.tensor([[0, 1, 2, 3]])
        result = model(input_ids=ids, attention_mask=ids.ne(0), position_ids=torch.arange(4)[None])["logits"]
        self.assertEqual(calls["input_ids"].tolist(), [[1, 2, 3, 0]])
        self.assertEqual(calls["position_ids"].tolist(), [[1, 2, 3, 4]])
        self.assertEqual(calls["router_token_mask"].tolist(), [[True, True, True, False]])
        torch.testing.assert_close(result[:, 1:], model.model(ids[:, 1:]))
        result.sum().backward()
        self.assertEqual(model.model.weight.grad[0].abs().sum().item(), 0)
        short = ids[:, 1:]
        compact = model(input_ids=short, attention_mask=short.ne(0))["logits"]
        torch.testing.assert_close(compact, model.model(short))
        self.assertEqual(calls["position_ids"].tolist(), [[0, 1, 2, 3]])
        model(input_ids=ids, attention_mask=ids.ne(0), router_token_mask=ids.gt(1))
        self.assertEqual(calls["router_token_mask"].tolist(), [[False, True, True, False]])
        with self.assertRaisesRegex(ValueError, "one document"):
            model(input_ids=ids.repeat(2, 1), attention_mask=ids.ne(0).repeat(2, 1))
