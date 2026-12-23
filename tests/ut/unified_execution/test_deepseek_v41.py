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
"""CPU checks for independent DeepSeek-V4.1 roles and shared operator selection."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.ops import ops
from hyper_rl.unified_execution.contract import validate_unified_config
from hyper_rl.unified_execution.models import get_model_family, model_families, resolve_runtime_symbol
from hyper_rl.unified_execution.models.deepseek_v41.training import response_log_probs
from hyper_rl.unified_execution.models.deepseek_v41.rollout import HyperParallelDeepseekV41ForCausalLM, incremental_config
from tests.support.deepseek_v41 import fused_recipe, tiny_recipe


class TestModelRegistration(unittest.TestCase):
    """The existing distributed worker payload stays restricted to supported families."""

    def test_scope(self):
        """The in-process model does not inherit GQA or distributed worker assumptions."""
        family = get_model_family("deepseek_v41")
        self.assertNotIn(family, model_families())
        self.assertIsNone(family.gqa_factory)
        self.assertEqual(family.vllm_architecture, HyperParallelDeepseekV41ForCausalLM.__name__)
        with self.assertRaisesRegex(ValueError, "single-process"):
            validate_unified_config({"model": {"name": family.model_type}, "train": {}, "rollout": {},
                                     "consistency": {"schema_version": 1, "mode": "architecture"}})


class TestDeepseekV41(unittest.TestCase):
    """Use real HP weights, attention, experts and gradients on CPU."""

    def setUp(self):
        self.addCleanup(ops.set_backends, ops.get_backends())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(41)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.recipe = tiny_recipe(Path(folder.name), capacity=48)
        builder = resolve_runtime_symbol(get_model_family("deepseek_v41").builder_target)
        self.actor = builder(**self.recipe, device="cpu")
        self.settings = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, dtype=torch.bfloat16, max_model_len=48,
                                         hf_config=SimpleNamespace(hp_recipe=self.recipe)),
            device_config=SimpleNamespace(device="cpu"), scheduler_config=SimpleNamespace(max_num_seqs=1),
            parallel_config=SimpleNamespace(world_size=1), cache_config=SimpleNamespace(enable_prefix_caching=False),
            quant_config=None, speculative_config=None,
        )
        self.worker = HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)
        self.worker.load_weights(self.actor.state_dict().items())

    def test_fusion_contract(self):
        """Use the same explicit recipe for both roles and fail before changing global HP ops."""
        self.assertEqual(self.actor.unified_fusion_backend, "native")
        self.assertEqual(self.worker.hp.unified_fusion_backend, "native")
        with tempfile.TemporaryDirectory() as tmp:
            recipe = fused_recipe(Path(tmp))
            metadata = incremental_config(dict(recipe, attention_backend="ascend_paged_bf16"))
            self.assertEqual(metadata["hp_recipe"]["fusion_backend"], "ascend_bf16")
        original = ops.get_backends()
        for backend, reason in (("ascend_bf16", "requires NPU"), ("auto", "fusion backend")):
            self.settings.model_config.hf_config.hp_recipe = dict(self.recipe, fusion_backend=backend)
            with self.assertRaisesRegex(ValueError, reason):
                HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)
            self.assertEqual(ops.get_backends(), original)

    def test_fusion_policy_drift(self):
        """A second model must not silently change the active model's process-wide dispatch."""
        original = ops.get_backends()
        for key, value in (("moe_router", "megagate"), ("swiglu", "torch_npu"), ("rms_norm", "torch_npu"),
                           ("grouped_matmul", "torch_npu"), ("moe_token_permute", "torch_npu"),
                           ("moe_token_unpermute", "torch_npu")):
            with self.subTest(key=key):
                self.assertEqual(original[key], "native")
                ops.set_backends({**original, key: value})
                with self.assertRaisesRegex(RuntimeError, "selection changed"):
                    self.worker(torch.tensor([4]), torch.tensor([0]))

    def test_indexer_backend_contract(self):
        """Native HP stays the default and CPU recipes cannot opt into CANN."""
        self.assertEqual(self.actor.unified_indexer_backend, "native")
        builder = resolve_runtime_symbol(get_model_family("deepseek_v41").builder_target)
        with self.assertRaisesRegex(ValueError, "indexer backend"):
            builder(**self.recipe, device="cpu", indexer_backend="unknown")
        with self.assertRaisesRegex(ValueError, "ascend_paged_bf16"):
            builder(**self.recipe, device="cpu", indexer_backend="cann")

    @patch("hyper_rl.unified_execution.ops.attention.paged_indexer.lightning_indexer")
    @patch("hyper_rl.unified_execution.ops.attention.paged_indexer._load_indexer_op")
    def test_tied_indexer_guard(self, load, dense):
        """The winning 512 IDs must be the latest logical positions in both layouts."""
        from hyper_rl.unified_execution.ops.attention.paged_indexer import verify_indexer_order

        selected = torch.arange(130, 642, dtype=torch.int32).view(1, 1, -1)
        dense.return_value = selected
        load.return_value.return_value = (selected.flip(-1), None)
        verify_indexer_order(torch.device("cpu"), 8)
        self.assertEqual(load.return_value.call_count, 2)
        for ratio, call in enumerate(load.return_value.call_args_list, 1):
            self.assertEqual(call.kwargs["cmp_ratio"], ratio)
            self.assertEqual(call.kwargs["layout_k"], "PA_BBND")
            self.assertEqual(call.kwargs["seqused_k"].tolist(), [642])
            self.assertEqual(call.args[1].size(1), 128 // ratio)
        for bad_dense in (False, True):
            wrong = selected - 130
            dense.return_value = wrong if bad_dense else selected
            load.return_value.return_value = (selected if bad_dense else wrong, None)
            with self.assertRaisesRegex(RuntimeError, "arch22-indexer-topk"):
                verify_indexer_order(torch.device("cpu"), 8)

    @patch("hyper_rl.unified_execution.ops.attention.paged_indexer._load_indexer_op")
    def test_strided_paged_indexer(self, load):
        """Consume the original Index K view and preserve C2 residuals and right padding."""
        from hyper_rl.unified_execution.ops.attention.paged_indexer import PagedIndexer
        from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import KVPages

        storage = torch.zeros(11, 64 * 640, dtype=torch.bfloat16)
        keys = storage[:, 64 * 512:].view(11, 64, 1, 128)
        table = torch.arange(9, dtype=torch.int32).flip(0).repeat(2, 1)
        lengths = torch.tensor([1, 1026], dtype=torch.int32)
        offsets = torch.tensor([0, 1, 2], dtype=torch.int32)
        plan = PagedIndexer(offsets, lengths, 2, 1026)
        indices = torch.full((2, 1, 512), -1, dtype=torch.int32)
        indices[1, 0] = torch.arange(512, 0, -1)
        load.return_value.return_value = (indices, None)
        query = torch.ones(1, 2, 8, 128, dtype=torch.bfloat16)
        selected = plan.select(query, query[..., 0], KVPages(keys, table), 512)
        call = load.return_value.call_args
        self.assertIs(call.args[1], keys)
        self.assertIs(call.kwargs["block_table"], table)
        self.assertIs(call.kwargs["cu_seqlens_q"], offsets)
        self.assertEqual(call.kwargs["cmp_residual_k"].tolist(), [1, 0])
        self.assertEqual(call.kwargs["seqused_k"].tolist(), [0, 513])
        self.assertEqual(call.args[2].dtype, torch.float32)
        self.assertTrue(torch.all(selected[0, 0] == -1))
        self.assertEqual(selected[0, 1].tolist(), list(range(1, 513)))

    def test_prefix_and_gradient(self):
        """Check independent prefill, decode, absolute positions and differentiable scoring."""
        tokens = torch.randint(4, 64, (39,))
        self.assertNotEqual(self.actor.lm_head.weight.data_ptr(), self.worker.hp.lm_head.weight.data_ptr())
        with torch.no_grad():
            rows = self.worker(tokens[:31], torch.arange(31))
            tail = self.worker(tokens[31:38], torch.arange(31, 38))
            logits = self.worker.compute_logits(torch.cat((rows[-1:], tail)))
            expected = logits.float().log_softmax(-1).gather(1, tokens[31:, None]).flatten()
            old = response_log_probs(self.actor, tokens, 31)
        current = response_log_probs(self.actor, tokens, 31)
        self.assertTrue(torch.isfinite(current).all())
        for values in (current, old):
            self.assertTrue(torch.equal(values.view(torch.int32), expected.view(torch.int32)))
        (-current.mean()).backward()
        for parameter in (self.actor.model.layers[2].self_attn.q_b_proj.weight, self.actor.lm_head.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.norm()), 0)

    def test_reject_incomplete_update_and_reset_prefix(self):
        """Reject incomplete state before copying and invalidate old history on publication."""
        ids = torch.tensor([5, 4])
        self.worker(ids, torch.arange(2))
        weights = self.actor.state_dict()
        head = self.worker.hp.lm_head.weight.detach().clone()
        weights["lm_head.weight"] = torch.zeros_like(head)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.worker.load_weights([("lm_head.weight", weights["lm_head.weight"])])
        self.assertTrue(torch.equal(head, self.worker.hp.lm_head.weight))
        self.worker.load_weights(weights.items())
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.worker(ids, torch.arange(2, 4))

    def test_reference_model(self):
        """At a full tile, compare against unmodified HP with identical state and no layout padding."""
        factory = resolve_runtime_symbol("hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.model_factory")
        reference = factory()(self.actor.config).bfloat16()
        reference.load_state_dict(self.actor.state_dict(), strict=True)
        tokens = torch.randint(4, 64, (1, 32))
        with torch.no_grad():
            expected = reference(input_ids=tokens).logits
            actual = self.actor(input_ids=tokens).logits
        # Masked padding can change rounding, so this independent check concerns
        # preservation of the native formula. Actor/rollout comparisons stay exact.
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)

    def test_contract(self):
        """Reject ambiguous inputs, unsupported scheduling and numerical policy drift."""
        with self.assertRaisesRegex(ValueError, "nonempty"):
            response_log_probs(self.actor, torch.tensor([1, 2]), 2)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.worker(torch.tensor([1, 2]), torch.tensor([0, 2]))
        self.settings.scheduler_config.max_num_seqs = 2
        with self.assertRaisesRegex(ValueError, "one device"):
            HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)
        ops.set_backends({})
        with self.assertRaisesRegex(RuntimeError, "selection changed"):
            self.worker(torch.tensor([4]), torch.tensor([0]))

    def test_attention_backend_admission(self):
        """Both roles default to HP and reject an inadmissible explicit selection."""
        self.assertEqual(self.actor.unified_attention_backend, "native")
        self.assertEqual(self.worker.hp.unified_attention_backend, "native")
        self.assertEqual(self.actor.unified_swa_backend, "explicit")
        for mode in ("aligned", "unknown"):
            self.settings.model_config.hf_config.hp_recipe = dict(self.recipe, swa_backend=mode)
            with self.assertRaisesRegex(ValueError, "SWA"):
                HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)
        for backend, reason in (("ascend_paged_bf16", "requires NPU"), ("auto", "Unknown DS4.1")):
            self.settings.model_config.hf_config.hp_recipe = dict(self.recipe, attention_backend=backend)
            with self.assertRaisesRegex(ValueError, reason):
                HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)

    def test_bind_only_core(self):
        """Verify the HP compressor, indexer, reuse and output projections survive the core replacement."""
        # Only the optional DS4.1 HP installation provides the CSA2 classes.
        from hyper_rl.unified_execution.modules.compressed_sparse_attention import bind_csa2_layout

        factory = resolve_runtime_symbol("hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.model_factory")
        model = factory()(self.actor.config).bfloat16()
        keys = list(model.state_dict())
        core = Mock()
        core.full.side_effect = lambda q, *args, **kwargs: q.transpose(1, 2)
        for layer in model.model.layers:
            bind_csa2_layout(layer.self_attn, 48, core=core)
        self.assertEqual(list(model.state_dict()), keys)
        with torch.no_grad():
            model(input_ids=torch.arange(17)[None])
        calls = core.full.call_args_list
        self.assertEqual([call.kwargs["ratio"] for call in calls], [0, 0, 2, 2])
        self.assertEqual(calls[2].args[1].size(-2), 17)
        self.assertEqual(calls[2].args[2].size(-2), 8)
        for index in (2, 3):
            self.assertIs(calls[2].args[index], calls[3].args[index])
        with self.assertRaisesRegex(ValueError, "core"):
            bind_csa2_layout(model.model.layers[0].self_attn, 48)
