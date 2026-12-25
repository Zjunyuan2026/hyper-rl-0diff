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

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from hyper_parallel.components.ops import ops
from hyper_rl.unified_execution.contract import validate_unified_config
from hyper_rl.unified_execution.models import get_model_family, model_families, resolve_runtime_symbol
from hyper_rl.unified_execution.models.deepseek_v41.engram import publication_state
from hyper_rl.unified_execution.models.deepseek_v41.host_lookup import SharedEngram
from hyper_rl.unified_execution.models.deepseek_v41.shared_engram import (
    DIRECTORY_ENV, SharedTables, create_shared_tables, include_export_tables, table_digest,
)
from hyper_rl.unified_execution.models.deepseek_v41.rollout import (
    HyperParallelDeepseekV41ForCausalLM, incremental_config,
)
from hyper_rl.unified_execution.models.deepseek_v41.training import response_log_probs
from hyper_rl.unified_execution.ops.attention.paged_indexer import PagedIndexer, verify_indexer_order
from hyper_rl.unified_execution.ops.attention.paged_sparse_mla import KVPages
from tests.support.deepseek_v41 import fused_recipe, tiny_recipe


class TestModelRegistration(unittest.TestCase):
    """HP checkpoint workers and GQA workers share the registry."""

    def test_scope(self):
        """The HP checkpoint does not inherit the Trainer GQA payload contract."""
        family = get_model_family("deepseek_v41")
        self.assertIn(family, model_families())
        self.assertTrue(family.uses_hp_checkpoint)
        self.assertIsNone(family.gqa_factory)
        self.assertEqual(family.vllm_architecture, HyperParallelDeepseekV41ForCausalLM.__name__)
        with self.assertRaisesRegex(ValueError, "HP checkpoint"):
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
            keys = call.args[1]
            self.assertEqual(keys.stride(0), 82048 if ratio == 1 else 65536)
            self.assertEqual(keys.storage_offset(), 65536 // ratio)
            self.assertTrue(torch.all(keys == 0))
            # Simulate an Arch22 kernel that ignores the actual distance between pages.
            compact = keys.as_strided(keys.shape, keys.contiguous().stride())
            self.assertTrue(torch.any(compact > 0))
        for bad_dense in (False, True):
            wrong = selected - 130
            dense.return_value = wrong if bad_dense else selected
            load.return_value.return_value = (selected if bad_dense else wrong, None)
            with self.assertRaisesRegex(RuntimeError, "indexer-topk"):
                verify_indexer_order(torch.device("cpu"), 8)

    @patch("hyper_rl.unified_execution.ops.attention.paged_indexer._load_indexer_op")
    def test_strided_paged_indexer(self, load):
        """Read the original Index K storage and preserve C2 residuals and right padding."""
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
        engram = self.actor.model.layers[1].engram
        self.assertFalse(engram.embed.weight.requires_grad)
        self.assertIsNone(engram.embed.weight.grad)
        for parameter in (self.actor.model.layers[2].self_attn.q_b_proj.weight, self.actor.lm_head.weight,
                          engram.wkv.weight, engram.q_weight, engram.k_weight):
            self.assertTrue(parameter.requires_grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.norm()), 0)

    def _stage_tables(self):
        path = Path(self.recipe["engram_assets_path"]).parent
        (path / "config.json").write_text(json.dumps({
            "v41_engram_assets_path": str(self.recipe["engram_assets_path"]),
        }), encoding="utf-8")
        save_file(self.actor.state_dict(), path / "model.safetensors")
        directory = create_shared_tables(str(path))
        self.addCleanup(directory.cleanup)
        return SharedTables(directory.name)

    def test_shared_training_rows_and_export(self):
        """The HP gate, WKV and trainable gradients survive externalizing the table."""
        tables = self._stage_tables()
        source = self.actor.model.layers[1].engram
        name = "model.layers.1.engram.embed.weight"
        replacement = SharedEngram(source, tables.view(name), mesh=None, rollout=False)
        ids = torch.randint(4, 64, (1, 12))
        hidden = torch.randn(1, 12, source.hc_mult, source.hidden_size, dtype=torch.bfloat16, requires_grad=True)
        inputs = (hidden, source.wkv.weight, source.q_weight, source.k_weight)
        reference = source(hidden, ids)
        expected = torch.autograd.grad(reference.float().sum(), inputs)
        self.actor.model.layers[1].engram = replacement
        self.actor.shared_engram = tables
        actual = replacement(hidden, ids)
        self.assertTrue(torch.equal(actual, reference))
        for grad, target in zip(torch.autograd.grad(actual.float().sum(), inputs), expected, strict=True):
            self.assertTrue(torch.equal(grad, target))
        self.assertEqual(table_digest(self.actor), tables.digest)
        self.assertNotIn(name, self.actor.state_dict())
        self.assertNotIn(name, dict(self.actor.named_parameters()))
        with include_export_tables(self.actor):
            self.assertTrue(torch.equal(self.actor.state_dict()[name], source.embed.weight))
        self.assertNotIn(name, self.actor.state_dict())
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with include_export_tables(self.actor):
                raise RuntimeError("abort")
        self.assertNotIn(name, self.actor.state_dict())

    def test_shared_table_staging_contract(self):
        """The external BF16 backing rejects noncanonical names and implicit precision conversion."""
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "config.json").write_text("{}", encoding="utf-8")
            name = "model.layers.1.engram.embed.weight"
            save_file({"other." + name: torch.ones(2, 4, dtype=torch.bfloat16)}, path / "model.safetensors")
            with self.assertRaisesRegex(ValueError, "canonical HP"):
                create_shared_tables(root)
            save_file({name: torch.ones(2, 4)}, path / "model.safetensors")
            with self.assertRaisesRegex(ValueError, "BF16"):
                create_shared_tables(root)

    def test_shared_replica_publication(self):
        """A worker can join late, requiring the original header but no mutable embedding destination."""
        tables = self._stage_tables()
        key = "model.layers.1.engram.embed.weight"
        state = self.actor.state_dict()
        with patch.dict(os.environ, {DIRECTORY_ENV: str(tables.root)}):
            worker = HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)
        with self.assertRaisesRegex(ValueError, "Incomplete initial Engram"):
            worker.load_weights(publication_state(state).items())
        with self.assertRaisesRegex(ValueError, "Invalid shared"):
            worker.load_weights([(key, state[key].float())])
        worker.load_weights(state.items())
        self.assertNotIn(key, worker.hp.state_dict())
        self.assertTrue(torch.equal(worker.hp.model.layers[1].engram.embed.tensor, state[key]))
        worker.load_weights(publication_state(state).items())
        with self.assertRaisesRegex(ValueError, "unexpected"):
            worker.load_weights(state.items())

    def test_shared_table_identity(self):
        """Verify physical identity when reopening the mapping and include hash assets in the resume key."""
        tables = self._stage_tables()
        key = "model.layers.1.engram.embed.weight"
        held = tables.view(key)
        path = tables.root / key
        path.rename(tables.root / "old")
        path.write_bytes(b"x" * held.nbytes)
        with self.assertRaisesRegex(RuntimeError, "storage changed"):
            tables.view(key)
        self.assertTrue(torch.equal(held, self.actor.state_dict()[key]))
        self.assertEqual(self._stage_tables().digest, tables.digest)
        assets = Path(self.recipe["engram_assets_path"])
        layout = json.loads(assets.read_text(encoding="utf-8"))
        layout["pad_token_id"] += 1
        assets.write_text(json.dumps(layout), encoding="utf-8")
        self.assertNotEqual(self._stage_tables().digest, tables.digest)

    def test_frozen_table_lifetime(self):
        """Initial load requires the table. First warmup retains it across simulated Level 2 discards."""
        self.settings.model_config.enable_sleep_mode = True
        worker = HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)
        state = self.actor.state_dict()
        online = publication_state(state)
        name = "model.layers.1.engram.embed.weight"
        self.assertEqual(state.keys() - online.keys(), {name})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            worker.load_weights(online.items())
        worker.load_weights(state.items())
        pooled = worker.hp.state_dict()
        ids = torch.tensor([4, 5])
        with torch.no_grad():
            expected = worker(ids, torch.arange(2)).clone()
            ptr = worker.hp.state_dict()[name].data_ptr()
            self.assertNotEqual(ptr, pooled[name].data_ptr())
            for value in pooled.values():
                value.zero_()
            worker.load_weights(online.items())
            self.assertTrue(torch.equal(worker.hp.state_dict()[name], state[name]))
            self.assertTrue(torch.equal(worker(ids, torch.arange(2)), expected))
            self.assertEqual(worker.hp.state_dict()[name].data_ptr(), ptr)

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
        self.worker.load_weights(publication_state(weights).items())
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.worker(ids, torch.arange(2, 4))

    def test_bucket_publication(self):
        """Receive master parameters without reallocating a captured replica or exposing partial state."""
        worker = self.worker
        worker.incremental = Mock()
        worker._prefix_cache = True
        worker.verify_numerical_policy = Mock()
        before = {k: v.data_ptr() for k, v in worker.hp.state_dict().items()}
        state = {k: v.clone() for k, v in worker.hp.state_dict().items()}
        entries = list(publication_state(state).items())
        name, tensor = next((k, t) for k, t in entries if t.dtype == torch.bfloat16)
        worker.begin_weight_update()
        with self.assertRaisesRegex(RuntimeError, "idle"):
            worker.begin_weight_update()
        with self.assertRaisesRegex(ValueError, "dtype"):
            worker.load_weights([(name, tensor.half())])
        master = -tensor.float()
        worker.load_weights([(name, master)])
        master.zero_()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            worker.load_weights([(name, tensor)])
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            worker.finish_weight_update()
        worker.incremental.reset.assert_not_called()
        table = "model.layers.1.engram.embed.weight"
        with self.assertRaisesRegex(ValueError, "unexpected"):
            worker.load_weights([(table, torch.zeros_like(state[table]))])
        projection = "model.layers.1.engram.wkv.weight"
        worker.load_weights((k, v) for k, v in entries if k not in (name, projection))
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            worker.finish_weight_update()
        worker.load_weights([(projection, -state[projection])])
        worker.finish_weight_update()
        worker.incremental.reset.assert_called_once()
        self.assertTrue(torch.equal(worker.hp.state_dict()[name], -tensor))
        self.assertTrue(torch.equal(worker.hp.state_dict()[projection], -state[projection]))
        self.assertTrue(torch.equal(worker.hp.state_dict()[table], state[table]))
        self.assertEqual(before, {k: v.data_ptr() for k, v in worker.hp.state_dict().items()})
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            worker.finish_weight_update()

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

    def test_full_graph_admission(self):
        """Full Decode requires DP=EP, CANN and no nested MoE capture."""
        config = self.settings
        hf = config.model_config.hf_config
        config.model_config.enforce_eager = False
        config.scheduler_config.max_num_batched_tokens = 129
        config.compilation_config = SimpleNamespace(
            mode=0, cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"), cudagraph_num_of_warmups=1,
        )
        hf.unified_incremental = True
        hf.hp_recipe = dict(self.recipe, fusion_backend="ascend_bf16", attention_backend="ascend_paged_bf16",
                            indexer_backend="cann", swa_backend="aligned")
        for owner, key, value in ((config.compilation_config, "mode", 3),
                                  (config.compilation_config.cudagraph_mode, "name", "FULL"),
                                  (config.compilation_config, "cudagraph_num_of_warmups", 0),
                                  (config.parallel_config, "data_parallel_size", 2),
                                  (hf, "moe_graph_sizes", [1, 2]), (hf, "unified_incremental", False)):
            with self.subTest(key=key), patch.object(owner, key, value, create=True):
                with self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY|MoE graph"):
                    HyperParallelDeepseekV41ForCausalLM(vllm_config=config)
        hf.hp_recipe["config"].update(swiglu_limit=10., num_experts_per_tok=6)
        config.parallel_config.data_parallel_size = 2
        for backend in ("mc2", "cann_megamoe"):
            hf.moe_backend = backend
            with patch("hyper_rl.unified_execution.models.deepseek_v41.rollout.ExpertParallel",
                       side_effect=RuntimeError("initialize EP group")) as init:
                with self.assertRaisesRegex(RuntimeError, "initialize EP group"):
                    HyperParallelDeepseekV41ForCausalLM(vllm_config=config)
                init.assert_called_once_with(config, backend, hf.hp_recipe)
                with patch.object(config.parallel_config, "tensor_parallel_size", 2, create=True):
                    with self.assertRaisesRegex(ValueError, "TP=1"):
                        HyperParallelDeepseekV41ForCausalLM(vllm_config=config)
        hf.hp_recipe["indexer_backend"] = "native"
        with self.assertRaisesRegex(ValueError, "CANN"):
            HyperParallelDeepseekV41ForCausalLM(vllm_config=config)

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

    def test_local_expert_topology(self):
        """Independent DP requires paged scheduling and explicit sharding for EP."""
        parallel = self.settings.parallel_config
        parallel.world_size = parallel.data_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "prefix replay"):
            HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)
        self.settings.model_config.hf_config.unified_incremental = True
        for key in ("enable_expert_parallel", "tensor_parallel_size", "prefill_context_parallel_size",
                    "pipeline_parallel_size", "decode_context_parallel_size"):
            setattr(parallel, key, True if key == "enable_expert_parallel" else 2)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "local experts"):
                HyperParallelDeepseekV41ForCausalLM(vllm_config=self.settings)
            delattr(parallel, key)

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
