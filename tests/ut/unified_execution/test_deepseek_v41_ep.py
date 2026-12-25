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
"""CPU checks for DS4.1 EP topology, masks, publication and physical expert layouts."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_rl.unified_execution.models.deepseek_v41.rollout import (
    HyperParallelDeepseekV41ForCausalLM, incremental_config, reload_incremental_weights,
)
from hyper_rl.unified_execution.vllm.moe.schedule import DPSchedule
from hyper_rl.unified_execution.models.deepseek_v41.moe import ExpertParallel, source_rows, validate_group
from hyper_rl.unified_execution.ops.moe.cann_megamoe import CannMegaMoE, verified_vendor
from hyper_rl.unified_execution.ops.moe.routing import ExpertLayout


class TestExpertParallel(unittest.TestCase):
    """Check independent DP queues and the interleaved single-queue layout."""

    def test_admission(self):
        """Keep the single-device default, expose MoE metadata only for explicit EP."""
        recipe = dict(attention_backend="ascend_paged_bf16", fusion_backend="ascend_bf16",
                      config=dict(swiglu_limit=10., n_routed_experts=16, num_experts_per_tok=6,
                                  moe_intermediate_size=576))
        self.assertNotIn("n_routed_experts", incremental_config(recipe))
        for backend in ("mc2", "cann_megamoe"):
            options = incremental_config(recipe, moe_backend=backend)
            self.assertEqual(options["moe_backend"], backend)
            self.assertEqual(options["n_routed_experts"], 16)
            self.assertNotIn("moe_backend", options["hp_recipe"])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            incremental_config(recipe, moe_backend="auto")
        recipe["config"]["swiglu_limit"] = 0.
        with self.assertRaisesRegex(ValueError, "swiglu_limit"):
            incremental_config(recipe, moe_backend="mc2")

    def test_group(self):
        """Accept both vLLM world conventions and reject mixed sources or remapping."""
        settings = dict(world_size=8, tensor_parallel_size=8, pipeline_parallel_size=1, data_parallel_size=1,
                        enable_eplb=False, enable_expert_parallel=True, decode_context_parallel_size=1,
                        prefill_context_parallel_size=1)
        self.assertEqual(validate_group(SimpleNamespace(**settings), 384), 8)
        for size in (2, 4, 8):
            for world in (1, size):
                group = dict(settings, world_size=world, tensor_parallel_size=1, data_parallel_size=size)
                self.assertEqual(validate_group(SimpleNamespace(**group), 384), size)
        for bad in (dict(data_parallel_size=4, tensor_parallel_size=2), dict(pipeline_parallel_size=2),
                    dict(decode_context_parallel_size=2), dict(prefill_context_parallel_size=2)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_group(SimpleNamespace(**(group | bad)), 384)
        for bad in (dict(world_size=1), dict(data_parallel_size=2), dict(enable_eplb=True),
                    dict(enable_expert_parallel=False), dict(tensor_parallel_size=4)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_group(SimpleNamespace(**(settings | bad)), 384)
        with self.assertRaisesRegex(ValueError, "shards"):
            validate_group(SimpleNamespace(**settings), 17)

    def test_publication(self):
        """An incomplete worker report must never count as a successful publication."""
        engine = Mock()
        engine.reset_prefix_cache.return_value = True
        actor = Mock(unified_attention_backend="ascend_paged_bf16")
        actor.state_dict.return_value = {"w": torch.ones(1)}
        for result in ([], [1, 0], [0, 1]):
            engine.apply_model.return_value = result
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                reload_incremental_weights(engine, actor)
        engine.apply_model.return_value = [1, 1]
        reload_incremental_weights(engine, actor)

    def test_close(self):
        """Release at most once, and reject using graph-owned addresses after shutdown."""
        worker = HyperParallelDeepseekV41ForCausalLM.__new__(HyperParallelDeepseekV41ForCausalLM)
        nn.Module.__init__(worker)
        worker.ep = Mock()
        worker._closed = False
        worker.close_moe()
        worker.close_moe()
        worker.ep.close.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            worker.load_weights([])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            worker(torch.tensor([1]), torch.tensor([0]))

    def test_shards(self):
        """Only packed expert tensors are split. An already local input must fail."""
        ep = ExpertParallel.__new__(ExpertParallel)
        ep.layout = ExpertLayout(16, 6, 1, 2, 4, 2)
        ep._keys = {"experts"}
        table = torch.arange(16).reshape(16, 1, 1)
        self.assertIs(ep.shard("gate", table), table)
        self.assertTrue(torch.equal(ep.shard("experts", table), table[8:12]))
        with self.assertRaisesRegex(ValueError, "full HP"):
            ep.shard("experts", table[:4])

    @torch.no_grad()
    @patch("torch.distributed.all_gather_into_tensor")
    def test_schedule(self, gather):
        """Replay several live counts with the same padded graph size, including a fully idle rank."""
        ep = ExpertParallel.__new__(ExpertParallel)
        ep.size, ep.rank, ep.group = 4, 3, object()
        ep._slots = torch.arange(3) * ep.size + ep.rank
        ep._active = torch.empty(3, dtype=torch.bool)
        active_address = ep._active.data_ptr()
        for live in (9, 1, 8, 5):
            x = torch.arange(27).view(1, 9, 3)
            ep._prepare_mask(None, (x[:, :live],))
            self.assertEqual(ep._active.tolist(), [i < live for i in (3, 7, 11)])
            self.assertEqual(ep._active.data_ptr(), active_address)
            rows = [source_rows(x, rank, ep.size).squeeze(0) for rank in range(4)]
            gather.side_effect = lambda out, local, group: out.copy_(torch.cat(rows))
            result = ep._forward(lambda v: v, x)
            self.assertTrue(torch.equal(result, x))
            self.assertTrue(torch.equal(gather.call_args.args[1], rows[-1]))

    def test_decode_schedule(self):
        """Decode reuses one mask address after eager, warmup and a fully idle step."""
        schedule = DPSchedule(8, torch.device("cpu"))
        self.assertNotIn("slots", vars(schedule))
        address = schedule.active.data_ptr()
        schedule.prepare(5, 7)
        slots = schedule.slots
        self.assertEqual(slots.tolist(), list(range(8)))
        for size, live in ((4, 3), (4, 0), (4, 1), (1, 1), (2, 1)):
            mask = torch.arange(size) < live
            schedule.prepare_decode(mask)
            self.assertEqual(schedule.extent, size)
            self.assertEqual(schedule.active.data_ptr(), address)
            self.assertTrue(torch.equal(schedule.active[:size], mask))
        # A level-2 wake remaps the scratch mask without restoring its contents.
        schedule.active.fill_(True)
        schedule.prepare(2, 7)
        self.assertIs(schedule.slots, slots)
        self.assertEqual(schedule.active.tolist(), [True, True] + [False] * 6)
        for shape in ((0,), (9,), (1, 1)):
            with self.assertRaisesRegex(ValueError, "bucket"):
                schedule.prepare_decode(torch.zeros(shape, dtype=torch.bool))

    def test_independent_queues(self):
        """Short and idle ranks issue identical tiles, return local rows and preserve mask storage."""
        ep = ExpertParallel.__new__(ExpertParallel)
        ep.schedule = DPSchedule(8, torch.device("cpu"))
        ep._active = ep.schedule.active
        address = ep._active.data_ptr()
        ep.kernel = Mock(side_effect=lambda layer, x, ids, weights, active: x + 1)
        ep.kernel.layout = ExpertLayout(16, 6, 2, 2, 2, 0)
        ep.kernel.limit = 3
        for live in (7, 1, 0, 4):
            ep.schedule.prepare(live, 7)
            x = torch.ones(max(1, live), 2)
            routes = torch.ones(len(x), 6, dtype=torch.long)
            ep.kernel.reset_mock()
            result = ep._route(None, x, routes, routes.float())
            self.assertTrue(torch.equal(result, x + 1))
            calls = ep.kernel.call_args_list
            self.assertEqual([len(c.args[1]) for c in calls], [3, 3, 1])
            self.assertTrue(torch.equal(torch.cat([c.args[4] for c in calls]), torch.arange(7) < live))
            self.assertEqual(ep._active.data_ptr(), address)
            for column in (1, 2, 3):
                padded = torch.cat([c.args[column] for c in calls])
                self.assertFalse(padded[len(x):].any())
        for live, extent in ((0, 0), (3, 2), (1, 9), (-1, 2)):
            with self.assertRaises(ValueError):
                ep.schedule.prepare(live, extent)

    def test_tiles(self):
        """Collective calls must split masks, routing weights and IDs at identical offsets."""
        ep = ExpertParallel.__new__(ExpertParallel)
        ep._active = torch.arange(513) < 511
        ep.kernel = Mock(side_effect=lambda layer, x, ids, weights, active: x)
        ep.kernel.layout = ExpertLayout(16, 6, 1, 2, 4, 2)
        ep.kernel.limit = 256
        x = torch.arange(513).view(513, 1)
        ids = x.expand(-1, 6)
        result = ep._route(None, x, ids, ids.float())
        self.assertTrue(torch.equal(result, x))
        self.assertEqual([len(c.args[1]) for c in ep.kernel.call_args_list], [256, 256, 1])
        for col, expected in ((2, ids), (3, ids.float()), (4, ep._active)):
            actual = torch.cat([call.args[col] for call in ep.kernel.call_args_list])
            self.assertTrue(torch.equal(actual, expected))


class TestCannWeights(unittest.TestCase):
    """Check kernel provenance and repeated in-place publication."""

    def test_vendor(self):
        """An earlier unverified provider must never fall through to another package."""
        with TemporaryDirectory() as tmp, patch.dict(os.environ, ASCEND_CUSTOM_OPP_PATH=tmp):
            with self.assertRaisesRegex(RuntimeError, "Missing"):
                verified_vendor()
            (Path(tmp) / "op_impl/ai_core/tbe/kernel/ascend910b/mega_moe").mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "Unverified"):
                verified_vendor()

    @torch.no_grad()
    def test_projection_layout(self):
        """Padding is zero in both gate and up. Aligned weights use no extra persistent copy."""
        for h, i in ((5, 3), (8, 4)):
            kernel = CannMegaMoE.__new__(CannMegaMoE)
            kernel.hidden, kernel.inner, kernel.h, kernel.i = h, i, 8, 4
            layer = nn.Module()
            layer.gate_up_proj = nn.Parameter(torch.empty(2, 2 * i, h))
            layer.down_proj = nn.Parameter(torch.empty(2, h, i))
            kernel.bind(layer)
            buffers = list(layer.buffers())
            self.assertEqual(len(buffers), 0 if h == 8 else 2)
            addresses = [v.data_ptr() for v in (*layer.parameters(), *buffers)]
            for version in (1, -1):
                a = torch.arange(4 * i * h).view(2, 2 * i, h).float() * version
                b = torch.arange(2 * h * i).view(2, h, i).float() * version
                layer.load_state_dict(dict(gate_up_proj=a, down_proj=b), strict=True)
                kernel.refresh(layer)
                self.assertEqual(addresses, [v.data_ptr() for v in (*layer.parameters(), *layer.buffers())])
                first, second = buffers or [v.transpose(1, 2) for v in layer.parameters()]
                self.assertTrue(first.is_contiguous() and second.is_contiguous())
                expected = torch.zeros(2, 8, 8)
                expected[:, :h, :i] = a[:, :i].transpose(1, 2)
                expected[:, :h, 4:4 + i] = a[:, i:].transpose(1, 2)
                self.assertTrue(torch.equal(first, expected))
                expected = torch.zeros(2, 4, 8)
                expected[:, :i, :h] = b.transpose(1, 2)
                self.assertTrue(torch.equal(second, expected))
