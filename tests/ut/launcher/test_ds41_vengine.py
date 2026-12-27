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
"""Publication lifecycle checks with a small in-process inference replica."""
import copy
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import ds41_vengine as engine
from ds41_update import ShardedAdam
from ds41_vrun import _init_local_group


class TestRollout(unittest.TestCase):
    def test_pipelined_shards_match_serial_and_reject_stale_weight(self):
        actor = torch.nn.Module()
        actor.dense = torch.nn.Linear(32, 16)
        actor.mlp = torch.nn.Module()
        actor.mlp.experts = torch.nn.Linear(32, 16, bias=False).bfloat16()
        actors = [actor, copy.deepcopy(actor)]
        world = Mock()
        world.rank.return_value = 0
        optimizers = [ShardedAdam(m, world, world_group=world, limit=101, pipeline=bool(i), lr=0.01)
                      for i, m in enumerate(actors)]

        def transfer(out, shard, group):
            self.assertIs(group, world)
            out.copy_(shard)

        with patch("ds41_update.dist.get_world_size", return_value=1), patch("ds41_update.dist.all_reduce"), \
                patch("ds41_update.dist.reduce_scatter_tensor", transfer), \
                patch("ds41_update.dist.all_gather_into_tensor", transfer):
            for scale in (0.002, 1.0):
                for m in actors:
                    for p in m.parameters():
                        p.grad = torch.full_like(p, scale)
                self.assertEqual(optimizers[0].step(), optimizers[1].step())
                for left, right in zip(*[m.parameters() for m in actors]):
                    torch.testing.assert_close(left, right, atol=0, rtol=0)
                for key, entries in optimizers[0].state.items():
                    for left, right in zip(entries, optimizers[1].state[key]):
                        torch.testing.assert_close(left, right, atol=0, rtol=0)
            actors[1].mlp.experts.weight.detach().add_(1.0)
            with self.assertRaisesRegex(RuntimeError, "master mismatch"):
                optimizers[1].step()

    def test_activation_storage(self):
        with patch.dict(sys.modules, ds41_hp_probe=Mock()):
            import ds41_vtrain

        actor = torch.nn.Linear(3, 1)
        device = torch.device("cpu")
        with patch.object(ds41_vtrain, "offload") as spill:
            with ds41_vtrain.activation_context(actor, device, 0):
                actor(torch.ones(1, 3)).sum().backward()
            spill.assert_not_called()
            torch.testing.assert_close(actor.weight.grad, torch.ones_like(actor.weight))
            with ds41_vtrain.activation_context(actor, device, 40) as stats:
                spill.return_value.__enter__.assert_called_once()
            spill.assert_called_once_with(actor, device, stats=stats, pool=None)

    def test_spill_bound_and_reuse(self):
        with patch.dict(sys.modules, ds41_hp_probe=Mock()):
            from ds41_train import PinnedSpill

        pool = PinnedSpill(1024, 512)
        pool.slabs = [torch.empty(512, dtype=torch.uint8) for _ in range(2)]
        x = torch.arange(128, dtype=torch.float32)
        a = pool.save(x)
        b = pool.save(x + 1)
        c = pool.save(x + 2)
        self.assertEqual(pool.bytes, 1024)
        for i, tensor in enumerate((a, b, c)):
            torch.testing.assert_close(tensor, x + i)
        pool.reset()
        self.assertEqual(pool.save(x.half()).data_ptr(), a.data_ptr())
        pool.save(x.view(16, 8).T)
        self.assertEqual(pool.bytes, 256)

    def test_profile(self):
        with patch.dict(sys.modules, ds41_hp_probe=Mock()):
            from ds41_vtrain import _summarize

        rows = [{"time": i} for i in range(100, 0, -1)]
        self.assertEqual(_summarize(rows)["time"], [1, 50, 95, 100, 0])

    def test_selective_activation_storage(self):
        with patch.dict(sys.modules, ds41_hp_probe=Mock()):
            from ds41_vtrain import activation_context

        actor = torch.nn.Module()
        actor.model = torch.nn.Module()
        layers = torch.nn.ModuleList(torch.nn.ReLU() for _ in range(40))
        actor.model.layers = layers
        x = torch.linspace(-1, 1, 65536, requires_grad=True)
        unit = x.numel() * x.element_size()
        for count in (0, 12, 40):
            with activation_context(actor, x.device, count) as stats:
                y = x
                for i, layer in enumerate(layers):
                    y = layer(y)
                    self.assertEqual(stats["bytes"], min(i + 1, count) * unit)
                loss = y.relu().sum()
            self.assertEqual(stats["bytes"], (41 if count == 40 else count) * unit)
            grad, = torch.autograd.grad(loss, x)
            torch.testing.assert_close(grad, (x > 0).float(), rtol=0, atol=0)

        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            with activation_context(actor, x.device, 12):
                layers[0].forward = Mock(side_effect=RuntimeError("forward failed"))
                layers[0](x)
        self.assertFalse(any(m._forward_pre_hooks or m._forward_hooks for m in layers))

    def test_miles_single_turn(self):
        with patch.dict(sys.modules, ds41_hp_probe=Mock()):
            from ds41_train import miles_chat_ids

        tokenizer = Mock()
        reference = [0, 128803, 3085, 344, 223, 20, 940, 223, 21, 33, 128804, 128822]
        tokenizer.encode.return_value.ids = reference
        self.assertEqual(miles_chat_ids(tokenizer, "What is 2 + 3?"), reference)
        tokenizer.encode.assert_called_once_with(
            "<｜begin▁of▁sentence｜><｜User｜>What is 2 + 3?<｜Assistant｜></think>", add_special_tokens=False)
        tokenizer.encode.return_value.ids = reference[:-1]
        with self.assertRaisesRegex(ValueError, "control tokens"):
            miles_chat_ids(tokenizer, "What is 2 + 3?")

    def test_fixed_ep_calls_and_effective_length(self):
        """EOS shortens the scored answer without changing peer call counts."""
        with patch.dict(sys.modules, ds41_hp_probe=Mock()):
            from ds41_vtrain import generate_actions

        for end in (0, 37, 255, None):
            worker = Mock()
            ids = [23] * 256
            if end is not None:
                ids[end] = 1
            scores = -torch.arange(256, dtype=torch.float32)
            worker.generate.return_value = ids, scores
            answer, logp = generate_actions(worker, [0, 3], 256, 7)
            worker.generate.assert_called_once_with([0, 3], 256, 7)
            expected = 256 if end is None else end + 1
            self.assertEqual(answer, ids[:expected])
            self.assertTrue(torch.equal(logp, scores[:expected]))
            self.assertNotEqual(logp.data_ptr(), scores.data_ptr())
        for truncated in (([1], scores), (ids, scores[:-1])):
            worker.generate.return_value = truncated
            with self.assertRaisesRegex(RuntimeError, "Incomplete EP"):
                generate_actions(worker, [0, 3], 256, 7)


class TestLocalGroup(unittest.TestCase):
    """Exercise per-Die rendezvous without binding a fixed local port."""

    def test_store_owns_listener(self) -> None:
        dist = Mock()
        store = dist.TCPStore.return_value
        store.port = 42345
        with patch.dict(os.environ, MASTER_PORT="33013"):
            _init_local_group(dist)
            dist.TCPStore.assert_called_once_with("127.0.0.1", 0, 1, True)
            dist.init_process_group.assert_called_once_with("hccl", store=store, rank=0, world_size=1)
            self.assertEqual(os.environ["MASTER_PORT"], "42345")


def _replica() -> torch.nn.Module:
    return torch.nn.Sequential(torch.nn.Linear(3, 4).bfloat16(), torch.nn.LayerNorm(4))


class TestReplica(unittest.TestCase):
    """Test handover without importing vLLM or requiring an accelerator."""

    def setUp(self) -> None:
        config = SimpleNamespace(hf_config=SimpleNamespace(hp_recipe={"capacity": 128}))
        self.worker = engine.FlashWorker(vllm_config=SimpleNamespace(model_config=config))
        self.actor = _replica()

    @patch.object(engine, "_FACTORY", _replica)
    def test_republish_with_retained_submodule(self) -> None:
        """A surviving Python reference must not keep a retired parameter's storage alive."""
        for version in range(3):
            with torch.inference_mode():
                self.assertEqual(self.worker.publish(self.actor, version), 4)
            retained = self.worker.hp[0]
            for name, dest in self.worker.hp.named_parameters():
                source = self.actor.get_parameter(name)
                self.assertFalse(dest.is_inference())
                self.assertFalse(dest.requires_grad)
                self.assertTrue(source.requires_grad)
                self.assertNotEqual(source.data_ptr(), dest.data_ptr())
                self.assertTrue(torch.equal(source.view(torch.int16), dest.view(torch.int16)))
            with torch.no_grad():
                self.actor[0].weight.add_(1)
            self.assertFalse(torch.equal(self.actor[0].weight, retained.weight))
            with self.assertRaisesRegex(RuntimeError, "handover"):
                self.worker.publish(self.actor, version + 1)
            expected = self.actor[0].weight.detach().clone()
            self.assertEqual(engine._drop(self.worker), version)
            self.assertEqual(retained.weight.untyped_storage().nbytes(), 0)
            self.assertTrue(torch.equal(self.actor[0].weight, expected))
            with self.assertRaisesRegex(RuntimeError, "handover"):
                self.worker.publish(self.actor, version)

    def test_reject_aliased_storage(self) -> None:
        """A separate module with the same parameter storage is not an independent publication."""
        replica = _replica()
        replica[0].weight = torch.nn.Parameter(self.actor[0].weight.detach())
        with patch.object(engine, "_FACTORY", lambda: replica), self.assertRaisesRegex(RuntimeError, "independent"):
            self.worker.publish(self.actor, 0)
        self.assertEqual(self.worker.version, -1)
