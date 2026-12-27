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
"""Offline checks for the native EP adapter and immutable Engram rows."""
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import torch

from ds41_experts import _device_order, compact_route, route
from ds41_native import DecodeGraph, LayerTrace, LocalExperts, Rows, _causal_indices, _read_pages, _separate_pages
from ds41_native import _check_continuous, _device_rows, _single_query, check_attention_branches
from ds41_native import _validate_decode, native_config, preserve_cache_pages
from ds41_native import _finish_warmup, release_weights, transfer
from ds41_vrun import configure_native_opp


class TestCompactEP(unittest.TestCase):
    def test_profile_chunks_removed_before_variable_prefill(self):
        with torch.device("meta"):
            layers = torch.nn.ModuleList([
                LocalExperts(object(), compact_ep=True, num_experts=384, top_k=6, scoring_func="sqrtsoftplus",
                             shared_experts=torch.nn.Identity(), gate=None, hash_indices_table=None,
                             swiglu_limit=10, routed_scaling_factor=1.5) for _ in range(40)])
        for layer in layers:
            layer.chunk_warmup = True
        sizes = []

        def dispatch(x, ids, local, group, compute, native):
            sizes.append(len(x))
            self.assertTrue(native)
            return x[:, None].expand(-1, ids.shape[1], -1)

        x = torch.arange(1024).float()[:, None]
        layers[0].project = lambda h, r: (h, h.long(), torch.ones_like(h))
        with patch("ds41_experts.compact_route", side_effect=dispatch):
            result = layers[0](x, x)
            self.assertEqual(sizes, [128]*8)
            self.assertEqual(_finish_warmup(layers), 40)
            self.assertFalse(any(layer.chunk_warmup for layer in layers))
            self.assertTrue(torch.equal(layers[0](x[:553], x[:553]), result[:553]))
            self.assertEqual(sizes, [128]*8 + [553])

    def test_hot_owner_stable_order(self):
        keys = torch.arange(128 * 384 + 384, dtype=torch.int32).mul_(131).remainder_(384)
        order, inverse = _device_order(keys, 384)
        self.assertTrue(torch.equal(order, keys.argsort(stable=True)))
        self.assertTrue(torch.equal(order[inverse], torch.arange(len(keys))))

    def test_asymmetric_exchange_and_gradients(self):
        # Four sources, one idle owner, unequal local sequence lengths and repeated destinations.
        peers, local = 4, 3
        barrier = Barrier(peers, timeout=10)
        packets = [None] * peers

        def exchange(out, inp, receive=None, send=None, group=None):
            rank = group.rank()
            packets[rank] = inp.detach().clone().split(send or [local] * peers)
            barrier.wait()
            data = [p[rank] for p in packets]
            self.assertEqual([len(x) for x in data], receive or [local] * peers)
            out.copy_(torch.cat(data))
            barrier.wait()

        def run(rank):
            group = SimpleNamespace(rank=lambda: rank)
            ids = (torch.tensor([7, 2, 4, 0, 1, 8]).repeat(rank + 1, 1) + rank) % 9
            x = torch.arange(len(ids) * 4).float().view(-1, 4).add(1).requires_grad_()
            weights = torch.arange(ids.numel()).float().reshape_as(ids).add(1).requires_grad_()
            coeff = torch.arange(local).float().add(1 + rank * local).requires_grad_()
            layouts = []

            def compute(rows, counts):
                layouts.append((rows.detach().clone(), counts.tolist()))
                return torch.cat([part * c for part, c in zip(rows.split(counts.tolist()), coeff)])

            def check(fn):
                y = fn(x, ids, local, group, compute)
                loss = (y * weights.unsqueeze(-1)).sum()
                return (y, *torch.autograd.grad(loss, (x, weights, coeff)))

            reference = check(route)
            actual = check(compact_route)
            native = compact_route(x.detach(), ids, local, group, compute, native=True)
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
            torch.testing.assert_close(layouts[1], layouts[0], atol=0, rtol=0)
            torch.testing.assert_close(native, x[:, None] * (ids + 1)[..., None], atol=0, rtol=0)
            self.assertEqual(len(layouts[2][0]), len(layouts[0][0]) - local * (peers - 1))

        with patch("ds41_experts.dist.get_world_size", return_value=peers), \
                patch("ds41_experts.dist.all_to_all_single", side_effect=exchange), \
                ThreadPoolExecutor(max_workers=peers) as pool:
            list(pool.map(run, range(peers)))

    def test_device_order_and_ep128_volume(self):
        group = SimpleNamespace(rank=lambda: 73)
        ids = torch.tensor([[221, 220, 219, 1, 2, 383]])
        payloads = []

        def echo(out, inp, *args, **kwargs):
            out.copy_(inp)
            if inp.ndim == 2:
                payloads.append(len(inp))

        with patch("ds41_experts.dist.get_world_size", return_value=128), \
                patch("ds41_experts.dist.all_to_all_single", side_effect=echo), \
                patch("ds41_experts.np.argsort", side_effect=AssertionError("host sort")):
            compact_route(torch.ones(1, 4), ids, 3, group, lambda x, counts: x, native=True)
            self.assertEqual(payloads, [9, 9])
            for bad in (-1, 384, 2**32):
                with self.assertRaises(ValueError):
                    compact_route(torch.ones(1, 4), torch.tensor([[bad]]), 3, group, lambda x, counts: x)


class _Lookup:
    def __init__(self, *args):
        self.rows = []

    def __call__(self, rows):
        self.rows.append(rows.clone())
        return rows.unsqueeze(-1).expand(*rows.shape, 256).contiguous()


class TestNative(unittest.TestCase):
    """Verify the lookup history and the weight lifetime separately from NPU generation."""

    def test_graph_queue_before_npu_init(self):
        with patch.dict(os.environ, TASK_QUEUE_ENABLE="2", RANK="0"), patch("builtins.print") as emit:
            configure_native_opp()
            self.assertEqual(os.environ["TASK_QUEUE_ENABLE"], "2")
            emit.assert_not_called()
            configure_native_opp(moe_graph=True)
            self.assertEqual(os.environ["TASK_QUEUE_ENABLE"], "1")
            emit.assert_called_once()

    @torch.no_grad()
    def test_graph_inputs_and_lifetime(self):
        npu = Mock()
        npu.stream.return_value = nullcontext()
        pool = object()
        graph = DecodeGraph(Mock(), pool, verify=True)
        with torch.device("meta"):
            layer = LocalExperts(None, num_experts=384, top_k=6, scoring_func="sqrtsoftplus",
                                 shared_experts=torch.nn.Identity(), gate=None, hash_indices_table=None,
                                 swiglu_limit=10, routed_scaling_factor=1.5)
        layer.decode_graph = graph
        layer._flash_version = 0
        project = lambda x, y: (x + y,)
        x = torch.ones(1, 3)
        with patch.object(torch, "npu", npu, create=True):
            def replay():
                graph.outputs[0].copy_(project(*graph.inputs)[0])

            handle = npu.NPUGraph.return_value
            handle.replay.side_effect = replay
            graph.run(project, x, x)
            out, = graph.run(project, x, x * 4)
            torch.testing.assert_close(out, x * 5)
            self.assertEqual(graph.replays, 2)
            handle.capture_begin.assert_called_once_with(pool=pool)
            handle.capture_end.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "input changed"):
                graph.run(project, x.double(), x)
            with self.assertRaisesRegex(RuntimeError, "Release captured"):
                transfer(layer, None, 1)
            release_weights(layer)
            handle.reset.assert_called_once()
            self.assertIsNone(layer.decode_graph)
            self.assertIsNone(graph.outputs)

    def test_native_decode_gate(self):
        reports = {n: dict(coverage=[True, True], op_vs_ref=[0.999999, 1.]) for n in (76, 77, 130)}
        layers = {n: {i: [1., 0.997] for i in range(40)} for n in reports}
        _validate_decode(reports, layers)
        for bad in (dict(op_vs_ref=[0.445022, 1.]), dict(op_vs_ref=[1., float("nan")]),
                    dict(coverage=[False, True]), dict(op_vs_ref=[])):
            with self.assertRaisesRegex(RuntimeError, "length=130"):
                _validate_decode({**reports, 130: dict(reports[130], **bad)}, layers)
        with self.assertRaisesRegex(RuntimeError, "length=77"):
            _validate_decode({76: reports[76]}, layers)
        layers[76][39] = [1., 0.69]
        with self.assertRaisesRegex(RuntimeError, "layer=39"):
            _validate_decode(reports, layers)

    def test_short_compressed_attention(self):
        last = _causal_indices(1, 76, 2, 512, torch.device("cpu"))
        full = _causal_indices(76, 76, 2, 512, torch.device("cpu"))
        self.assertTrue(torch.equal(last[0], full[-1]))
        self.assertEqual(last[0, :38].tolist(), list(range(38)))
        self.assertTrue((last[0, 38:] == -1).all())
        self.assertTrue((full[0] == -1).all())
        self.assertEqual(full[1, 0], 0)
        with self.assertRaises(ValueError):
            _causal_indices(1, 513, 1, 512, torch.device("cpu"))
        cache = torch.arange(48).view(3, 8, 1, 2)[:, :4]
        rows = _read_pages(cache, torch.tensor([[2, 0]]), 6)
        self.assertEqual(rows.flatten().tolist(), list(range(32, 40)) + [0, 1, 2, 3])
        table = torch.tensor([[-1, 2, 0]])
        self.assertTrue(torch.equal(_read_pages(cache, table, 10, 6), rows[2:]))
        self.assertTrue(torch.equal(_read_pages(cache, table, 8, 4), rows[:4]))
        with self.assertRaises(ValueError):
            _read_pages(cache, table, 10, 3)
        with self.assertRaises(ValueError):
            _read_pages(cache, table, 10, 10)

    def test_device_attention_probe(self):
        cache = torch.arange(48).reshape(3, 8, 1, 2)[:, :4]
        table = torch.tensor([[-1, 2, 0]], dtype=torch.int32)
        self.assertTrue(torch.equal(_device_rows(cache, table, 6, 10), _read_pages(cache, table, 10, 6)))
        with self.assertRaises(ValueError):
            _device_rows(cache, table, 3, 6)
        q = torch.zeros(1, 2, 2, dtype=torch.bfloat16)
        q[0, 1, 0] = 2
        raw, cmp = torch.eye(2).chunk(2)
        output = _single_query(q, raw, cmp, torch.tensor([0., 1.]), 0.5)
        self.assertEqual(output.dtype, q.dtype)
        expected = torch.tensor([[[0., 0., 0.], [1., 0., 1.]]]).softmax(-1)[:, :, :2]
        self.assertTrue(torch.equal(output, expected.to(q.dtype)))
        with self.assertRaises(ValueError):
            _single_query(q.expand(2, -1, -1), raw, cmp, torch.zeros(2), 1.)

    def test_attention_preflight(self):
        check = Mock()
        module = "hyper_rl.unified_execution.ops.attention.paged_sparse_mla"
        device = torch.device("cpu")
        replacement = SimpleNamespace(PagedSparseMLA=check)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {module: replacement}):
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(dict(num_attention_heads=64, compress_ratios=[0, 2, 1, 2])))
            with patch("builtins.print") as emit:
                check_attention_branches(path.parent, device, 1)
                self.assertEqual(emit.call_count, 2)
                self.assertEqual(check.call_args_list, [call(device, 64, (1,)), call(device, 64, (2,))])
                check.side_effect = RuntimeError("invisible branch")
                with self.assertRaisesRegex(RuntimeError, "invisible branch"):
                    check_attention_branches(path.parent, device, 1)
                self.assertEqual(emit.call_count, 2)

    def test_continuous_gradient_marker(self):
        def last_query(q, raw, compressed, ids, sink, scale, ratio, *args):
            keys = raw[0, 0, -128:].float()
            if ratio:
                keys = torch.cat((keys, compressed[0, ids[0, -1]].float()))
            scores = q[0, :, -1].float() @ keys.T * scale
            probs = torch.cat((scores, sink[:, None]), dim=-1).softmax(-1)
            return (probs[:, :-1] @ keys)[None, None].bfloat16()

        for ratio in (0, 1, 2):
            _check_continuous(last_query, "cpu", 4, ratio)
        with self.assertRaises(AssertionError):
            _check_continuous(lambda *args: torch.zeros(1, 1, 4, 512), "cpu", 4, 2)

    def test_cache_probe_preserves_or_removes_stride(self):
        class Plane(torch.nn.Module):
            def bind_kv_cache(self, view):
                self.kv_cache = [view]

        model = torch.nn.Module()
        model.long_kv_cache = Plane()
        model.swa_cache_layer = Plane()
        slab = torch.ones(8, 128, 1, 4)
        model.long_kv_cache.bind_kv_cache(slab[:, :64])
        model.swa_cache_layer.bind_kv_cache(slab)
        self.assertEqual(_separate_pages(model, compact=False, all_layers=False), 1)
        private = model.long_kv_cache.kv_cache[0]
        self.assertEqual(private.stride(), slab.stride())
        self.assertEqual(private.shape, (8, 64, 1, 4))
        self.assertNotEqual(private.data_ptr(), slab.data_ptr())
        self.assertIs(model.swa_cache_layer.kv_cache[0], slab)
        self.assertEqual(_separate_pages(model, compact=True, all_layers=True), 2)
        self.assertTrue(model.long_kv_cache.kv_cache[0].is_contiguous())
        self.assertNotEqual(model.swa_cache_layer.kv_cache[0].data_ptr(), slab.data_ptr())

    def test_page_geometry(self):
        class Builder:
            def __init__(self, kv_cache_spec, layer_names, vllm_config, device, *, enabled):
                self.page = vllm_config.cache_config.block_size
                self.options = (device, enabled)

        preserve_cache_pages(Builder)
        preserve_cache_pages(Builder)
        for name, spec, configured, expected in [
                ("deepseek_v41", 128, 16, 128), ("deepseek_v41", 128, 128, 128),
                ("deepseek_v41", 16, 128, 128), ("other", 128, 16, 16)]:
            cfg = SimpleNamespace(cache_config=SimpleNamespace(block_size=configured))
            layout = SimpleNamespace(block_size=spec, model_version=name)
            result = Builder(layout, [], cfg, "npu", enabled=True)
            self.assertEqual(result.page, expected)
            self.assertEqual(result.options, ("npu", True))
            self.assertEqual(cfg.cache_config.block_size, configured)
            self.assertEqual(layout.block_size, spec)

    def test_native_opp_order(self):
        with patch.dict(os.environ, {"ASCEND_CUSTOM_OPP_PATH": "train:multi"}):
            configure_native_opp()
            configure_native_opp()
            train, multi, vendor = os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":")
            self.assertEqual((train, multi), ("train", "multi"))
            self.assertTrue(vendor.endswith("/_cann_ops_custom/vendors/custom_transformer"))

    def test_isolated_paged_probe(self):
        train = "/tmp/train_smla_v1/opp/vendors/custom_transformer"
        with patch.dict(os.environ, {"ASCEND_CUSTOM_OPP_PATH": train + ":multi",
                                     "LD_LIBRARY_PATH": "base:" + train + "/op_api/lib"}):
            configure_native_opp(isolate=True)
            multi, vendor = os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":")
            self.assertEqual(multi, "multi")
            self.assertTrue(vendor.endswith("/_cann_ops_custom/vendors/custom_transformer"))
            self.assertEqual(os.environ["LD_LIBRARY_PATH"], "base")

    def test_routing_bias_only_affects_selection(self):
        gate = torch.nn.Linear(1, 384, bias=False)
        with torch.no_grad():
            gate.weight.copy_(torch.linspace(-2, 2, 384)[:, None])
        gate.e_score_correction_bias = torch.zeros(384)
        gate.e_score_correction_bias[0] = 4
        group = object()
        with torch.device("meta"):
            experts = LocalExperts(group, num_experts=384, top_k=6, scoring_func="sqrtsoftplus",
                                   shared_experts=torch.nn.Identity(), gate=gate, hash_indices_table=None,
                                   swiglu_limit=10, routed_scaling_factor=1.5)

        def exchange(hidden, ids, local, peers, compute):
            self.assertIs(peers, group)
            self.assertEqual(local, 3)
            self.assertEqual(ids.tolist(), [[0, 383, 382, 381, 380, 379]])
            return ids.float().unsqueeze(-1)

        with patch("ds41_experts.route", side_effect=exchange):
            x = torch.ones(1, 1)
            output = experts(x, x)
        selected = torch.tensor([0, 383, 382, 381, 380, 379])
        uncorrected = torch.log1p(gate.weight[selected, 0].exp()).sqrt()
        expected = 1 + 1.5 * (selected * uncorrected).sum() / uncorrected.sum()
        torch.testing.assert_close(output.squeeze(), expected)

    def test_republish_grouped_projection(self):
        key = "model.layers.0.self_attn.wo_a.weight"
        model = torch.nn.Module()
        source = torch.arange(24).reshape(6, 4).float()
        param = torch.nn.Parameter(torch.empty_like(source))
        with patch.object(model, "named_parameters", return_value=[(key, param)]), \
                patch("ds41_native.sources", return_value={key: source}):
            transfer(model, None, 0)
            self.assertTrue(torch.equal(param, source))
            param.data = param.view(2, 3, 4).transpose(1, 2).contiguous()
            release_weights(model)
            source.add_(100)
            transfer(model, None, 1)
            self.assertTrue(torch.equal(param, torch.stack([source[:3].T, source[3:].T])))
            self.assertNotEqual(param.data_ptr(), source.data_ptr())
            with patch("ds41_native.sources", return_value={key: source.view(4, 6)}):
                with self.assertRaisesRegex(RuntimeError, "Native shape"):
                    transfer(model, None, 2)

    def test_miles_config(self):
        flat = dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"], dtype="bfloat16",
                    rope_scaling={"factor": 16, "rope_type": "yarn"}, max_position_embeddings=1048576,
                    num_hidden_layers=40, n_routed_experts=384, engram_layer_ids=[1, 14])
        native = native_config(flat)
        self.assertEqual(native["architectures"], flat["architectures"])
        self.assertNotIn("rope_scaling", native)
        for key in ("max_position_embeddings", "rope_scaling", "engram_layer_ids", "n_routed_experts"):
            self.assertEqual(native["text_config"][key], flat[key])
        with self.assertRaises(ValueError):
            native_config(dict(flat, num_hidden_layers=10))

    def test_decode_matches_prefill(self):
        assets = dict(token_map=list(range(50)), pad_token_id=2, primes=[[[13] * 8] * 3],
                      multipliers=[[1, 3, 5, 7]], layer_ids=[1])
        with tempfile.TemporaryDirectory() as tmp, patch("ds41_storage.FrozenRows", _Lookup):
            meta = Path(tmp)
            (meta / "engram_released.json").write_text(json.dumps(assets), encoding="utf-8")
            obj = Rows(meta, meta)
            ids = torch.tensor([0, 4, 22, 23, 7, 3])
            positions = torch.arange(6)
            all_rows = obj.prepare(ids, positions)[0][1]
            first = obj.prepare(ids[:4], positions[:4])[0][1]
            second = obj.prepare(ids[4:5], positions[4:5])[0][1]
            third = obj.prepare(ids[5:], positions[5:])[0][1]
            self.assertTrue(torch.equal(torch.cat([first, second, third]), all_rows))
            self.assertEqual(all_rows[0, 0].item(), 6)
            self.assertEqual(all_rows[3, 16 * 256].item(), 16*13 + ((23 ^ (22*3) ^ (4*5)) % 13))

    def test_native_republication(self):
        model = torch.nn.Linear(3, 4, bias=False)
        source = torch.arange(12).float().reshape(4, 3)
        with patch("ds41_native.sources", return_value={"weight": source.chunk(2)}):
            transfer(model, None, 0)
            self.assertTrue(torch.equal(model.weight, source))
            self.assertEqual(release_weights(model), 0)
            self.assertEqual(model.weight.numel(), 0)
            source.add_(1)
            transfer(model, None, 1)
            self.assertTrue(torch.equal(model.weight, source))
            self.assertNotEqual(model.weight.data_ptr(), source.data_ptr())
            self.assertEqual(release_weights(model), 1)

    def test_compare_matching_positions(self):
        class Attention(torch.nn.Module):
            def forward(self, positions, x):
                return x

        def wrapper(attention):
            layer = SimpleNamespace(self_attn=attention, mlp=torch.nn.Identity())
            return SimpleNamespace(model=SimpleNamespace(layers=[layer]))

        a, b = wrapper(Attention()), wrapper(torch.nn.Identity())
        trace = LayerTrace()
        trace.attach(a, native=True)
        x = torch.eye(6)
        with torch.inference_mode():
            for size in (2, 3):
                trace.start(size)
                for part in (x[:size], x[size:size+1], x[size+1:size+2]):
                    layer = a.model.layers[0]
                    layer.mlp(layer.self_attn(None, part))
        trace.attach(b, native=False)
        layer = b.model.layers[0]
        layer.mlp(layer.self_attn(x[None]))
        with patch("builtins.print") as emit:
            trace.finish(2)
        self.assertFalse(trace.handles or trace.values)
        self.assertEqual(emit.call_count, 2)
        for i, event in enumerate(emit.call_args_list):
            data = json.loads(event.args[1])
            self.assertEqual(data["position"], i)
            self.assertEqual(data["input_output"], {"0.mlp": [1, 1], "0.self_attn": [1, 1]})
