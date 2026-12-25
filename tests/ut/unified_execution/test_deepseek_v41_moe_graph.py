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
"""CPU coverage of EP=1 graph admission, fixed buffers and publication safeguards."""

import unittest
from collections import Counter
from contextlib import nullcontext
from unittest.mock import Mock

import torch

from hyper_rl.unified_execution.models.deepseek_v41.rollout import incremental_config
from hyper_rl.unified_execution.vllm.moe.schedule import DPSchedule
from hyper_rl.unified_execution.models.deepseek_v41.moe_graph import MoEGraph, graph_sizes


class TestMoEGraph(unittest.TestCase):
    """Graph capture itself is tested on NPU. Use aliasing CPU buffers to check replay ownership."""

    def setUp(self):
        self.graph = MoEGraph.__new__(MoEGraph)
        graph = self.graph
        graph._layer = torch.nn.Linear(3, 3, bias=False).eval()
        graph._original = Mock(return_value=torch.ones(1, 1, 3))
        graph._sizes = (1, 4)
        graph._pad = True
        graph._buffers = {n: torch.ones(1, n, 3) for n in graph._sizes}
        graph._contexts = {n: object() for n in graph._sizes}
        graph._override = nullcontext
        graph._wrapper = Mock(side_effect=lambda x: x)
        graph._outputs = dict(graph._buffers)
        graph._invalidated = False
        graph.stats = Counter()
        graph._addresses = graph._storage()

    def test_sizes(self):
        """Require positive unique integer graph sizes and explicit padding."""
        self.assertEqual(graph_sizes([4, 1], True), (1, 4))
        self.assertEqual(graph_sizes((), False), ())
        for sizes in ([True], [-1], [1, 1], [1.0], "12", [0], None):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                graph_sizes(sizes, False)
        for sizes, pad in (([], True), ([1], 1)):
            with self.assertRaises(ValueError):
                graph_sizes(sizes, pad)
        with self.assertRaisesRegex(ValueError, "fusion_backend"):
            incremental_config({"attention_backend": "ascend_paged_bf16"}, moe_graph_sizes=(1,))

    @torch.no_grad()
    def test_replay_ownership(self):
        """Padded rows are cleared and a subsequent replay cannot overwrite earlier live rows."""
        x = torch.full((1, 3, 3), 2.)
        result = self.graph.forward(x, input_ids=torch.arange(3)[None])
        self.assertEqual(self.graph._buffers[4][:, 3].count_nonzero().item(), 0)
        self.graph.forward(torch.zeros(1, 4, 3))
        self.assertTrue(torch.equal(result, x))
        self.assertEqual(self.graph.stats, Counter(replays=2, padded=1, padding_rows=1))
        self.graph._original.assert_not_called()

    @torch.no_grad()
    def test_common_dp_bucket(self):
        """A single decode follows the remote prefill bucket, including a shared eager fallback."""
        graph = self.graph
        graph.schedule = DPSchedule(5, torch.device("cpu"))
        x = torch.ones(1, 1, 3)
        for extent in (3, 4):
            graph.schedule.prepare(1, extent)
            self.assertTrue(torch.equal(graph.forward(x), x))
            self.assertIs(graph._wrapper.call_args.args[0], graph._buffers[4])
        graph.schedule.prepare(1, 5)
        graph.forward(x)
        graph._original.assert_called_once_with(x, input_ids=None)
        self.assertEqual(graph.stats, Counter(replays=2, padded=2, padding_rows=6, eager=1))

    @torch.no_grad()
    def test_eager_preserves_arguments(self):
        """Unsupported sizes or router metadata must run HP with their original semantics."""
        self.graph._pad = False
        for n in (2, 5):
            self.graph.forward(torch.ones(1, n, 3))
        x = torch.ones(1, 4, 3)
        mask = torch.ones(1, 4, dtype=torch.bool)
        self.graph.forward(x, router_token_mask=mask)
        self.graph._original.assert_called_with(x, input_ids=None, router_token_mask=mask)
        self.assertEqual(self.graph.stats["eager"], 3)
        self.graph._wrapper.assert_not_called()

    def test_guards(self):
        """Reject invalid activation inputs, recapture and replaced parameter storage."""
        x = torch.ones(1, 4, 3)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            self.graph.forward(x)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "input"):
                self.graph.forward(x.double())
            with self.assertRaisesRegex(RuntimeError, "recapture"):
                self.graph._capture(x)
            self.graph._layer.weight.add_(1)
            self.graph.validate_storage()
            self.graph._layer.weight = torch.nn.Parameter(self.graph._layer.weight.clone())
            with self.assertRaisesRegex(RuntimeError, "storage changed"):
                self.graph.validate_storage()
            with self.assertRaisesRegex(RuntimeError, "storage changed"):
                self.graph.forward(x)
