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
"""CPU validation of shared expert ownership and router input contracts."""

import unittest
from unittest.mock import Mock

import torch

from hyper_rl.unified_execution.ops.moe.routing import ExpertLayout, run_experts


class TestRouting(unittest.TestCase):
    """Keep scheduler-dependent source semantics while sharing expert arithmetic inputs."""

    def test_ownership(self) -> None:
        """All ranks cover a contiguous global table exactly once."""
        table = torch.randn(16, 12, 5)
        layouts = [ExpertLayout(16, 6, 5, 6, 8, rank) for rank in range(8)]
        shards = [layout.shard("gate_up", table) for layout in layouts]
        self.assertTrue(torch.equal(torch.cat(shards), table))
        self.assertEqual([x.first for x in layouts], list(range(0, 16, 2)))
        for size, rank in ((3, 0), (2, 2), (0, 0), (2, -1)):
            with self.assertRaisesRegex(ValueError, "layout"):
                ExpertLayout(16, 6, 5, 6, size, rank)
        group = Mock()
        group.size.return_value = 8
        group.rank.return_value = 2
        layouts[2].check_group(group)
        with self.assertRaisesRegex(ValueError, "group"):
            layouts[3].check_group(group)

    def test_independent_empty_source(self) -> None:
        """An empty local source still calls the backend to serve peers."""
        kernel = Mock(layout=ExpertLayout(8, 2, 5, 6, 2, 0), limit=None)
        states = torch.empty(0, 5)
        ids = torch.empty(1, 0, 2, dtype=torch.long)
        weights = torch.empty(1, 0, 2, dtype=torch.bfloat16)
        run_experts(kernel, None, states, ids, weights)
        kernel.assert_called_once()
        _, _, actual_ids, actual_weights, mask = kernel.call_args.args
        self.assertIsNone(mask)
        self.assertEqual(actual_ids.shape, (0, 2))
        self.assertEqual(actual_ids.dtype, torch.int32)
        self.assertEqual(actual_weights.dtype, weights.dtype)
        with self.assertRaisesRegex(ValueError, "mask"):
            run_experts(kernel, None, states, ids, weights, torch.empty(0, dtype=torch.bool))

    def test_masked_tiles(self) -> None:
        """Allow a non-DS TopK and preserve masks, probabilities and router order across tiles."""
        kernel = Mock(layout=ExpertLayout(8, 2, 5, 6, 2, 0), limit=2)
        kernel.side_effect = lambda layer, x, ids, w, mask: x
        states = torch.randn(5, 5)
        ids = torch.arange(10).remainder(8).view(1, 5, 2)
        weights = torch.randn(1, 5, 2, dtype=torch.bfloat16)
        active = torch.arange(5) < 4
        out = run_experts(kernel, None, states, ids, weights, active)
        self.assertTrue(torch.equal(out, states))
        self.assertEqual([len(call.args[1]) for call in kernel.call_args_list], [2, 2, 1])
        for index, expected in ((2, ids[0].int()), (3, weights[0].float()), (4, active)):
            actual = torch.cat([call.args[index] for call in kernel.call_args_list])
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(torch.equal(actual, expected))
        for mask in (None, active[:-1], active.int()):
            with self.assertRaisesRegex(ValueError, "boolean mask"):
                run_experts(kernel, None, states, ids, weights, mask)
