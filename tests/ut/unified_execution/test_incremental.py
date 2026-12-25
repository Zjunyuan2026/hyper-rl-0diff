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
"""CPU checks for incremental DS4.1 request geometry and state ownership."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from hyper_rl.unified_execution.models.deepseek_v41.incremental import DecodeBatch, PairState, QueryBatch
from hyper_rl.unified_execution.models.deepseek_v41.rollout import incremental_config, reload_incremental_weights


class TestIncremental(unittest.TestCase):
    """Exercise page boundaries, incomplete pairs, and reused prefixes."""

    def test_decode_padding_and_pairs(self):
        """Inactive rows may contain stale positions, pages and slots. Preserve the null block."""
        lengths = torch.tensor([128, 129, 0, 0])
        positions = torch.tensor([127, 128, 5000, 128])
        batch = DecodeBatch(lengths, positions, 1152)
        self.assertEqual(batch.pairs.rows.tolist(), [4, 0, 5, 1, 6, 2, 7, 3])
        pages = torch.arange(4 * 128).reshape(4, 128).int()
        untouched = pages[0].clone()
        table = torch.tensor([[1, 0], [2, 3], [9999, 9999], [1, 2]])
        tokens, valid = batch.engram(pages, table, torch.tensor([17, 18, 19, 20]), 2)
        self.assertEqual(tokens[:2].tolist(), [[253, 254, 17], [382, 383, 18]])
        self.assertEqual(valid.tolist(), [[True] * 3] * 2 + [[False] * 3] * 2)
        self.assertTrue(torch.equal(pages[0], untouched))
        state = torch.full((3, 4, 1, 8), 23.)
        pair = PairState(batch, state, torch.tensor([2, 1, 0, 0]))
        rotary = torch.ones(1, 4, 4)
        saved, _ = pair.embeddings((rotary, -rotary))
        self.assertTrue(saved.eq(23).all())
        x = torch.arange(32).view(1, 4, 8).float()
        gathered = pair.projections(x)
        self.assertTrue(torch.equal(gathered[:, :4], x))
        self.assertTrue(gathered[:, 4:].eq(23).all())
        self.assertTrue(torch.equal(state[1, 0, 0], x[0, 1]))
        self.assertTrue(state[1, 2, 0, :4].eq(-1).all())
        self.assertTrue(state[[0, 2]].eq(23).all())

    def test_idle_decode(self):
        """A DP dummy can report a positive length without owning any slot."""
        lengths = torch.tensor([1, 0, 0, 0])
        pages = torch.full((3, 128), 7, dtype=torch.int32)
        batch = DecodeBatch(lengths, torch.zeros(4, dtype=torch.long), 1152, swa_slots=torch.full((4,), -1))
        self.assertFalse(batch.live.any())
        self.assertFalse(batch.pending_mask.any())
        self.assertEqual(lengths.tolist(), [1, 0, 0, 0])
        _, valid = batch.engram(pages, torch.tensor([[1], [2], [1], [2]]), torch.arange(4), 2)
        self.assertFalse(valid.any())
        self.assertTrue(pages.eq(7).all())
        slots = torch.tensor([128, 257, -1, -1])
        real = DecodeBatch(lengths, torch.zeros(4, dtype=torch.long), 1152, swa_slots=slots)
        self.assertEqual(real.live.tolist(), [True, False, False, False])
        self.assertTrue(real.pending_mask[0].all())
        with self.assertRaisesRegex(ValueError, "SWA slot"):
            DecodeBatch(lengths, torch.arange(4), 1152, swa_slots=slots[:1])

    def test_invalid_decode_size(self):
        """The graph input contains exactly one token per physical request row."""
        with self.assertRaisesRegex(ValueError, "one device length"):
            DecodeBatch(torch.tensor([5]), torch.tensor([0, 1]), 1152)

    def test_private_pairs(self):
        """Match full-document pairs and first-token positions across odd page seams."""
        projections = torch.arange(131 * 8).view(1, 131, 8).bfloat16()
        cos = torch.arange(131 * 4).view(1, 131, 4).float()
        state = torch.full((3, 32, 1, 8), torch.nan)
        chunks = [0, 1, 2, 31, 63, 127, 128, 131]
        complete, positions, emitted = [], [], []
        for start, end in zip(chunks, chunks[1:]):
            batch = QueryBatch(torch.tensor([0, end - start]), torch.tensor([end]), torch.arange(start, end), 131)
            ring = PairState(batch, state, torch.tensor([2]))
            rotary = ring.embeddings((cos[:, start:end], -cos[:, start:end]))
            self.assertTrue(torch.equal(rotary[0], -rotary[1]))
            positions.append(rotary[0])
            data = ring.projections(projections[:, start:end])
            rows, _ = batch.pairs.indices(data.device)
            complete.append(data.index_select(1, rows))
            emitted.extend(batch.positions[rows[1::2]].tolist())
        self.assertEqual(emitted, list(range(1, 131, 2)))
        self.assertTrue(torch.equal(torch.cat(complete, dim=1), projections[:, :130]))
        self.assertTrue(torch.equal(torch.cat(positions, dim=1), cos[:, :130:2]))

    def test_mixed_pairs_reorder(self):
        """Interleave fresh prefill, prior odd states and an unfinished decode, then reorder."""
        state = torch.full((8, 32, 1, 4), torch.nan)

        def run(offsets, lengths, positions, slots, values):
            batch = QueryBatch(torch.tensor(offsets), torch.tensor(lengths), torch.tensor(positions), 32)
            ring = PairState(batch, state, torch.tensor(slots))
            inputs = torch.tensor(values).float()[None, :, None].expand(-1, -1, 4)
            cos, sin = ring.embeddings((inputs + 10, inputs + 20))
            projected = ring.projections(inputs.bfloat16())[0, batch.pairs.rows, 0]
            self.assertEqual(cos.flatten().view(-1, 4)[:, 0].tolist(), (projected[::2] + 10).tolist())
            self.assertEqual(sin.flatten().view(-1, 4)[:, 0].tolist(), (projected[::2] + 20).tolist())
            return projected.tolist()

        self.assertEqual(run([0, 1, 4], [1, 3], [0, 0, 1, 2], [3, 2], [1, 7, 8, 9]), [7, 8])
        self.assertEqual(run([0, 2, 3, 4], [5, 1, 2], [3, 4, 0, 1], [2, 6, 3], [10, 11, 5, 2]),
                         [9, 10, 1, 2])
        self.assertEqual(run([0, 1, 2], [2, 6], [1, 5], [6, 2], [6, 12]), [5, 6, 11, 12])

    def test_shared_prefix_lookback(self):
        """A new branch may read shared pages but only write its own suffix."""
        pages = torch.full((6, 4), -1, dtype=torch.int32)
        table = torch.tensor([[3, 1, 5], [3, 4, 2]], dtype=torch.int32)
        batch = QueryBatch(torch.tensor([0, 6]), torch.tensor([6]), torch.arange(6), 12)
        tokens, valid = batch.engram(pages, table[:1], torch.arange(6), 2)
        self.assertEqual(valid[:2].tolist(), [[False, False, True], [False, True, True]])
        self.assertEqual(tokens[3].tolist(), [1, 2, 3])
        batch = QueryBatch(torch.tensor([0, 1, 3]), torch.tensor([7, 6]), torch.tensor([6, 4, 5]), 12)
        tokens, valid = batch.engram(pages, table, torch.tensor([6, 99, 98]), 2)
        self.assertTrue(valid.all())
        self.assertEqual(tokens.tolist(), [[4, 5, 6], [2, 3, 99], [3, 99, 98]])

    def test_ragged_index_selection(self):
        """Gather only the logical pages and return the right HP selection to each live row."""
        batch = QueryBatch(torch.tensor([0, 1, 3, 7]), torch.tensor([4, 2, 7]),
                           torch.tensor([3, 0, 1, 3, 4, 5, 6]), 8)
        pages = torch.arange(8 * 6).view(8, 2, 1, 3)[..., :1]
        table = torch.tensor([[2, 7, -1, -1], [5, -1, -1, -1], [4, 0, 6, 1]])
        query = torch.arange(7).view(1, 7, 1, 1)
        weights = query.squeeze(-1) + 10

        def select(q, k, w, *args):
            self.assertTrue(torch.equal(q.squeeze(-1) + 10, w))
            self.assertEqual(q[0, 0].item(), 0)
            self.assertEqual(q[1].flatten().tolist(), [3, 4, 5, 6])
            self.assertEqual(k[0, :4, 0].tolist(), [12, 15, 42, 45])
            self.assertEqual(k[1, :, 0].tolist(), [24, 27, 0, 3, 36, 39, 6])
            upper = args[-1]
            self.assertEqual(upper[0, 0].item(), 4)
            self.assertEqual(upper[1].tolist(), [4, 5, 6, 7])
            return upper.int().unsqueeze(-1) - torch.tensor([3, 2, 1], dtype=torch.int32), None

        out = batch.index_select(select, pages, table, query, weights, 1, 3)
        self.assertEqual(out.tolist(), [[[1, 2, 3], [0, -1, -1], [0, 1, -1],
                                         [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]]])

    def test_invalid_geometry(self):
        """A padded or invalid query row must never acquire another request's history."""
        for offsets, lengths in [([0, 1, 1], [3, 1]), ([0, 3], [2]), ([0, 1], [5]), ([0, 1, 2], [2])]:
            with self.assertRaisesRegex(ValueError, "DS4.1"):
                QueryBatch(torch.tensor(offsets), torch.tensor(lengths), torch.arange(offsets[-1]), 4)

    def test_backend_contract(self):
        """Never use the incremental scheduler with the reference Actor's core."""
        with self.assertRaisesRegex(ValueError, "ascend_paged_bf16"):
            incremental_config({"attention_backend": "native"})

    def test_publication_requires_prefix_eviction(self):
        """Failed eviction leaves the live worker and its old prefix entries together."""
        engine = Mock()
        engine.reset_prefix_cache.return_value = False
        actor = SimpleNamespace(unified_attention_backend="ascend_paged_bf16", state_dict=lambda: {"w": 1})
        with self.assertRaisesRegex(RuntimeError, "evict"):
            reload_incremental_weights(engine, actor)
        engine.apply_model.assert_not_called()

    def test_publication_checks_worker_result(self):
        """Only a complete load on the incremental replica can finish publication."""
        engine = Mock()
        engine.reset_prefix_cache.return_value = True
        actor = SimpleNamespace(unified_attention_backend="ascend_paged_bf16", unified_fusion_backend="ascend_bf16",
                                unified_indexer_backend="native", unified_swa_backend="aligned",
                                state_dict=lambda: {"w": 1})
        worker = Mock()
        engine.apply_model.side_effect = lambda load: [load(worker)]
        worker.hp.unified_indexer_backend = "cann"
        with self.assertRaisesRegex(ValueError, "indexer backend"):
            reload_incremental_weights(engine, actor)
        worker.load_weights.assert_not_called()
        worker.hp.unified_indexer_backend = "native"
        worker.hp.unified_fusion_backend = "native"
        with self.assertRaisesRegex(ValueError, "fusion backend"):
            reload_incremental_weights(engine, actor)
        worker.load_weights.assert_not_called()
        worker.hp.unified_fusion_backend = "ascend_bf16"
        worker.hp.unified_swa_backend = "explicit"
        with self.assertRaisesRegex(ValueError, "SWA backend"):
            reload_incremental_weights(engine, actor)
        worker.load_weights.assert_not_called()
        worker.hp.unified_swa_backend = "aligned"
        worker.load_weights.return_value = set()
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            reload_incremental_weights(engine, actor)
        worker.load_weights.return_value = {"hp.w"}
        reload_incremental_weights(engine, actor)
        self.assertTrue(worker.load_weights.call_args.kwargs["prefix_reset"])
