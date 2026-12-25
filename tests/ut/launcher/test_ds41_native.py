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
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from ds41_native import Rows, native_config, release_weights, transfer


class _Lookup:
    def __init__(self, *args):
        self.rows = []

    def __call__(self, rows):
        self.rows.append(rows.clone())
        return rows.unsqueeze(-1).expand(*rows.shape, 256).contiguous()


class TestNative(unittest.TestCase):
    """Verify the lookup history and the weight lifetime separately from NPU generation."""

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
