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
"""CPU tests for DS4.1 MXFP8 row conversion."""

import struct
import unittest

from scripts.ds41_engram import decode_rows


class TestEngramDecode(unittest.TestCase):
    """Check block order, BF16 bit patterns and invalid values."""

    def test_block_order(self) -> None:
        elements = bytes([0x38, 0xb8, 0, 0x80]) * 64
        scales = bytes(range(124, 132))
        actual = decode_rows(elements, scales)
        expected = b"".join(struct.pack("<4H", s << 7, 0x8000 | (s << 7), 0, 0x8000) * 8 for s in scales)
        self.assertEqual(actual, expected)

    def test_subnormal_rounding(self) -> None:
        elements = bytes([1, 4, 12, 0x81]) * 64
        self.assertEqual(decode_rows(elements, bytes(8)), struct.pack("<4H", 0, 0, 2, 0x8000) * 64)

    def test_invalid_rows(self) -> None:
        for element, scale in ((127, 127), (255, 127), (56, 255), (126, 254)):
            with self.assertRaises(ValueError):
                decode_rows(bytes([element]) * 256, bytes([scale]) * 8)
        with self.assertRaises(ValueError):
            decode_rows(bytes(255), bytes(8))
