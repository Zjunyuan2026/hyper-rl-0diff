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
"""Bitwise rounding and autograd for the HP decoder's final mHC contraction."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from hyper_parallel.models.deepseek_v41 import modeling_deepseek_v41 as hp

from hyper_rl.unified_execution.modules import shifted_mhc
from hyper_rl.unified_execution.modules.shifted_mhc import bind_final_mhc, ordered_hc_pre, prepare_mhc_decode


class TestDecodeMHC(unittest.TestCase):
    """Only a missing optional API may fall back to the standard schedule."""

    def test_unpatched_wheel(self) -> None:
        """A stock installation remains usable and reports its selected schedule."""
        with patch.object(shifted_mhc, "import_module", return_value=SimpleNamespace()):
            with self.assertLogs(shifted_mhc.__name__, level="WARNING") as messages:
                activate = prepare_mhc_decode([1, 4], 1280, torch.device("cpu"))
        self.assertIs(activate, nullcontext)
        self.assertIn("mhc-decode", messages.output[0])

    def test_decoder_owns_plans(self) -> None:
        """Prepare once per decoder and reuse the returned selector at capture time."""
        device = torch.device("cpu")
        first, second = Mock(), Mock()
        prepare = Mock(side_effect=[first, second])
        module = SimpleNamespace(prepare_mega_mhc_decode=prepare)
        with patch.object(shifted_mhc, "import_module", return_value=module):
            self.assertIs(prepare_mhc_decode([1, 4], 1280, device), first)
            prepare.assert_called_once_with([1, 4], 1280, device)
            self.assertIs(prepare_mhc_decode([1, 4], 1280, device), second)

    def test_broken_patch(self) -> None:
        """A failed schedule build must surface before vLLM starts graph capture."""
        module = SimpleNamespace(prepare_mega_mhc_decode=Mock(side_effect=RuntimeError("task count")))
        with patch.object(shifted_mhc, "import_module", return_value=module):
            with self.assertRaisesRegex(RuntimeError, "task count"):
                prepare_mhc_decode([4], 1280, torch.device("cpu"))


class TestFinalMHC(unittest.TestCase):
    """Keep the training reduction order independent of token count."""

    def test_boundary(self):
        """The original 910B4 reproduction sits one FP32 ULP from the BF16 midpoint."""
        terms = torch.tensor([0.0026739793829619884, 0.1535358428955078, 0.025600114837288857,
                              0.0965103879570961], dtype=torch.float32)
        left, right, third, fourth = terms
        paired = ((left + third) + (right + fourth)).bfloat16()
        self.assertEqual(paired.item(), 0.27734375)
        for size in (1, 2, 3, 135):
            with self.subTest(rows=size):
                states = torch.ones(1, size, 4, 1, dtype=torch.bfloat16)
                mixing = terms.expand(1, size, 4)
                self.assertTrue(ordered_hc_pre(states, mixing).eq(0.279296875).all())

    def test_gradients(self):
        """Gradients flow through all residual streams and coefficients."""
        states = torch.arange(24.).reshape(1, 3, 4, 2).requires_grad_()
        mixing = torch.arange(12.).reshape(1, 3, 4).requires_grad_()
        out = ordered_hc_pre(states, mixing)
        out.sum().backward()
        self.assertTrue(torch.equal(states.grad, mixing.unsqueeze(-1).expand_as(states)))
        self.assertTrue(torch.equal(mixing.grad, states.sum(-1)))

    def test_instance_binding(self):
        """Preserve HP's unbound implementation, original forward body and keyword defaults."""
        original = hp.DeepseekV41Model.forward
        original_pre = hp._hc_pre
        decoder = hp.DeepseekV41Model.__new__(hp.DeepseekV41Model)
        torch.nn.Module.__init__(decoder)
        bind_final_mhc(decoder)
        bound = decoder.forward
        bind_final_mhc(decoder)
        self.assertIs(bound, decoder.forward)
        self.assertIs(bound.__func__.__code__, original.__code__)
        self.assertIs(bound.__func__.__globals__["_hc_pre"], ordered_hc_pre)
        self.assertIs(hp._hc_pre, original_pre)
        self.assertIs(hp.DeepseekV41Model.forward, original)

    def test_incompatible_forward(self):
        with self.assertRaisesRegex(RuntimeError, "_hc_pre"):
            bind_final_mhc(torch.nn.Identity())
