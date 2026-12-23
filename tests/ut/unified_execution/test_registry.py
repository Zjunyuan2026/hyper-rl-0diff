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
"""Discovery, runtime isolation and compatibility for the shared model registry."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from hyper_rl.unified_execution.models import get_model_family, model_families
from hyper_rl.unified_execution.models.registry import _index
from hyper_rl.unified_execution.patches import SERIES
from hyper_rl.unified_execution.vllm import entrypoints


class TestRegistry(unittest.TestCase):
    """The model catalog may be read before Torch, HP or vLLM is installed."""

    def test_only_registration_modules(self) -> None:
        """A clean interpreter with no site packages can discover all built-in families."""
        root = Path(__file__).resolve().parents[3]
        program = """
import sys
from hyper_rl.unified_execution.models import model_families
names = {x.model_type for x in model_families(include_in_process=True)}
assert {"qwen3", "qwen3_moe", "deepseek_v41"} <= names
assert not {"torch", "hyper_parallel", "vllm", "torch_npu"}.intersection(sys.modules)
"""
        subprocess.run([sys.executable, "-S", "-c", program], cwd=root, check=True)

    def test_collisions(self) -> None:
        """Registration order cannot choose between duplicate model types or worker names."""
        family = get_model_family("qwen3")
        with self.assertRaisesRegex(ValueError, "model type"):
            _index((family, replace(family, vllm_architecture="Other")))
        with self.assertRaisesRegex(ValueError, "architecture"):
            _index((family, replace(family, model_type="other")))

    def test_distributed_entrypoints(self) -> None:
        """The plugin resolves only the requested distributed worker."""
        direct = get_model_family("deepseek_v41")
        with patch.object(entrypoints, "resolve_runtime_symbol") as resolve:
            with self.assertRaises(AttributeError):
                getattr(entrypoints, direct.vllm_architecture)
            resolve.assert_not_called()
            for family in model_families():
                self.assertIs(getattr(entrypoints, family.vllm_architecture), resolve.return_value)
                resolve.assert_called_once_with(family.rollout_target)
                resolve.reset_mock()

    def test_patch_series(self) -> None:
        """Every patch has a build target. The alternative training patches must stay exclusive."""
        folder = Path(__file__).resolve().parents[3] / "hyper_rl" / "unified_execution" / "patches"
        indexed = {p.resolve() for series in SERIES.values() for p in series.paths()}
        self.assertEqual(indexed, {p.resolve() for p in folder.rglob("*.patch")})
        self.assertTrue(set(SERIES["train-explicit"].paths()).isdisjoint(SERIES["train-aligned"].paths()))
        self.assertEqual(SERIES["paged-explicit"].paths(), SERIES["paged-aligned"].paths()[:-1])

    def test_direct_target(self) -> None:
        """The direct-engine class can be resolved separately from the vLLM plugin."""
        from hyper_rl.unified_execution.models import resolve_runtime_symbol
        from hyper_rl.unified_execution.models.deepseek_v41.rollout import HyperParallelDeepseekV41ForCausalLM

        family = get_model_family("deepseek_v41")
        self.assertIs(resolve_runtime_symbol(family.rollout_target), HyperParallelDeepseekV41ForCausalLM)
