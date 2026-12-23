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
"""Lazy model identities; implementations remain owned by HyperParallel/HF."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


def resolve_runtime_symbol(target: str) -> object:
    """Load a declared class or factory only when its runtime needs it."""
    module, name = target.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


@dataclass(frozen=True)
class ModelFamily:
    """Describe existing model classes without implementing another forward."""

    model_type: str
    vllm_architecture: str
    rollout_module: str
    execution_targets: dict[str, str]
    builder_target: str
    gqa_factory: str | None
    row_projections: tuple[str, ...]
    attention_attribute: str = "self_attn"
    attention_output: str = "o_proj"
    in_process_only: bool = False
    expert_paths: Callable[[Any], Iterable[str]] | None = None
    expert_weight_suffix: str | None = None

    @property
    def rollout_target(self) -> str:
        """Return the worker class path without importing its runtime."""
        return f"{self.rollout_module}.{self.vllm_architecture}"

    @property
    def moe(self) -> bool:
        """A routed-expert model must declare its authoritative HP router."""
        return "moe_block" in self.execution_targets

    def execution_types(self) -> dict[str, type]:
        """Load authoritative forward owners only in a model execution process."""
        return {role: resolve_runtime_symbol(target) for role, target in self.execution_targets.items()}


def _index(families: Iterable[ModelFamily]) -> dict[str, ModelFamily]:
    result = {}
    architectures = set()
    for family in families:
        if not isinstance(family, ModelFamily):
            raise TypeError("Expected ModelFamily in FAMILIES")
        if family.model_type in result:
            raise ValueError(f"Duplicate unified model type {family.model_type}")
        if family.vllm_architecture in architectures:
            raise ValueError(f"Duplicate vLLM architecture {family.vllm_architecture}")
        architectures.add(family.vllm_architecture)
        result[family.model_type] = family
    return result


@lru_cache(maxsize=1)
def _families() -> dict[str, ModelFamily]:
    # Only registration modules are loaded here. Runtime imports require a worker process.
    registrations = sorted(Path(__file__).parent.glob("*/registration.py"))
    return _index(
        family
        for path in registrations
        for family in importlib.import_module(f".{path.parent.name}.registration", __package__).FAMILIES
    )


def model_families(*, include_in_process: bool = False) -> tuple[ModelFamily, ...]:
    """List distributed worker families, optionally including direct-engine adapters."""
    return tuple(family for family in _families().values() if include_in_process or not family.in_process_only)


def get_model_family(model_type: str) -> ModelFamily:
    """Select a model using only its registration metadata."""
    families = _families()
    if model_type not in families:
        raise ValueError(f"Unsupported unified execution model family: {model_type!r}")
    return families[model_type]
