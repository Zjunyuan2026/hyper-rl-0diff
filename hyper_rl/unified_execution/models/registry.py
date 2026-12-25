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
    attention_backend: str
    ep_backends: tuple[str, ...] = ()
    attention_attribute: str = "self_attn"
    attention_output: str = "o_proj"
    checkpoint_registration: str | None = None
    expert_paths: Callable[[Any], Iterable[str]] | None = None
    expert_weight_suffix: str | None = None

    @property
    def uses_hp_checkpoint(self) -> bool:
        """HP checkpoints bring their own config class and model factory."""
        return self.checkpoint_registration is not None

    @property
    def rollout_target(self) -> str:
        """Return the worker class path without importing its runtime."""
        return f"{self.rollout_module}.{self.vllm_architecture}"

    @property
    def moe(self) -> bool:
        """A routed-expert model must declare its authoritative HP router."""
        return "moe_block" in self.execution_targets

    def rollout_experts(self, ep_size: int, selection: str | None = None) -> str:
        """Choose one implementation for the resolved inference ownership, before graph capture."""
        if type(ep_size) is not int or ep_size < 1:
            raise ValueError("EP size must be a positive integer")
        if not self.moe and ep_size != 1:
            raise ValueError("Dense unified execution does not use expert parallelism")
        options = self.ep_backends if ep_size > 1 else (("local",) if self.moe else ("none",))
        if selection is None:
            return options[0]
        if selection not in options:
            raise ValueError(f"{self.model_type} EP={ep_size} requires consistency.moe_backend in {options}")
        return selection

    def execution_types(self) -> dict[str, type]:
        """Load authoritative forward owners only in a model execution process."""
        return {role: resolve_runtime_symbol(target) for role, target in self.execution_targets.items()}


def _index(families: Iterable[ModelFamily]) -> dict[str, ModelFamily]:
    result = {}
    architectures = set()
    for family in families:
        if not isinstance(family, ModelFamily):
            raise TypeError("Expected ModelFamily in FAMILIES")
        if bool(family.ep_backends) != family.moe:
            raise ValueError(f"EP backends and router disagree for {family.model_type}")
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


def model_families() -> tuple[ModelFamily, ...]:
    """List all registered families, including workers using an HP checkpoint."""
    return tuple(_families().values())


def get_model_family(model_type: str) -> ModelFamily:
    """Select a model using only its registration metadata."""
    families = _families()
    if model_type not in families:
        raise ValueError(f"Unsupported unified execution model family: {model_type!r}")
    return families[model_type]
