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
"""Engram table lifetime for the unified DeepSeek-V4.1 RL policy."""

import json
from collections.abc import Callable, Iterable
from functools import wraps
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn


def is_engram_table(name: str) -> bool:
    """Only the n-gram lookup table is immutable. Projections and norms remain trainable."""
    return name.endswith(".engram.embed.weight")


def with_frozen_engram(factory: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
    """Freeze before HP plans VP/HSDP and the optimizer selects its parameters."""

    @wraps(factory)
    def build(*args, **kwargs) -> nn.Module:
        model = factory(*args, **kwargs)
        for name, param in model.named_parameters():
            if is_engram_table(name):
                param.requires_grad_(False)
        return model

    return build


def publication_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep the full checkpoint intact and omit only the tables for online updates."""
    return {name: value for name, value in state.items() if not is_engram_table(name)}


@torch.no_grad()
def retain_engram_tables(model: nn.Module) -> None:
    """Move tables out of the vLLM weights pool once, before ACL graph capture.

    Level 2 discards pooled weights. The immutable tables stay on the device
    across sleeps, so neither a host backup nor a new publication is needed.
    """
    for name, param in model.named_parameters():
        if is_engram_table(name):
            param.set_(param.detach().clone())


def _table_files(root: Path) -> dict[str, Path]:
    index = root / "model.safetensors.index.json"
    if index.is_file():
        files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return {key: root / shard for key, shard in files.items() if is_engram_table(key)}
    files = {}
    for shard in root.glob("*.safetensors"):
        with safe_open(str(shard), framework="pt", device="cpu") as weights:
            for key in filter(is_engram_table, weights.keys()):
                if key in files:
                    raise ValueError(f"Duplicate frozen Engram table {key} in {root}")
                files[key] = shard
    return files


def validate_engram_tables(actor: Path, rollout: Path, layers: Iterable[int]) -> None:
    """Check the immutable checkpoint data before the first rollout, without a distributed gather."""
    expected = {f"model.layers.{layer}.engram.embed.weight" for layer in layers}
    if not expected:
        return
    source, target = _table_files(actor), _table_files(rollout)
    if source.keys() != expected or target.keys() != expected:
        raise ValueError("Expected the same frozen Engram table names in both HP checkpoints")
    for name, path in source.items():
        if path.samefile(target[name]):
            continue
        # Shared shards need no reads. For independent copies bound the comparison to a slice of rows.
        with (
            safe_open(str(path), framework="pt", device="cpu") as left,
            safe_open(str(target[name]), framework="pt", device="cpu") as right,
        ):
            a, b = left.get_slice(name), right.get_slice(name)
            if a.get_shape() != b.get_shape() or a.get_dtype() != b.get_dtype():
                raise ValueError(f"Frozen Engram table metadata mismatch for {name}")
            for start in range(0, a.get_shape()[0], 16384):
                rows = slice(start, start + 16384)
                if not torch.equal(a[rows].view(torch.uint8), b[rows].view(torch.uint8)):
                    raise ValueError(f"Frozen Engram table content mismatch for {name}")
