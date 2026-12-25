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
"""Resolve HP compute and storage meshes before any process groups are created."""

import os
from typing import Any, Mapping

from hyper_parallel.distributed.mesh import ParallelLayout, ParallelTopologySpec, resolve_parallel_layout


_DEGREES = ("tp_size", "cp_size", "ep_size", "vp_size", "pp_size")
_SHARDS = ("dp_shard_size", "edp_shard_size", "vdp_shard_size")
_ACCELERATOR = {*_DEGREES, "sequence_parallel", "loss_parallel"}
_FSDP = {*_SHARDS, "mix_precision", "enable_offload", "reshard_after_forward", "reshard_after_backward",
         "requires_grad_sync", "comm_fusion", "comm_fusion_zero_copy", "forward_prefetch_depth",
         "backward_prefetch_depth", "replicate_params", "wrapper_class"}


def trainer_world_size(train: Mapping[str, Any]) -> int:
    """Use the recipe's preflight size or the world supplied by torchrun."""
    world = train.get("world_size")
    if world is None:
        world = int(os.environ.get("WORLD_SIZE", "1"))
    if type(world) is not int or world < 1:
        raise ValueError("train.world_size must be a positive integer")
    return world


def _degrees(section: Mapping[str, Any], path: str, fields: tuple[str, ...], allowed: set[str]) -> dict[str, int]:
    if not isinstance(section, Mapping):
        raise ValueError(f"{path} must be a mapping")
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"Unsupported {path} fields {sorted(unknown)}. Use train.world_size, "
                         "train.accelerator.*_size and train.fsdp_config.*_shard_size")
    values = {key: section.get(key, 1) for key in fields}
    for key, value in values.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{path}.{key} must be a positive integer")
    return values


def training_layout(train: Mapping[str, Any]) -> ParallelLayout:
    """Use HP's layout resolver for preflight, batch sizing and checkpoint identity."""
    accelerator = train.get("accelerator", {})
    axes = _degrees(accelerator, "train.accelerator", _DEGREES, _ACCELERATOR)
    fsdp = train.get("fsdp_config", {})
    shards = _degrees(fsdp, "train.fsdp_config", _SHARDS, _FSDP)
    precision = train.get("mixed_precision", {})
    if not isinstance(precision, Mapping) or set(precision) - {"enabled"}:
        raise ValueError("Use train.fsdp_config.mix_precision for parameter and gradient dtypes")
    if not isinstance(precision.get("enabled", True), bool):
        raise ValueError("train.mixed_precision.enabled must be a boolean")
    for name in ("sequence_parallel", "loss_parallel"):
        if not isinstance(accelerator.get(name, False), bool):
            raise ValueError(f"train.accelerator.{name} must be a boolean")
    for name in ("enable_offload", "reshard_after_forward", "reshard_after_backward", "requires_grad_sync",
                 "comm_fusion"):
        if name in fsdp and not isinstance(fsdp[name], bool):
            raise ValueError(f"train.fsdp_config.{name} must be a boolean")
    if axes["pp_size"] != 1 or axes["cp_size"] not in (1, 2, 4):
        raise ValueError("Hyper-RL invalid topology: requires PP=1, CP=1, 2 or 4")
    if axes["ep_size"] == 1 and shards["edp_shard_size"] != 1:
        raise ValueError("train.fsdp_config.edp_shard_size requires ep_size>1")
    if axes["vp_size"] == 1 and shards["vdp_shard_size"] != 1:
        raise ValueError("train.fsdp_config.vdp_shard_size requires vp_size>1")
    spec = ParallelTopologySpec(
        **axes, **shards,
        sequence_parallel=accelerator.get("sequence_parallel", False),
        loss_parallel=accelerator.get("loss_parallel", False),
    )
    return resolve_parallel_layout(spec, trainer_world_size(train))
