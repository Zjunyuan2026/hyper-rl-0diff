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
"""World size, validation and parameter ownership for Hyper-RL's HP layout."""

import pytest

from hyper_rl.config.parallel import training_layout


def test_torchrun_world_is_global(monkeypatch):
    """Offline recipes can omit the count under torchrun, even across multiple nodes."""
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    layout = training_layout({
        "accelerator": {"cp_size": 4, "ep_size": 8, "vp_size": 8},
        "fsdp_config": {"dp_shard_size": 8, "edp_shard_size": 2, "vdp_shard_size": 2},
    })
    assert layout.world_size == 16
    assert layout.dp_size == 4
    assert layout.dp_replicate_size == 2
    assert layout.spec.edp_shard_size == layout.spec.vdp_shard_size == 2


@pytest.mark.parametrize("world", [False, 0, -2, 2.5, "8"])
def test_invalid_world_size(world):
    """Never infer a process count from a storage group or coerce noninteger sizes."""
    with pytest.raises(ValueError, match="world_size"):
        training_layout({"world_size": world, "fsdp_config": {"dp_shard_size": 8}})


@pytest.mark.parametrize("accelerator,fsdp,reason", [
    ({"dp_shard": 4}, {}, "Unsupported train.accelerator"),
    ({"tp_size": 2}, {"dp_shard_size": 8}, "dp_shard_size"),
    ({"cp_size": 4}, {"dp_shard_size": 3}, "dp_shard_size"),
    ({"ep_size": 4}, {"edp_shard_size": 4}, "edp_shard_size"),
    ({"vp_size": 4}, {"vdp_shard_size": 4}, "vdp_shard_size"),
    ({}, {"vdp_shard_size": 2}, "requires vp_size"),
    ({}, {"edp_shard_size": 2}, "requires ep_size"),
    ({"cp_size": True}, {}, "positive integer"),
    ({}, {"dp_shard_size": False}, "positive integer"),
    ({}, {"comm_fusion": "false"}, "boolean"),
])
def test_invalid_storage_or_compute_mesh(accelerator, fsdp, reason):
    """Reject incompatible layouts before any collective can run."""
    with pytest.raises(ValueError, match=reason):
        training_layout({"world_size": 8, "accelerator": accelerator, "fsdp_config": fsdp})
