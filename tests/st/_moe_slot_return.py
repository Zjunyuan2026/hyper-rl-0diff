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
"""Compare EP AllReduce and split returns for changing Qwen3 TopK slots on Ascend."""

import os

import torch
import torch.distributed as dist

from hyper_rl.unified_execution.vllm.moe.collectives import check_replica_group, expert_source_ranks, return_slots


def _check(group: dist.ProcessGroup, tp: dist.ProcessGroup, bucket: int) -> None:
    """Exercise ACL replay with different owners, signed zero and an empty source."""
    rank, world = group.rank(), group.size()
    sources = world // tp.size()
    source = rank // tp.size()
    shape = (sources * bucket, 8, 2048)
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    slots = torch.zeros(shape, device=device, dtype=torch.bfloat16)
    kwargs = dict(bucket=bucket, source_index=source, group=group, sharded=False)
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for _ in range(3):
            return_slots(slots.clone(), replicas=tp, **kwargs)
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            result = return_slots(slots, replicas=tp, **kwargs)
        for repeat in range(4):
            # Every rank generates the same logical result. Only one owner contributes each slot.
            rng = torch.Generator().manual_seed(19 + repeat)
            expected = torch.randn(shape, generator=rng).bfloat16()
            expected[::bucket, 0, 0] = -0.0
            if repeat == 1:
                expected[:bucket].zero_()
            owners = torch.randint(world, shape[:2], generator=rng)
            if repeat == 2:
                owners.zero_()
            slots.copy_(expected.masked_fill((owners != rank).unsqueeze(-1), 0.0))
            baseline = return_slots(slots.clone(), **kwargs)
            graph.replay()
            stream.synchronize()
            bits = expected.chunk(sources)[source].view(torch.int16)
            for actual in (baseline, result):
                if not torch.equal(actual.cpu().view(torch.int16), bits):
                    raise AssertionError(f"Incorrect EP slots on rank {rank}, bucket {bucket}, replay {repeat}")
    if rank == 0:
        print(f"PASS EP={world} TP={tp.size()} bucket={bucket} replays=4", flush=True)


def main() -> None:
    """Use one complete EP domain and consecutive TP2 replicas on a single node."""
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world not in (4, 8):
            raise ValueError("Run this case on four or eight Ascend devices")
        owners = list(range(world))
        sources = expert_source_ranks(owners, owners, 2, False, rank)
        groups = [dist.new_group(owners[start:start + 2]) for start in range(0, world, 2)]
        tp = groups[rank // 2]
        check_replica_group(owners, sources, dist.get_process_group_ranks(tp), rank)
        for bucket in (1, 3, 32, 129):
            _check(dist.group.WORLD, tp, bucket)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
