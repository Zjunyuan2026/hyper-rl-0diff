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
"""Local ACL graphs for HP text MoE. Attention and the vLLM scheduler stay eager."""

from bisect import bisect_left
from collections import Counter
from typing import Any

import torch
from torch import nn

from hyper_rl.unified_execution.vllm.moe.schedule import DPSchedule


def graph_sizes(sizes: list[int] | tuple[int, ...], pad: bool) -> tuple[int, ...]:
    """Validate opt-in capture sizes in live token rows, independent of the prompt capacity."""
    if not isinstance(sizes, (list, tuple)) or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("MoE graph sizes must be positive integer token counts")
    if len(set(sizes)) != len(sizes):
        raise ValueError("Duplicate MoE graph size")
    if type(pad) is not bool or (pad and not sizes):
        raise ValueError("MoE graph padding requires a boolean and at least one capture size")
    return tuple(sorted(sizes))


class MoEGraph:
    """One graph set per local HP MoE, with fixed input addresses and owned output storage."""

    schedule: DPSchedule | None = None

    def __init__(self, layer: nn.Module, config: Any, sizes: tuple[int, ...], pad: bool) -> None:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, create_forward_context, override_forward_context
        from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

        self._layer = layer
        self._original = layer.forward
        self._sizes = sizes
        self._pad = pad
        self._override = override_forward_context
        self._buffers = {}
        self._contexts = {}
        self._outputs = {}
        self._invalidated = False
        self.stats = Counter()
        self._wrapper = ACLGraphWrapper(self._capture, config, CUDAGraphMode.PIECEWISE)
        device = next(layer.parameters()).device
        for size in reversed(sizes):
            buf = torch.zeros((1, size, config.model_config.hf_config.hidden_size), device=device, dtype=torch.bfloat16)
            self._buffers[size] = buf
            self._contexts[size] = create_forward_context(
                None, config, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                batch_descriptor=BatchDescriptor(num_tokens=size), additional_kwargs={"is_draft_model": False},
            )
            with self._override(self._contexts[size]):
                for _ in range(3):
                    self._original(buf)
                torch.npu.current_stream().synchronize()
                # ACLGraphWrapper retains only weak references after capture.
                self._outputs[size] = self._wrapper(buf)
                self._contexts[size].capturing = False
        self._addresses = self._storage()
        if self.stats["captures"] != len(sizes):
            raise RuntimeError("Incomplete DS4.1 MoE graph capture")

    def _storage(self) -> tuple[int, ...]:
        return tuple(x.data_ptr() for x in (*self._layer.parameters(), *self._layer.buffers()))

    def validate_storage(self) -> None:
        """Refuse replay after a weight publication changed a captured address."""
        if self._invalidated or self._addresses != self._storage():
            self._invalidated = True
            raise RuntimeError("Captured MoE storage changed. Recreate the rollout worker")

    def _capture(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) in self._outputs:
            raise RuntimeError("Unexpected DS4.1 MoE graph recapture")
        self.stats["captures"] += 1
        return self._original(x)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None,
                **kwargs: Any) -> torch.Tensor:
        """Replay only ordinary text routes and copy live outputs before reusing graph memory."""
        if self._invalidated:
            raise RuntimeError("Captured MoE storage changed. Recreate the rollout worker")
        if self._layer.training or torch.is_grad_enabled():
            raise RuntimeError("DS4.1 MoE graph requires inference")
        size = hidden_states.size(1)
        # A short decode and a peer's long prefill must take the same graph or eager branch.
        extent = self.schedule.extent if self.schedule is not None else size
        idx = bisect_left(self._sizes, extent)
        if (not size or idx == len(self._sizes) or (not self._pad and self._sizes[idx] != extent)
                or any(value is not None for value in kwargs.values())):
            self.stats["eager"] += 1
            return self._original(hidden_states, input_ids=input_ids, **kwargs)
        bucket = self._sizes[idx]
        buf = self._buffers[bucket]
        if (hidden_states.shape != (1, size, buf.size(2)) or hidden_states.device != buf.device
                or hidden_states.dtype != buf.dtype):
            raise ValueError("Unexpected DS4.1 MoE graph input")
        # HP DeepseekV41MoE discards input_ids. No auxiliary router state or capacity limit is enabled.
        buf[:, :size].copy_(hidden_states)
        if size < bucket:
            buf[:, size:].zero_()
        with self._override(self._contexts[bucket]):
            result = self._wrapper(buf)
            output = result[:, :size].clone()
        self.stats["replays"] += 1
        self.stats["padded"] += int(bucket != size)
        self.stats["padding_rows"] += bucket - size
        return output


@torch.inference_mode()
def capture_moe_graphs(hp: nn.Module, config: Any, sizes: tuple[int, ...], pad: bool,
                       schedule: DPSchedule | None = None) -> list[MoEGraph]:
    """Capture the already loaded local experts and bind them without changing HP state names."""
    from vllm_ascend.worker.model_runner_v1 import graph_capture

    device = next(hp.parameters()).device
    if device.type != "npu" or hp.training or hp.unified_fusion_backend != "ascend_bf16":
        raise ValueError("MoE graph requires the fused BF16 HP inference model on NPU")
    layers = [block.mlp for block in hp.model.layers]
    with graph_capture(device) as capture:
        graphs = [MoEGraph(layer, config, sizes, pad) for layer in layers]
        capture.stream.synchronize()
    for layer, graph in zip(layers, graphs, strict=True):
        graph.schedule = schedule
        layer.forward = graph.forward
    return graphs
