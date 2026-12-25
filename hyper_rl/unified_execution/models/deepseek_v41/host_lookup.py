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
"""HP Engram fusion over external frozen CPU rows, with separate VP and Ascend lookup paths."""

import ctypes
import logging
import re
import weakref
from dataclasses import replace
from functools import wraps
from typing import Any, Callable

import torch
from torch import nn

from hyper_parallel.components.modules.engram import EngramModule
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.vocab_parallel import VocabPartition, vocab_lookup
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import MODEL_SPEC
from hyper_rl.unified_execution.models.deepseek_v41.shared_engram import SharedTables

logger = logging.getLogger(__name__)


class OwnerRows:
    """Use HP's job-owned VP group. Only requested rows cross the host/device boundary."""

    def __init__(self, table: torch.Tensor, partition: VocabPartition):
        self.partition = partition
        start = partition.global_row_start
        self.rows = table[start:start + partition.rows_per_owner]

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        unique, inverse = torch.unique(ids.flatten(), sorted=True, return_inverse=True)

        def read(local_ids):
            return self.rows.index_select(0, local_ids.cpu()).to(ids.device)

        values = vocab_lookup(unique, read, partition=self.partition, sorted_ids=True)
        return values.index_select(0, inverse).view(*ids.shape, self.rows.shape[1])


def _unregister(lib: Any, table: torch.Tensor, device: torch.device) -> None:
    """Keep the CPU mapping alive until the device has finished reading it."""
    torch.npu.synchronize(device)
    rc = lib.aclrtHostUnregister(ctypes.c_void_p(table.data_ptr()))
    if rc:
        raise RuntimeError(f"Failed to release Engram host registration: {rc}")


class AscendRows:
    """Adapt a Trainer-owned mapping to the native vLLM-Ascend BF16 lookup kernel."""

    def __init__(self, table: torch.Tensor, logical_rows: int):
        self.tensor = table
        self.logical_rows = logical_rows
        self.ptrs = None
        self._release = None

    def _register(self, device: torch.device) -> None:
        # The first eager warmup runs outside vLLM's disposable weights pool.
        import vllm_ascend.ops  # pylint: disable=unused-import,import-outside-toplevel
        from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, DeviceOperator, _host_library

        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Warm up shared Engram before capturing Decode")
        lib = _host_library()
        ptr = ctypes.c_void_p(self.tensor.data_ptr())
        rc = lib.aclrtHostRegisterV2(ptr, self.tensor.nbytes, DeviceOperator.host_register_flags())
        if rc:
            raise RuntimeError(f"Cannot register Engram CPU mapping: {rc}")
        self._release = weakref.finalize(self, _unregister, lib, self.tensor, device)
        try:
            address = ctypes.c_void_p()
            rc = lib.aclrtHostGetDevicePointer(ptr, ctypes.byref(address), 0)
            if rc:
                raise RuntimeError(f"Cannot map Engram to NPU: {rc}")
            stride = self.tensor.stride(0) * self.tensor.element_size()
            chunks = range(0, len(self.tensor), CHUNK_ROWS)
            self.ptrs = torch.tensor([address.value + start * stride for start in chunks],
                                     device=device, dtype=torch.int64)
        except BaseException:
            self._release()
            raise

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        if self.ptrs is None:
            self._register(ids.device)
        from vllm_ascend.models.deepseek_v41.engram.npu import gather_dequantize_host_uva

        heads = ids.shape[-1]
        result = gather_dequantize_host_uva(self, None, ids.reshape(-1, heads).contiguous(),
                                           local_heads=heads, pad_heads=heads, vocab_end=self.logical_rows)
        return result.view(*ids.shape, self.tensor.shape[1])


class SharedEngram(EngramModule):
    """Adopt the HP trainable components before planning. The external table has its own VP layout."""

    def __init__(self, source: EngramModule, table: torch.Tensor, *, mesh: Any, rollout: bool):
        super().__init__(module=source)
        if (table.shape[0] not in (self.logical_num_embeddings, self.padded_num_embeddings)
                or table.shape[1] != source.embed.weight.shape[1]):
            raise ValueError(f"Shared Engram dimensions disagree at layer {self.layer_id}")
        del self.embed
        if rollout:
            self.embed = AscendRows(table, self.logical_num_embeddings)
        else:
            partition = VocabPartition.from_mesh(mesh, self.logical_num_embeddings, self.padded_num_embeddings)
            self.embed = OwnerRows(table, partition)
            if getattr(mesh, "cp_size", 1) > 1:
                cp = mesh.device_mesh["cp"]
                self._parallel_state = dict(cp_size=mesh.cp_size, cp_group=cp.get_group(), cp_rank=cp.get_local_rank())

    def parallel_module_spec(self) -> None:
        """The external VP table already borrows the job mesh. HP only plans the replicated fusion parameters."""
        return None

    def checkpoint_logical_shapes(self) -> dict:
        """Checkpoint loading covers only the trainable part of this module."""
        return {}


def _shared_layouts(*, model, context):
    layouts = {} if MODEL_SPEC.sharding is None else dict(MODEL_SPEC.sharding(model=model, context=context))
    for name, layer in model.named_modules():
        if isinstance(layer, SharedEngram):
            replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
            layouts[name] = ModuleShardingSpec(
                params={key: dict(replicated) for key, _ in layer.named_parameters()},
                in_src={}, in_dst={}, is_boundary=False,
            )
    return layouts


SHARED_MODEL_SPEC = replace(MODEL_SPEC, sharding=_shared_layouts)


def shared_factory(factory: Callable, tables: SharedTables, *, mesh: Any = None, rollout: bool = False) -> Callable:
    """Replace only the table while the HP skeleton is on meta. Preserve HP projection and gate math."""

    @wraps(factory)
    def build(*args, **kwargs):
        model = factory(*args, **kwargs)
        names = set()
        for index, layer in enumerate(model.model.layers):
            if not hasattr(layer, "engram"):
                continue
            name = f"model.layers.{index}.engram.embed.weight"
            table = tables.view(name)
            layer.engram = SharedEngram(layer.engram, table, mesh=mesh, rollout=rollout)
            names.add(name)
            logger.info("Attached shared Engram %s role=%s inode=%d local_rows=%d", name,
                        "rollout" if rollout else "train", tables.files[name]["inode"],
                        len(table) if rollout else len(layer.engram.embed.rows))
        if names != tables.files.keys():
            raise ValueError("The shared Engram layer set differs from the HP model")
        model._keys_to_ignore_on_load_unexpected = [
            *(getattr(model, "_keys_to_ignore_on_load_unexpected", None) or []),
            *(f"^{re.escape(name)}$" for name in sorted(names)),
        ]
        model.shared_engram = tables
        return model

    return build
