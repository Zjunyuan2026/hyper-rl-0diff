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
"""BF16 CANN MegaMoE with a verified Ascend 910B kernel package."""

import hashlib
import os
from pathlib import Path
import weakref
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hyper_rl.unified_execution.ops.moe.routing import ExpertLayout


# ops-transformer 0b080751, Arch22 BF16 ND, ShuffleK disabled. Never admit the stock binaries.
_MEGA_ND = {
    "MegaMoe_180688ebf8c30733ed9366f1401a906a.o": "7cd042526183287545da3abae351427711f4c15cec7242248392f8ce960566fd",
    "MegaMoe_3d3d368913432fe0cc49a7a981477fb7.o": "e95913137593e203cc53bc6f1c3cdca4fa2e71dcdc4de01a994144b301c36d00",
}


def verified_vendor() -> Path:
    """Validate the first custom vendor providing the A2 MegaMoE kernel."""
    for entry in os.getenv("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if not entry:
            continue
        vendor = Path(entry)
        directory = vendor / "op_impl/ai_core/tbe/kernel/ascend910b/mega_moe"
        if not directory.is_dir():
            continue
        for name, digest in _MEGA_ND.items():
            binary = directory / name
            if not binary.is_file() or hashlib.sha256(binary.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Unverified A2 MegaMoE at {directory}. Require BF16 ND without ShuffleK")
        return vendor.resolve()
    raise RuntimeError("Missing verified A2 MegaMoE vendor in ASCEND_CUSTOM_OPP_PATH")


class CannMegaMoE:
    """Use one symmetric buffer per worker and stable input-major weights per layer."""

    def __init__(self, group: Any, layout: ExpertLayout, limit: int) -> None:
        layout.check_group(group)
        if layout.swiglu_limit is None:
            raise ValueError("CANN MegaMoE requires an explicit SwiGLU clamp")
        self.layout = layout
        self.vendor = verified_vendor()
        self._host = self.vendor / "op_api/lib/libcust_opapi.so"
        digest = "e879bf9219b2e4a4b0e56d6d4e626d2f90708a226a82bab26110c6cd5a6d2908"
        if not self._host.is_file() or hashlib.sha256(self._host.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unverified A2 MegaMoE host library {self._host}")
        self._loaded = False
        # Load the optional Python extension only after validating its vendor.
        from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

        self._op = mega_moe
        self.limit = limit
        self.hidden = layout.hidden_size
        self.inner = layout.intermediate_size
        self.h = (self.hidden + 511) // 512 * 512
        self.i = (self.inner + 255) // 256 * 256
        size, experts = layout.ep_size, layout.num_experts
        local = layout.local_count
        if local > 128 or not 1024 <= self.h <= 8192 or not 512 <= self.i <= 3072:
            raise ValueError("Unsupported A2 MegaMoE expert count or projection shape")
        # CANN asks for the communicator with init_comm=False. Initialize vLLM's lazy MC2 group first.
        group._get_backend(torch.device("npu")).get_hccl_comm_name(layout.ep_rank, init_comm=True)
        self.buffer = get_symm_buffer_for_mega_moe(
            group, experts, limit, layout.top_k, self.h, 2 * self.i,
            max_recv_token_num=size * limit * min(layout.top_k, local),
            dispatch_quant_mode=0,
        )
        self.close = weakref.finalize(self, self.buffer.destroy)

    def bind(self, layer: nn.Module) -> None:
        """Share parameter storage when aligned. For cropped models retain zero-padded physical tables."""
        n = layer.gate_up_proj.size(0)
        for name, shape in (("gate_up_proj", (n, self.h, 2 * self.i)), ("down_proj", (n, self.i, self.h))):
            param = getattr(layer, name)
            if tuple(param.transpose(1, 2).shape) == shape:
                setattr(layer, name, nn.Parameter(param.new_empty(shape).transpose(1, 2), requires_grad=False))
            else:
                layer.register_buffer(f"packed_{name}", param.new_zeros(shape), persistent=False)

    @torch.no_grad()
    def refresh(self, layer: nn.Module) -> None:
        """Pack the two projections independently so gate padding cannot shift up channels."""
        if not hasattr(layer, "packed_gate_up_proj"):
            return
        gate, up = layer.gate_up_proj.chunk(2, 1)
        for src, dst in zip((gate, up), layer.packed_gate_up_proj.chunk(2, 2), strict=True):
            dst[:, :self.hidden, :self.inner].copy_(src.transpose(1, 2))
        layer.packed_down_proj[:, :self.inner, :self.hidden].copy_(layer.down_proj.transpose(1, 2))

    def __call__(self, layer: nn.Module, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor,
                 active: torch.Tensor) -> torch.Tensor:
        if hasattr(layer, "packed_gate_up_proj"):
            a, b = layer.packed_gate_up_proj, layer.packed_down_proj
        else:
            a, b = layer.gate_up_proj.transpose(1, 2), layer.down_proj.transpose(1, 2)
        if self.h != self.hidden:
            x = F.pad(x, (0, self.h - self.hidden))
        y, _ = self._op(x, ids, w, list(a.unbind()), list(b.unbind()), self.buffer,
                        x_active_mask=active.to(torch.int8), activation_clamp=self.layout.swiglu_limit)
        if not self._loaded:
            # The CANN and vLLM extensions both ship a libcust_opapi.so. Check the actual mapping on warmup.
            mappings = Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
            if not any(line.endswith(" " + str(self._host.resolve())) for line in mappings):
                raise RuntimeError(f"CANN MegaMoE did not load the verified host library {self._host}")
            self._loaded = True
        return y[:, :self.hidden].contiguous()
