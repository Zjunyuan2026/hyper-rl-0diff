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
"""Expert parallelism for BF16 DS4.1 rollout on a single Ascend 910B node."""

from functools import partial
from typing import Any, Callable

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F

from hyper_rl.unified_execution.ops.moe.cann_megamoe import CannMegaMoE
from hyper_rl.unified_execution.ops.moe.mc2 import MC2
from hyper_rl.unified_execution.ops.moe.routing import ExpertLayout, run_experts
from hyper_rl.unified_execution.vllm.moe.schedule import DPSchedule


_EP_KERNELS = {"mc2": MC2, "cann_megamoe": CannMegaMoE}


def validate_backend(backend: str, recipe: dict[str, Any]) -> None:
    """Keep EP opt-in, independent of the Actor's operator choices."""
    if backend == "local":
        return
    if backend not in _EP_KERNELS:
        raise ValueError(f"Unknown DS4.1 MoE backend {backend}")
    if recipe.get("fusion_backend") != "ascend_bf16" or recipe.get("attention_backend") != "ascend_paged_bf16":
        raise ValueError("DS4.1 EP requires paged attention and fusion_backend=ascend_bf16")
    cfg = recipe["config"]
    if cfg.get("swiglu_limit") != 10.0 or cfg["num_experts_per_tok"] != 6:
        raise ValueError("DS4.1 EP requires Top-6 and swiglu_limit=10")


def validate_group(parallel: Any, experts: int) -> int:
    """One EP group per node, with either independent DP queues or a shared TP queue."""
    dp, tp = parallel.data_parallel_size, parallel.tensor_parallel_size
    size = dp * tp
    # external_launcher includes DP in world_size, the server's per-engine world does not.
    if (size not in (2, 4, 8) or min(dp, tp) != 1 or parallel.world_size not in (tp, size)
            or not parallel.enable_expert_parallel or parallel.pipeline_parallel_size != 1 or parallel.enable_eplb
            or parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1):
        raise ValueError("DS4.1 requires DP=EP or TP=EP (2/4/8), other dimensions 1 and no EPLB")
    if not 6 <= experts <= 1024 or experts % size:
        raise ValueError("DS4.1 requires equally sized, nonempty expert shards and at least six experts")
    return size


def source_rows(hidden: torch.Tensor, rank: int, size: int) -> torch.Tensor:
    """Stripe scheduler rows across ranks. All ranks enter collectives even for one live token."""
    rows, width = hidden.shape[1:]
    padded = F.pad(hidden, (0, 0, 0, -rows % size)) if rows % size else hidden
    return padded.view(-1, size, width)[:, rank].contiguous().unsqueeze(0)


class ExpertParallel:
    """Share communication, masks and rank ownership across all HP MoE layers."""

    schedule: DPSchedule | None = None

    def __init__(self, config: Any, backend: str, recipe: dict[str, Any]) -> None:
        # These groups exist only in initialized vLLM-Ascend workers.
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
        from vllm_ascend.distributed.parallel_state import get_mc2_group

        validate_backend(backend, recipe)
        cfg = recipe["config"]
        self.experts = cfg["n_routed_experts"]
        self.size = validate_group(config.parallel_config, self.experts)
        self.device = torch.device(config.device_config.device)
        if self.device.type != "npu" or "910B" not in torch.npu.get_device_name(self.device):
            raise ValueError("DS4.1 BF16 EP backends currently require Ascend 910B")
        ep, mc2 = get_ep_group(), get_mc2_group()
        independent = config.parallel_config.data_parallel_size > 1
        source = get_dp_group() if independent else get_tp_group()
        if ep.ranks != source.ranks or ep.ranks != mc2.ranks or ep.world_size != self.size:
            raise ValueError("DS4.1 requires matching source, EP and MC2 rank order")
        self.rank = ep.rank_in_group
        self.layout = ExpertLayout(
            num_experts=self.experts, top_k=cfg["num_experts_per_tok"], hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["moe_intermediate_size"], ep_size=self.size, ep_rank=self.rank,
            swiglu_limit=cfg["swiglu_limit"],
        )
        self.local = self.layout.local_count
        self.group = source.device_group
        limit = config.scheduler_config.max_num_batched_tokens
        if independent:
            from vllm_ascend.utils import should_skip_allreduce_across_dp_group

            if should_skip_allreduce_across_dp_group(config):
                raise ValueError("DS4.1 DP×EP requires vLLM cross-DP token synchronization")
            capacity = limit
            self.schedule = DPSchedule(capacity, self.device)
            self._active = self.schedule.active
        else:
            capacity = (limit + self.size - 1) // self.size
            self._slots = torch.arange(capacity, device=self.device, dtype=torch.int32) * self.size + self.rank
            self._active = torch.ones(capacity, device=self.device, dtype=torch.bool)
        self._keys = set()
        self.kernel = _EP_KERNELS[backend](mc2.device_group, self.layout, min(capacity, 256))
        self._layers = []

    def build(self, builder: Callable, config: Any) -> nn.Module:
        """Shard before allocating the first weight and restore HP's RoPE and Engram buffers."""
        from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state

        with torch.device("meta"):
            hp = builder(config)
        for idx, layer in enumerate(hp.model.layers):
            module = layer.mlp.experts
            for name in ("gate_up_proj", "down_proj"):
                param = getattr(module, name)
                if param.size(0) != self.experts:
                    raise ValueError("Unexpected HP expert count")
                local = param.new_empty((self.local, *param.shape[1:]))
                setattr(module, name, nn.Parameter(local, requires_grad=False))
                self._keys.add(f"model.layers.{idx}.mlp.experts.{name}")
        hp.to(dtype=torch.bfloat16).to_empty(device=self.device)
        rebuild_materialized_state(hp, MaterializationContext(reason="checkpoint_load", device=self.device))
        hp.to(dtype=torch.bfloat16)
        for layer in hp.model.layers:
            mlp = layer.mlp
            self._layers.append(mlp.experts)
            self.kernel.bind(mlp.experts)
            mlp.experts.forward = partial(self._route, mlp.experts)
            if self.schedule is None:
                mlp.forward = partial(self._forward, mlp.forward)
        if self.schedule is None:
            hp.model.layers[0].mlp.register_forward_pre_hook(self._prepare_mask)
        return hp

    def shard(self, name: str, value: torch.Tensor) -> torch.Tensor:
        """Select the contiguous global expert interval from an unsharded HP snapshot."""
        if name not in self._keys:
            return value
        return self.layout.shard(name, value)

    @torch.no_grad()
    def refresh(self) -> None:
        """Refresh any derived physical layouts in place, including after publication."""
        for layer in self._layers:
            self.kernel.refresh(layer)

    def close(self) -> None:
        """Finish all graph work before releasing a shared symmetric buffer."""
        torch.npu.synchronize(self.device)
        self.kernel.close()

    def _prepare_mask(self, _module: nn.Module, args: tuple) -> None:
        rows = args[0].size(1)
        if rows < 1 or rows > self._slots.numel() * self.size:
            raise ValueError("DS4.1 EP input exceeds scheduler capacity")
        torch.lt(self._slots, rows, out=self._active)

    def _forward(self, original: Callable, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None,
                 **kwargs: Any) -> torch.Tensor:
        if torch.is_grad_enabled() or hidden_states.size(0) != 1 or any(x is not None for x in kwargs.values()):
            raise ValueError("DS4.1 EP supports inference on packed text only")
        # HP ignores input_ids for this text-only MoE. Keep its gate, shared expert and BF16 addition.
        local = original(source_rows(hidden_states, self.rank, self.size)).squeeze(0).contiguous()
        rows, width = local.shape
        gathered = local.new_empty((self.size * rows, width))
        dist.all_gather_into_tensor(gathered, local, group=self.group)
        ordered = gathered.view(self.size, rows, width).transpose(0, 1).reshape(1, -1, width)
        return ordered[:, :hidden_states.size(1)]

    def _route(self, layer: nn.Module, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        rows = len(x)
        # In eager mode only dispatch needs padding. Captured inputs already span a common bucket.
        if self.schedule is not None and rows < self.schedule.extent:
            pad = (0, 0, 0, self.schedule.extent - rows)
            x = F.pad(x, pad)
            ids = F.pad(ids.reshape(rows, -1), pad)
            weights = F.pad(weights.reshape(rows, -1), pad)
        return run_experts(self.kernel, layer, x, ids, weights, self._active[:len(x)])[:rows]
