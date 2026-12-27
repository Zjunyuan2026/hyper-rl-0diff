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
"""Exercise the HP actor, HCCL dispatch and independent action recomputation on the small PR fixture."""

import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from ds41_experts import shard_experts


def start():
    """Select the device before importing any attention or MoE backends."""
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    import cann_ops_transformer  # noqa: F401
    from hyper_rl.unified_execution.batch_invariant import initialize_batch_invariant
    from hyper_rl.unified_execution.models.deepseek_v41.builder import select_backends

    policy = initialize_batch_invariant({})
    if policy["level"] != 3 or not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Level 3 required")
    expected = select_backends(fused=True, indexer="cann", attention="cann")
    if dist.get_rank() == 0:
        print("Numerics", policy, "operators", expected, flush=True)
    return device, expected


def fixture(device: torch.device, backends: dict, group, *, compact: bool = False,
            grpo: bool = False) -> torch.nn.Module:
    """Materialize a four-layer HP fixture with experts partitioned over the supplied group."""
    from tests.support.deepseek_v41 import fused_recipe
    from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import model_factory
    from hyper_rl.unified_execution.models.deepseek_v41.builder import guard_backends

    torch.manual_seed(41)
    with tempfile.TemporaryDirectory() as directory:
        recipe = fused_recipe(Path(directory), capacity=384)
        recipe["config"].update(v41_compress_ratios=[0, 0, 2, 1], v41_kv_source_layer_ids=[2, 3],
                                v41_index_source_layer_ids=[2, 3])
        if grpo:
            from ds41_model import GRPO_SETTINGS
            recipe["config"].update(GRPO_SETTINGS)
        cfg = build_config(recipe["config"], recipe["engram_assets_path"])
        if grpo:
            settings = {key: getattr(cfg, key) for key in
                        ("v41_indexer_loss_coeff", "router_aux_loss_coef", "router_bias_update_rate")}
            print("BATCH HP objective", settings, flush=True)
            if any(value != 0 for value in settings.values()):
                raise RuntimeError(f"Unexpected HP auxiliary training settings {settings}")
        model = model_factory(dict(use_mega_gate=True, use_mega_mhc=True, use_mega_moe=False))(cfg).bfloat16()
    rank, size = group.rank(), group.size()
    original = []
    for layer in model.model.layers:
        experts = layer.mlp.experts
        for name in ("gate_up_proj", "down_proj"):
            param = getattr(experts, name)
            original.append(param.detach().chunk(size, dim=0)[rank].clone())
            setattr(experts, name, torch.nn.Parameter(torch.empty_like(param, device="meta")))
    shard_experts(model, group, compact_ep=compact)
    for layer in model.model.layers:
        for name in ("gate_up_proj", "down_proj"):
            setattr(layer.mlp.experts, name, torch.nn.Parameter(original.pop(0)))
    model.to(device)
    guard_backends(model, backends, device)
    return model


def run(device, backends):
    """Compare a changed causal suffix and verify gradients across the full EP group."""
    model = fixture(device, backends, dist.group.WORLD)
    rank, size = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(711 + rank)
    tokens = torch.randint(3, 64, (1, 384), dtype=torch.long, device="cpu")
    tokens[:, 127:] = 0
    model.eval()
    with torch.no_grad():
        out = model(input_ids=tokens.to(device), use_cache=False, logits_to_keep=slice(126, 127))
        logits = out.logits[0, 0].float().cpu()
        sampled = torch.multinomial(logits.softmax(-1), 1).item()
        saved = logits.log_softmax(-1)[sampled]
    tokens[0, 127] = sampled
    tokens[:, 128:160] = torch.randint(3, 64, (1, 32))
    model.train()
    out = model(input_ids=tokens.to(device), use_cache=False, logits_to_keep=slice(126, 158))
    logp = out.logits[0, 0].float().cpu().log_softmax(-1)[sampled]
    same = (logp.detach().view(torch.int32) == saved.view(torch.int32)).item()
    print(f"rank={rank} sampled={sampled} infer={saved.item()} train={logp.item()} equal={same}", flush=True)
    (-logp).backward()
    grads = [p.grad for n, p in model.named_parameters() if ".mlp.experts." in n]
    ok = same and torch.isfinite(logp).item() and all(g is not None and torch.isfinite(g).all().item() for g in grads)
    status = torch.tensor([int(ok)], dtype=torch.int32, device=device)
    dist.all_reduce(status)
    if status.item() != size:
        raise RuntimeError("Probe failed exact recomputation or backward")
    if not rank:
        print(f"PASS small HP EP{size} actor forward, exact action and backward. Fixture only.", flush=True)


if __name__ == "__main__":
    try:
        run(*start())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
