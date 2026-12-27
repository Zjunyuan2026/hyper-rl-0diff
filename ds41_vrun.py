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
"""Run HP and a separate vLLM replica on each Die, using explicit EP groups."""
import json
import os
from pathlib import Path
import sys
import tempfile


def configure_native_opp(*, isolate=False, moe_graph=False):
    """Register paged kernels before CANN initialization, after HP's training operators."""
    if moe_graph:
        # The multi-node launcher requests queue 2, which rejects ACL graph capture.
        os.environ["TASK_QUEUE_ENABLE"] = "1"
        if os.environ.get("RANK", "0") == "0":
            print("FLASH graph_queue", json.dumps(dict(TASK_QUEUE_ENABLE=1)), flush=True)
    vendor = "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
    if isolate:
        # Only for the inference-only control process. HP needs the training ABI for backward.
        for key in ("ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH"):
            if key in os.environ:
                paths = os.environ[key].split(":")
                exclude = {"train_smla_paged", "train_smla_v1"}
                os.environ[key] = ":".join(p for p in paths if exclude.isdisjoint(Path(p).parts))
    paths = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":")
    if vendor not in paths:
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join(filter(None, [*paths, vendor]))


def _init_local_group(dist) -> None:
    """Let the OS bind a free port and keep the same listener through HCCL init."""
    store = dist.TCPStore("127.0.0.1", 0, 1, True)
    os.environ["MASTER_PORT"] = str(store.port)
    dist.init_process_group("hccl", store=store, rank=0, world_size=1)


def configure_epoch_memory():
    """Request base pages in this Linux worker before loading torch or allocating optimizer state."""
    import ctypes

    prctl = ctypes.CDLL(None, use_errno=True).prctl
    prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    set_thp_disable, get_thp_disable = 41, 42
    if prctl(set_thp_disable, 1, 0, 0, 0) or prctl(get_thp_disable, 0, 0, 0, 0) != 1:
        print("FLASH worker_memory_warning", os.environ.get("RANK"), ctypes.get_errno(), flush=True)
    elif os.environ.get("RANK") == "0":
        print("FLASH worker_memory", json.dumps(dict(thp_disabled=True)), flush=True)


def initialize(*, inference_probe=False, epoch=False):
    rank, local, size = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    host, port = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]) + 7
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(local), VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", LOCAL_WORLD_SIZE="1",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT="0")
    for key in ("TORCHELASTIC_USE_AGENT_STORE", "VLLM_BATCH_INVARIANT", "RAY_ADDRESS"):
        os.environ.pop(key, None)
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    from ds41_vengine import topology
    from hyper_rl.unified_execution.batch_invariant import initialize_batch_invariant
    from hyper_rl.unified_execution.models.deepseek_v41.builder import select_backends
    if not inference_probe:
        import cann_ops_transformer  # noqa: F401

    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    _init_local_group(dist)
    policy = initialize_batch_invariant({})
    expected = None if inference_probe else select_backends(fused=True, indexer="cann", attention="cann")
    if policy["level"] != 3:
        raise RuntimeError("Level 3 required")
    all_ranks, ep, pair = topology(host, port, rank, size, timeout_minutes=30 if epoch else 12)
    if (all_ranks.rank(), ep.rank(), pair.rank()) != (rank, rank % (size // 2), rank // (size // 2)):
        raise RuntimeError("Inconsistent HCCL member rank")
    if rank == 0:
        print("FLASH HCCL", size, ep.size(), pair.size(), flush=True)
    if inference_probe:
        print("NATIVE OPP isolated", os.environ.get("ASCEND_CUSTOM_OPP_PATH"), flush=True)
        return rank, device, expected, all_ranks, ep, pair
    # Bind the continuous forward, metadata and gradient APIs before loading vLLM's paged vendor.
    from hyper_parallel.components.ops.impl.dsa._sparse_flash_mla import sparse_flash_mla
    q = torch.zeros(1, 16, 128, 512, dtype=torch.bfloat16, device=device, requires_grad=True)
    kv = torch.ones(1, 1, 128, 512, dtype=torch.bfloat16, device=device, requires_grad=True)
    sink = torch.zeros(16, device=device, requires_grad=True)
    result = sparse_flash_mla(q, kv, None, None, sink, 512**-0.5, 0, 128, 0, ((0, 128, 0, 0, 0),))
    result.float().mean().backward()
    torch.npu.synchronize()
    if rank == 0:
        print("FLASH continuous API ready", os.environ.get("ASCEND_CUSTOM_OPP_PATH"), flush=True)
    return rank, device, expected, all_ranks, ep, pair


def probe(rank, device, expected, world, ep, pair):
    import torch
    import torch.distributed as dist
    from ds41_experts import shard_experts
    from ds41_vengine import Engine
    from tests.support.deepseek_v41 import fused_recipe
    from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import model_factory
    from hyper_rl.unified_execution.models.deepseek_v41.builder import guard_backends

    torch.manual_seed(41)
    width = 128
    with tempfile.TemporaryDirectory() as tmp:
        recipe = fused_recipe(Path(tmp), capacity=width)
        recipe["config"].update(v41_compress_ratios=[0, 0, 2, 1], v41_kv_source_layer_ids=[2, 3],
                                v41_index_source_layer_ids=[2, 3])
        cfg = build_config(recipe["config"], recipe["engram_assets_path"])

        def factory():
            obj = model_factory(dict(use_mega_gate=True, use_mega_mhc=True, use_mega_moe=False))(cfg).bfloat16()
            values = []
            for layer in obj.model.layers:
                for key in ("gate_up_proj", "down_proj"):
                    p = getattr(layer.mlp.experts, key)
                    values.append(p.detach().chunk(ep.size())[ep.rank()].clone())
                    setattr(layer.mlp.experts, key, torch.nn.Parameter(torch.empty_like(p, device="meta")))
            shard_experts(obj, ep)
            for layer in obj.model.layers:
                for key in ("gate_up_proj", "down_proj"):
                    setattr(layer.mlp.experts, key, torch.nn.Parameter(values.pop(0)))
            obj.to(device)
            guard_backends(obj, expected, device)
            return obj

        actor = factory()
        engine = Engine(recipe["config"], width, factory, actor, rank)
        for version in (0, 1):
            prompt = [0] + list(range(4, 38))
            ids, raw = engine.generate(prompt, 4, 333 + rank)
            engine.release()
            tokens = torch.full((1, width), 2, dtype=torch.long, device=device)
            tokens[0, :len(prompt)+len(ids)] = torch.tensor(prompt + ids, device=device)
            out = actor(input_ids=tokens, use_cache=False, logits_to_keep=slice(34, 38))
            lp = out.logits[0].float().log_softmax(-1).gather(1, torch.tensor(ids, device=device)[:, None]).flatten()
            print("FLASH probe", rank, version, raw.tolist(), lp.detach().cpu().tolist(), flush=True)
            if not torch.equal(lp.detach().cpu().view(torch.int32), raw.view(torch.int32)):
                raise RuntimeError("Raw logprob mismatch")
            if version == 0:
                (-lp.mean()).backward()
                with torch.no_grad():
                    grad = actor.lm_head.weight.grad.float()
                    dist.all_reduce(grad, group=world)
                    actor.lm_head.weight.add_(grad.to(actor.lm_head.weight.dtype), alpha=-0.01)
                actor.zero_grad(set_to_none=True)
                engine.publish(actor, 1)
        dist.barrier(group=world)
        if rank == 0:
            print("PASS independent vLLM EP probe", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        probe(*initialize())
    else:
        spec = json.loads(Path(sys.argv[1]).read_bytes())
        epoch = spec.get("gsm8k_epoch", False)
        strict = spec.get("strict256", False)
        if strict:
            os.environ["TASK_QUEUE_ENABLE"] = "1"
        if epoch or strict:
            configure_epoch_memory()
        if spec.get("native"):
            configure_native_opp(moe_graph=spec.get("moe_graph", False))
        topology = initialize(epoch=epoch or strict)
        from ds41_vtrain import run
        run(Path(sys.argv[1]), *topology)
