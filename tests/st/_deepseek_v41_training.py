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
"""TP1 HP Actors and independent vLLM queues in isolated OPP environments on A2."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import torch_npu
from safetensors.torch import load_file, save_file

from hyper_parallel.components.ops import ops
from hyper_parallel.core.fully_shard.hsdp_utils import GroupInfo
from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import model_factory
from hyper_parallel.trainer.config import normalize_distributed_setup_overrides
from hyper_parallel.trainer.runtime.distributed import create_distributed_setup_from_config
from hyper_rl.algorithm import build_algorithm
from hyper_rl.config.loader import load_config
from hyper_rl.config.resolve import build_runtime_config
from hyper_rl.data.contracts import Trajectory
from hyper_rl.data.experience import ExperiencePreparer, build_experience_batch
from hyper_rl.rollout.base import GenerationSettings
from hyper_rl.trainer.distributed import run_synchronized
from hyper_rl.unified_execution.batch_invariant import initialize_batch_invariant
from hyper_rl.unified_execution.models.deepseek_v41.engram import is_engram_table, publication_state
from hyper_rl.unified_execution.models.deepseek_v41.training import snapshot_training_state
from hyper_rl.weight_sync.packed_weight import (
    build_packed_weight_buckets, materialize_packed_weight_bucket, unpack_packed_weights,
)
from hyper_rl.workers.adapters.context_parallel import gather_cp_log_probs
from hyper_rl.workers.actor import Actor
from hyper_rl.workers.engine.model import build_role_model
from hyper_rl.workers.engine.optimizer import build_role_optimizer
from hyper_rl.workers.targets import TargetPreparer
from tests.support.deepseek_v41 import full_decode_config, fused_recipe, generate_full_decode


def _wait(path: Path) -> Path:
    deadline = time.monotonic() + 780
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"Peer did not publish {path.name}")
        time.sleep(0.25)
    return path


def _rollout(root: Path, backend: str, full_decode: bool, reuse: bool) -> None:
    # Only the rollout process may import vLLM-Ascend and register its paged MLA.
    from vllm import LLM, ModelRegistry, SamplingParams
    from hyper_rl.unified_execution.models.deepseek_v41.rollout import (
        incremental_config, register_replay, reload_incremental_state,
    )

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world not in (1, 2):
        raise ValueError("The two-prompt rollout fixture requires one or two DP ranks")
    if full_decode and (backend == "local") != (world == 1):
        raise ValueError("The FULL_DECODE_ONLY fixture requires DP=EP")
    indexer = "cann" if full_decode else "native"
    folder = root / "paged"
    if rank == 0:
        folder.mkdir()
        recipe = fused_recipe(folder, capacity=1152)
        if not reuse:
            recipe["config"].update(v41_compress_ratios=[0, 0, 2, 1], v41_kv_source_layer_ids=[2, 3],
                                    v41_index_source_layer_ids=[2, 3])
        recipe.update(attention_backend="ascend_paged_bf16", swa_backend="aligned", indexer_backend=indexer)
        cfg = build_config(recipe["config"], recipe["engram_assets_path"])
        cfg.engram_n_heads, cfg.engram_max_ngram_size = 2, 3
        cfg.save_pretrained(root / "actor")
        model = model_factory(dict(use_mega_gate=True, use_mega_mhc=True, use_mega_moe=False))(cfg).bfloat16()
        save_file(model.state_dict(), root / "actor/model.safetensors")
        del model
        (folder / "model.safetensors").symlink_to(root / "actor/model.safetensors")
        sizes = () if full_decode else (1, 2, 4, 8, 32, 129)
        metadata = incremental_config(recipe, moe_graph_sizes=sizes, moe_graph_pad=bool(sizes), moe_backend=backend)
        (folder / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
        (folder / "ready").touch()
    else:
        _wait(folder / "ready")
    options = dict(distributed_executor_backend="external_launcher", additional_config={"enable_cpu_binding": False},
                   data_parallel_size=world, enable_expert_parallel=backend != "local") if world > 1 else {}
    if full_decode:
        options["compilation_config"] = full_decode_config()
    register_replay(ModelRegistry)
    engine = LLM(**options, model=str(folder), dtype="bfloat16", enforce_eager=not full_decode,
                 skip_tokenizer_init=True, max_model_len=1152, max_num_seqs=4, max_num_batched_tokens=129,
                 block_size=128, enable_prefix_caching=True, enable_chunked_prefill=True, async_scheduling=False,
                 gpu_memory_utilization=0.32, seed=41)
    sampling = SamplingParams(max_tokens=5, temperature=1., top_k=-1, top_p=1., logprobs=0,
                              ignore_eos=True, detokenize=False)
    generator = torch.Generator().manual_seed(41)
    prompts = [torch.randint(4, 64, (n,), generator=generator).tolist() for n in (131, 1057)]
    prompts = prompts[rank::world]
    for version in (0, 1):
        if version:
            state = load_file(_wait(root / "updated.safetensors"))
            reload_incremental_state(engine, state, indexer=indexer, fusion="ascend_bf16", swa="aligned")
        requests = [{"prompt_token_ids": p} for p in prompts for _ in range(2)]
        if full_decode:
            outputs = generate_full_decode(engine, requests, sampling)
        else:
            before = engine.apply_model(lambda worker: worker.moe_graph_stats())[0]
            outputs = engine.generate(requests, sampling, use_tqdm=False)
            after = engine.apply_model(lambda worker: worker.moe_graph_stats())[0]
            if not after or any(new.get("replays", 0) <= old.get("replays", 0)
                                for old, new in zip(before, after, strict=True)):
                raise AssertionError("Expected MoE graph replay on live requests in every layer")
        actions = []
        for request, result in zip(requests, outputs, strict=True):
            reply = result.outputs[0]
            tokens = list(reply.token_ids)
            if list(result.prompt_token_ids) != request["prompt_token_ids"] or len(tokens) != 5:
                raise AssertionError("Incomplete or misaligned rollout")
            raw = [row[t].logprob for row, t in zip(reply.logprobs, tokens, strict=True)]
            actions.append([request["prompt_token_ids"], tokens, raw])
        if world > 1:
            from vllm.distributed import get_dp_group

            # Reassemble the two complete prompt groups for the Actor without exchanging any KV.
            groups = [None] * world
            dist.all_gather_object(groups, actions, group=get_dp_group().cpu_group)
            actions = [sample for group in groups for sample in group]
            if rank:
                continue
        tmp = root / "sampling.tmp"
        tmp.write_text(json.dumps(actions), encoding="utf-8")
        tmp.rename(root / f"actions-{version}.json")
        print("SAMPLED", version, len(actions), "DP", world, backend, flush=True)
    if world > 1:
        from vllm.distributed import destroy_distributed_environment, destroy_model_parallel

        engine.apply_model(lambda worker: worker.close_moe())
        destroy_model_parallel()
        destroy_distributed_environment()


def _experience(root: Path, version: int, mesh):
    rows = []
    samples = json.loads(_wait(root / f"actions-{version}.json").read_text(encoding="utf-8"))
    for i, (prompt, actions, raw) in enumerate(samples):
        if (i // 2) % mesh.dp_size != mesh.dp_rank:
            continue
        tokens = torch.tensor(prompt + actions, device="npu")
        mask = torch.arange(len(tokens), device="npu") >= len(prompt)
        scores = torch.zeros(len(tokens) - 1, device="npu")
        scores[mask[1:]] = torch.tensor(raw, dtype=torch.float32, device="npu")
        rows.append(Trajectory(
            trajectory_id=str(i), prompt_id=str(i // 2), group_id=str(i // 2), policy_version=version,
            worker_policy_version=version, turns=(), token_ids=tokens, attention_mask=torch.ones_like(mask),
            action_mask=mask, rollout_log_probs=scores, reward=float(i % 2), reward_components={},
            done=True, truncated=False, terminal_reason="length",
        ))
    settings = GenerationSettings(5, 1., 1., -1, True, 0, 2, collect_log_probs=True)
    return build_experience_batch(tuple(rows), 0., settings, {})


def _assert_equal(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    actual, expected = actual.detach().cpu(), expected.detach().cpu()
    if actual.dtype != torch.float32 or expected.dtype != torch.float32 or not actual.numel():
        raise AssertionError(f"{label} requires nonempty FP32 action scores")
    if not torch.isfinite(actual).all() or not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
        raise AssertionError(f"{label} differs: {actual} vs {expected}")


def _snapshot(model, schema, *, initial=False):
    """Exercise the Trainer's full-gather buckets before the isolated worker reloads its snapshot."""
    if dist.get_world_size() == 1:
        return snapshot_training_state(model, schema, initial=initial)
    state = model.state_dict()
    if state.keys() != schema.keys():
        raise AssertionError("Unexpected HP parameters before publication")
    if not initial:
        state = publication_state(state)
    result = {}
    for bucket in build_packed_weight_buckets(state, 64 * 1024**2):
        payload = materialize_packed_weight_bucket(state, bucket, device=torch.device("npu"))
        if payload is not None:
            for name, tensor in unpack_packed_weights(payload, bucket.worker_metadata()):
                if tensor.dtype != schema[name] and (tensor.dtype, schema[name]) != (torch.float32, torch.bfloat16):
                    raise AssertionError(f"Unexpected publication dtype for {name}")
                result[name] = tensor.to(device="cpu", dtype=schema[name], copy=True).contiguous()
    if dist.get_rank() == 0 and result.keys() != state.keys():
        raise AssertionError("Incomplete gathered policy")
    return result


def _train(root: Path, cp: int, ep: int, vp: int, shard: int | None) -> None:
    _wait(root / "actions-0.json")
    world = dist.get_world_size()
    dp, remainder = divmod(world, cp)
    if remainder or dp not in (1, 2):
        raise ValueError("The two-prompt fixture requires one or two DP ranks")
    cfg = load_config("examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml", [])
    path = str(root / "actor")
    paged = json.loads((root / "paged/config.json").read_text(encoding="utf-8"))
    indexer = paged["hp_recipe"]["indexer_backend"]
    cfg["model"].update(weights_path=path, tokenizer_path=path, training_backend="deepseek_v41_ascend_bf16",
                        indexer_backend=indexer)
    cfg["train"].update(plan_overrides=[], prompt_batch_size=2 // dp, response_mini_batch_size=4 // dp)
    cfg["rollout"].update(num_return_sequences=2, max_new_tokens=5)
    shard = dp if shard is None else shard
    cfg["train"].update(world_size=world, activation_checkpoint="off", reference_cpu_offload=False)
    cfg["train"]["accelerator"].update(ep_size=ep, cp_size=cp, vp_size=vp)
    cfg["train"]["fsdp_config"].update(dp_shard_size=shard, comm_fusion=False)
    # The colocated Trainer validates equal world sizes. This fixture launches only its Actor role
    # and compares against independently launched TP1 samplers.
    cfg["rollout"]["vllm"].update(model_path=path, data_parallel_size=world)
    cfg["algorithm"]["kl_coef"] = 0.
    algorithm = build_algorithm(cfg["algorithm"])
    runtime = build_runtime_config(cfg)
    setup = create_distributed_setup_from_config(runtime)
    normalize_distributed_setup_overrides(setup, runtime)
    if cp > 1 and setup.strategy_config is None:
        setup.strategy_config = runtime.fsdp_config
    mesh = setup.mesh_context
    if (mesh.dp_size, mesh.cp_size, mesh.ep_size, mesh.vp_size, mesh.tp_size) != (dp, cp, ep, vp, 1):
        raise AssertionError("Unexpected HP parallel layout")
    if (mesh.dp_shard_size, mesh.dp_replicate_size) != (shard, world // shard):
        raise AssertionError("Unexpected HSDP storage mesh")
    if runtime.training.global_batch_size != 2:
        raise AssertionError("Parameter sharding changed the logical prompt batch")
    dp_mesh = mesh.device_mesh["dp"] if cp > 1 and dp > 1 else mesh.dp_cp_mesh
    info = GroupInfo(group_name="rl_dp", group=dp_mesh.get_group() if dp > 1 else None, rank_size=dp)
    model = build_role_model(runtime, setup, frozen=False, token_log_probs_mode="dense")
    expert_type = type(model.model.layers[0].mlp.experts).__name__
    print(f"ACTOR {dist.get_rank()} DP {mesh.dp_rank} CP {mesh.cp_rank} EP {mesh.ep_rank} "
          f"VP {mesh.vp_size} {expert_type} HSDP {mesh.dp_replicate_size}x{mesh.dp_shard_size}", flush=True)
    initial = load_file(root / "actor/model.safetensors")
    schema = {name: value.dtype for name, value in initial.items()}
    restored = _snapshot(model, schema, initial=True)
    if dist.get_rank() == 0 and (initial.keys() != restored.keys() or
                                 any(not torch.equal(v, restored[k]) for k, v in initial.items())):
        raise AssertionError("HP pretrained loader changed the Actor state")
    optimizer, scheduler = build_role_optimizer(runtime, model)
    optimized = {id(param) for group in optimizer.param_groups for param in group["params"]}
    for name, param in model.named_parameters():
        if is_engram_table(name) and (param.requires_grad or id(param) in optimized):
            raise AssertionError(f"Frozen Engram table entered training: {name}")
    actor = Actor(model, algorithm, 1, optimizer=optimizer, lr_scheduler=scheduler, device=torch.device("npu"),
                  dp_size=dp, dp_group_info=info, response_mini_batch_size=4 // dp, gradient_sync_each_micro_batch=True)
    targets = TargetPreparer(actor=actor, algorithm=algorithm, critic=None, reference_actor=None,
                             run_synchronized=run_synchronized, experience_preparer=ExperiencePreparer(algorithm, info),
                             old_log_prob_source=cfg["train"]["old_log_prob_source"])
    for version in (0, 1):
        rollout = _experience(root, version, mesh)
        raw = rollout.rollout_log_probs.clone()
        batch, _ = targets.prepare(rollout, collect_diagnostics=False, timings={})
        mask = batch.loss_action_mask.bool()
        if batch.worker_policy_version != version or int(mask.sum()) != 20 // dp:
            raise AssertionError("Unexpected policy version or action count")
        _assert_equal(batch.old_log_probs[mask], raw[mask], "O/R")
        actor.train()
        for i, live in enumerate(mask):
            current = actor.sequence_log_probs(batch.sequences[i:i+1], batch.attention_mask[i:i+1], cp_local=True)
            if not current.requires_grad:
                raise AssertionError("Missing training graph")
            if cp > 1:
                current = gather_cp_log_probs(current.detach(), model.unified_cp_mesh)[:, :live.numel()]
            _assert_equal(current[0, live], raw[i, live], "T/R")
            del current
        if not mesh.cp_rank:
            print(f"MATCH {version} {int(mask.sum())} R=O=T DP {mesh.dp_rank}", flush=True)
        if not version:
            update = actor.update(batch)
            if not math.isfinite(update.gradient_norm) or update.gradient_norm <= 0 or update.optimizer_steps != 1:
                raise AssertionError(f"Unexpected GRPO update {update}")
            if update.old_current_log_ratio_abs != 0 or update.valid_tokens != 20:
                raise AssertionError(f"Training anchors changed during update {update}")
            state = _snapshot(model, schema)
            if dist.get_rank() != 0:
                continue
            for name in ("lm_head.weight", "model.layers.2.self_attn.q_b_proj.weight",
                         "model.layers.2.mlp.experts.down_proj"):
                if torch.equal(state[name], initial[name]) or not torch.isfinite(state[name]).all():
                    raise AssertionError(f"Expected a finite update to {name}")
            tmp = root / "updating.safetensors"
            save_file(state, tmp)
            tmp.rename(root / "updated.safetensors")
            print("UPDATE", update, flush=True)
    used = dict((k, backend) for k, _, backend in ops.used_backends())
    if (used.get("deepseek_sparse_attention") != "cann" or used.get("swiglu") != "native"
            or used.get("dsa_indexer") != indexer):
        raise AssertionError(f"Unexpected training operators {used}")
    print(f"PASS DS4.1 continuous HP Actor rank={dist.get_rank()} {used}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("actor", "rollout"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full-decode", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--rollout-moe", choices=("local", "mc2", "cann_megamoe"), default="local")
    parser.add_argument("--cp", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--vp", type=int, default=1)
    parser.add_argument("--dp-shard-size", type=int, help="Dense HP parameter shard group size")
    args = parser.parse_args()
    torch_npu.npu.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.manual_seed(41)
    initialize_batch_invariant({})
    if args.role == "rollout":
        _rollout(args.directory.resolve(), args.rollout_moe, args.full_decode, args.reuse)
    else:
        if "RANK" in os.environ:
            dist.init_process_group("hccl")
        else:
            init_method = (args.directory.resolve() / "hccl").as_uri()
            dist.init_process_group("hccl", init_method=init_method, rank=0, world_size=1)
        try:
            _train(args.directory.resolve(), args.cp, args.ep, args.vp, args.dp_shard_size)
        finally:
            dist.destroy_process_group()
