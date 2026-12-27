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
"""Full Flash training with standalone vLLM sampling and explicit shard updates."""
from contextlib import contextmanager, ExitStack, nullcontext
import gc
import json
import random
import time

import torch
import torch.distributed as dist

from ds41_storage import load
from ds41_train import LIMIT as LONG_LIMIT, WIDTH as LONG_WIDTH, PinnedSpill, dataset, offload
from ds41_update import ShardedAdam
from ds41_vengine import Engine
from hyper_rl.algorithm.reward import extract_answer

WIDTH = 128
LIMIT = 12


@contextmanager
def activation_context(actor, device, count, pool=None):
    """Spill saved tensors inside the first decoder layers, or the entire original pass at 40."""
    stats = {"bytes": 0}
    if count == 0:
        yield stats
        return
    if pool is not None:
        pool.reset()
    spill = offload(actor, device, stats=stats, pool=pool)
    if count == 40:
        with spill:
            yield stats
        return
    layers = actor.model.layers
    if len(layers) != 40 or not 0 < count < 40:
        raise ValueError("Selective offload requires a prefix of the 40 Flash decoder layers")
    visited = set()
    # Enter saved_tensors_hooks only during the selected forward calls. The packed
    # tensors retain their unpack function until backward, even after the scope exits.
    with ExitStack() as handles, ExitStack() as active:
        def enter(layer, _args):
            visited.add(layer)
            active.enter_context(spill)

        def leave(_layer, _args, _output):
            active.close()

        for index in range(count):
            layer = layers[index]
            handles.callback(layer.register_forward_pre_hook(enter).remove)
            handles.callback(layer.register_forward_hook(leave).remove)
        yield stats
        if len(visited) != count or not stats["bytes"]:
            raise RuntimeError(f"Selective offload missed decoder activations: {len(visited)}/{count} layers")


def _summarize(rows):
    summary = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        ordered = sorted(values)
        summary[name] = [round(ordered[i], 4) for i in (0, (len(rows)-1)//2, (95*len(rows)-1)//100, -1)]
        summary[name].append(values.index(ordered[-1]))
    return summary


def _profile(values, device, world, output, version, phase, status):
    names = sorted(values)
    local = torch.tensor([values[key] for key in names], dtype=torch.float32, device=device)
    gathered = local.new_empty(world.size() * len(names))
    dist.all_gather_into_tensor(gathered, local, group=world)
    if world.rank() == 0:
        rows = [dict(zip(names, row)) for row in gathered.view(world.size(), -1).tolist()]
        (output / f"{phase}-{version}.json").write_text(json.dumps(rows, allow_nan=False))
        summary = _summarize(rows)
        layers = [key for key in names if key.startswith("layer_")]
        if layers:
            slowest = max(layers, key=lambda key: summary[key][3])
            summary = {k: v for k, v in summary.items() if k not in layers or k == slowest}
        status(phase, version=version, columns="min,p50,p95,max,slow_rank", **summary)


@contextmanager
def _layer_clock(actor, times):
    """Measure host progress, including waits already present in each EP layer."""
    with ExitStack() as handles:
        def mark(_layer, _args, _output):
            times.append(time.monotonic())

        for layer in actor.model.layers:
            handles.callback(layer.register_forward_hook(mark).remove)
        times.append(time.monotonic())
        yield


def short_data(meta):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq

    tok = Tokenizer.from_file(str(meta / "tokenizer.json"))
    data = pq.read_table(meta / "train.parquet", columns=["question", "answer"]).to_pydict()
    rows = list(range(len(data["question"])))
    random.Random(41).shuffle(rows)
    entries = []
    for row in rows:
        text = data["question"][row].strip() + '\nReturn only the final numeric answer formatted as "#### NUMBER".'
        prompt = [0] + tok.encode("<｜User｜>" + text + "<｜Assistant｜>", add_special_tokens=False).ids
        target = extract_answer(data["answer"][row])
        if len(prompt) <= WIDTH - LIMIT and target is not None:
            entries.append((row, prompt, target))
        if len(entries) == 128:
            return tok, entries
    raise ValueError("Not enough GSM8K questions")


def generate_actions(engine, prompt, limit, seed):
    """Every EP peer runs the same number of calls. Only count actions through the first EOS."""
    ids, saved = engine.generate(prompt, limit, seed)
    n = ids.index(1) + 1 if 1 in ids else len(ids)
    if len(ids) != limit or len(saved) != limit:
        raise RuntimeError("Incomplete EP generation")
    return ids[:n], saved[:n].clone()


def run(path, rank, device, expected, world, ep, pair):
    from pathlib import Path
    from hyper_rl.unified_execution.batch_invariant import verify_batch_invariant

    def status(event, **values):
        if not rank:
            print("FLASH", event, json.dumps(values, allow_nan=False, ensure_ascii=False), flush=True)

    def reduce(values):
        stats = torch.tensor(values, dtype=torch.int32, device=device)
        dist.all_reduce(stats, group=world)
        return stats.tolist()

    spec = json.loads(path.read_bytes())
    native = spec.get("native", False)
    full = spec.get("full_rollout", False)
    strict = spec.get("strict256", False)
    if type(strict) is not bool or (strict and (native or full or spec.get("batch4_trial") or spec.get("gsm8k_epoch"))):
        raise ValueError("Strict long responses require the independent worker")
    long_answers = full or strict
    pinned = spec.get("pinned_spill", False)
    pipeline = spec.get("pipeline_adam", False)
    compact_ep = spec.get("compact_ep", False)
    if not isinstance(compact_ep, bool) or (compact_ep and not long_answers):
        raise ValueError("Compact expert routing requires long rollouts")
    moe_graph = spec.get("moe_graph", False)
    if not isinstance(moe_graph, bool) or (moe_graph and not full):
        raise ValueError("MoE decode graphs require full native rollouts")
    activation_offload = spec.get("activation_offload", True)
    offload_layers = spec.get("offload_layers", 40 if activation_offload else 0)
    if (not isinstance(pinned, bool) or not isinstance(pipeline, bool)
            or (pinned and not long_answers) or (pipeline and not full) or (pinned and not offload_layers)):
        raise ValueError("Invalid native training performance settings")
    if (type(offload_layers) is not int or not 0 <= offload_layers <= 40
            or activation_offload is not (offload_layers > 0) or (not long_answers and offload_layers != 40)):
        raise ValueError("Invalid activation offload settings for this rollout")
    if full and not native:
        raise ValueError("Full rollout requires native vLLM")
    width, limit = (LONG_WIDTH, LONG_LIMIT) if long_answers else (WIDTH, LIMIT)
    backend = "native" if native else "vllm"
    if not spec.get("vllm") or world.size() != 256 or ep.size() != 128 or pair.size() != 2:
        raise RuntimeError("Require 256 ranks and independent vLLM")
    output = path.parent
    meta = Path(spec["metadata"])
    model_args = (Path(spec["model"]), meta, Path(spec["stage"]), ep, device, expected)
    status("loading", world=256, ep=128, engine=backend)
    actor = load(*model_args, compact_ep=compact_ep)
    opt = ShardedAdam(actor, pair, world_group=world, pipeline=pipeline)
    pool = PinnedSpill() if pinned else None
    steps = spec.get("strict_steps", 2)
    if type(steps) is not int or (steps != 2 and not (strict and steps == 10)):
        raise ValueError("Unsupported update count")
    trials = 8 if full else steps + 2
    if long_answers:
        status("offload", activation=activation_offload, layers=offload_layers, optimizer="cpu")
        status("performance", compact_ep=compact_ep, pinned_spill=pinned, pipeline_adam=pipeline,
               threads=torch.get_num_threads(),
               buckets=len(opt.parts))
        if spec.get("prompt_format") != "miles_chat":
            raise RuntimeError("Expected a Miles chat run manifest")
        if spec.get("batch4_trial"):
            from ds41_batch_trial import trial
            return trial(spec, output, actor, opt, pool, ep, status)
        if strict and spec.get("questions_per_step") == 128:
            from ds41_strict_batch import run_batches
            return run_batches(output, meta, model_args, actor, opt, pool, steps, status)
        tok, entries = dataset(meta, count=trials * 32, chat=True)
        status("prompt", mode="miles_chat", suffix=entries[0][1][-2:])
    else:
        tok, entries = short_data(meta)
    dist.barrier(group=world)
    actor_bytes = torch.npu.memory_allocated()
    status("starting_vllm", allocated_gib=actor_bytes / 2**30)
    if native:
        from ds41_native import NativeEngine
        if spec.get("paged_opp"):
            from ds41_native import check_attention_branches
            check_attention_branches(meta, device, rank)
        engine = NativeEngine(meta, Path(spec["stage"]), ep, actor, rank, capacity=max(256, width),
                              moe_graph=moe_graph)
        status("native_decoder", implementation=engine.implementation, layers=40, experts=384)
    else:
        engine = Engine(json.loads((meta / "config.json").read_bytes()), width,
                        lambda: load(*model_args, empty_replica=True, compact_ep=compact_ep), actor, rank,
                        strict256=strict)
    reports = []
    dist.barrier(group=world)
    status("published", version=0, tensors=len(actor.state_dict()), ranks=256)

    def sample(prompt, row, seed, count, phase):
        ids, lp = generate_actions(engine, prompt, count, seed)
        if moe_graph:
            stats = engine.graph_stats()
            if stats["batch_replays"] < count - 1:
                raise RuntimeError(f"Missing native MoE graph replays: {stats}")
            status("moe_graph", phase=phase, **stats)
        if full or (strict and phase == "train"):
            lengths = torch.tensor([len(ids), int(ids[-1] == 1), int(len(ids) > 1),
                                    int(not torch.isfinite(lp).all())], device=device, dtype=torch.int32)
            dist.all_reduce(lengths, group=world)
            total, eos, multi, bad = lengths.tolist()
            if not multi or bad:
                raise RuntimeError(f"Unusable {phase} rollout: multi={multi} nonfinite={bad}")
            status("generation", phase=phase, version=engine.version, tokens=total, eos=eos,
                   at_limit=256-eos, mean_tokens=round(total / 256, 2))
            if not rank:
                status("sample", phase=phase, version=engine.version, row=row, tokens=len(ids),
                       question=tok.decode(prompt, skip_special_tokens=True),
                       response=tok.decode(ids, skip_special_tokens=True))
        return ids, lp

    for trial in range(trials):
        version = opt.version
        if version == steps:
            break
        if engine.version != version:
            raise RuntimeError("Stale vLLM version")
        verify_batch_invariant({})
        row, prompt, target = entries[trial * 32 + rank // 8]
        status("vllm_rollout", version=version, trial=trial, actions=limit)
        started = time.monotonic()
        seed = 82000 + trial * 256 + rank
        trace = engine.trace if full and not rank and not version else None
        if trace is not None:
            trace.start(len(prompt))
        ids, saved = sample(prompt, row, seed, limit, "train")
        n = len(ids)
        reward = int(extract_answer(tok.decode(ids, skip_special_tokens=True)) == target)
        local = torch.tensor([row, reward], dtype=torch.int32, device=device)
        all_rows = local.new_empty(512)
        dist.all_gather_into_tensor(all_rows, local, group=world)
        rows, rewards = all_rows.cpu().view(32, 8, 2).unbind(-1)
        if (rows != rows[:, :1]).any() or len(rows.unique()) != 32:
            raise RuntimeError("Bad prompt group")
        rewards = rewards.float()
        mean, std = rewards.mean(1, keepdim=True), rewards.std(1, keepdim=True)
        mixed, correct = int((std > 0).sum()), int(rewards.sum())
        status("rewards", mixed=mixed, correct=correct)
        generated = time.monotonic()
        if not mixed:
            status("retry", trial=trial, reason="no within-group reward variation")
            continue
        advantage = ((rewards - mean) / (std + 1e-6)).flatten()[rank].item()
        engine.release()
        dist.barrier(group=world)
        allocated = torch.npu.memory_allocated()
        retained = torch.tensor([allocated - actor_bytes], device=device, dtype=torch.int64)
        dist.all_reduce(retained, op=dist.ReduceOp.MAX, group=world)
        status("vllm_released", allocated_gib=allocated / 2**30, max_extra_gib=retained.item() / 2**30)
        if retained.item() > 6 * 2**30:
            raise RuntimeError("vLLM still holds too much memory for HP backward")
        released = time.monotonic()
        tokens = torch.full((1, width), 2, dtype=torch.long)
        tokens[0, :len(prompt)+n] = torch.tensor(prompt + ids)
        actor.train()
        if trace is not None:
            trace.attach(actor, native=False)
        with activation_context(actor, device, offload_layers, pool) as spill:
            begin = len(prompt) - 1
            times = []
            clock = _layer_clock(actor, times) if full else nullcontext()
            with clock:
                logits = actor(input_ids=tokens.to(device), use_cache=False,
                               logits_to_keep=slice(begin, begin + n)).logits[0].float()
            if full:
                torch.npu.synchronize()
                actor_done = time.monotonic()
            if trace is not None:
                trace.finish(n)
            trace_done = time.monotonic()
            scores = logits.log_softmax(-1).gather(1, torch.tensor(ids, device=device)[:, None]).flatten().cpu()
            mismatch = scores.detach().view(torch.int32) != saved.view(torch.int32)
            if not native and mismatch.any():
                pos = int(mismatch.nonzero()[0])
                print(f"DIFF rank={rank} i={pos} sampled={saved[pos]} hp={scores[pos].item()}", flush=True)
            scores_done = time.monotonic()
            total, diff, bad = reduce([n, int(mismatch.sum()), int((~torch.isfinite(scores.detach() + saved)).sum())])
            status("drift" if native else "0diff", version=version, tokens=total, bitdiff=diff, nonfinite=bad)
            if bad or (diff and not native) or not scores.requires_grad:
                raise RuntimeError("HP vs vLLM rescoring failed")
            first_hp = scores[0].detach().clone()
            ratio = (scores - saved).exp()
            if native and reduce([int(not torch.isfinite(ratio.detach()).all())])[0]:
                raise RuntimeError("Invalid importance ratio")
            loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).sum() * (256 / total)
            if long_answers:
                if pinned and offload_layers == 40:
                    # Full-pass hooks can also pack logits after the actor fence.
                    torch.npu.synchronize()
                status("hp_forward", version=version, allocated_gib=torch.npu.memory_allocated() / 2**30,
                       reserved_gib=torch.npu.memory_reserved() / 2**30, offloaded_gib=spill["bytes"] / 2**30,
                       pinned_gib=pool.bytes / 2**30 if pinned else 0)
                forward_done = time.monotonic()
            loss.backward()
        if strict:
            torch.npu.synchronize()
            gradients_ready = time.monotonic()
        if full:
            torch.npu.synchronize()
            gradients_ready = time.monotonic()
            peak = torch.tensor([torch.npu.max_memory_allocated()], device=device, dtype=torch.int64)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=world)
            max_peak_gib = peak.item() / 2**30
            metrics = dict(actor=actor_done-released, pack=spill.get("pack_s", 0.0),
                           head_fence=actor_done-times[-1], trace=trace_done-actor_done,
                           scores=scores_done-trace_done, loss_sync=forward_done-scores_done,
                           backward=gradients_ready-forward_done, peak_sync=time.monotonic()-gradients_ready)
            layers = {f"layer_{i}": b-a for i, (a, b) in enumerate(zip(times, times[1:]))}
            _profile({**metrics, **layers}, device, world, output, version+1, "hp_profile", status)
        record = dict(row=row, tokens=prompt + ids, prompt_length=len(prompt), version=version,
                      sampled=saved.tolist(), rescored=scores.detach().tolist(), reward=reward,
                      advantage=advantage, engine=backend, seed=seed)
        if strict:
            record["strict256"] = True
        if long_answers:
            record.update(full_rollout=full, prompt_format=spec["prompt_format"], activation_offload=activation_offload,
                          offload_layers=offload_layers, offloaded_bytes=spill["bytes"],
                          response=tok.decode(ids, skip_special_tokens=True))
        (output / f"step-{version + 1}-rank-{rank}.json").write_text(json.dumps(record))
        del loss, logits, ratio, scores
        gc.collect()
        torch.npu.empty_cache()
        status("optimizer", version=version, peak_gib=torch.npu.max_memory_allocated() / 2**30)
        backward_done = time.monotonic()
        report = opt.step()
        optimizer_done = time.monotonic()
        gc.collect()
        torch.npu.empty_cache()
        dist.barrier(group=world)
        updated = time.monotonic()
        if full:
            _profile(dict(opt.timing, cleanup_sync=updated-optimizer_done), device, world, output,
                     opt.version, "adam_profile", status)
            publish_start = time.monotonic()
        count = engine.publish(actor, opt.version)
        dist.barrier(group=world)
        published = time.monotonic()
        status("published", version=opt.version, tensors=count, ranks=256)
        # The old action and the new action share the prompt, so compare their first position.
        if full:
            status("post_rollout", version=opt.version, actions=limit)
        new_ids, new_lp = sample(prompt, row, seed, limit if full else 1, "post_publish")
        if full:
            post = dict(version=opt.version, row=row, seed=seed, tokens=new_ids, sampled=new_lp.tolist(),
                        response=tok.decode(new_ids, skip_special_tokens=True))
            (output / f"post-{opt.version}-rank-{rank}.json").write_text(json.dumps(post))
        with torch.no_grad():
            actor.eval()
            new_logits = actor(input_ids=tokens.to(device), use_cache=False,
                               logits_to_keep=slice(begin, begin + 1)).logits[0, 0].float().log_softmax(-1)
            hp_new = new_logits[new_ids[0]].cpu()
            original = new_logits[ids[0]].cpu()
            changed, mismatch, invalid = reduce([int(original != first_hp),
                                                 int(hp_new.view(torch.int32) != new_lp[0].view(torch.int32)),
                                                 int(not torch.isfinite(hp_new + new_lp[0] + original))])
        if not changed or invalid or (mismatch and not native):
            raise RuntimeError(f"New policy failed changed={changed} mismatch={mismatch}")
        report.update(changed_first_action=changed, correct=correct, mixed_groups=mixed, tokens=total,
                      bitdiff=diff, post_publish_bitdiff=mismatch, tensors_per_rank=count, engine=backend)
        if strict:
            if not all(report[key] > 0 for key in ("norm", "changed_dense", "changed_expert")) or count != 964:
                raise RuntimeError("Missing strict actor update or incomplete publication")
            checked = time.monotonic()
            report.update(strict256=True, activation_offload=activation_offload, offload_layers=offload_layers,
                          compact_ep=compact_ep, pinned_spill=pinned, rollout_s=generated-started,
                          release_s=released-generated, forward_loss_s=forward_done-released,
                          backward_s=gradients_ready-forward_done, record_cleanup_s=backward_done-gradients_ready,
                          optimizer_s=updated-backward_done, publish_s=published-updated,
                          post_check_s=checked-published, step_s=checked-started)
            status("strict_timing", version=opt.version, reward=correct/256, rollout_s=generated-started,
                   generated_tokens_s=total/(generated-started), seconds_per_decode_round=(generated-started)/limit,
                   step_s=checked-started)
        if native:
            checked = time.monotonic()
            report.update(rollout_s=generated-started, release_rescore_backward_s=backward_done-generated,
                          optimizer_s=updated-backward_done, publish_check_s=checked-updated)
            if full:
                report.update(activation_offload=activation_offload, offload_layers=offload_layers,
                              compact_ep=compact_ep, pinned_spill=pinned, pipeline_adam=pipeline)
                if moe_graph:
                    report["moe_graph"] = True
                status("timing", version=opt.version, release_s=released-generated,
                       forward_loss_s=forward_done-released, backward_s=gradients_ready-forward_done,
                       record_cleanup_s=backward_done-gradients_ready, publish_s=published-publish_start,
                       profile_s=publish_start-updated,
                       post_check_s=checked-published, max_peak_gib=max_peak_gib)
        reports.append(report)
        status("step_complete", **report)
        if not rank:
            (output / "steps.json").write_text(json.dumps(reports, indent=2))
    if len(reports) != steps:
        raise RuntimeError(f"Expected {steps} nonzero updates")
    engine.release()
    dist.barrier(group=world)
    (output / f"rank-{rank}.ok").touch()
    status("PASS", engine=backend, steps=steps, world_size=256)
