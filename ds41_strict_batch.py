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
"""Strict GRPO updates on the native GSM8K schedule with four sequential requests per rank."""
import json
from pathlib import Path
import time
from typing import Callable

import torch
import torch.distributed as dist

from ds41_batch_plan import advantages, assignments, load_prompts, schedule
from ds41_batch_step import _records, score_batch, train_four
from ds41_report import write
from ds41_storage import load
from ds41_strict_metrics import check_actions, collect_profiles, evaluate, snapshot
from ds41_vengine import Engine


class CheckedUpdate:
    """Gate the single AdamW update on global bitwise equality across all four backwards."""

    def __init__(self, optimizer, samples: list, total: int, status: Callable) -> None:
        self.optimizer = optimizer
        self.world = optimizer.world
        self.device = optimizer.device
        self.samples = samples
        self.total = total
        self.status = status
        self.accumulations = 0

    def accumulate(self) -> None:
        """Accumulate gradients without publishing a new policy."""
        self.optimizer.accumulate()
        self.accumulations += 1

    def step(self, *, microbatches: int, zero_advantage: bool) -> dict:
        """Check all action scores before allowing the trainer to commit gradients."""
        if microbatches != 4 or self.accumulations != 3 or len(self.samples) != 4 or zero_advantage:
            raise RuntimeError("Incomplete or inactive 128-question update")
        count = diff = bad = 0
        for sample in self.samples:
            raw, hp = sample["sampled"], sample["rescored"]
            if (raw.shape != hp.shape or raw.shape != (len(sample["ids"]),)
                    or not (raw.dtype == hp.dtype == torch.float32)):
                raise RuntimeError("Invalid strict score layout")
            count += raw.numel()
            diff += int((raw.view(torch.int32) != hp.view(torch.int32)).sum())
            bad += int((~torch.isfinite(raw) | ~torch.isfinite(hp)).sum())
        stats = torch.tensor([count, diff, bad], device=self.device)
        dist.all_reduce(stats, group=self.world)
        count, diff, bad = stats.tolist()
        self.status("0diff", version=self.optimizer.version, tokens=count, bitdiff=diff, nonfinite=bad)
        if count != self.total or diff or bad:
            raise RuntimeError("Strict batch failed before optimizer update")
        report = self.optimizer.step(microbatches=4)
        report["bitdiff"] = diff
        return report


@torch.no_grad()
def _post_check(engine, actor, samples, prompts, widths, optimizer):
    actor.eval()
    changed = mismatch = bad = 0
    for sample, width in zip(samples, widths, strict=True):
        prompt = prompts[sample["row"]]
        engine.select_width(width)
        ids, lp = engine.generate(prompt, 1, sample["seed"])
        tokens = torch.full((1, width), 2, dtype=torch.long, device=optimizer.device)
        tokens[0, :len(prompt)] = torch.tensor(prompt, device=optimizer.device)
        begin = len(prompt) - 1
        logits = actor(input_ids=tokens, use_cache=False, logits_to_keep=slice(begin, begin+1)).logits
        scores = logits[0, 0].float().log_softmax(-1)
        hp = scores[ids[0]].cpu()
        original = scores[sample["ids"][0]].cpu()
        changed += int(original != sample["rescored"][0])
        mismatch += int(hp.view(torch.int32) != lp[0].view(torch.int32))
        bad += int(not torch.isfinite(original + hp + lp[0]))
    stats = torch.tensor([changed, mismatch, bad], device=optimizer.device)
    dist.all_reduce(stats, group=optimizer.world)
    changed, mismatch, bad = stats.tolist()
    if not changed or mismatch or bad:
        raise RuntimeError(f"New policy failed changed={changed} mismatch={mismatch} invalid={bad}")
    return changed, mismatch


def _update(actor, optimizer, pool, engine, dataset, step, status, actor_bytes):
    from ds41_vtrain import activation_context
    from hyper_rl.algorithm.reward import extract_answer
    from hyper_rl.unified_execution.batch_invariant import verify_batch_invariant

    world, device = optimizer.world, optimizer.device
    tokenizer, prompts, targets = dataset
    version = optimizer.version
    if engine.version != version:
        raise RuntimeError("Stale strict rollout policy")
    verify_batch_invariant({})
    requests = assignments(step, version, world.rank())
    widths = [512 if max(len(prompts[row]) for row in lane) > 128 else 384 for lane in step]
    started = time.monotonic()
    actions = []
    for lane, ((row, seed), width) in enumerate(zip(requests, widths, strict=True)):
        engine.select_width(width)
        status("vllm_rollout", version=version, lane=lane+1, width=width, actions=256)
        actions.append(engine.generate(prompts[row], 256, seed))
    samples = score_batch(actions, requests, targets, tokenizer, extract_answer)
    records = _records(samples, world, device)
    values, total = advantages(records)
    if not torch.equal(records[:, :, 0], torch.tensor(step).T.repeat_interleave(8, dim=0)):
        raise RuntimeError("Unexpected strict rollout assignment")
    mixed = int(values.reshape(32, 8, 4).ne(0).any(dim=1).sum())
    correct = int(records[:, :, 1].sum())
    status("rewards", questions=128, responses=1024, mixed=mixed, correct=correct, reward=correct/1024)
    if not mixed:
        raise RuntimeError("No within-group reward variation for this update")
    for sample, value in zip(samples, values[world.rank()].tolist(), strict=True):
        sample.update(advantage=value, version=version)
    generated = time.monotonic()
    engine.release()
    dist.barrier(group=world)
    retained = torch.tensor([torch.npu.memory_allocated() - actor_bytes], device=device)
    dist.all_reduce(retained, op=dist.ReduceOp.MAX, group=world)
    if retained.item() > 6 * 2**30:
        raise RuntimeError("Strict replica retained too much NPU memory")
    released = time.monotonic()

    def context(width):
        return activation_context(actor, device, 12 if width == 384 else 40, pool)

    checked = CheckedUpdate(optimizer, samples, total, status)
    report = train_four(actor, checked, samples, prompts, widths, total, mixed,
                        context=context, synchronize=torch.npu.synchronize, status=status)
    if optimizer.version != version + 1 or not all(report[k] > 0 for k in ("norm", "changed_dense", "changed_expert")):
        raise RuntimeError("Missing strict optimizer update")
    publish_start = time.monotonic()
    count = engine.publish(actor, optimizer.version)
    dist.barrier(group=world)
    published = time.monotonic()
    if count != 964:
        raise RuntimeError("Incomplete strict publication")
    status("published", version=optimizer.version, tensors=count, ranks=256)
    changed, mismatch = _post_check(engine, actor, samples, prompts, widths, optimizer)
    report.update(engine="vllm", strict256=True, questions=128, responses=1024, widths=widths,
                  activation_offload=True, offload_layers=12, compact_ep=True, pinned_spill=True,
                  changed_first_action=changed, post_publish_bitdiff=mismatch, tensors_per_rank=count,
                  correct=correct, reward=correct/1024, rollout_s=generated-started, release_s=released-generated,
                  publish_s=published-publish_start, post_check_s=time.monotonic()-published)
    return report, samples


def run_batches(output: Path, meta: Path, model_args: tuple, actor, optimizer, pool,
                steps: int, status: Callable) -> None:
    """Use the exact first batches and seeds from the native plan, with one publication per batch."""
    world = optimizer.world
    dataset = load_prompts(meta)
    plan = schedule(list(map(len, dataset[1])))[:steps]
    if world.size() != 256 or optimizer.version or pool is None or steps not in (2, 10):
        raise RuntimeError("Unexpected strict batch initialization")
    history = []
    if steps == 10:
        test = load_prompts(meta, Path("/inputs/data/test.parquet"))
        if (len(test[1]) != 500 or max(map(len, test[1])) > 256
                or set(map(tuple, test[1])) & set(map(tuple, dataset[1]))):
            raise ValueError("Expected 500 disjoint held-out questions within the strict context")
    dist.barrier(group=world)
    actor_bytes = torch.npu.memory_allocated()
    status("strict_plan", steps=steps, questions_per_step=128, responses_per_step=1024, actions=256)
    engine = Engine(json.loads((meta / "config.json").read_bytes()), 512,
                    lambda: load(*model_args, empty_replica=True, compact_ep=True), actor, world.rank(),
                    strict256=True)
    dist.barrier(group=world)
    status("published", version=0, tensors=len(actor.state_dict()), ranks=256)
    reports = []
    if steps == 10:
        evaluate(engine, world, test, output, 0, history, status)
    for index, step in enumerate(plan, 1):
        status("batch4_start", batch=index, version=engine.version)
        started = time.monotonic()
        report, samples = _update(actor, optimizer, pool, engine, dataset, step, status, actor_bytes)
        for lane, (sample, width) in enumerate(zip(samples, report["widths"], strict=True)):
            prompt = dataset[1][sample["row"]]
            record = dict(version=index-1, row=sample["row"], seed=sample["seed"], prompt_length=len(prompt),
                          tokens=prompt + sample["ids"], sampled=sample["sampled"].tolist(),
                          rescored=sample["rescored"].tolist(), response=sample["response"], reward=sample["reward"],
                          advantage=sample["advantage"], engine="vllm", strict256=True, prompt_format="miles_chat",
                          activation_offload=True, offload_layers=12 if width == 384 else 40,
                          offloaded_bytes=sample["spill_bytes"])
            path = output / f"step-{index}-lane-{lane+1}-rank-{world.rank()}.json"
            write(path, json.dumps(record, allow_nan=False))
        if steps == 10:
            collect_profiles(optimizer, report, output, status)
        dist.barrier(group=world)
        if steps == 10:
            if not world.rank():
                check_actions(output, report)
            dist.barrier(group=world)
        report["step_s"] = report["batch_s"] = time.monotonic()-started
        status("strict_timing", version=index, reward=report["reward"], rollout_s=report["rollout_s"],
               generated_tokens_s=report["tokens"]/report["rollout_s"], step_s=report["step_s"])
        status("step_complete", **report)
        reports.append(report)
        if world.rank() == 0:
            write(output / "steps.json", json.dumps(reports, allow_nan=False))
            if steps == 10:
                snapshot(output, index, status)
        dist.barrier(group=world)
    if steps == 10:
        evaluate(engine, world, test, output, steps, history, status)
    engine.release()
    dist.barrier(group=world)
    (output / f"rank-{world.rank()}.ok").touch()
    status("PASS", engine="vllm", steps=steps, world_size=256)
