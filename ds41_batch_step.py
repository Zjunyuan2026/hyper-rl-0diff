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
"""One four-request GRPO validation batch with independent data and optimizer counters."""

from contextlib import nullcontext
import time

import torch
import torch.distributed as dist

from ds41_batch_native import _generate
from ds41_batch_plan import advantages, assignments


def score_batch(actions: list, requests: list, targets: list, tokenizer, extract) -> list:
    """Trim each response at its own EOS after all EP peers finish the same decode schedule."""
    if len(requests) != 4 or len(actions) != 4:
        raise ValueError("Expected four requests and four results")
    samples = []
    for (ids, raw), (row, seed) in zip(actions, requests, strict=True):
        if len(ids) != 256 or raw.shape != (256,) or not torch.isfinite(raw).all() or (raw > 0).any():
            raise ValueError("Incomplete or invalid raw generation")
        size = ids.index(1) + 1 if 1 in ids else len(ids)
        response = tokenizer.decode(ids[:size], skip_special_tokens=True)
        samples.append(dict(row=row, seed=seed, response=response, ids=ids[:size], sampled=raw[:size].clone(),
                            reward=int(extract(response) == targets[row]), at_limit=ids[size-1] != 1))
    return samples


def _records(samples, world, device):
    local = torch.tensor([[s["row"], s["reward"], len(s["ids"])] for s in samples],
                         device=device, dtype=torch.int32).flatten()
    collected = local.new_empty(world.size() * local.numel())
    dist.all_gather_into_tensor(collected, local, group=world)
    return collected.cpu().view(world.size(), 4, 3)


def backward_action(actor, prompt: list, sample: dict, width: int, scale: float, device: torch.device) -> torch.Tensor:
    """Compute the original clipped GRPO objective with one global valid-token denominator."""
    ids = sample["ids"]
    n = len(ids)
    if not 1 <= n <= 256 or not 2 <= len(prompt) <= width - n or sample["sampled"].shape != (n,):
        raise ValueError("Invalid action span")
    start = len(prompt) - 1
    tokens = torch.full((1, width), 2, dtype=torch.long)
    tokens[0, :len(prompt)+n] = torch.tensor(prompt + ids)
    begin = time.monotonic()
    logits = actor(input_ids=tokens.to(device), use_cache=False, logits_to_keep=slice(start, start+n)).logits[0]
    selected = tokens[0, len(prompt):len(prompt)+n, None].to(device)
    scores = logits.float().log_softmax(-1).gather(1, selected).flatten().cpu()
    ratio = (scores - sample["sampled"]).exp()
    if not torch.isfinite(ratio.detach()).all() or not torch.isfinite(scores.detach()).all():
        raise RuntimeError("Invalid policy scores or importance ratios")
    advantage = sample["advantage"]
    loss = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).sum() * scale
    sample["forward_loss_s"] = time.monotonic() - begin
    loss.backward()
    return scores.detach()


def train_four(actor, optimizer, samples: list, prompts: list, widths: list, total: int, mixed: int,
               *, context=None, synchronize=None, status=None) -> dict:
    """Run all four backwards, including uniform-reward groups, then make one global update decision."""
    if len(samples) != 4 or len(widths) != 4 or total <= 0 or mixed < 0:
        raise ValueError("Invalid global batch")
    actor.train()
    scale = optimizer.world.size() / total
    elapsed, reductions = [], []
    for lane, (sample, width) in enumerate(zip(samples, widths, strict=True)):
        start = time.monotonic()
        with context(width) if context else nullcontext() as spill:
            scores = backward_action(actor, prompts[sample["row"]], sample, width, scale, optimizer.device)
        if synchronize:
            synchronize()
        sample["rescored"] = scores
        elapsed.append(time.monotonic() - start)
        if spill is not None:
            sample["spill_bytes"] = spill.get("bytes", 0)
            sample["pack_s"] = spill.get("pack_s", 0.)
        if lane < 3:
            start = time.monotonic()
            optimizer.accumulate()
            reductions.append(time.monotonic() - start)
        if status:
            status("batch4_hp", lane=lane+1, width=width, hp_s=elapsed[-1],
                   accumulate_s=reductions[-1] if lane < 3 else None)
    start = time.monotonic()
    report = optimizer.step(microbatches=4, zero_advantage=mixed == 0)
    if synchronize:
        synchronize()
    forward_s = sum(s["forward_loss_s"] for s in samples)
    report.update(hp_s=elapsed, forward_loss_s=forward_s, backward_sync_s=sum(elapsed)-forward_s,
                  offload_gib=sum(s.get("spill_bytes", 0) for s in samples)/2**30,
                  pack_s=sum(s.get("pack_s", 0.) for s in samples),
                  accumulate_s=reductions, optimizer_s=time.monotonic()-start,
                  mixed_groups=mixed, updated=mixed > 0, tokens=total)
    return report


def validate_step(actor, engine, rows, optimizer, pool, dataset, step: list, index: int, *, status=None) -> tuple:
    """Validate one scheduled EP128 batch. The caller owns scheduling and persistence of returned records."""
    from ds41_vtrain import activation_context
    from hyper_rl.algorithm.reward import extract_answer
    from hyper_rl.unified_execution.batch_invariant import verify_batch_invariant

    world = optimizer.world
    if world.size() != 256 or engine.version != optimizer.version or not engine.moe_graph:
        raise RuntimeError("Expected 256 synchronized native workers at the current policy version")
    verify_batch_invariant({})
    tokenizer, prompts, targets = dataset
    requests = assignments(step, index, world.rank())
    widths = [512 if max(len(prompts[r]) for r in lane) > 128 else 384 for lane in step]
    version = optimizer.version
    started = time.monotonic()
    actions = _generate(engine, rows, [prompts[r] for r, _ in requests], [s for _, s in requests], 256)
    if engine.graph_stats()["batch_replays"] != 255:
        raise RuntimeError("Incomplete four-request decode")
    samples = score_batch(actions, requests, targets, tokenizer, extract_answer)
    records = _records(samples, world, optimizer.device)
    values, total = advantages(records)
    expected = torch.tensor(step).T.repeat_interleave(8, dim=0)
    if not torch.equal(records[:, :, 0], expected):
        raise RuntimeError("Rollout order differs from the global schedule")
    mixed = int(values.reshape(32, 8, 4).ne(0).any(dim=1).sum())
    for sample, value in zip(samples, values[world.rank()].tolist(), strict=True):
        sample.update(advantage=value, version=version)
    generated = time.monotonic()
    if status:
        status("batch4_rewards", correct=int(records[:, :, 1].sum()), mixed=mixed,
               tokens=total, rollout_s=generated-started)
    engine.release()
    dist.barrier(group=world)

    def context(width):
        return activation_context(actor, optimizer.device, 12 if width == 384 else 40, pool)

    report = train_four(actor, optimizer, samples, prompts, widths, total, mixed,
                        context=context, synchronize=torch.npu.synchronize, status=status)
    report.update(batch=index+1, correct=int(records[:, :, 1].sum()), rollout_s=generated-started, widths=widths,
                  prompt_tokens=sum(len(prompts[r]) for lane in step for r in lane)*8)
    publish_start = time.monotonic()
    if report["updated"]:
        engine.publish(actor, report["version"])
    else:
        engine.restore_unchanged(actor)
    dist.barrier(group=world)
    report["publish_sync_s"] = time.monotonic() - publish_start
    report["elapsed_s"] = time.monotonic() - started
    for sample in samples:
        sample["sampled"] = sample["sampled"].tolist()
        sample["rescored"] = sample["rescored"].tolist()
    return report, samples
