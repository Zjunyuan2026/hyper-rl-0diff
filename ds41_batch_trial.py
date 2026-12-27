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
"""Bounded EP128 trial. The management host imports the report checks without PyTorch."""

import json
import math
from pathlib import Path
import time


def trial_indices(plan, lengths):
    """Use two regular batches then the batch containing the longest question."""
    longest = lengths.index(max(lengths))
    regular = [i for i, step in enumerate(plan) if all(lengths[r] <= 128 for lane in step for r in lane)]
    long = [i for i, step in enumerate(plan) if any(longest in lane for lane in step)]
    if len(regular) < 2 or len(long) != 1 or lengths[longest] <= 128:
        raise ValueError("Expected both regular and long GSM8K prompts")
    return regular[:2] + long


def validate_reports(reports):
    """Require all three batches even when the data and optimizer versions differ."""
    if len(reports) != 3 or len({r["batch"] for r in reports}) != 3:
        raise ValueError("Incomplete three-batch trial")
    version = 0
    for i, report in enumerate(reports):
        active = report["mixed_groups"] > 0
        version += int(active)
        widths = report["widths"]
        if (report["version"] != version or report["updated"] is not active
                or report["responses"] != 1024 or not 1024 <= report["tokens"] <= 1024*256
                or len(widths) != 4 or not set(widths) <= {384, 512} or (512 in widths) != (i == 2)
                or not 0 <= report["correct"] <= 1024 or not 0 <= report["mixed_groups"] <= 128
                or not math.isfinite(report["mean_abs_logp"]) or not math.isfinite(report["norm"])
                or not 0 < report["batch_s"] < math.inf
                or any((report[k] <= 0 if active else report[k] != 0)
                       for k in ("norm", "changed_dense", "changed_expert"))):
            raise ValueError(f"Invalid batch report {i+1}")


def _audit(output, plan, indices, dataset, reports):
    """Reconstruct the groups and scores from persisted rank records before declaring success."""
    from ds41_batch_plan import assignments
    from hyper_rl.algorithm.reward import extract_answer

    tokenizer, _, targets = dataset
    seen = set()
    for index, report in zip(indices, reports, strict=True):
        groups = {}
        tokens = correct = 0
        error = 0.
        for rank in range(256):
            records = json.loads((output / f"batch-{index+1}-rank-{rank}.json").read_bytes())
            for (row, seed), s in zip(assignments(plan[index], index, rank), records, strict=True):
                ids = s["ids"]
                response = tokenizer.decode(ids, skip_special_tokens=True)
                reward = int(extract_answer(response) == targets[row])
                if (s["row"] != row or seed != s["seed"] or seed in seen or reward != s["reward"]
                        or s["version"] != report["version"] - int(report["updated"])
                        or response != s["response"] or len(ids) != len(s["sampled"])
                        or not 1 <= len(ids) <= 256 or 1 in ids[:-1] or (len(ids) < 256 and ids[-1] != 1)):
                    raise ValueError(f"Invalid action in batch {index+1}, rank {rank}")
                seen.add(seed)
                tokens += len(ids)
                correct += reward
                groups.setdefault(row, []).append((reward, s["advantage"]))
                error += sum(abs(a-b) for a, b in zip(s["sampled"], s["rescored"], strict=True))
        mixed = 0
        for group in groups.values():
            if len(group) != 8:
                raise ValueError("Incomplete GRPO group")
            mean = sum(x for x, _ in group) / 8
            std = math.sqrt(sum((x-mean)**2 for x, _ in group) / 7)
            mixed += int(std > 0)
            for reward, value in group:
                if not math.isclose(value, (reward-mean)/(std+1e-6), abs_tol=1e-6):
                    raise ValueError("Incorrect group advantage")
        if (len(groups) != 128 or correct != report["correct"] or tokens != report["tokens"]
                or mixed != report["mixed_groups"] or not math.isfinite(error)):
            raise ValueError("Rollout records disagree with global counts")
        report["mean_abs_logp"] = error / tokens
    validate_reports(reports)


def trial(spec, output, actor, optimizer, pool, ep, status):
    """Keep the native engine and FP32 optimizer state alive across three data batches."""
    import torch
    import torch.distributed as dist
    from ds41_batch_native import BatchRows
    from ds41_batch_plan import load_prompts, schedule
    from ds41_batch_step import validate_step
    from ds41_native import NativeEngine, check_attention_branches
    from ds41_vtrain import _profile

    world, device = optimizer.world, optimizer.device
    rank = world.rank()
    meta, stage = Path(spec["metadata"]), Path(spec["stage"])
    dataset = load_prompts(meta)
    lengths = list(map(len, dataset[1]))
    plan = schedule(lengths)
    indices = trial_indices(plan, lengths)
    dist.barrier(group=world)
    status("batch4_plan", batches=[i+1 for i in indices], max_prompt=max(lengths), responses=3072)
    check_attention_branches(meta, device, rank)
    rows = BatchRows(meta, stage)
    engine = NativeEngine(meta, stage, ep, actor, rank, capacity=512, moe_graph=True, probe_rows=rows)
    reports = []
    dist.barrier(group=world)
    for order, index in enumerate(indices, 1):
        started = time.monotonic()
        status("batch4_start", trial=order, batch=index+1, version=engine.version)
        report, samples = validate_step(actor, engine, rows, optimizer, pool, dataset, plan[index], index,
                                        status=status)
        (output / f"batch-{index+1}-rank-{rank}.json").write_text(json.dumps(samples, allow_nan=False))
        _profile(optimizer.timing, device, world, output, index+1, "adam_profile", status)
        peak = torch.tensor([torch.npu.max_memory_allocated()], device=device, dtype=torch.int64)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=world)
        dist.barrier(group=world)
        report.update(trial=order, responses=1024, max_peak_gib=peak.item()/2**30,
                      batch_s=time.monotonic()-started)
        reports.append(report)
        status("batch4_complete", **report)
    engine.release()
    if not rank:
        _audit(output, plan, indices, dataset, reports)
        (output / "steps.json").write_text(json.dumps(reports, allow_nan=False, indent=2))
        status("batch4_audit", responses=3072, mean_abs_logp=[r["mean_abs_logp"] for r in reports])
    dist.barrier(group=world)
    (output / f"rank-{rank}.ok").touch()
    status("PASS", engine="native", batches=3, world_size=256)


def estimate(reports, wall_s):
    """Extrapolate the five long lanes separately. Keep observed cold start and cleanup."""
    validate_reports(reports)
    first, regular, long = [r["batch_s"] for r in reports]
    extra = max(0., long-regular) / reports[2]["widths"].count(512)
    overhead = max(0., wall_s-first-regular-long)
    seconds = overhead + first + regular*49 + extra*5
    return dict(wall_s=wall_s, all_batches_updated=all(r["updated"] for r in reports),
                overhead_s=round(overhead, 1), regular_s=round(regular, 1),
                extra_long_lane_s=round(extra, 1), projected_h=round(seconds/3600, 3),
                margin_s=round(7*3600-seconds))


if __name__ == "__main__":
    import sys

    result = Path(sys.argv[1])
    data = json.loads((result / "steps.json").read_bytes())
    print("FLASH batch4_estimate", json.dumps(estimate(data, int(sys.argv[2]))))
    print("PASS batch4 audit and cleanup", result)
