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


def validate_reports(reports, *, epoch=False):
    """Require all three batches even when the data and optimizer versions differ."""
    if epoch:
        if [r["batch"] for r in reports] != list(range(1, 51)):
            raise ValueError("Expected 50 ordered training batches")
    elif len(reports) != 3 or len({r["batch"] for r in reports}) != 3:
        raise ValueError("Incomplete three-batch trial")
    version = 0
    for i, report in enumerate(reports):
        active = report["mixed_groups"] > 0
        version += int(active)
        widths = report["widths"]
        if (report["version"] != version or report["updated"] is not active
                or report["responses"] != 1024 or not 1024 <= report["tokens"] <= 1024*256
                or len(widths) != 4 or not set(widths) <= {384, 512}
                or (not epoch and (512 in widths) != (i == 2))
                or not 0 <= report["correct"] <= 1024 or not 0 <= report["mixed_groups"] <= 128
                or not math.isfinite(report["mean_abs_logp"]) or not math.isfinite(report["norm"])
                or not 0 < report["batch_s"] < math.inf
                or any((report[k] <= 0 if active else report[k] != 0)
                       for k in ("norm", "changed_dense", "changed_expert"))):
            raise ValueError(f"Invalid batch report {i+1}")


def _audit(output, plan, indices, dataset, reports, *, single=False):
    """Reconstruct the groups and scores from persisted rank records before declaring success."""
    from ds41_batch_plan import assignments
    from ds41_metrics import action_metrics
    from hyper_rl.algorithm.reward import extract_answer

    tokenizer, _, targets = dataset
    seen = set()
    for index, report in zip(indices, reports, strict=True):
        groups = {}
        tokens = correct = 0
        samples = []
        formatted = 0
        for rank in range(256):
            records = json.loads((output / f"batch-{index+1}-rank-{rank}.json").read_bytes())
            for (row, seed), s in zip(assignments(plan[index], index, rank), records, strict=True):
                ids = s["ids"]
                response = tokenizer.decode(ids, skip_special_tokens=True)
                answer = extract_answer(response)
                formatted += int(answer is not None)
                reward = int(answer == targets[row])
                if (s["row"] != row or seed != s["seed"] or seed in seen or reward != s["reward"]
                        or s["version"] != report["version"] - int(report["updated"])
                        or response != s["response"] or len(ids) != len(s["sampled"])
                        or not 1 <= len(ids) <= 256 or 1 in ids[:-1] or (len(ids) < 256 and ids[-1] != 1)):
                    raise ValueError(f"Invalid action in batch {index+1}, rank {rank}")
                seen.add(seed)
                tokens += len(ids)
                correct += reward
                groups.setdefault(row, []).append((reward, s["advantage"]))
                samples.append(s)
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
                or mixed != report["mixed_groups"]):
            raise ValueError("Rollout records disagree with global counts")
        report.update(action_metrics(samples), format_rate=formatted/len(samples))
    if not single:
        validate_reports(reports)


def _host_sample(output, rank, batch, event):
    """Write host-wide counters once per node, never blocking training on optional telemetry."""
    if rank % 16:
        return
    try:
        row = dict(batch=batch, event=event, timestamp=time.time())
        for line in Path("/proc/vmstat").read_text().splitlines():
            key, value = line.split()
            if key in {"compact_stall", "compact_fail", "thp_fault_fallback", "pgmajfault"}:
                row[key] = int(value)
        psi = Path("/proc/pressure/memory")
        if psi.is_file():
            for line in psi.read_text().splitlines():
                row[line.split()[0]+"_us"] = int(line.split("total=")[-1])
        with (output/f"host-{rank//16}.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(row), file=stream)
    except (OSError, ValueError, IndexError):
        pass


def trial(spec, output, actor, optimizer, pool, ep, status):
    """Keep the native engine and FP32 optimizer state alive across all data batches."""
    import torch
    import torch.distributed as dist
    from ds41_batch_native import BatchRows
    from ds41_batch_plan import load_prompts, schedule
    from ds41_batch_step import validate_step
    from ds41_native import NativeEngine, check_attention_branches
    from ds41_vtrain import _profile
    from ds41_eval import evaluate
    from ds41_report import make_report, write

    world, device = optimizer.world, optimizer.device
    rank = world.rank()
    meta, stage = Path(spec["metadata"]), Path(spec["stage"])
    dataset = load_prompts(meta)
    lengths = list(map(len, dataset[1]))
    plan = schedule(lengths)
    epoch = spec.get("gsm8k_epoch", False)
    indices = list(range(50)) if epoch else trial_indices(plan, lengths)
    history = []
    if epoch:
        test = load_prompts(meta, Path("/inputs/data/test.parquet"))
        if (len(test[1]) != 500 or max(map(len, test[1])) > 256
                or set(map(tuple, test[1])) & set(map(tuple, dataset[1]))):
            raise ValueError("Expected 500 held-out questions within the native context")
        if sorted(r for step in plan for lane in step for r in lane) != list(range(6400)):
            raise ValueError("Incomplete training schedule")
    dist.barrier(group=world)
    status("batch4_plan", batches=[i+1 for i in indices], max_prompt=max(lengths), responses=1024*len(indices))
    check_attention_branches(meta, device, rank)
    rows = BatchRows(meta, stage)
    engine = NativeEngine(meta, stage, ep, actor, rank, capacity=512, moe_graph=True, probe_rows=rows)
    reports = []
    dist.barrier(group=world)
    if epoch:
        evaluate(engine, rows, world, test, output, 0, history, status)
    for order, index in enumerate(indices, 1):
        if epoch:
            _host_sample(output, rank, index+1, "begin")
        started = time.monotonic()
        status("batch4_start", trial=order, batch=index+1, version=engine.version)
        report, samples = validate_step(actor, engine, rows, optimizer, pool, dataset, plan[index], index,
                                        status=status)
        (output / f"batch-{index+1}-rank-{rank}.json").write_text(json.dumps(samples, allow_nan=False))
        _profile(optimizer.timing, device, world, output, index+1, "adam_profile", status)
        if epoch:
            _host_sample(output, rank, index+1, "end")
            phases = {k: report[k] for k in ("forward_loss_s", "backward_sync_s", "pack_s", "offload_gib",
                                             "rollout_s", "publish_sync_s", "optimizer_s")}
            _profile(phases, device, world, output, index+1, "stage_profile", status)
        peak = torch.tensor([torch.npu.max_memory_allocated()], device=device, dtype=torch.int64)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=world)
        dist.barrier(group=world)
        if epoch:
            if not rank:
                _audit(output, plan, [index], dataset, [report], single=True)
            dist.barrier(group=world)
        report.update(trial=order, responses=1024, max_peak_gib=peak.item()/2**30,
                      batch_s=time.monotonic()-started)
        reports.append(report)
        status("batch4_complete", **report)
        if epoch:
            if not rank:
                write(output/"steps.json", json.dumps(reports, allow_nan=False, indent=2))
                status("logp", batch=index+1, mae=report["mean_abs_logp"], maximum=report["max_abs_logp"],
                       rmse=report["logp_rmse"], p95=report["logp_p95"], p99=report["logp_p99"],
                       reward=report["correct"]/1024, tokens_s=report["tokens"]/report["batch_s"])
            if order % 10 == 0:
                evaluate(engine, rows, world, test, output, order, history, status)
            if not rank:
                try:
                    make_report(output)
                except (OSError, ValueError, ArithmeticError) as exc:
                    # The management host rebuilds the dashboard from the audited records after cleanup.
                    status("report_warning", batch=order, message=str(exc))
            dist.barrier(group=world)
    engine.release()
    if not rank:
        if epoch:
            validate_reports(reports, epoch=True)
            if [e["batch"] for e in history] != list(range(0, 51, 10)):
                raise ValueError("Incomplete evaluation schedule")
        else:
            _audit(output, plan, indices, dataset, reports)
        write(output/"steps.json", json.dumps(reports, allow_nan=False, indent=2))
        status("batch4_audit", responses=len(reports)*1024, updates=optimizer.version, evaluations=len(history))
    dist.barrier(group=world)
    (output / f"rank-{rank}.ok").touch()
    status("PASS", engine="native", batches=len(reports), world_size=256)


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
