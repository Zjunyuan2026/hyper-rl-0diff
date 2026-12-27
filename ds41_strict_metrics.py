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

"""Held-out inference and persisted response checks for strict multi-request updates."""

import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ds41_eval import audit_test, requests
from ds41_metrics import action_metrics
from ds41_report import make_report, write


def evaluate(engine, world, dataset: tuple, output: Path, version: int, history: list, status) -> None:
    """Use the same first 500 slots and seeds as native evaluation, in two synchronized rounds."""
    from hyper_rl.algorithm.reward import extract_answer

    if engine.version != version or world.size() != 256:
        raise RuntimeError("Unexpected evaluation policy or world size")
    started = time.monotonic()
    status("eval_start", batch=version, version=version)
    tokenizer, prompts, targets = dataset
    rank = world.rank()
    records = []
    for row, seed in requests(rank)[:2]:
        engine.select_width(512)
        ids, raw = engine.generate(prompts[row], 256, seed)
        if (len(ids) != 256 or raw.shape != (256,) or not torch.isfinite(raw).all()
                or (raw > 0).any() or engine.version != version):
            raise RuntimeError("Invalid strict evaluation rollout")
        if seed >= 900500:
            continue
        if 1 in ids:
            ids = ids[:ids.index(1)+1]
        response = tokenizer.decode(ids, skip_special_tokens=True)
        records.append(dict(row=row, seed=seed, version=version, ids=ids, sampled=raw[:len(ids)].tolist(),
                            response=response, at_limit=ids[-1] != 1, reward=int(extract_answer(response) == targets[row])))
    write(output / f"test-{version}-rank-{rank}.json", json.dumps(records, allow_nan=False))
    dist.barrier(group=world)
    if not rank:
        result = audit_test(output, version, version, dataset)
        result["seconds"] = time.monotonic() - started
        history.append(result)
        write(output / "evaluation.json", json.dumps(history, allow_nan=False, indent=2))
        status("eval_complete", **result)
        snapshot(output, version, status)
    dist.barrier(group=world)


def snapshot(output: Path, batch: int, status) -> None:
    """A presentation failure must not destroy a validated batch or block the next update."""
    try:
        make_report(output)
    except (OSError, ValueError, ArithmeticError, KeyError) as exc:
        status("report_warning", batch=batch, message=str(exc))


def collect_profiles(optimizer, report: dict, output: Path, status) -> None:
    """Collect timing and peak memory for all participants before committing a step."""
    from ds41_vtrain import _profile

    world, device = optimizer.world, optimizer.device
    batch = report["version"]
    report.update(batch=batch, publish_sync_s=report["publish_s"])
    phases = {k: report[k] for k in ("forward_loss_s", "backward_sync_s", "pack_s", "offload_gib",
                                     "rollout_s", "publish_sync_s", "optimizer_s")}
    _profile(optimizer.timing, device, world, output, batch, "adam_profile", status)
    _profile(phases, device, world, output, batch, "stage_profile", status)
    peak = torch.tensor([torch.npu.max_memory_allocated()], device=device, dtype=torch.int64)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=world)
    report["max_peak_gib"] = peak.item() / 2**30


def check_actions(output: Path, report: dict) -> None:
    """Measure the two saved LogP streams instead of assuming a successful check means zero."""
    from hyper_rl.algorithm.reward import extract_answer

    batch = report["version"]
    samples = []
    for rank in range(256):
        for lane in range(1, 5):
            path = output / f"step-{batch}-lane-{lane}-rank-{rank}.json"
            sample = json.loads(path.read_bytes())
            ids = sample["tokens"][sample["prompt_length"]:]
            if (sample["version"] != batch-1 or not 1 <= len(ids) <= 256 or 1 in ids[:-1]
                    or (ids[-1] != 1 and len(ids) < 256)):
                raise ValueError(f"Invalid action record {path.name}")
            sample.update(ids=ids, at_limit=ids[-1] != 1)
            samples.append(sample)
    metrics = action_metrics(samples)
    if (metrics["paired_tokens"] != report["tokens"] or metrics["max_abs_logp"] != 0
            or sum(s["reward"] for s in samples) != report["correct"]):
        raise ValueError("Strict action records disagree with the global step")
    report.update(metrics, format_rate=sum(extract_answer(s["response"]) is not None for s in samples)/len(samples),
                  prompt_tokens=sum(s["prompt_length"] for s in samples))
