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
"""Recheck every saved HP action, group reward and version after the Pods exit."""
import argparse
import json
import math
from pathlib import Path
import statistics
import struct


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit_step(folder, report, step, world=256, group=8):
    """Recompute exact FP32 equality from the two independent serialized log probabilities."""
    check(report["version"] == step, "Version order")
    for field in ("norm", "changed_dense", "changed_expert", "changed_first_action"):
        check(math.isfinite(report[field]) and report[field] > 0, f"Invalid {field}")
    check(0 < report["clip"] <= 1, "Bad gradient clipping")
    prompts = set()
    total = correct = mixed = 0
    for start in range(0, world, group):
        batch = []
        for rank in range(start, start + group):
            label = f"step-{step}-rank-{rank}"
            record = json.loads((folder / (label + ".json")).read_bytes())
            check(record["version"] == step - 1, label + " stale version")
            prefix = record["prompt_length"]
            ids = record["tokens"]
            a, b = record["sampled"], record["rescored"]
            check(1 < prefix <= 128 and ids[0] == 0 and all(type(x) is int and 0 <= x < 129280 for x in ids),
                  label + " invalid token ids")
            check(0 < len(a) == len(b) == len(ids) - prefix <= 256, label + " action count")
            check(1 not in ids[prefix:-1] and (len(a) == 256 or ids[-1] == 1), label + " EOS")
            for index, (x, y) in enumerate(zip(a, b)):
                check(math.isfinite(x) and math.isfinite(y) and x <= 0 and y <= 0
                      and struct.pack("<f", x) == struct.pack("<f", y), f"{label} action {index}")
            check(record["reward"] in (0, 1), label + " invalid reward")
            total += len(a)
            correct += record["reward"]
            batch.append(record)
        keys = {(r["row"], tuple(r["tokens"][:r["prompt_length"]])) for r in batch}
        check(len(keys) == 1 and batch[0]["row"] not in prompts, f"Bad prompt group {start}")
        prompts.add(batch[0]["row"])
        rewards = [r["reward"] for r in batch]
        avg, std = statistics.mean(rewards), statistics.stdev(rewards)
        mixed += int(std > 0)
        for item in batch:
            expected = (item["reward"] - avg) / (std + 1e-6)
            check(math.isclose(expected, item["advantage"], abs_tol=1e-6), f"Bad advantage {start}")
    check(report["tokens"] == total and report["bitdiff"] == 0, "Action totals")
    check(report["mixed_groups"] == mixed > 0 and report["correct"] == correct, "Reward totals")
    print(f"Step {step} ranks={world} tokens={total} BitDiff=0 mixed={mixed} correct={int(correct)}")
    return prompts


def audit(folder):
    check((folder / "pass").is_file(), "Cluster did not report completion")
    for rank in range(256):
        check((folder / f"rank-{rank}.ok").is_file(), f"Missing rank {rank}")
    reports = json.loads((folder / "steps.json").read_bytes())
    check(len(reports) == 2, "Expected exactly two updates")
    first, second = [audit_step(folder, report, step) for step, report in enumerate(reports, 1)]
    check(first.isdisjoint(second), "Prompts repeated across updates")
    print("PASS HP two-step action and update records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
