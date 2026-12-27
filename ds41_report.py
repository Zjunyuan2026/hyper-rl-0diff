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
"""Write a self-contained offline report, using only the Python standard library."""

import argparse
import csv
import html
import io
import json
from pathlib import Path

from ds41_metrics import action_metrics, flatten, profile_summary


def write(path, content):
    """Readers always see the previous or the next complete file."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def _csv(path, rows):
    if rows:
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
        write(path, "\ufeff"+stream.getvalue())


def make_report(output, wall_s=None, *, interrupted=False):
    manifest = output / "probe.json"
    spec = json.loads(manifest.read_bytes()) if manifest.exists() else {}
    strict = spec.get("strict256") and spec.get("eval_batches") == [0, 10]
    steps = output/"steps.json"
    records = json.loads(steps.read_bytes()) if steps.exists() else []
    evaluation = output/"evaluation.json"
    tests = json.loads(evaluation.read_bytes()) if evaluation.exists() else []
    rows = []
    for report in records:
        batch = report["batch"]
        row = flatten(report)
        if "max_abs_logp" not in row:
            samples = [s for rank in range(256)
                       for s in json.loads((output/f"batch-{batch}-rank-{rank}.json").read_bytes())]
            row.update(action_metrics(samples))
        if row["paired_tokens"] != row["tokens"]:
            raise ValueError("Incomplete LogP coverage")
        row.update(profile_summary(output/f"adam_profile-{batch}.json"))
        stage = output/f"stage_profile-{batch}.json"
        if stage.exists():
            row.update(profile_summary(stage))
        rows.append(row)
    if not rows and not tests:
        raise ValueError("No completed evaluation or training batch")
    _csv(output/"metrics.csv", rows)
    _csv(output/"test_rewards.csv", tests)
    seconds = sum(r["batch_s"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    count = sum(r["responses"] for r in rows)
    complete = ([r["batch"] for r in rows] == list(range(1, 51))
                and [e["batch"] for e in tests] == list(range(0, 51, 10)))
    if strict:
        complete = ([r["batch"] for r in rows] == list(range(1, 11))
                    and [e["batch"] for e in tests] == [0, 10]
                    and all(e["version"] == e["batch"] and e["questions"] == 500 for e in tests)
                    and all(r["strict256"] and r["updated"] and r["responses"] == 1024
                            and r["bitdiff"] == r["post_publish_bitdiff"] == r["max_abs_logp"] == 0 for r in rows))
        if wall_s and not interrupted and not complete:
            raise ValueError("Incomplete strict training or held-out evaluation")
    state = "interrupted" if interrupted else "complete" if complete and wall_s else "snapshot"
    summary = dict(state=state, batches=len(rows), evaluations=len(tests),
                   updates=sum(r["updated"] for r in rows), responses=count,
                   tokens=tokens, train_reward=sum(r["correct"] for r in rows)/count if count else None,
                   test_reward=tests[-1]["reward"] if tests else None,
                   batch_total_s=seconds, evaluation_s=sum(t["seconds"] for t in tests),
                   wall_s=wall_s, tokens_s=tokens/seconds if seconds else None,
                   job_tokens_s=tokens/wall_s if wall_s and count else None,
                   mean_abs_logp=sum(r["mean_abs_logp"]*r["tokens"] for r in rows)/tokens if tokens else None,
                   max_abs_logp=max((r["max_abs_logp"] for r in rows), default=None),
                   logp_rmse=(sum(r["logp_rmse"]**2*r["tokens"] for r in rows)/tokens)**.5 if tokens else None,
                   peak_gib=max((r["max_peak_gib"] for r in rows), default=None),
                   publish_sync_s=sum(r["publish_sync_s"] for r in rows))
    doc = json.dumps(dict(summary=summary, train=rows, test=tests), allow_nan=False, indent=1)
    write(output/"metrics.json", doc)
    template = Path(__file__).with_name("ds41_report.html").read_text(encoding="utf-8")
    if strict:
        template = template.replace(" / 50 ", " / 10 ").replace(" / 6 ", " / 2 ")
        template = template.replace("DeepSeek V4.1 Flash", "DeepSeek V4.1 Flash (Strict 0Diff)")
    page = template.replace("@@RUN@@", html.escape(output.name)).replace("@@DATA@@", doc.replace("<", r"\u003c"))
    write(output/"report.html", page)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wall-s", type=float)
    parser.add_argument("--interrupted", action="store_true")
    args = parser.parse_args()
    print("FLASH report", json.dumps(make_report(args.output, args.wall_s, interrupted=args.interrupted)))
    print("Report", (args.output/"report.html").resolve())
