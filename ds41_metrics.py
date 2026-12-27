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
"""Audit and summarize action-level records without copying prompts into the dashboard."""

import json
import math
import statistics


def action_metrics(samples):
    """Each valid action through the first EOS contributes exactly one paired raw LogP."""
    errors = []
    signed = 0.
    worst = (-1., None, None, None)
    clipped = 0
    objective = 0.
    for s in samples:
        if not len(s["ids"]) == len(s["sampled"]) == len(s["rescored"]) or not s["ids"]:
            raise ValueError("Missing paired action")
        for pos, (old, new) in enumerate(zip(s["sampled"], s["rescored"])):
            delta = new - old
            if not math.isfinite(delta):
                raise ValueError("Nonfinite LogP difference")
            error = abs(delta)
            errors.append(error)
            signed += delta
            if error > worst[0]:
                worst = (error, s["row"], s["seed"], pos)
            ratio = math.exp(delta)
            clipped += int(ratio < .8 or ratio > 1.2)
            a = s["advantage"]
            objective -= min(ratio*a, min(max(ratio, .8), 1.2)*a)
    errors.sort()
    n = len(errors)
    if not n:
        raise ValueError("Empty batch")
    return dict(mean_abs_logp=math.fsum(errors)/n, max_abs_logp=worst[0],
                max_row=worst[1], max_seed=worst[2], max_token_offset=worst[3],
                logp_p95=errors[math.ceil(n*.95)-1], logp_p99=errors[math.ceil(n*.99)-1],
                logp_rmse=math.sqrt(math.fsum(x*x for x in errors)/n), logp_bias=signed/n,
                logp_unequal=sum(x != 0 for x in errors)/n, ratio_outside=clipped/n,
                grpo_loss=objective/n, paired_tokens=n,
                limit_rate=sum(bool(s.get("at_limit", False)) for s in samples)/len(samples))


def profile_summary(path):
    """Distributions across workers. Waiting phases may overlap across ranks."""
    rows = json.loads(path.read_bytes())
    if len(rows) != 256:
        raise ValueError("Expected 256 timing records")
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        for suffix, value in (("p50", statistics.median(values)), ("p95", sorted(values)[243]),
                              ("max", max(values)), ("slow_rank", values.index(max(values)))):
            result[f"{key}_{suffix}"] = value
    return result


def flatten(report):
    """Make elapsed time denominators and cluster-level throughput explicit."""
    result = {k: v for k, v in report.items() if not isinstance(v, (tuple, list, dict))}
    for name in ("hp_s", "accumulate_s", "widths"):
        for i, val in enumerate(report[name], 1):
            result[f"lane{i}_{name}"] = val
    tokens, seconds, count = report["tokens"], report["batch_s"], report["responses"]
    hp = sum(report["hp_s"])
    acc = sum(report["accumulate_s"])
    train = hp + acc + report["optimizer_s"]
    result.update(hp_s=hp, accumulate_s=acc, train_s=train, reward=report["correct"]/count,
                  mean_length=tokens/count, tokens_s=tokens/seconds, responses_s=count/seconds,
                  tokens_s_die=tokens/seconds/256, train_tokens_s=tokens/train if train else None,
                  hp_tokens_s=tokens/hp if hp else None,
                  rollout_tokens_s=tokens/report["rollout_s"] if report["rollout_s"] else None,
                  scheduled_tokens_s=count*256/report["rollout_s"] if report["rollout_s"] else None,
                  other_s=seconds-train-report["rollout_s"]-report["publish_sync_s"])
    return result
