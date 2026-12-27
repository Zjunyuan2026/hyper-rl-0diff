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

"""Render the 18 strict training figures to a ZIP stream on the development Pod."""

import io
import json
from pathlib import Path
import sys
import zipfile


def figures():
    """Group the same measurements as the offline dashboard, separating incompatible scales."""
    return {
        "01-reward": [("Reward", {"Train": "reward"}, "reward")],
        "02-groups": [("Mixed groups (of 128)", {"Groups": "mixed_groups"})],
        "03-length": [("Tokens per response", {"Train": "mean_length"}, "mean_length")],
        "04-limit": [("Fraction at length limit", {"Train": "limit_rate"}, "limit_rate")],
        "05-grpo": [("GRPO loss", {"Loss": "grpo_loss"}), ("Gradient norm", {"Norm": "norm"})],
        "06-ratio": [("Fraction outside [0.8, 1.2]", {"Ratio": "ratio_outside"})],
        "07-step-time": [("Time (s)", {"Total": "batch_s", "Rollout": "rollout_s"}),
                         ("Time (s)", {"HP": "hp_s", "Accumulation": "accumulate_s", "AdamW": "optimizer_s"})],
        "08-publish": [("Time (s)", {"Publication and sync": "publish_sync_s"})],
        "09-training": [("Time (s)", {"Forward + loss": "forward_loss_s", "Backward + sync": "backward_sync_s",
                                      "Packing": "pack_s"})],
        "10-offload": [("Offload (GiB)", {"Rank 0": "offload_gib", "Max": "offload_gib_max"})],
        "11-throughput": [("Tokens/s", {"End-to-end": "tokens_s", "Rollout": "rollout_tokens_s"}),
                          ("Tokens/s", {"Training": "train_tokens_s", "Scheduled": "scheduled_tokens_s"})],
        "12-microbatches": [("HP time (s)", {f"Lane {i}": f"lane{i}_hp_s" for i in lanes})
                            for lanes in ((1, 2), (3, 4))],
        "13-logp": [("LogP MAE", {"MAE": "mean_abs_logp"}), ("LogP RMSE", {"RMSE": "logp_rmse"}),
                    ("LogP bias", {"HP minus vLLM": "logp_bias"})],
        "14-logp-tail": [("Absolute LogP error", {"P95": "logp_p95", "P99": "logp_p99"}),
                         ("Max absolute error", {"Maximum": "max_abs_logp"})],
        "15-reduce": [("Reduce + D2H (s)", {"P50": "reduce_d2h_p50", "P95": "reduce_d2h_p95",
                                            "Max": "reduce_d2h_max"})],
        "16-optimizer": [("Max time (s)", {"CPU math": "cpu_math_max"}),
                         ("Max time (s)", {"State + norm": "state_norm_max", "Clip sync": "clip_sync_max",
                                           "Gather + H2D": "gather_h2d_max"})],
        "17-memory": [("Peak memory (GiB)", {"NPU peak": "max_peak_gib"})],
        "18-evaluation": [("Evaluation time (s)", {}, "seconds")],
    }


def render(doc: dict, out) -> None:
    """Plot only measured values. A trailing average starts after five complete training steps."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    train, test = doc["train"], doc["test"]
    steps = [r["batch"] for r in train]
    held = [r["batch"] for r in test]
    if steps != list(range(1, 11)) or held != [0, 10] or doc["summary"]["state"] != "complete":
        raise ValueError("Expected a complete strict 10-step run with evaluations at 0 and 10")
    colors = ["#2056ef", "#168452", "#874caf"]
    with zipfile.ZipFile(out, "w") as archive:
        for name, panels in figures().items():
            fig, axes = plt.subplots(len(panels), 1, figsize=(9, 3.2*len(panels)+0.8), squeeze=False,
                                     sharex=True, constrained_layout=True)
            for ax, (ylabel, lines, *eval_key) in zip(axes[:, 0], panels):
                for i, (label, key) in enumerate(lines.items()):
                    y = [r[key] for r in train]
                    ax.plot(steps, y, "o-", color=colors[i], alpha=.46, lw=1.2, ms=4, label=label+" raw")
                    avg = [sum(y[j-4:j+1])/5 for j in range(4, len(y))]
                    ax.plot(steps[4:], avg, color=colors[i], lw=2.1, label=label+" MA5")
                if eval_key:
                    ax.plot(held, [r[eval_key[0]] for r in test], "s-", color="#eb5108", lw=1.8, label="Test")
                ax.set_ylabel(ylabel)
                ax.grid(axis="y", color="#e6e6e6")
                ax.set_axisbelow(True)
                ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, fontsize=9, frameon=False)
            axes[-1, 0].set(xlabel="Training step", xticks=range(0 if held and len(panels[0]) == 3 else 1, 11))
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=260)
            plt.close(fig)
            archive.writestr(name+".png", buf.getvalue())


def unpack(folder: Path) -> None:
    """Check the complete stream before writing PNGs from the fixed list of figure names."""
    names = [key+".png" for key in figures()]
    with zipfile.ZipFile(folder / "plots.zip") as archive:
        if sorted(archive.namelist()) != names or archive.testzip() is not None:
            raise ValueError("Unexpected or incomplete PNG archive")
        dest = folder / "plots"
        dest.mkdir(exist_ok=True)
        for name in names:
            data = archive.read(name)
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid PNG")
            (dest / name).write_bytes(data)
    print("PASS 18 PNG", dest)


if __name__ == "__main__":
    if sys.argv[1] == "unpack":
        unpack(Path(sys.argv[2]))
    elif sys.argv[1] == "render":
        render(json.loads(Path(sys.argv[2]).read_bytes()), sys.stdout.buffer)
    else:
        raise SystemExit("Expected render METRICS_JSON or unpack OUTPUT_DIR")
