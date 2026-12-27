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
import re
import statistics
import struct


def check(condition, message):
    if not condition:
        raise ValueError(message)


def _answer(text: str):
    numbers = re.findall(r"#### (-?[0-9.,]+)", text[-300:])
    return numbers[-1].replace(",", "") if numbers else None


def verify_response(record, table, tokenizer):
    """Recover the exact question and score the response again without reading a saved answer string."""
    row = record["row"]
    check(0 <= row < len(table["question"]), "Invalid GSM8K row")
    question = table["question"][row].strip()
    prompt = question + '\nSolve step by step. End with "#### NUMBER" on its own line.'
    if record.get("engine") in ("vllm", "native") and not (record.get("full_rollout") or record.get("strict256")):
        prompt = question + '\nReturn only the final numeric answer formatted as "#### NUMBER".'
    expected = [0] + tokenizer.encode("<｜User｜>" + prompt + "<｜Assistant｜>", add_special_tokens=False).ids
    if record.get("prompt_format") == "miles_chat":
        expected.append(128822)
    prefix = record["prompt_length"]
    check(record["tokens"][:prefix] == expected, f"GSM8K prompt mismatch at row {row}")
    answer = tokenizer.decode(record["tokens"][prefix:], skip_special_tokens=True)
    if record.get("full_rollout") or record.get("strict256"):
        check(record["response"] == answer, "Saved response disagrees with action ids")

    truth = _answer(table["answer"][row])
    check(truth is not None and int(truth == _answer(answer)) == record["reward"], f"GSM8K reward mismatch at row {row}")
    return truth


def verify_post(record, post, step, limit, tokenizer=None):
    """Check the new policy generated a separate rollout for the same prompt."""
    check(post["version"] == step and post["row"] == record["row"] and post["seed"] == record["seed"],
          "Wrong post-publication version, question or seed")
    ids = post["tokens"]
    check(0 < len(ids) == len(post["sampled"]) <= limit and
          all(type(x) is int and 0 <= x < 129280 for x in ids), "Post-publication actions")
    check(1 not in ids[:-1] and (len(ids) == limit or ids[-1] == 1), "Post-publication EOS")
    check(all(math.isfinite(x) and x <= 0 for x in post["sampled"]), "Post-publication log probabilities")
    if tokenizer is not None:
        check(tokenizer.decode(ids, skip_special_tokens=True) == post["response"], "Post-publication text")
    return len(ids)


def audit_step(folder, report, step, world=256, group=8, inputs=None, full=False, prompt_format=None, strict=False):
    """Recompute exact FP32 equality from the two independent serialized log probabilities."""
    check(report["version"] == step, "Version order")
    native = report.get("engine") == "native"
    independent = native or report.get("engine") == "vllm"
    if independent:
        check(0 <= report["post_publish_bitdiff"] <= (world if native else 0) and report["tensors_per_rank"] > 0,
              "vLLM publication")
    check(not full or native, "Unexpected full rollout engine")
    check(report.get("strict256", False) is strict, "Inconsistent strict mode")
    if strict:
        check(not full and report.get("engine") == "vllm" and prompt_format == "miles_chat", "Strict rollout mode")
    four = strict and report.get("questions") == 128
    responses = world * (4 if four else 1)
    if four:
        check(world == 256 and group == 8 and report["responses"] == responses, "Invalid strict batch size")
        check(len(report["widths"]) == 4 and all(w in (384, 512) for w in report["widths"]), "Bad replay widths")
        check(len(report["hp_s"]) == 4 and len(report["accumulate_s"]) == 3, "Incomplete gradient accumulation")
    limit = 12 if independent and not (full or strict) else 256
    eos = 0
    max_error = 0.0
    post_tokens = 0
    formatted = post_formatted = post_correct = 0
    for field in ("norm", "changed_dense", "changed_expert", "changed_first_action"):
        check(math.isfinite(report[field]) and report[field] > 0, f"Invalid {field}")
    check(0 < report["clip"] <= 1, "Bad gradient clipping")
    prompts = set()
    total = correct = mixed = drift = 0
    abs_error = 0.0
    for start in range(0, responses, group):
        batch = []
        for slot in range(start, start + group):
            lane, rank = divmod(slot, world)
            label = f"step-{step}-lane-{lane+1}-rank-{rank}" if four else f"step-{step}-rank-{rank}"
            record = json.loads((folder / (label + ".json")).read_bytes())
            check(record["version"] == step - 1, label + " stale version")
            check(record.get("engine") == report.get("engine"), label + " wrong engine")
            check(record.get("full_rollout", False) == full, label + " wrong rollout mode")
            check(record.get("prompt_format") == prompt_format, label + " wrong prompt format")
            check(record.get("strict256", False) is strict, label + " wrong strict mode")
            width = report["widths"][lane] if four else 384
            if four:
                check(record["seed"] == 82000 + (step-1)*1024 + slot, label + " wrong sampling seed")
            if full or strict:
                check(record.get("activation_offload", True) is report.get("activation_offload", True),
                      label + " wrong activation offload mode")
                depth = 40 if width == 512 else report.get("offload_layers")
                check(record.get("offload_layers") == depth,
                      label + " wrong offload layer count")
                if "offload_layers" in report:
                    copied = record.get("offloaded_bytes")
                    check(type(copied) is int and copied >= 0 and (copied > 0) == (report["offload_layers"] > 0),
                          label + " unexpected offload volume")
            if prompt_format is not None:
                prefix = record["tokens"][:record["prompt_length"]]
                check((full or strict) and prompt_format == "miles_chat" and prefix[:2] == [0, 128803] and
                      prefix[-2:] == [128804, 128822], label + " invalid Miles chat prompt")
            if full:
                post = json.loads((folder / f"post-{step}-rank-{rank}.json").read_bytes())
                post_tokens += verify_post(record, post, step, limit, inputs[1] if inputs else None)
            prefix = record["prompt_length"]
            ids = record["tokens"]
            a, b = record["sampled"], record["rescored"]
            check(1 < prefix <= width - 256 and ids[0] == 0 and
                  all(type(x) is int and 0 <= x < 129280 for x in ids),
                  label + " invalid token ids")
            check(0 < len(a) == len(b) == len(ids) - prefix <= limit, label + " action count")
            check(1 not in ids[prefix:-1] and (len(a) == limit or ids[-1] == 1), label + " EOS")
            eos += int(ids[-1] == 1)
            for index, (x, y) in enumerate(zip(a, b)):
                check(math.isfinite(x) and math.isfinite(y) and x <= 0 and y <= 0, f"{label} action {index}")
                equal = struct.pack("<f", x) == struct.pack("<f", y)
                check(native or equal, f"{label} action {index}")
                drift += int(not equal)
                abs_error += abs(x - y)
                max_error = max(max_error, abs(x - y))
            check(record["reward"] in (0, 1), label + " invalid reward")
            if inputs is not None:
                truth = verify_response(record, *inputs)
                if full:
                    formatted += int(_answer(record["response"]) is not None)
                    prediction = _answer(post["response"])
                    post_formatted += int(prediction is not None)
                    post_correct += int(prediction == truth)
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
    check(report["tokens"] == total and report["bitdiff"] == drift, "Action totals")
    check(report["mixed_groups"] == mixed > 0 and report["correct"] == correct, "Reward totals")
    if strict:
        if four:
            check(len(prompts) == 128 and report["reward"] == correct/responses, "Wrong strict prompt count or reward")
        check(total > responses and max_error == 0, "Strict long-response audit failed")
        print(f"Strict step={step} EOS={eos} limit_no_EOS={responses-eos} MAE={abs_error/total} max={max_error} "
              f"reward={correct/responses:.6f} mean_length={total/responses:.2f}")
    if full:
        check(post_tokens > world and total > world, "Single-token-only batch")
        print(f"PASS version {step} post-publication rollout ranks={world} tokens={post_tokens}")
        if inputs is not None:
            print(f"Step {step} paired responses n={world} train_formatted={formatted} train_correct={correct} "
                  f"post_formatted={post_formatted} post_correct={post_correct}")
    print(f"Step {step} ranks={world} tokens={total} BitDiff={drift} mixed={mixed} correct={int(correct)}")
    if native:
        print(f"Native mean absolute LogP difference={abs_error/total:.7g}")
    return prompts


def audit_publications(log, reports, native=False, steps=2):
    """Require complete vLLM handovers interleaved with all on-policy comparisons."""
    entries = re.findall(r"FLASH (native_decoder|published|0diff|drift|step_complete|PASS) (\{[^\n{}]*\})", log)
    expected = []
    backend = "native" if native else "vllm"
    if native:
        expected.append(("native_decoder", dict(implementation="AscendDeepseekV41LLMForCausalLM",
                                                layers=40, experts=384)))
    # 966 model tensors minus two immutable host Engram tables.
    check(len(reports) == steps, "Publication count")
    for version in range(steps + 1):
        expected.append(("published", dict(version=version, tensors=964, ranks=256)))
        if version:
            report = reports[version - 1]
            check(report.get("engine") == backend and report["version"] == version, "Wrong rollout engine or version")
            check(report["tensors_per_rank"] == 964 and 0 <= report["post_publish_bitdiff"] <= (256 if native else 0),
                  "Incomplete or stale vLLM publication")
            expected.append(("step_complete", report))
        if version < steps:
            drift = reports[version]["bitdiff"] if native else 0
            expected.append(("drift" if native else "0diff",
                             dict(version=version, tokens=reports[version]["tokens"], bitdiff=drift, nonfinite=0)))
    expected.append(("PASS", dict(engine=backend, steps=steps, world_size=256)))
    check([(event, json.loads(raw)) for event, raw in entries] == expected, "Incomplete vLLM publication log")
    if native:
        print("PASS HP -> native Ascend V4.1 versions 0, 1, 2 on 256 ranks, 964 source tensors/rank")
    elif steps == 10:
        print("PASS HP -> vLLM versions 0 through 10 on 256 ranks, 964 tensors/rank, all post-update BitDiff=0")
    else:
        print("PASS HP -> vLLM versions 0, 1, 2 on 256 ranks, 964 tensors/rank, both post-update BitDiff=0")


def audit(folder, meta=None):
    inputs = None
    if meta is not None:
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer

        inputs = (pq.read_table(meta / "train.parquet", columns=["question", "answer"]).to_pydict(),
                  Tokenizer.from_file(str(meta / "tokenizer.json")))
    check((folder / "pass").is_file(), "Cluster did not report completion")
    for rank in range(256):
        check((folder / f"rank-{rank}.ok").is_file(), f"Missing rank {rank}")
    reports = json.loads((folder / "steps.json").read_bytes())
    spec = json.loads((folder / "probe.json").read_bytes())
    strict = spec.get("strict256", False)
    steps = spec.get("strict_steps", 2)
    check(type(steps) is int and (steps == 2 or (strict and steps == 10)), "Unexpected update count")
    check(len(reports) == steps, "Incomplete training updates")
    questions = spec.get("questions_per_step", 32)
    if strict:
        check(questions in (32, 128) and all(r.get("questions", 32) == questions for r in reports),
              "Wrong number of questions per strict update")
        check(spec.get("vllm") and not spec.get("native") and not spec.get("full_rollout"), "Strict manifest")
    if spec.get("full_rollout") or strict:
        mode = spec.get("activation_offload", True)
        check(isinstance(mode, bool) and all(r.get("activation_offload", True) is mode for r in reports),
              "Activation offload mode differs from manifest")
        layers = spec.get("offload_layers")
        if layers is not None:
            check(type(layers) is int and 0 <= layers <= 40 and mode == (layers > 0), "Invalid offload layer count")
        check(all(r.get("offload_layers") == layers for r in reports), "Offload depth differs from manifest")
        check(all(r.get("moe_graph", False) is spec.get("moe_graph", False) for r in reports),
              "MoE graph mode differs from manifest")
        for key in ("pipeline_adam", "pinned_spill", "compact_ep"):
            check(all(r.get(key, False) is spec.get(key, False) for r in reports), f"{key} differs from manifest")
    if spec.get("vllm"):
        audit_publications((folder / "runs/probe/node0.log").read_text(encoding="utf-8", errors="replace"), reports,
                           native=spec.get("native", False), steps=steps)
    else:
        check(all(r.get("engine") is None for r in reports), "Unexpected engine in shared HP run")
    seen = set()
    for step, report in enumerate(reports, 1):
        questions = audit_step(folder, report, step, inputs=inputs, full=spec.get("full_rollout", False),
                               prompt_format=spec.get("prompt_format"), strict=strict)
        check(seen.isdisjoint(questions), "Prompts repeated across updates")
        seen.update(questions)
    if inputs is not None:
        print(f"PASS {questions*steps} GSM8K prompts and {8*questions*steps} recomputed rewards")
    print("PASS HP two-step action and update records" if steps == 2 else "PASS HP ten-step action and update records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--meta", type=Path, help="Verify prompts and rewards with PyArrow and tokenizers")
    audit(**vars(parser.parse_args()))
