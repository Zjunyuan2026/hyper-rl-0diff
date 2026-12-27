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
"""Run bounded 16-node checks or an explicit two-step shared HP experiment."""

import argparse
import json
import os
import signal
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SMOKE = """import os, torch, torch_npu, torch.distributed as dist
from datetime import timedelta
local = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(local)
dist.init_process_group("hccl", timeout=timedelta(seconds=300))
try:
    rank = dist.get_rank()
    if dist.get_world_size()!=256: raise RuntimeError("expected 256 ranks")
    x = torch.tensor([rank+1], dtype=torch.float32, device=f"npu:{local}")
    dist.all_reduce(x)
    if x.item()!=32896: raise RuntimeError("bad sum")
    from pathlib import Path
    (Path(__file__).resolve().parent/f"rank-{rank}.ok").touch()
    print(f"HCCL_OK rank={rank} sum=32896", flush=True)
finally:
    dist.destroy_process_group()
"""
BOOT = r"""set -eo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$RUN:$PROJECT_ROOT:$EXTRA_PATH:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY RAY_ADDRESS
ulimit -n 65535 || true
if [[ $ROLE == Master ]]; then i=0; else i=$((10#${POD_NAME##*-}+1)); fi
(( i>=0 && i<16 ))
exec > >(tee "$RUN/start-$i.log") 2>&1
trap 'touch "$RUN/failed-$i"' ERR
test -r "$PROJECT_ROOT/hyper_rl/launcher/launch_multinode.py"
for path in ${EXTRA_PATH//:/ }; do test -d "$path"; done
if [[ -n ${DS41_MODEL:-} ]]; then
    test -r "$DS41_MODEL/config.json"
    test -r "$DS41_MODEL/model.safetensors.index.json"
    test -r "$DS41_DATA/train.parquet"
    test -r "$DS41_DATA/test.parquet"
    python -B "$PROJECT_ROOT/scripts/ds41_preflight.py" --artifacts "$PROJECT_ROOT/.validation" --artifacts-only
fi
python -c 'import torch,torch_npu; n=torch.npu.device_count(); print("NPU",n); assert n==16'
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
if [[ -n ${FLASH_META:-} ]]; then
    python -B "$PROJECT_ROOT/ds41_storage.py" --model "$DS41_MODEL" --data "$DS41_DATA" --metadata "$FLASH_META" --folder "$FLASH_STAGE"
    touch "$RUN/staged-$i"
    for node in {0..15}; do until test -e "$RUN/staged-$node"; do sleep 2; done; done
fi
opts=(--node-ip-address="$HCCL_IF_IP" --resources="{\"NPU\":16,\"rl_node_${i}\":1}" --min-worker-port=20000 --max-worker-port=28999 --disable-usage-stats)
if (( i==0 )); then
    ray start --head --port=6166 --include-dashboard=false "${opts[@]}"
    echo "$HCCL_IF_IP" > "$RUN/ip.tmp"
    mv "$RUN/ip.tmp" "$RUN/ip"
    export RAY_ADDRESS="$HCCL_IF_IP:6166"
    python -c 'import ray,time
ray.init(address="auto")
for _ in range(180):
    nodes=[n for n in ray.nodes() if n["Alive"]]
    if len(nodes)==16 and len({n["NodeManagerAddress"] for n in nodes})==16: break
    time.sleep(2)
else: raise RuntimeError("expected 16 Ray nodes")'
    python -m hyper_rl.launcher.launch_multinode --nodes 16 --nproc 16 --device-base 0 --no-relay --no-cleanup --workdir "$RUN" --run-id probe --master-addr "$HCCL_IF_IP" --config "$RUN/probe.json" --module "${FLASH_ENTRY:-ds41_probe}"
    for rank in {0..255}; do test -f "$RUN/rank-$rank.ok"; done
    if [[ -n ${FLASH_META:-} ]]; then test -s "$RUN/steps.json"; fi
    echo "PASS 16 nodes / 256 ranks ${FLASH_ENTRY:-ds41_probe}"
    touch "$RUN/pass"
else
    until test -s "$RUN/ip"; do sleep 2; done
    ray start --address="$(cat "$RUN/ip"):6166" "${opts[@]}"
    until test -e "$RUN/pass"; do sleep 2; done
fi
"""


def add_inputs(pod: dict, model: Path, data: Path) -> None:
    """Mount the two input directories read-only, keeping the existing checkout and memory budget."""
    volumes = {v["name"]: v for v in pod["volumes"]}
    container = pod["containers"][0]
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    shm = mounts.get("/dev/shm", {})
    shared = volumes.get(shm.get("name"), {}).get("emptyDir", {})
    if shared.get("medium") != "Memory" or shm.get("readOnly"):
        raise ValueError("Expected a writable memory-backed /dev/shm")
    shared["sizeLimit"] = "600Gi"
    for key, directory in (("model", model), ("data", data)):
        name = "ds41-" + key
        target = "/inputs/" + key
        if name in volumes or target in mounts:
            raise ValueError(f"Conflicting input volume or mount for {name}")
        path = directory.resolve(strict=True)
        if not path.is_dir() or path == path.parent:
            raise ValueError(f"Expected dedicated input directory for {name}")
        for mount in mounts.values():
            host = volumes[mount["name"]].get("hostPath", {}).get("path")
            if not host or mount.get("readOnly"):
                continue
            base = Path(host).resolve()
            if path.is_relative_to(base) or base.is_relative_to(path):
                raise ValueError(f"{name} overlaps a writable hostPath mount at {mount['mountPath']}")
        pod["volumes"].append(dict(name=name, hostPath=dict(path=str(path), type="Directory")))
        container["volumeMounts"].append(dict(name=name, mountPath=target, readOnly=True))
        container["env"].append(dict(name="DS41_" + key.upper(), value=target))


def manifest(name, zone, template, extra_path, model=None, data=None):
    """Use the local job's image, namespace, placement and existing volume mappings."""
    import copy

    job = copy.deepcopy(template)
    spec = job["spec"]
    labels = {"ds41-probe": name}
    meta = job["metadata"]
    meta["name"] = name
    meta.setdefault("labels", {}).update(labels)
    meta["labels"]["fault-retry-times"] = "0"
    roles = spec["replicaSpecs"]
    master = roles["Master"]
    if set(roles) != {"Master"}:
        raise ValueError("Provide a single-node Master template")
    roles["Worker"] = copy.deepcopy(master)
    for role, replica in roles.items():
        replica.update(replicas=1 if role == "Master" else 15, restartPolicy="Never")
        item = replica["template"]
        item.setdefault("metadata", {}).setdefault("labels", {}).update(labels)
        pod = item["spec"]
        pod.pop("priorityClassName", None)
        pod.pop("priority", None)
        pod.update(activeDeadlineSeconds=1260, terminationGracePeriodSeconds=30)
        if zone:
            pod["nodeSelector"]["zone"] = zone
        if len(pod["containers"]) != 1 or pod.get("initContainers"):
            raise ValueError("Expected a single training container without init containers")
        container = pod["containers"][0]
        names = {v["name"] for v in pod["volumes"] if v.get("hostPath", {}).get("path") == str(ROOT)}
        roots = [v["mountPath"] for v in container["volumeMounts"] if v["name"] in names and not v.get("readOnly")]
        if not roots:
            raise ValueError("The template must mount this checkout read-write on all nodes")
        root = roots[0]
        for field in ("requests", "limits"):
            if str(container["resources"][field].get("huawei.com/Ascend910")) != "16":
                raise ValueError("Expected a 16-device template")
        env = [
            dict(name="PROJECT_ROOT", value=root),
            dict(name="ROLE", value=role),
            dict(name="RUN", value=f"{root}/results/{name}"),
            dict(name="EXTRA_PATH", value=extra_path),
            dict(name="HCCL_IF_IP", valueFrom=dict(fieldRef=dict(fieldPath="status.hostIP"))),
            dict(name="POD_NAME", valueFrom=dict(fieldRef=dict(fieldPath="metadata.name"))),
        ]
        container.pop("args", None)
        container.update(workingDir=root, env=env,
                         command=["/bin/bash", "-c", 'exec timeout -k 15s 1200s bash "$RUN/start.sh"'])
        if model is not None:
            add_inputs(pod, model, data)
    policy = spec.setdefault("runPolicy", {})
    policy["backoffLimit"] = 0
    policy.setdefault("schedulingPolicy", {})["minAvailable"] = 16
    return job


def kube(namespace, *args, timeout=45):
    """Use the management node's existing noninteractive kubectl credentials."""
    command = ["sudo", "-n", "kubectl", "-n", namespace, *args]
    return subprocess.check_output(command, text=True, timeout=timeout).strip()


def _read_node_logs(directory: Path, offsets: dict) -> None:
    """Catch failed torchrun workers before the other nodes time out in HCCL."""
    for log in sorted((directory / "runs/probe").glob("node*.log")):
        with log.open("rb") as stream:
            stream.seek(offsets.get(log, 0))
            while True:
                raw = stream.readline()
                if not raw.endswith(b"\n"):
                    break
                offsets[log] = stream.tell()
                line = raw.decode("utf-8", errors="replace")
                if "FLASH sample " in line:
                    if log.name == "node0.log":
                        print(line.rstrip(), flush=True)
                    continue
                if "NPUWorkspaceAllocator tried to allocate" in line:
                    sys.exit(f"Workspace allocation failed in {log}: {line.strip()[:900]}")
                if log.name == "node0.log" and ("FLASH " in line or "Error:" in line):
                    full_step = "FLASH batch4_complete" in line or "FLASH step_complete" in line
                    print(line.rstrip()[:4096 if full_step else 900], flush=True)
                if ("torch.distributed.elastic.multiprocessing.errors.ChildFailedError:" in line or
                        "OutOfMemoryError:" in line or "RuntimeError: NPU out of memory" in line or
                        ("torch.distributed.DistNetworkError:" in line and "EADDRINUSE" in line)):
                    sys.exit(f"Distributed worker failed in {log}: {line.strip()[:600]}")


def monitor(namespace, name, directory, seconds=1500, training=False):
    """Wait for all rank markers or a bounded failure."""
    end = time.monotonic() + seconds
    offsets = {}
    poll_failures = 0
    while time.monotonic() < end:
        if training:
            _read_node_logs(directory, offsets)
        if (directory / "pass").exists():
            if training:
                reports = json.loads((directory / "steps.json").read_bytes())
                spec = json.loads((directory / "probe.json").read_bytes())
                native = spec.get("native", False)
                if spec.get("batch4_trial"):
                    from ds41_batch_trial import validate_reports
                    epoch = spec.get("gsm8k_epoch", False)
                    validate_reports(reports, epoch=epoch)
                    if epoch:
                        evaluations = json.loads((directory / "evaluation.json").read_bytes())
                        if ([r["batch"] for r in evaluations] != list(range(0, 51, 10))
                                or any(r["questions"] != 500 for r in evaluations)):
                            sys.exit("Incomplete held-out evaluations")
                    print(f"PASS {len(reports)} four-request batches on 16 nodes / 256 ranks", flush=True)
                    return
                if spec.get("strict256"):
                    steps = spec.get("strict_steps", 2)
                    if (steps not in (2, 10) or [r["version"] for r in reports] != list(range(1, steps + 1))
                            or spec.get("questions_per_step") != 128
                            or not all(r.get("questions") == 128 and r.get("responses") == 1024 for r in reports)
                            or not all(r["strict256"] and r["engine"] == "vllm" and r["tensors_per_rank"] == 964
                                       and r["tokens"] > 1024 and r["norm"] > 0 and r["mixed_groups"] > 0
                                       and r["changed_dense"] > 0 and r["changed_expert"] > 0
                                       and r["bitdiff"] == r["post_publish_bitdiff"] == 0 for r in reports)):
                        sys.exit("Invalid strict training reports")
                    if steps == 10:
                        tests = json.loads((directory / "evaluation.json").read_bytes())
                        if (spec.get("eval_batches") != [0, 10] or [t["batch"] for t in tests] != [0, 10]
                                or any(t["questions"] != 500 or t["version"] != t["batch"] for t in tests)):
                            sys.exit("Invalid strict evaluations")
                        print("PASS 2 held-out evaluations of 500 questions", flush=True)
                    print(f"PASS {steps} strict GRPO updates, 16 nodes / 256 ranks", flush=True)
                    return
                if ([r["version"] for r in reports] != [1, 2] or
                        not all(r["tokens"] > 0 and r["norm"] > 0 and (
                            r.get("engine") == "native" and r["tensors_per_rank"] == 964 and
                            r["changed_dense"] > 0 and r["changed_expert"] > 0 and r["mixed_groups"] > 0
                            if native else r["bitdiff"] == 0) for r in reports)):
                    sys.exit("Invalid training reports")
                print("PASS HP two-step GRPO", reports, flush=True)
            print("PASS 16 nodes / 256 ranks", flush=True)
            return
        if any(directory.glob("failed-*")):
            sys.exit(f"Pod failure. See {directory}")
        try:
            pods = json.loads(kube(namespace, "get", "pods", "-l", "ds41-probe=" + name, "-o", "json"))["items"]
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            poll_failures += 1
            if not training or poll_failures >= 4:
                raise
            print(f"Pod status temporarily unavailable ({poll_failures}/4): {exc}", flush=True)
            time.sleep(10)
            continue
        poll_failures = 0
        states = [pod["status"]["phase"] for pod in pods]
        print("Running", states.count("Running"), "Pending", states.count("Pending"),
              "Staged", len(list(directory.glob("staged-*"))), flush=True)
        if "Failed" in states:
            sys.exit("Failed Pod")
        time.sleep(10)
    sys.exit("Timeout")


def cleanup(namespace, name, uid):
    """Only delete the job created for this run."""
    actual = kube(namespace, "get", "ascendjob", name, "--ignore-not-found", "-o", "jsonpath={.metadata.uid}")
    if actual:
        if actual != uid:
            sys.exit(f"Unknown job UID. Check {name} manually")
        print(kube(namespace, "delete", "ascendjob", name, "--cascade=foreground", "--wait=true",
                   "--timeout=180s", timeout=190))
    left = kube(namespace, "get", "pods", "-l", "ds41-probe=" + name, "-o", "name")
    if left:
        sys.exit("Check remaining Pods: " + left)
    print("No matching Pods remain")


def interrupt(*_):
    """Return control to the job cleanup handler."""
    raise KeyboardInterrupt


def prepare_training(job, directory, meta, minutes):
    """Use an isolated per-Pod staging directory, without embedding private inputs in source control."""
    relative = meta.resolve(strict=True).relative_to(ROOT)
    for file in ("engram_released.json", "headers.json", "config.json", "train.parquet", "tokenizer.json"):
        if not (meta / file).is_file():
            raise ValueError(f"Missing {file} in supplied metadata folder")
    seconds = minutes * 60
    stage = "/dev/shm/" + directory.name
    for replica in job["spec"]["replicaSpecs"].values():
        pod = replica["template"]["spec"]
        pod["activeDeadlineSeconds"] = seconds + 45
        container = pod["containers"][0]
        root = container["workingDir"]
        metadata = str(Path(root) / relative)
        container["command"][-1] = f'exec timeout -k 15s {seconds}s bash "$RUN/start.sh"'
        container["env"].extend([dict(name="FLASH_META", value=metadata), dict(name="FLASH_STAGE", value=stage),
                                 dict(name="FLASH_ENTRY", value="ds41_entry")])
    return dict(model="/inputs/model", metadata=metadata, stage=stage, root=root)


def check_paged_package(template):
    """Validate the private OPP even when only the mounted container can traverse vendors/."""
    package = Path(".validation/train_smla_paged/opp/vendors/custom_transformer")
    files = [package / component for component in (
        "bin/set_env.bash", "op_impl/cpu/aicpu_kernel/impl/libtransformer_aicpu_kernels.so")]
    try:
        for path in files:
            info = (ROOT / path).stat()
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                raise ValueError(f"Missing private train-paged component: {ROOT / path}")
    except FileNotFoundError as error:
        raise ValueError(f"Missing private train-paged component: {error.filename}") from error
    except PermissionError:
        namespace = json.loads(template.read_bytes())["metadata"]["namespace"]
        pod = os.environ.get("AUDIT_POD") or "zhangjunyuan-hyper-rl-0diff-master-0"
        verify = ('for f in "$@"; do test -f "$f" && test -s "$f" && test -r "$f" || '
                  '{ echo "Unreadable: $f" >&2; exit 1; }; done')
        try:
            kube(namespace, "exec", pod, "--", "bash", "-c", verify, "check",
                 *(f"/repo/{path.as_posix()}" for path in files))
        except (subprocess.SubprocessError, OSError) as error:
            raise ValueError(f"Could not verify train-paged files in {namespace}/{pod}") from error
        print(f"Verified private train-paged files in {namespace}/{pod}", flush=True)


def main():
    """Only run and train create an AscendJob. Training requires explicit model, data and metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["render", "check", "run", "train-check", "train"],
                        nargs="?", default="render")
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--strict-steps", type=int, choices=(2, 10), help="Strict updates (default 2)")
    parser.add_argument("--strict256", action="store_true",
                        help="Independent vLLM strict updates, 256 actions, Miles chat and compact EP")
    parser.add_argument("--vllm", action="store_true", help="Independent vLLM, rank-local publication, short responses")
    parser.add_argument("--native", action="store_true", help="Native Ascend V4.1 forward, measure logprob drift")
    parser.add_argument("--paged-opp", action="store_true", help="Use the private combined train-paged OPP")
    parser.add_argument("--moe-graph", action="store_true", help="Capture shared MLP and router for native decode")
    parser.add_argument("--pinned-spill", action="store_true", help="Use bounded pinned host slabs for HP activations")
    parser.add_argument("--pipeline-adam", action="store_true", help="Overlap CPU AdamW with weight all-gather")
    parser.add_argument("--compact-ep", action="store_true", help="Device routing with local expert padding only")
    parser.add_argument("--batch4-trial", action="store_true", help="Run four-request batches (three by default)")
    parser.add_argument("--gsm8k-epoch", action="store_true", help="Explicitly extend the four-request run to 50 batches")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--no-activation-offload", dest="offload_layers", action="store_const", const=0,
                         help="Keep HP saved activations on the NPU during full native rollouts")
    storage.add_argument("--offload-layers", type=int, help="Offload the first N decoder layers (0-40, default 40)")
    parser.add_argument("--full-rollout", action="store_true",
                        help="Use step-by-step GSM8K prompts and up to 256 new tokens before and after each update")
    parser.add_argument("--minutes", type=int, default=70)
    parser.add_argument("--zone")
    parser.add_argument("--extra-path", default="")
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Mount the full Miles checkpoint for input checks")
    parser.add_argument("--data", type=Path, help="Mount the GSM8K Parquet directory for input checks")
    args = parser.parse_args()
    training = args.action in ("train", "train-check")
    if args.strict_steps is not None and not args.strict256:
        parser.error("--strict-steps requires --strict256")
    if args.strict256 and (not args.vllm or args.native or not training):
        parser.error("--strict256 requires --vllm train or train-check and excludes --native")
    if args.gsm8k_epoch and not args.batch4_trial:
        parser.error("--gsm8k-epoch requires --batch4-trial")
    if args.batch4_trial and not (args.native and args.full_rollout and args.offload_layers == 12
                                  and args.moe_graph and args.compact_ep and args.paged_opp
                                  and args.pinned_spill and not args.pipeline_adam):
        parser.error("Four-request trial requires the validated native EP128 configuration")
    if args.native and (not training or args.vllm):
        parser.error("--native requires train or train-check and excludes --vllm")
    if args.full_rollout and not args.native:
        parser.error("--full-rollout requires --native")
    if args.moe_graph and not args.full_rollout:
        parser.error("--moe-graph requires --full-rollout")
    if args.compact_ep and not args.full_rollout:
        parser.error("--compact-ep requires --full-rollout")
    if (args.pinned_spill or args.pipeline_adam) and not args.full_rollout:
        parser.error("Pinned spill and pipelined AdamW require --full-rollout")
    if args.pinned_spill and args.offload_layers == 0:
        parser.error("--pinned-spill requires activation offload")
    if args.offload_layers is not None and (not args.full_rollout or not 0 <= args.offload_layers <= 40):
        parser.error("Activation offload settings require --full-rollout and a layer count in [0, 40]")
    if args.paged_opp and not args.native:
        parser.error("--paged-opp requires --native")
    if args.paged_opp:
        try:
            check_paged_package(args.template)
        except ValueError as error:
            parser.error(str(error))
    if args.vllm and not training:
        parser.error("--vllm requires train or train-check")
    maximum = 540 if args.gsm8k_epoch else 110
    if args.strict_steps == 10:
        maximum = 420
    if training and (not args.model or not args.meta or not 5 <= args.minutes <= maximum):
        parser.error(f"Supply --model --data --meta and a training duration of 5 to {maximum} minutes")
    if (args.model is None) != (args.data is None):
        parser.error("--model and --data must be provided together")
    if args.model is not None:
        from scripts.ds41_preflight import checkpoint, parquet

        checkpoint(args.model, ep=128)
        for split in ("train", "test"):
            parquet(args.data / (split + ".parquet"))
    template = json.loads(args.template.read_text(encoding="utf-8"))
    namespace = template["metadata"]["namespace"]
    name = ("ds41-grpo-" if training else "ds41-check-") + uuid.uuid4().hex[:16]
    directory = ROOT / "results" / name
    if not (ROOT / "hyper_rl/launcher/launch_multinode.py").is_file():
        sys.exit("Missing launcher")
    job = manifest(name, args.zone, template, args.extra_path, args.model, args.data)
    config = prepare_training(job, directory, args.meta, args.minutes) if training else {}
    if args.vllm:
        config["vllm"] = True
        if args.strict256:
            config.update(strict256=True, prompt_format="miles_chat", compact_ep=True, pinned_spill=True,
                          activation_offload=True, offload_layers=12)
            config["strict_steps"] = args.strict_steps or 2
            config["questions_per_step"] = 128
            if config["strict_steps"] == 10:
                config["eval_batches"] = [0, 10]
                print("Held-out GSM8K: 500 questions at steps 0 and 10 only", flush=True)
            print("Strict batch: 128 questions x 8 = 1024 responses, four microbatches per update", flush=True)
            print(f"Strict independent vLLM TP1, EP128, {config['strict_steps']} Miles chat updates, 256-token cap",
                  flush=True)
        else:
            print("Independent vLLM TP1, EP128, two short-answer updates", flush=True)
    if args.native:
        config.update(native=True, vllm=True)
        if args.paged_opp:
            config["paged_opp"] = True
            print("Native CSA metadata package: train_smla_paged", flush=True)
        if args.full_rollout:
            layers = 40 if args.offload_layers is None else args.offload_layers
            if args.moe_graph:
                config["moe_graph"] = True
                print("Native ACL graph: shared MLP and router", flush=True)
            config.update(full_rollout=True, prompt_format="miles_chat",
                          compact_ep=args.compact_ep,
                          pinned_spill=args.pinned_spill, pipeline_adam=args.pipeline_adam,
                          activation_offload=layers > 0, offload_layers=layers)
            print(f"HP activation offload={layers}/40 layers, AdamW on CPU", flush=True)
        mode = "256-token rollouts" if args.full_rollout else "short-answer rollouts"
        if args.batch4_trial:
            config["batch4_trial"] = True
            config["gsm8k_epoch"] = args.gsm8k_epoch
            batches = 50 if args.gsm8k_epoch else 3
            print(f"Native TP1 EP128, {batches} batches, four requests per Die, 12/40 or 40/40 offload", flush=True)
        else:
            print(f"Native Ascend V4.1 TP1 with EP128 adapter, two updates, {mode}", flush=True)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.batch4_trial or args.strict256:
        # Keep all actor and engine modules together, ahead of the mounted main checkout on sys.path.
        for source in Path(__file__).resolve().parent.glob("ds41_*.py"):
            (directory / source.name).write_bytes(source.read_bytes())
        (directory / "ds41_report.html").write_bytes(Path(__file__).with_name("ds41_report.html").read_bytes())
    elif training:
        (directory / "ds41_entry.py").write_bytes((ROOT / "ds41_entry.py").read_bytes())
    for filename, data in {"start.sh": BOOT, "ds41_probe.py": SMOKE, "probe.json": json.dumps(config),
                           "job.json": json.dumps(job, indent=2)}.items():
        (directory / filename).write_text(data, encoding="utf-8")
    print(directory, namespace, args.zone, flush=True)
    if args.model is not None:
        from scripts.ds41_preflight import mounts

        mounts(directory / "job.json", {"model": args.model, "data": args.data, "artifacts": ROOT / ".validation"})
        if training:
            engine = "HP + independent vLLM" if args.vllm else "shared HP"
            if args.native:
                engine = "HP + native vLLM-Ascend"
            label = f"{batches} GRPO batches" if args.batch4_trial else "Two GRPO updates"
            if args.strict256:
                label = f"{config['strict_steps']} strict GRPO updates"
            print(f"{label}, 256 ranks, {engine}")
        else:
            print("Master + 15 workers. HCCL check only.")
    if args.action == "render":
        return
    path = str(directory / "job.json")
    print(kube(namespace, "create", "--dry-run=server", "-f", path))
    if args.action in ("check", "train-check"):
        return
    print(f"Emergency cleanup: sudo kubectl delete ascendjob {name} -n {namespace} "
          "--cascade=foreground --wait=true --timeout=180s", flush=True)
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    uid = None
    try:
        uid = kube(namespace, "create", "-f", path, "-o", "jsonpath={.metadata.uid}")
        monitor(namespace, name, directory, args.minutes * 60 if training else 1500, training)
    finally:
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        cleanup(namespace, name, uid)


if __name__ == "__main__":
    if ("--batch4-trial" in sys.argv or "--strict256" in sys.argv) and ROOT != Path.cwd().resolve():
        if ROOT.parent != Path.cwd().resolve() / "results":
            sys.exit("Run the batch trial from the checkout with the branch unpacked under results")
        ROOT = Path.cwd().resolve()
    main()
