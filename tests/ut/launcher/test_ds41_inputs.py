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
"""Offline coverage for DS4.1 cluster input preparation."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import ds41_16n as launcher
from scripts import ds41_preflight


def _template(root: Path) -> dict:
    resources = {"huawei.com/Ascend910": 16, "memory": "1500Gi"}
    container = dict(image="test", resources=dict(requests=resources, limits=resources), volumeMounts=[
        dict(name="repo", mountPath="/repo"), dict(name="shm", mountPath="/dev/shm")])
    volumes = [dict(name="repo", hostPath=dict(path=str(root))),
               dict(name="shm", emptyDir=dict(medium="Memory", sizeLimit="300Gi"))]
    pod = dict(containers=[container], nodeSelector={}, volumes=volumes)
    return dict(metadata=dict(namespace="test"), spec=dict(replicaSpecs=dict(Master=dict(template=dict(spec=pod)))))


class TestInputs(unittest.TestCase):
    """No Kubernetes credentials or accelerator dependencies are used."""

    def test_private_paged_package_checks_both_files_in_audit_pod(self):
        with tempfile.TemporaryDirectory() as folder:
            template = Path(folder) / "config.json"
            template.write_text(json.dumps(_template(Path(folder))), encoding="utf-8")
            with patch.dict(os.environ, AUDIT_POD="dev"), patch.object(Path, "stat", side_effect=PermissionError), \
                    patch.object(launcher, "kube") as kube:
                launcher.check_paged_package(template)
                args = kube.call_args.args
                self.assertEqual(args[:6], ("test", "exec", "dev", "--", "bash", "-c"))
                base = "/repo/.validation/train_smla_paged/opp/vendors/custom_transformer/"
                self.assertEqual(Path(args[-2]).as_posix(), base + "bin/set_env.bash")
                self.assertEqual(Path(args[-1]).as_posix(),
                                 base + "op_impl/cpu/aicpu_kernel/impl/libtransformer_aicpu_kernels.so")
                kube.side_effect = OSError("unavailable")
                with self.assertRaisesRegex(ValueError, "Could not verify"):
                    launcher.check_paged_package(template)

    def test_missing_paged_package_prevents_submission(self):
        args = ["launcher", "train", "--template", "template.json", "--native", "--paged-opp"]
        with tempfile.TemporaryDirectory() as folder, patch.object(launcher, "ROOT", Path(folder)), \
                patch.object(sys, "argv", args), patch.object(launcher, "kube") as kube, \
                patch("sys.stderr") as error, self.assertRaises(SystemExit):
            launcher.main()
        self.assertIn("Missing private train-paged component", str(error.write.call_args))
        kube.assert_not_called()

    def test_response_is_printed_once_without_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as folder, patch("builtins.print") as emit:
            root = Path(folder)
            logs = root / "runs/probe"
            logs.mkdir(parents=True)
            line = "FLASH sample " + json.dumps(dict(response="answer " * 150 + "#### 120"))
            path = logs / "node0.log"
            path.write_bytes(line.encode())
            offsets = {}
            launcher._read_node_logs(root, offsets)
            emit.assert_not_called()
            with path.open("ab") as stream:
                stream.write(b"\n")
            launcher._read_node_logs(root, offsets)
            launcher._read_node_logs(root, offsets)
            emit.assert_called_once_with(line, flush=True)

    def test_worker_failure_while_other_nodes_are_running(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            logs = root / "runs/probe"
            logs.mkdir(parents=True)
            (logs / "node0.log").write_bytes(b"initializing HCCL\n")
            worker = logs / "node11.log"
            worker.write_bytes(b"WARNING: experimental backend\ntorch.distributed.DistNetworkError: port: 33013")
            offsets = {}
            launcher._read_node_logs(root, offsets)
            with worker.open("ab") as stream:
                stream.write(b", name: EADDRINUSE\n")
            with self.assertRaisesRegex(SystemExit, "node11.log.*EADDRINUSE"):
                launcher._read_node_logs(root, offsets)
            worker.write_bytes(b"torch.distributed.elastic.multiprocessing.errors.ChildFailedError: \n")
            with self.assertRaisesRegex(SystemExit, "node11.log.*ChildFailedError"):
                launcher.monitor("test", "example", root, training=True)
            worker.write_bytes(b"[rank3]: RuntimeError: NPU out of memory. Tried to allocate 100 MiB\n")
            with self.assertRaisesRegex(SystemExit, "node11.log.*NPU out of memory"):
                launcher.monitor("test", "example", root, training=True)
            worker.write_bytes(b"NPU out of memory. NPUWorkspaceAllocator tried to allocate 2.49 GiB\n")
            with self.assertRaisesRegex(SystemExit, "node11.log.*2.49 GiB"):
                launcher.monitor("test", "example", root, training=True)

    def test_activation_offload_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "repo"
            (root / "hyper_rl/launcher").mkdir(parents=True)
            (root / "hyper_rl/launcher/launch_multinode.py").touch()
            (root / "ds41_entry.py").touch()
            model, data = root.parent / "weights", root.parent / "data"
            model.mkdir()
            data.mkdir()
            template = root / "template.json"
            template.write_text(json.dumps(_template(root)), encoding="utf-8")
            args = ["launcher", "train-check", "--model", str(model), "--data", str(data), "--meta", str(root),
                    "--template", str(template), "--native", "--full-rollout"]
            batch = ["--batch4-trial", "--paged-opp", "--moe-graph", "--offload-layers", "12",
                     "--compact-ep", "--pinned-spill"]
            with patch.object(launcher, "ROOT", root), patch.object(sys, "argv", args + batch), \
                    patch.object(ds41_preflight, "checkpoint"), patch.object(ds41_preflight, "parquet"), \
                    patch.object(launcher, "prepare_training", return_value={}), \
                    patch.object(launcher, "check_paged_package"), patch.object(launcher, "kube") as kube:
                launcher.main()
            kube.assert_called_once()
            self.assertEqual(kube.call_args.args[:3], ("test", "create", "--dry-run=server"))
            folder = Path(kube.call_args.args[-1]).parent
            self.assertTrue(json.loads((folder / "probe.json").read_bytes())["batch4_trial"])
            for module in ("ds41_entry", "ds41_batch_step", "ds41_batch_trial", "ds41_vrun", "ds41_update"):
                self.assertTrue((folder / (module + ".py")).stat().st_size)
            with patch.object(launcher, "ROOT", root), patch.object(sys, "argv", args+batch+[
                    "--gsm8k-epoch", "--minutes", "540"]), patch.object(ds41_preflight, "checkpoint"), \
                    patch.object(ds41_preflight, "parquet"), patch.object(launcher, "prepare_training", return_value={}), \
                    patch.object(launcher, "check_paged_package"), patch.object(launcher, "kube") as kube:
                launcher.main()
            folder = Path(kube.call_args.args[-1]).parent
            self.assertTrue(json.loads((folder / "probe.json").read_bytes())["gsm8k_epoch"])
            self.assertTrue((folder / "ds41_report.html").is_file())
            for flags in (batch[:-1], batch + ["--pipeline-adam"], ["--gsm8k-epoch"],
                          batch + ["--gsm8k-epoch", "--minutes", "541"]):
                with patch.object(sys, "argv", args + flags), patch("sys.stderr"), self.assertRaises(SystemExit):
                    launcher.main()
            for flags, layers in (([], 40), (["--no-activation-offload"], 0), (["--offload-layers", "0"], 0),
                                  (["--offload-layers", "12", "--moe-graph", "--pipeline-adam", "--pinned-spill"], 12),
                                  (["--offload-layers", "40", "--compact-ep"], 40)):
                with patch.object(launcher, "ROOT", root), patch.object(sys, "argv", args + flags), \
                        patch.object(ds41_preflight, "checkpoint"), patch.object(ds41_preflight, "parquet"), \
                        patch.object(launcher, "prepare_training", return_value={}), \
                        patch.object(launcher, "kube") as kube:
                    launcher.main()
                kube.assert_called_once()
                path = Path(kube.call_args.args[-1]).with_name("probe.json")
                spec = json.loads(path.read_bytes())
                self.assertIs(spec["activation_offload"], layers > 0)
                self.assertEqual(spec["offload_layers"], layers)
                self.assertIs(spec.get("moe_graph", False), "--moe-graph" in flags)
                self.assertIs(spec["pinned_spill"], "--pinned-spill" in flags)
                self.assertIs(spec["pipeline_adam"], "--pipeline-adam" in flags)
                self.assertIs(spec["compact_ep"], "--compact-ep" in flags)
                self.assertTrue(spec["full_rollout"] and spec["native"] and spec["vllm"])
            for flags in (["--offload-layers", "-1"], ["--offload-layers", "41"],
                          ["--no-activation-offload", "--pinned-spill"],
                          ["--no-activation-offload", "--offload-layers", "12"]):
                with patch.object(sys, "argv", args + flags), patch("sys.stderr"), self.assertRaises(SystemExit):
                    launcher.main()

    def test_check_only(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "repo"
            (root / "hyper_rl/launcher").mkdir(parents=True)
            (root / "hyper_rl/launcher/launch_multinode.py").touch()
            model, data = root.parent / "weights", root.parent / "data"
            model.mkdir()
            data.mkdir()
            template = root / "template.json"
            template.write_text(json.dumps(_template(root)), encoding="utf-8")
            args = ["launcher", "check", "--model", str(model), "--data", str(data), "--template", str(template)]
            with patch.object(launcher, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(ds41_preflight, "checkpoint"), patch.object(ds41_preflight, "parquet"), \
                    patch.object(launcher, "kube", return_value="dry run") as kube:
                launcher.main()
            kube.assert_called_once()
            self.assertEqual(kube.call_args.args[:4], ("test", "create", "--dry-run=server", "-f"))
            job = json.loads(Path(kube.call_args.args[-1]).read_bytes())
            self.assertEqual(json.loads(template.read_bytes()), _template(root))
            for role, count in (("Master", 1), ("Worker", 15)):
                entry = job["spec"]["replicaSpecs"][role]
                self.assertEqual(entry["replicas"], count)
                pod = entry["template"]["spec"]
                volumes = {v["name"]: v for v in pod["volumes"]}
                self.assertEqual(volumes["shm"]["emptyDir"]["sizeLimit"], "600Gi")
                container = pod["containers"][0]
                self.assertEqual(container["image"], "test")
                self.assertEqual(container["resources"]["requests"]["memory"], "1500Gi")
                mounts = {m["name"]: m for m in container["volumeMounts"]}
                for name, path in (("ds41-model", model), ("ds41-data", data)):
                    self.assertTrue(mounts[name]["readOnly"])
                    self.assertEqual(volumes[name]["hostPath"], dict(path=str(path.resolve()), type="Directory"))

    def test_unchanged_probe_and_invalid_inputs(self) -> None:
        template = _template(launcher.ROOT)
        job = launcher.manifest("probe", None, template, "")
        pod = job["spec"]["replicaSpecs"]["Worker"]["template"]["spec"]
        self.assertEqual(len(pod["volumes"]), 2)
        self.assertEqual(pod["volumes"][1]["emptyDir"]["sizeLimit"], "300Gi")
        pod["volumes"][1]["emptyDir"]["medium"] = ""
        with self.assertRaisesRegex(ValueError, "memory-backed"):
            launcher.add_inputs(pod, launcher.ROOT, launcher.ROOT)
        pod["volumes"][1]["emptyDir"]["medium"] = "Memory"
        with self.assertRaisesRegex(ValueError, "overlaps"):
            launcher.add_inputs(pod, launcher.ROOT, launcher.ROOT)
        pod["containers"][0]["volumeMounts"].append(dict(name="other", mountPath="/inputs/model"))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            launcher.add_inputs(pod, launcher.ROOT, launcher.ROOT)
