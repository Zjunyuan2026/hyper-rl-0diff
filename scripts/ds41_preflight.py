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
"""Inspect DS4.1 Flash checkpoint headers, local dependencies and mounts without requesting devices."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import stat
import struct


def _headers(model: Path) -> dict:
    index = json.loads((model / "model.safetensors.index.json").read_bytes())
    shards = defaultdict(list)
    for key, name in index["weight_map"].items():
        shards[name].append(key)
    tensors = {}
    sizes = Counter()
    widths = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1}
    for name, keys in sorted(shards.items()):
        path = model / name
        with path.open("rb") as stream:
            length, = struct.unpack("<Q", stream.read(8))
            if not 0 < length <= 100_000_000:
                raise ValueError(f"Invalid header size in {name}")
            header = json.loads(stream.read(length))
        available = path.stat().st_size - 8 - length
        previous = 0
        for key in sorted(keys, key=lambda k: header[k]["data_offsets"][0]):
            item = header[key]
            start, end = item["data_offsets"]
            dtype = item["dtype"]
            size = math.prod(item["shape"]) * widths[dtype]
            if start < previous or end > available or end - start != size:
                raise ValueError(f"Invalid offsets or truncated file for {key} in {name}")
            previous = end
            tensors[key] = (dtype, item["shape"])
            sizes[dtype] += size
    total = sum(sizes.values())
    if total != index.get("metadata", {}).get("total_size", total):
        raise ValueError("Indexed tensor bytes disagree with metadata.total_size")
    print(f"Shards={len(shards)} indexed={total / 2**30:.2f} GiB bytes={dict(sizes)}")
    return tensors


def checkpoint(model: Path, ep: int) -> None:
    """Validate the full Miles expert layout and estimate payloads for a proposed EP group."""
    config = json.loads((model / "config.json").read_bytes())
    text = config.get("text_config", config)
    layers, experts = text["num_hidden_layers"], text["n_routed_experts"]
    hidden, width = text["hidden_size"], text["moe_intermediate_size"]
    if (layers, experts, hidden, width) != (40, 384, 5120, 2304):
        raise ValueError("Expected the full DS4.1 Flash model")
    if ep <= 0 or experts % ep:
        raise ValueError(f"EP={ep} does not evenly divide {experts} experts")
    tensors = _headers(model)
    for layer in range(layers):
        for expert in range(experts):
            prefix = f"layers.{layer}.ffn.experts.{expert}."
            for weight in ("w1", "w2", "w3"):
                key = prefix + weight + ".weight"
                expected = [hidden, width] if weight == "w2" else [width, hidden]
                if tensors.get(key) != ("BF16", expected):
                    raise ValueError(f"Expected BF16 {expected} for {key}, found {tensors.get(key)}")
    fused = 4 * experts * hidden * width
    print(f"Experts={layers}x{experts} BF16. Hypothetical EP={ep} experts/rank={experts // ep} "
          f"gate_up/layer full={fused / 2**30:.3f} GiB local={fused / ep / 2**20:.2f} MiB")
    print(f"Nested config={'text_config' in config} candidate_topk_blocks={text.get('candidate_topk_blocks')}")
    rows = text["engram_num_embeddings"]
    ids = text["engram_layer_ids"]
    if not rows or len(rows) != len(ids):
        raise ValueError("Missing or inconsistent Engram configuration")
    for layer, count in zip(ids, rows):
        prefix = f"layers.{layer}.engram.embed."
        dtype, shape = tensors[prefix + "weight"]
        if len(shape) != 2 or shape[0] < count or shape[1] != text["engram_head_dim"]:
            raise ValueError(f"Unexpected Engram shape {shape} at layer {layer}")
        for key in sorted(k for k in tensors if k.startswith(prefix)):
            print(key, *tensors[key])
        if dtype == "F8_E4M3":
            if shape[1] % 32 or tensors.get(prefix + "scale") != ("F8_E8M0", [shape[0], shape[1] // 32]):
                raise ValueError(f"Unexpected Engram block scale layout at layer {layer}")
        if dtype != "BF16":
            print(f"REVIEW layer {layer} needs a verified {dtype} decoder for BF16 shared memory")
    print(f"Engram BF16 one copy={2 * sum(rows) * text['engram_head_dim'] / 2**30:.2f} GiB")
    print("Tokenizer files:", sorted(p.name for p in model.glob("*token*")))


def parquet(path: Path) -> None:
    """Read only the Parquet envelope, without loading samples."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        magic = stream.read(4)
        stream.seek(-8, 2)
        length, trailer = struct.unpack("<I4s", stream.read(8))
    if magic != b"PAR1" or trailer != magic or not 0 < length <= size - 12:
        raise ValueError(f"Invalid Parquet envelope in {path.name}")
    print(path.name, size, "bytes")


def _file(path: Path) -> None:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise ValueError(f"Not a nonempty file: {path}")
    with path.open("rb") as stream:
        stream.read(1)


def _vendor(root: Path, train: bool) -> None:
    vendor = root / "opp/vendors/custom_transformer"
    _file(vendor / "bin/set_env.bash")
    _file(vendor / "op_impl/cpu/aicpu_kernel/impl/libtransformer_aicpu_kernels.so")
    kernel = vendor / "op_impl/ai_core/tbe/kernel/ascend910_93"
    for op in (["sparse_flash_mla", "sparse_flash_mla_grad"] if train else ["sparse_flash_mla"]):
        files = [p for p in (kernel / op).iterdir() if p.suffix == ".o"]
        if not files:
            raise ValueError(f"No kernels for {op}")
        for path in files:
            _file(path)
            _file(path.with_suffix(".json"))
    package = "cann_ops_transformer" if train else "vllm_ascend"
    (root / "python" / package / "__init__.py").stat()


def _indexer(root: Path) -> None:
    name = (root / "gen/kernel_name.txt").read_text().strip()
    if not name.startswith("LightningIndexerV2_") or Path(name).name != name:
        raise ValueError("Invalid Indexer kernel name")
    folder = root / "opp/built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/lightning_indexer_v2"
    obj = folder / (name + ".o")
    meta = folder / (name + ".json")
    if obj.is_symlink() or meta.is_symlink():
        raise ValueError("Expected a local BF16 Indexer kernel and metadata")
    if hashlib.sha256(obj.read_bytes()).hexdigest() != json.loads(meta.read_bytes())["sha256"]:
        raise ValueError("Indexer object and metadata do not match")


def mounts(template: Path, paths: dict) -> None:
    """Report coverage of host paths by the existing template without submitting it."""
    pod = json.loads(template.read_bytes())["spec"]["replicaSpecs"]["Master"]["template"]["spec"]
    volumes = {v["name"]: v for v in pod["volumes"]}
    covered = set()
    for mount in pod["containers"][0]["volumeMounts"]:
        volume = volumes[mount["name"]]
        if mount["mountPath"] == "/dev/shm":
            print("Shared memory limit:", volume.get("emptyDir", {}).get("sizeLimit", "unspecified"))
        host = volume.get("hostPath", {}).get("path")
        if not host or mount.get("subPathExpr"):
            continue
        base = (Path(host) / mount.get("subPath", "")).resolve()
        for label, path in paths.items():
            if path.resolve().is_relative_to(base):
                covered.add(label)
                print(label, Path(mount["mountPath"]) / path.resolve().relative_to(base),
                      "ro" if mount.get("readOnly") else "rw")
    if paths.keys() - covered:
        raise ValueError(f"Template lacks hostPath coverage for {sorted(paths.keys() - covered)}")


def artifact_checks(root: Path) -> dict:
    """Return independent file checks that can also run under the container identity."""
    return {
        "HP": lambda: (root / "hp_5d16466e/hyper_parallel/__init__.py").stat(),
        "Multicore": lambda: _file(root / "hyper_multicore_0.5.0/hyper_multicore/lib/set_env.bash"),
        "train OPP": lambda: _vendor(root / "train_smla_v1", True),
        "rollout OPP": lambda: _vendor(root / "vllm_ascend_csa_v2", False),
        "Indexer": lambda: _indexer(root / "indexer_topk_v1"),
    }


def main() -> int:
    """Check each input independently, including when the login user cannot read private artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--artifacts-only", action="store_true")
    for arg in ("model", "data", "template"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--ep", type=int, help="Proposed group size for arithmetic only")
    args = parser.parse_args()
    checks = artifact_checks(args.artifacts)
    if not args.artifacts_only:
        if None in (args.model, args.data, args.template, args.ep):
            parser.error("Full checks need --model --data --template --ep")
        paths = {"model": args.model, "data": args.data, "artifacts": args.artifacts}
        checks.update({
            "checkpoint headers": lambda: checkpoint(args.model, args.ep),
            "train": lambda: parquet(args.data / "train.parquet"),
            "test": lambda: parquet(args.data / "test.parquet"),
            "mounts": lambda: mounts(args.template, paths),
        })
    issues = 0
    for label, check in checks.items():
        try:
            check()
            print("OK", label)
        except PermissionError as error:
            issues += 1
            print("UNREADABLE", label, error)
        except (OSError, ValueError, KeyError, TypeError, IndexError, struct.error) as error:
            issues += 1
            print("FAIL", label, error)
    print(f"Static checks only. Issues={issues}. No device, runtime loading or weight sync tested.")
    return int(issues > 0)


if __name__ == "__main__":
    raise SystemExit(main())
