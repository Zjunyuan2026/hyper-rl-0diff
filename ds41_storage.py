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
"""Bounded per-node staging and per-rank weight loading for the full Flash checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import time


class Shards:
    """Address raw tensor ranges using the live Safetensors headers, without mapping a whole shard."""

    def __init__(self, model: Path, metadata: Path):
        self.root = model
        self.headers = json.loads((metadata / "headers.json").read_bytes())
        self.index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
        if set(self.index) != set(self.headers):
            raise ValueError("Checkpoint index changed")
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"):
            if (metadata / name).read_bytes() != (model / name).read_bytes():
                raise ValueError(f"Checkpoint {name} changed")
        self.files = {}

    def region(self, key: str) -> tuple:
        name = self.index[key]
        if name not in self.files:
            path = (self.root / name).resolve(strict=True)
            if not path.is_relative_to(self.root.resolve()):
                raise ValueError(f"Unexpected shard path {path}")
            stream = path.open("rb")
            length, = struct.unpack("<Q", stream.read(8))
            if not 0 < length <= 100_000_000:
                raise ValueError("Invalid header length")
            self.files[name] = stream, 8 + length, json.loads(stream.read(length))
        stream, offset, header = self.files[name]
        info = header[key]
        if info != self.headers[key]:
            raise ValueError(f"Tensor header changed for {key}")
        start, end = info["data_offsets"]
        return stream.fileno(), offset + start, end - start

    def copy(self, key: str, folder: Path) -> None:
        fd, offset, size = self.region(key)
        with (folder / key).open("xb") as out:
            os.posix_fallocate(out.fileno(), 0, size)
            while size:
                chunk = os.pread(fd, min(size, 32 << 20), offset)
                if not chunk:
                    raise EOFError(key)
                out.write(chunk)
                size -= len(chunk)
                offset += len(chunk)

    def expert(self, key: str):
        import torch

        fd, offset, size = self.region(key)
        raw = bytearray(os.pread(fd, size, offset))
        if len(raw) != size:
            raise EOFError(key)
        return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(self.headers[key]["shape"])

    def close(self):
        for stream, _, _ in self.files.values():
            stream.close()
        self.files.clear()


def stage(model: Path, data: Path, metadata: Path, folder: Path) -> None:
    """Stage compressed frozen tables and replicated dense weights once per Pod."""
    if (data / "train.parquet").read_bytes() != (metadata / "train.parquet").read_bytes():
        raise ValueError("Training split changed")
    source = Shards(model, metadata)
    keys = sorted(key for key in source.index if ".ffn.experts." not in key)
    if any(not re.fullmatch(r"[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*", k) for k in keys):
        raise ValueError("Invalid tensor file name")
    total = sum(source.region(key)[2] for key in keys)
    folder.mkdir(mode=0o700, exist_ok=False)
    if shutil.disk_usage(folder).free < total + (8 << 30):
        raise RuntimeError("Insufficient local tmpfs for compressed tables and dense weights")
    print(f"Stage {len(keys)} entries, {total/2**30:.1f} GiB", flush=True)
    start = time.monotonic()
    for key in keys:
        source.copy(key, folder)
        if ".engram.embed." in key:
            print(f"Staged {key} t={time.monotonic()-start:.1f}", flush=True)
    source.close()
    print(f"STAGED t={time.monotonic()-start:.1f}", flush=True)


class FrozenRows:
    """Lookup only requested hash rows, with identical decoding in rollout and training."""

    def __init__(self, folder: Path, name: str, count: int):
        import numpy as np

        self.weight = np.memmap(folder / name, mode="r", dtype=np.uint8, shape=(count, 256))
        self.scale = np.memmap(folder / (name[:-6] + "scale"), mode="r", dtype=np.uint8, shape=(count, 8))

    def __call__(self, ids):
        import torch
        from scripts.ds41_engram import decode_rows

        rows = ids.detach().cpu().numpy()
        if rows.min() < 0 or rows.max() >= len(self.weight):
            raise IndexError("Engram row outside the checkpoint")
        data = decode_rows(self.weight[rows].tobytes(), self.scale[rows].tobytes())
        return torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(*ids.shape, 256).to(ids.device)


def load(model_root: Path, metadata: Path, folder: Path, group, device, backends, *,
         empty_replica=False, compact_ep=False):
    """Read BF16 expert slices directly into their owners. Preserve FP32 routing and mHC parameters."""
    import torch
    import torch.distributed as dist
    from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
    from hyper_rl.unified_execution.models.deepseek_v41.builder import guard_backends, check_fused_layer
    from ds41_model import skeleton, plan
    from ds41_experts import shard_experts

    # A standalone vLLM default world has rank zero on every Die.
    rank = group.rank()
    source = Shards(model_root, metadata)
    model = skeleton(model_root, metadata / "engram_released.json")
    mapping = plan(model, source.headers)
    for i, layer in enumerate(model.model.layers):
        check_fused_layer(layer)
        if hasattr(layer, "engram"):
            key = mapping[f"model.layers.{i}.engram.embed.weight"]
            rows = layer.engram.logical_num_embeddings
            del layer.engram.embed
            layer.engram.embed = FrozenRows(folder, key, rows)
    shard_experts(model, group, compact_ep=compact_ep)
    model.to_empty(device=device)
    rebuild_materialized_state(model, MaterializationContext(reason="checkpoint_load", device=device))
    model.to(dtype=torch.bfloat16)
    if empty_replica:
        for name, param in model.named_parameters():
            if name in mapping and source.headers[mapping[name]]["dtype"] == "F32" and param.dtype != torch.float32:
                param.data = torch.empty_like(param, dtype=torch.float32)
        source.close()
        guard_backends(model, backends, device)
        return model
    count = 384 // dist.get_world_size(group)
    signature = hashlib.sha256()
    with torch.no_grad():
        for name, param in model.named_parameters():
            match = re.fullmatch(r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)", name)
            if match:
                layer, kind = match.groups()
                for j in range(count):
                    prefix = f"layers.{layer}.ffn.experts.{rank * count + j}."
                    if kind == "gate_up_proj":
                        param[j, :2304].copy_(source.expert(prefix + "w1.weight"))
                        param[j, 2304:].copy_(source.expert(prefix + "w3.weight"))
                    else:
                        param[j].copy_(source.expert(prefix + "w2.weight"))
                if rank == 0 and int(layer) % 5 == 0 and kind == "down_proj":
                    print("Loaded experts through layer", layer, flush=True)
            else:
                key = mapping[name]
                info = source.headers[key]
                dtype = {"F32": torch.float32, "BF16": torch.bfloat16}[info["dtype"]]
                if dtype != param.dtype:
                    param.data = torch.empty_like(param, dtype=dtype)
                path = folder / key
                if path.stat().st_size != param.numel() * param.element_size():
                    raise ValueError(f"Truncated {key}")
                tensor = torch.from_file(str(path), shared=False, size=param.numel(), dtype=dtype, device="cpu")
                param.copy_(tensor.view_as(param))
            signature.update(name.encode())
            signature.update(param.flatten()[:16].cpu().view(torch.uint8).numpy().tobytes())
    source.close()
    if set(model.state_dict()) != set(dict(model.named_parameters())):
        raise RuntimeError("Unexpected persistent buffers in checkpoint layout")
    guard_backends(model, backends, device)
    print(f"Loaded full 40 layers EP rank {rank} sample digest {signature.hexdigest()} "
          f"allocated GiB {torch.npu.memory_allocated() / 2**30:.2f}", flush=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "data", "metadata", "folder"):
        parser.add_argument("--" + field, required=True, type=Path)
    stage(**vars(parser.parse_args()))
