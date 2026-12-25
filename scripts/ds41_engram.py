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
"""Sample Miles Engram rows on the host and compare MXFP8 decoders on a CPU with Torch."""

import argparse
import base64
import functools
import json
import math
from pathlib import Path
import random
import struct
import sys


def _read_rows(model: Path, index: dict, name: str, dtype: str, shape: list, selected: list) -> str:
    path = (model / index[name]).resolve(strict=True)
    if not path.is_relative_to(model.resolve()):
        raise ValueError("Shard outside checkpoint directory")
    with path.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        if not 0 < length <= 100_000_000:
            raise ValueError("Invalid Safetensors header")
        item = json.loads(stream.read(length))[name]
        start, end = item["data_offsets"]
        if item["dtype"] != dtype or item["shape"] != shape or start < 0 or end - start != math.prod(shape):
            raise ValueError(f"Unexpected layout for {name}")
        if 8 + length + end > path.stat().st_size:
            raise ValueError(f"Truncated {name}")
        result = bytearray()
        for row in selected:
            stream.seek(8 + length + start + row * shape[1])
            result.extend(stream.read(shape[1]))
        if len(result) != len(selected) * shape[1]:
            raise ValueError(f"Short read for {name}")
    return base64.b64encode(result).decode("ascii")


def sample(model: Path) -> dict:
    """Read matching rows from both Engram tables and their possibly separate scale shards."""
    config = json.loads((model / "config.json").read_bytes())
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    config = config.get("text_config", config)
    if config["engram_layer_ids"] != [1, 14] or config["engram_head_dim"] != 256:
        raise ValueError("Expected DS4.1 Flash Engram tables")
    result = {}
    for layer, count in zip(config["engram_layer_ids"], config["engram_num_embeddings"]):
        if count <= 16384:
            raise ValueError("Expected full-size Engram tables")
        fixed = {0, 1, 31, 32, 127, 128, 16383, 16384, count // 2, count - 1}
        extra = [r for r in random.Random(layer).sample(range(count), 128) if r not in fixed]
        selected = sorted(fixed.union(extra[:128 - len(fixed)]))
        name = f"layers.{layer}.engram.embed."
        result[str(layer)] = {
            "rows": selected,
            "weight": _read_rows(model, index, name + "weight", "F8_E4M3", [count, 256], selected),
            "scale": _read_rows(model, index, name + "scale", "F8_E8M0", [count, 8], selected),
        }
    return result


@functools.lru_cache(maxsize=1)
def _decode_table():
    """Build BF16 bit patterns for OCP MXFP8 E4M3 elements and E8M0 block scales."""
    import numpy as np

    codes = np.arange(256, dtype=np.int32)
    exponent = (codes >> 3) & 15
    mantissa = (codes & 7) + 8 * (exponent != 0)
    values = np.ldexp(mantissa.astype(np.float32), np.maximum(exponent, 1) - 10)
    values[128:] *= -1
    with np.errstate(over="ignore", under="ignore"):
        bits = np.ldexp(values[None, :], codes[:, None] - 127).view(np.uint32)
    # Round to nearest even, including BF16 subnormals, preserving the sign of zero.
    table = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    table[255, :] = 0x7fc0
    table[:, [127, 255]] = 0x7fc0
    return table


def decode_rows(weight: bytes, scale: bytes) -> bytes:
    """Decode a bounded contiguous row chunk with one scale per 32 consecutive values."""
    import numpy as np

    if not scale or len(scale) % 8 or len(weight) != len(scale) * 32:
        raise ValueError("Expected complete rows with 256 values and eight scales")
    indices = np.frombuffer(weight, dtype=np.uint8).reshape(-1, 32)
    scales = np.frombuffer(scale, dtype=np.uint8).reshape(-1, 1)
    bits = _decode_table()[scales, indices]
    if np.any((bits & 0x7f80) == 0x7f80):
        raise ValueError("Invalid MXFP8 encoding or BF16 overflow")
    return bits.astype("<u2", copy=False).tobytes()


def verify(samples: dict) -> None:
    """Compare against independent PyTorch CPU conversions, including signed zero."""
    import torch

    if set(samples) != {"1", "14"}:
        raise ValueError("Expected both Engram layers")
    torch.set_num_threads(1)
    for layer, batch in samples.items():
        rows = batch["rows"]
        weight = base64.b64decode(batch["weight"], validate=True)
        scale = base64.b64decode(batch["scale"], validate=True)
        if len(rows) != 128 or len(set(rows)) != 128 or len(weight) != len(rows) * 256:
            raise ValueError("Incomplete sample")
        actual = decode_rows(weight, scale)
        w = torch.frombuffer(bytearray(weight), dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        s = torch.frombuffer(bytearray(scale), dtype=torch.uint8).view(torch.float8_e8m0fnu).float()
        expected = (w.view(-1, 32) * s[:, None]).bfloat16().view(-1)
        if not torch.isfinite(expected).all() or not torch.count_nonzero(expected.float()):
            raise ValueError(f"Nonfinite or empty reference in layer {layer}")
        result = torch.frombuffer(bytearray(actual), dtype=torch.int16)
        different = (result != expected.view(torch.int16)).sum().item()
        print(f"Engram layer={layer} rows={len(rows)} BitDiff={different}/{result.numel()}")
        if different:
            raise ValueError(f"BF16 mismatch in layer {layer}")
    print("PASS sampled MXFP8 decode vs Torch CPU. No training or rollout executed.")


def main() -> None:
    """Send the sample through a pipe only. Do not log tensor data."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample", type=Path, metavar="MODEL")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.sample:
        if sys.stdout.isatty():
            parser.error("Pipe --sample to --verify")
        json.dump(sample(args.sample), sys.stdout)
    else:
        verify(json.loads(sys.stdin.buffer.read(200000)))


if __name__ == "__main__":
    main()
