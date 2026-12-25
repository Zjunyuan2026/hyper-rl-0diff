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
"""One immutable BF16 table per layer and per colocated DS4.1 job."""

import hashlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from hyper_rl.unified_execution.models.deepseek_v41.engram import _table_files

logger = logging.getLogger(__name__)
DIRECTORY_ENV = "HYPER_RL_V41_ENGRAM_DIR"


def _write_table(source: Path, name: str, destination: Path) -> dict:
    """Reserve the entire backing first so insufficient tmpfs space fails before a mapped write."""
    digest = hashlib.sha256()
    with safe_open(str(source), framework="pt", device="cpu") as weights:
        tensor = weights.get_slice(name)
        shape = tensor.get_shape()
        if tensor.get_dtype() != "BF16" or len(shape) != 2 or min(shape) <= 0:
            raise ValueError(f"Shared Engram requires a BF16 matrix for {name}")
        rows, width = shape
        with destination.open("xb") as output:
            os.posix_fallocate(output.fileno(), 0, rows * width * 2)
            for start in range(0, rows, 16384):
                data = memoryview(tensor[start:start + 16384].view(torch.uint8).numpy()).cast("B")
                digest.update(data)
                output.write(data)
    stat = destination.stat()
    logger.info("Created shared Engram %s inode=%d bytes=%d", name, stat.st_ino, stat.st_size)
    return dict(shape=shape, sha256=digest.hexdigest(), inode=stat.st_ino, device=stat.st_dev)


def create_shared_tables(checkpoint: str) -> tempfile.TemporaryDirectory:
    """Stream the verified checkpoint once. The Trainer owns the private directory through server teardown."""
    root = Path(checkpoint)
    tables = _table_files(root)
    if not tables:
        raise ValueError("No frozen Engram tables in the Actor checkpoint")
    # These keys become filenames in a job-owned directory. Accept only canonical HP keys.
    if any(not re.fullmatch(r"model\.layers\.[0-9]+\.engram\.embed\.weight", key) for key in tables):
        raise ValueError("Expected canonical HP Engram checkpoint names")
    directory = tempfile.TemporaryDirectory(prefix="hyper-rl-engram-", dir="/dev/shm")
    try:
        path = Path(directory.name)
        files = {key: _write_table(shard, key, path / key) for key, shard in sorted(tables.items())}
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        assets = config.get("v41_engram_assets_path")
        layout = json.loads(Path(assets).read_text(encoding="utf-8")) if assets else None
        identity = {k: (v["shape"], v["sha256"]) for k, v in files.items()}
        digest = hashlib.sha256(json.dumps([identity, layout], sort_keys=True).encode()).hexdigest()
        (path / "tables.json").write_text(json.dumps(dict(files=files, digest=digest)), encoding="utf-8")
        return directory
    except BaseException:
        directory.cleanup()
        raise


class SharedTables:
    """Attach to the same tmpfs pages in training and inference, without registering model parameters."""

    def __init__(self, directory: str):
        self.root = Path(directory)
        manifest = json.loads((self.root / "tables.json").read_text(encoding="utf-8"))
        self.files = manifest["files"]
        self.digest = manifest["digest"]

    def view(self, name: str) -> torch.Tensor:
        """Return a CPU view with the exact storage identity written by the job owner."""
        meta = self.files[name]
        rows, width = meta["shape"]
        path = self.root / name
        stat = path.stat()
        if (stat.st_dev, stat.st_ino, stat.st_size) != (meta["device"], meta["inode"], rows * width * 2):
            raise RuntimeError(f"Shared Engram storage changed for {name}")
        return torch.from_file(str(path), shared=True, size=rows * width, dtype=torch.bfloat16,
                               device="cpu").view(rows, width)


def table_digest(model: torch.nn.Module) -> str | None:
    """Identify both immutable bytes and hash layout in a resumable RL checkpoint."""
    tables = getattr(model, "shared_engram", None)
    return tables.digest if isinstance(tables, SharedTables) else None


@contextmanager
def include_export_tables(model: torch.nn.Module) -> Iterator[None]:
    """Expose full CPU views only to the final HF writer, outside online synchronization and DCP."""
    tables = getattr(model, "shared_engram", None)
    if not isinstance(tables, SharedTables):
        yield
        return

    def add_tables(_module, state, prefix, _metadata):
        for name in tables.files:
            key = prefix + name
            if key in state:
                raise RuntimeError(f"Duplicate Engram tensor in HF export: {key}")
            state[key] = tables.view(name)

    hook = model.register_state_dict_post_hook(add_tables)
    try:
        yield
    finally:
        hook.remove()
