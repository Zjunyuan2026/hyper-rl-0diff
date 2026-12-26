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
"""Ordered patch sets. Each set applies to a single upstream source tree."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PatchSeries:
    """Keep alternative build configurations separate, even when the upstream is the same."""

    upstream: str
    revision: str
    files: tuple[str, ...]

    def paths(self) -> tuple[Path, ...]:
        """Resolve from the installed package and fail on missing patch data."""
        paths = tuple(Path(__file__).parent / self.upstream / name for name in self.files)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        return paths


_TRAIN = "ops-transformer/arch22/sparse_flash_mla"
_PAGED = "vllm-ascend/arch22/sparse_flash_mla"
_PAGED_BASE = ("csa-metadata.patch", "ordered-kv.patch")

SERIES = {
    "vllm-shutdown": PatchSeries("vllm/runtime", "ced6857a", ("idle-shutdown.patch",)),
    "train-explicit": PatchSeries(_TRAIN, "0b080751", ("smla-level3.patch",)),
    "train-paged": PatchSeries(_TRAIN, "0b080751", ("smla-level3.patch", "paged-csa-metadata.patch")),
    "train-aligned": PatchSeries(_TRAIN, "0b080751", ("csa-only.patch",)),
    "paged-explicit": PatchSeries(_PAGED, "c09d3e20b", _PAGED_BASE),
    "paged-aligned": PatchSeries(_PAGED, "c09d3e20b", _PAGED_BASE + ("aligned-swa.patch",)),
    "indexer": PatchSeries("cann-opp/arch22/lightning_indexer_v2", "9.2.1", ("indexer-topk.patch",)),
    "indexer-stride": PatchSeries("ops-transformer/arch22/lightning_indexer_v2", "0b080751", ("key-stride.patch",)),
    "mega-moe": PatchSeries("ops-transformer/arch22/mega_moe", "0b080751", ("disable-shufflek-bf16.patch",)),
    "mhc-decode": PatchSeries("hyper-multicore/arch22/mega_mhc", "716051ac", ("decode-schedule.patch",)),
}
