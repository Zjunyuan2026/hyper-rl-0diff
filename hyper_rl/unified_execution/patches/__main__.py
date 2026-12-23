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
"""Print patch paths or run a read-only applicability check on one upstream tree."""

import argparse
from pathlib import Path
import subprocess

from . import SERIES


def main() -> None:
    """List build choices without importing any runtime or modifying the source tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=tuple(SERIES), nargs="?")
    parser.add_argument("--check", type=Path, metavar="SOURCE_ROOT", help="Run git apply --check only")
    args = parser.parse_args()
    if args.series is None:
        if args.check is not None:
            parser.error("--check requires a series")
        for name, series in SERIES.items():
            print(name, series.upstream, series.revision)
        return
    paths = SERIES[args.series].paths()
    if args.check is not None:
        # git apply can silently skip patches from a subdirectory inside another checkout.
        for path in paths:
            for line in path.read_bytes().splitlines():
                if line.startswith(b"+++ b/"):
                    target = args.check / line[6:].decode()
                    if not target.is_file():
                        parser.error(f"Missing patch target {target}")
        subprocess.run(["git", "-c", "core.whitespace=cr-at-eol", "apply", "--check", *paths],
                       cwd=args.check, check=True)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
