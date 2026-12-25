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
"""Apply the private training operator paths after the launcher's CANN setup."""
import json
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    root = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["root"]
    os.environ["PROJECT_ROOT"] = root
    os.environ["DS41_ARTIFACTS"] = str(Path(root) / ".validation")
    os.execv("/bin/bash", ["bash", "-c", 'cd "$PROJECT_ROOT" && source scripts/ds41_hp_env.sh && exec "$@"',
                           "ds41", sys.executable, "-B", "-u", "ds41_train.py", *sys.argv[1:]])
