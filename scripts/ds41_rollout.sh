#!/usr/bin/env bash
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
# Run from a management host. The Python launcher owns job creation and UID-checked cleanup.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-train}" in
    train|train-check) action=${1:-train} ;;
    *) echo 'Usage: bash scripts/ds41_rollout.sh [train|train-check]' >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo 'Unexpected extra arguments' >&2; exit 2; fi
template=${TEMPLATE:-configs/hyper_rl_0diff.json}
model=${MODEL:-../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles}
data=${DATA:-../dataset/gsm8k-6400-500}
meta=${META:-results/flash-meta-KyPa0O}
zone=${ZONE:-production}
minutes=${MINUTES:-55}
namespace=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata"]["namespace"])' "$template")
mkdir -p logs
log=$(mktemp "logs/ds41-rollout-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Live log: $PWD/$log"
sudo -v
if [[ "$action" == train ]]; then
    active=$(sudo -n kubectl get ascendjob,pod -n "$namespace" -l ds41-probe -o name)
    if [[ -n "$active" ]]; then
        echo "Existing ds41 job or Pod in $namespace, skipping submission: $active" >&2
        exit 1
    fi
fi
date | tee -a "$log"
python -u -B ds41_16n.py "$action" --native --full-rollout --template "$template" --zone "$zone" \
    --model "$model" --data "$data" --meta "$meta" --minutes "$minutes" 2>&1 | tee -a "$log"
if [[ "$action" == train-check ]]; then exit 0; fi
job=$(grep -m1 -oE 'ds41-grpo-[0-9a-f]{16}' "$log")
result=results/$job
echo "Results: $PWD/$result" | tee -a "$log"
python -B scripts/ds41_audit.py "$result" 2>&1 | tee -a "$log"
if python -B -c 'import pyarrow.parquet, tokenizers' 2>/dev/null; then
    python -B scripts/ds41_audit.py "$result" --meta "$meta" 2>&1 | tee -a "$log"
else
    relative=$(python -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve().relative_to(pathlib.Path.cwd()))' "$meta")
    pod=${AUDIT_POD:-zhangjunyuan-hyper-rl-0diff-master-0}
    sudo kubectl exec -n "$namespace" "$pod" -- python -B /repo/scripts/ds41_audit.py \
        "/repo/$result" --meta "/repo/$relative" 2>&1 | tee -a "$log"
fi
left=$(sudo kubectl get ascendjob,pod -n "$namespace" -l "ds41-probe=$job" -o name)
if [[ -n "$left" ]]; then echo "Check resources: $left" | tee -a "$log"; exit 1; fi
echo "PASS two native GRPO updates, full rollouts and cleanup: $job" | tee -a "$log"
date | tee -a "$log"
