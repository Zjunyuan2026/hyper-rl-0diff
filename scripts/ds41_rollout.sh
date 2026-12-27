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
    train|train-check|check-attention|check-native) action=${1:-train} ;;
    *) echo 'Usage: bash scripts/ds41_rollout.sh [train|train-check|check-attention|check-native]' >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo 'Unexpected extra arguments' >&2; exit 2; fi
template=${TEMPLATE:-configs/hyper_rl_0diff.json}
model=${MODEL:-../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles}
data=${DATA:-../dataset/gsm8k-6400-500}
meta=${META:-results/flash-meta-KyPa0O}
zone=${ZONE:-production}
minutes=${MINUTES:-55}
train_flags=()
case "${DS41_COMPACT_EP-0}" in
    0) ;;
    1) train_flags+=(--compact-ep) ;;
    *) echo 'DS41_COMPACT_EP must be 0 or 1' >&2; exit 2 ;;
esac
case "${DS41_PINNED_SPILL-0}" in
    0) ;;
    1) train_flags+=(--pinned-spill) ;;
    *) echo 'DS41_PINNED_SPILL must be 0 or 1' >&2; exit 2 ;;
esac
case "${DS41_PIPELINE_ADAM-0}" in
    0) ;;
    1) train_flags+=(--pipeline-adam) ;;
    *) echo 'DS41_PIPELINE_ADAM must be 0 or 1' >&2; exit 2 ;;
esac
graph_flags=()
case "${DS41_MOE_GRAPH-0}" in
    0) ;;
    1) graph_flags+=(--moe-graph) ;;
    *) echo 'DS41_MOE_GRAPH must be 0 or 1' >&2; exit 2 ;;
esac
if [[ "$action" == check-attention && ${#graph_flags[@]} -gt 0 ]]; then
    echo 'Use check-native for MoE graph verification' >&2
    exit 2
fi
case "${DS41_PAGED_OPP:-0}" in
    0) ;;
    1) train_flags+=(--paged-opp) ;;
    *) echo 'DS41_PAGED_OPP must be 0 or 1' >&2; exit 2 ;;
esac
if [[ -v DS41_OFFLOAD_LAYERS ]]; then
    if [[ -v DS41_ACTIVATION_OFFLOAD ]]; then
        echo 'Set only one of DS41_OFFLOAD_LAYERS and DS41_ACTIVATION_OFFLOAD' >&2
        exit 2
    fi
    if [[ ! $DS41_OFFLOAD_LAYERS =~ ^([0-9]|[1-3][0-9]|40)$ ]]; then
        echo 'DS41_OFFLOAD_LAYERS must be an integer from 0 to 40' >&2
        exit 2
    fi
    train_flags+=(--offload-layers "$DS41_OFFLOAD_LAYERS")
else
    case "${DS41_ACTIVATION_OFFLOAD-1}" in
        0) train_flags+=(--no-activation-offload) ;;
        1) ;;
        *) echo 'DS41_ACTIVATION_OFFLOAD must be 0 or 1' >&2; exit 2 ;;
    esac
fi
namespace=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata"]["namespace"])' "$template")
mkdir -p logs
log=$(mktemp "logs/ds41-rollout-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Live log: $PWD/$log"
sudo -v
if [[ "$action" == check-attention || "$action" == check-native ]]; then
    probe=--check-branches
    if [[ "$action" == check-native ]]; then probe=--check-native; fi
    relative=$(python -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve().relative_to(pathlib.Path.cwd()))' "$meta")
    pod=${AUDIT_POD:-zhangjunyuan-hyper-rl-0diff-master-0}
    sudo kubectl exec -n "$namespace" "$pod" -- env DS41_PAGED_OPP="${DS41_PAGED_OPP:-0}" bash -c \
        'cd /repo && source scripts/ds41_hp_env.sh && exec timeout -k 8s 240s torchrun --standalone --nproc-per-node=2 ds41_native.py "$@"' \
        check "/repo/$relative" "$probe" "${graph_flags[@]}" 2>&1 | tee -a "$log"
    for rank in 0 1; do
        if [[ "$action" == check-native ]]; then
            grep -qx "PASS native decode rank=$rank" "$log" || exit 1
            if (( ${#graph_flags[@]} )); then
                grep -qx "PASS native MoE graph rank=$rank" "$log" || exit 1
            fi
        fi
        for ratio in 1 2; do
            grep -qE "^PASS native KV visibility rank=$rank heads=[0-9]+ ratio=$ratio$" "$log" || exit 1
        done
        for ratio in 0 1 2; do
            grep -qE "^PASS HP attention gradient rank=$rank heads=[0-9]+ ratio=$ratio$" "$log" || exit 1
        done
    done
    echo 'PASS native attention visibility and HP gradients on both development ranks' | tee -a "$log"
    exit 0
fi
if [[ "$action" == train ]]; then
    active=$(sudo -n kubectl get ascendjob,pod -n "$namespace" -l ds41-probe -o name)
    if [[ -n "$active" ]]; then
        echo "Existing ds41 job or Pod in $namespace, skipping submission: $active" >&2
        exit 1
    fi
fi
date | tee -a "$log"
python -u -B ds41_16n.py "$action" --native --full-rollout "${train_flags[@]}" "${graph_flags[@]}" \
    --template "$template" --zone "$zone" \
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
