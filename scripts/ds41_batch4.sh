#!/usr/bin/env bash
# Run from the mounted checkout, with the branch archived directly under results/.
set -euo pipefail
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
root=$(pwd -P)
[[ "$source_dir" == "$root" || "$(dirname "$source_dir")" == "$root/results" ]] || exit 2
action=${1:-train-check}
[[ $# -le 1 && ( "$action" == train || "$action" == train-check ) ]] || exit 2
template=${TEMPLATE:-configs/hyper_rl_0diff.json}
namespace=$(python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata"]["namespace"])' "$template")
sudo -v
mkdir -p logs
log=$(mktemp "logs/ds41-batch4-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Live log: $log"
date | tee -a "$log"
started=$SECONDS
if [[ "$action" == train ]]; then
    active=$(sudo -n kubectl get ascendjob,pod -n "$namespace" -l ds41-probe -o name)
    if [[ -n "$active" ]]; then echo "Existing project jobs: $active" >&2; exit 1; fi
fi
python -u -B "$source_dir/ds41_16n.py" "$action" --batch4-trial --native --full-rollout \
    --paged-opp --moe-graph --compact-ep --pinned-spill --offload-layers 12 \
    --template "$template" --zone "${ZONE:-production}" --minutes 70 \
    --model "${MODEL:-../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles}" \
    --data "${DATA:-../dataset/gsm8k-6400-500}" --meta "${META:-results/flash-meta-KyPa0O}" 2>&1 | tee -a "$log"
if [[ "$action" == train-check ]]; then exit 0; fi
job=$(grep -m1 -oE 'ds41-grpo-[0-9a-f]{16}' "$log")
left=$(sudo kubectl get ascendjob,pod -n "$namespace" -l "ds41-probe=$job" -o name)
if [[ -n "$left" ]]; then echo "Check resources: $left" >&2; exit 1; fi
python -B "$source_dir/ds41_batch_trial.py" "results/$job" "$((SECONDS-started))" | tee -a "$log"
date | tee -a "$log"
