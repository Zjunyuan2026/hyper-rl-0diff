#!/usr/bin/env bash
# Run from the mounted checkout, with the branch archived directly under results/.
set -euo pipefail
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
root=$(pwd -P)
[[ "$source_dir" == "$root" || "$(dirname "$source_dir")" == "$root/results" ]] || exit 2
action=${1:-train-check}
[[ $# -le 1 ]] || exit 2
extra=()
minutes=70
case "$action" in
    train|train-check) ;;
    epoch|epoch-check)
        extra=(--gsm8k-epoch)
        minutes=540
        action=train${action#epoch}
        ;;
    *) exit 2 ;;
esac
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
rc=0
python -u -B "$source_dir/ds41_16n.py" "$action" --batch4-trial --native --full-rollout \
    --paged-opp --moe-graph --compact-ep --pinned-spill --offload-layers 12 \
    --template "$template" --zone "${ZONE:-production}" --minutes "$minutes" "${extra[@]}" \
    --model "${MODEL:-../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles}" \
    --data "${DATA:-../dataset/gsm8k-6400-500}" --meta "${META:-results/flash-meta-KyPa0O}" 2>&1 | tee -a "$log" || rc=$?
if [[ "$action" == train-check ]]; then exit "$rc"; fi
job=$(grep -m1 -oE 'ds41-grpo-[0-9a-f]{16}' "$log" || true)
if (( rc )); then
    if (( ${#extra[@]} )) && [[ -n "$job" && ( -s "results/$job/steps.json" || -s "results/$job/evaluation.json" ) ]]; then
        echo "Partial run $job (exit $rc)" | tee -a "$log"
        python -B "$source_dir/ds41_report.py" "results/$job" --wall-s "$((SECONDS-started))" --interrupted \
            2>&1 | tee -a "$log" || echo "Report rebuild failed. Check the last snapshot in results/$job" >&2
    fi
    exit "$rc"
fi
[[ -n "$job" ]] || exit 1
left=$(sudo kubectl get ascendjob,pod -n "$namespace" -l "ds41-probe=$job" -o name)
if [[ -n "$left" ]]; then echo "Check resources: $left" >&2; exit 1; fi
if (( ${#extra[@]} )); then
    python -B "$source_dir/ds41_report.py" "results/$job" --wall-s "$((SECONDS-started))" | tee -a "$log"
    echo "PASS 50 GSM8K batches, 6 evaluations and cleanup: $job" | tee -a "$log"
else
    python -B "$source_dir/ds41_batch_trial.py" "results/$job" "$((SECONDS-started))" | tee -a "$log"
fi
date | tee -a "$log"
