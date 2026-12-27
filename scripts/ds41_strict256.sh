#!/usr/bin/env bash
# Run inside the mounted checkout with the independent code snapshot under results/.
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
root=$(pwd -P)
[[ "$src" == "$root" || "$(dirname "$src")" == "$root/results" ]] || exit 2
mode=${1:-train-check}
steps=${2:-2}
case "$steps" in
    2) minutes=90 ;;
    10) minutes=420 ;;
    *) exit 2 ;;
esac
[[ $# -le 2 && ( "$mode" == train-check || "$mode" == train ) ]] || exit 2
template=${TEMPLATE:-configs/hyper_rl_0diff.json}
namespace=$(python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata"]["namespace"])' "$template")
meta=${META:-results/flash-meta-KyPa0O}
audit_pod=${AUDIT_POD:-zhangjunyuan-hyper-rl-0diff-master-0}
audit=$(python -B -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve().relative_to(pathlib.Path.cwd()))' "$src/scripts/ds41_audit.py")
meta_rel=$(python -B -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve().relative_to(pathlib.Path.cwd()))' "$meta")
if [[ "$mode" == train && -z "${TMUX:-}" ]]; then
    echo "Start the training command in tmux so an SSH disconnect leaves the launcher running." >&2
fi
sudo -v
active=$(sudo -n kubectl get ascendjob,pod -n "$namespace" -l ds41-probe -o name)
if [[ -n "$active" ]]; then echo "Existing project jobs: $active" >&2; exit 1; fi
mkdir -p logs
log=$(mktemp "logs/ds41-strict256-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Live log: $log"
started=$SECONDS
rc=0
{
    date
    echo "Code: $src"
    python -uB "$src/ds41_16n.py" "$mode" --vllm --strict256 --template "$template" \
        --zone "${ZONE:-production}" --minutes "$minutes" --strict-steps "$steps" --meta "$meta" \
        --model "${MODEL:-../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles}" \
        --data "${DATA:-../dataset/gsm8k-6400-500}"
} 2>&1 | tee -a "$log" || rc=$?
if (( rc != 0 )); then
    job=$(grep -m1 -oE 'ds41-grpo-[0-9a-f]{16}' "$log" || true)
    if [[ "$steps" == 10 && -n "$job" && -s "results/$job/evaluation.json" ]]; then
        python -B "$src/ds41_report.py" "results/$job" --interrupted --wall-s "$((SECONDS-started))" \
            2>&1 | tee -a "$log" || echo "Check saved step records for $job" >&2
    fi
    exit "$rc"
fi
if [[ "$mode" == train-check ]]; then echo "PASS strict256 preflight"; exit 0; fi
job=$(grep -m1 -oE 'ds41-grpo-[0-9a-f]{16}' "$log")
if [[ "$steps" == 10 ]]; then
    python -B "$src/ds41_report.py" "results/$job" --wall-s "$((SECONDS-started))" 2>&1 | tee -a "$log"
fi
left=$(sudo -n kubectl get ascendjob,pod -n "$namespace" -l "ds41-probe=$job" -o name)
if [[ -n "$left" ]]; then echo "Check resources: $left" >&2; exit 1; fi
if [[ "$steps" == 10 ]]; then
    plots=$(dirname "$audit")/ds41_strict_plots.py
    if sudo -n kubectl exec -n "$namespace" "$audit_pod" -- python -B "/repo/$plots" \
        render "/repo/results/$job/metrics.json" > "results/$job/plots.zip.tmp" 2>> "$log" &&
        mv "results/$job/plots.zip.tmp" "results/$job/plots.zip" &&
        python -B "$plots" unpack "results/$job" 2>&1 | tee -a "$log"; then
        echo "PNG archive: results/$job/plots.zip" | tee -a "$log"
    else
        echo "PNG export failed. Retain report.html and retry rendering from metrics.json." | tee -a "$log"
    fi
fi
python -B "$src/scripts/ds41_audit.py" "results/$job" 2>&1 | tee -a "$log"
sudo -n kubectl exec -n "$namespace" "$audit_pod" -- python -B "/repo/$audit" "/repo/results/$job" \
    --meta "/repo/$meta_rel" 2>&1 | tee -a "$log"
echo "PASS strict256 audit and cleanup $job" | tee -a "$log"
date | tee -a "$log"
