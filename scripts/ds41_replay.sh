#!/usr/bin/env bash
# Run from the shared checkout root. Only an explicit run may allocate nodes.
set -euo pipefail

rev=34d4720c840e4a5529a8cb9ddf2f7c8ebbff0f6c
mode=${1:-check}
if [[ $# -gt 1 || ( $mode != check && $mode != run ) ]]; then
    echo "Usage: bash ds41_replay.sh [check|run]" >&2
    exit 2
fi
if [[ $mode == run && -z ${TMUX:-} ]]; then
    echo "Start a tmux session before submitting the epoch." >&2
    exit 2
fi
if [[ "$(pwd -P)" != "$(git rev-parse --show-toplevel)" ]]; then
    echo "Run from the root of the mounted checkout." >&2
    exit 2
fi
git cat-file -e "$rev^{commit}" || {
    echo "Fetch the history of origin/ds41-batch4-probe first." >&2
    exit 1
}
# The launcher and environment are read from the mount even with an archived entry point.
git diff --exit-code --stat "$rev" -- hyper_rl scripts/ds41_preflight.py scripts/ds41_hp_env.sh ds41_storage.py
: "${META:?Set META to the prepared metadata directory inside this checkout}"
: "${AUDIT_POD:?Set AUDIT_POD to the development Pod in the template namespace}"
export TEMPLATE=${TEMPLATE:-configs/hyper_rl_0diff.json}
export MODEL=${MODEL:-../models/DeepSeek/DeepSeek-V4.1-Flash-BF16-Miles}
export DATA=${DATA:-../dataset/gsm8k-6400-500}
namespace=$(python -B -c 'import json, sys
print(json.load(open(sys.argv[1]))["metadata"]["namespace"])' "$TEMPLATE")
relative=$(python -B -c 'from pathlib import Path
import sys
print(Path(sys.argv[1]).resolve(strict=True).relative_to(Path.cwd()))' "$META")
for file in config.json tokenizer.json tokenizer_config.json model.safetensors.index.json; do
    cmp "$MODEL/$file" "$META/$file"
done
cmp "$DATA/train.parquet" "$META/train.parquet"
if [[ -n ${INPUT_SHA256:-} ]]; then
    sha256sum -c "$INPUT_SHA256"
fi

mkdir -p results
snapshot=$(mktemp -d results/batch4-XXXXXX)
git -c core.autocrlf=false -c core.eol=lf archive "$rev" | tar -x -C "$snapshot"
echo "Mounted HEAD=$(git rev-parse HEAD) archive=$rev path=$snapshot"
sudo -v
if [[ -n ${PRIVATE_SHA256:-} ]]; then
    sudo -n kubectl exec -i -n "$namespace" "$AUDIT_POD" -- bash -ec \
        'cd /home/rl/.validation && sha256sum -c -' < "$PRIVATE_SHA256"
fi
sudo -n kubectl exec -n "$namespace" "$AUDIT_POD" -- bash -ec '
    cd "$1"
    export PROJECT_ROOT="$PWD" DS41_PAGED_OPP=1 TASK_QUEUE_ENABLE=1
    python -B scripts/ds41_preflight.py --artifacts /home/rl/.validation --artifacts-only
    source scripts/ds41_hp_env.sh
    python -B ds41_batch_plan.py "$2"
' plan "/repo/$snapshot" "/repo/$relative"

bash "$snapshot/scripts/ds41_batch4.sh" epoch-check
if [[ $mode == run ]]; then
    bash "$snapshot/scripts/ds41_batch4.sh" epoch
else
    echo "Preflight complete. No training job submitted."
fi
