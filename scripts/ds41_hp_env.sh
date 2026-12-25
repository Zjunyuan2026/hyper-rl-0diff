#!/usr/bin/env bash
# Use the validated training operator package in the current process only.
root=${PROJECT_ROOT:-/repo}
private=${DS41_ARTIFACTS:-/home/rl/.validation}
train="$private/train_smla_v1"
multi="$private/hyper_multicore_0.5.0"
unset ASCEND_CUSTOM_OPP_PATH VLLM_BATCH_INVARIANT
source "$multi/hyper_multicore/lib/set_env.bash" || return 1
source "$train/opp/vendors/custom_transformer/bin/set_env.bash" || return 1
export ASCEND_OPP_PATH="$private/indexer_topk_v1/opp"
export PYTHONPATH="$train/python:$multi:$private/hp_5d16466e:$root:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
