#!/usr/bin/env bash
# Use the validated training operator package in the current process only.
root=${PROJECT_ROOT:-/repo}
private=${DS41_ARTIFACTS:-/home/rl/.validation}
train="$private/train_smla_v1"
opp="$train/opp"
if [[ ${DS41_PAGED_OPP:-0} == 1 ]]; then
    opp="$private/train_smla_paged/opp"
    test -s "$opp/vendors/custom_transformer/op_impl/cpu/aicpu_kernel/impl/libtransformer_aicpu_kernels.so" || {
        echo "Missing private train-paged metadata library under $opp" >&2
        return 1
    }
fi
multi="$private/hyper_multicore_0.5.0"
unset ASCEND_CUSTOM_OPP_PATH VLLM_BATCH_INVARIANT
source "$multi/hyper_multicore/lib/set_env.bash" || return 1
source "$opp/vendors/custom_transformer/bin/set_env.bash" || return 1
if [[ ${DS41_PAGED_OPP:-0} == 1 ]]; then
    # A copied CANN set_env.bash can still export its original installation prefix.
    old_opp="$private/train_smla_v1/opp/"
    new_opp="$private/train_smla_paged/opp/"
    export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH//"$old_opp"/"$new_opp"}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH//"$old_opp"/"$new_opp"}"
    if [[ ":${ASCEND_CUSTOM_OPP_PATH}:" != *":${new_opp}vendors/custom_transformer:"* ||
          "$ASCEND_CUSTOM_OPP_PATH" == */train_smla_v1/opp/* ]]; then
        echo "Invalid train-paged OPP path: $ASCEND_CUSTOM_OPP_PATH" >&2
        return 1
    fi
fi
export ASCEND_OPP_PATH="$private/indexer_topk_v1/opp"
export PYTHONPATH="$train/python:$multi:$private/hp_5d16466e:$root:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
