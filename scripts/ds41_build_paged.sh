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
# Build in a disposable checkout. Never replace the installed training or vLLM package.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
src=${1:?Pass the path to an ops-transformer checkout containing 0b080751}
rev=0b08075141913daeaf1e856faf7480ed393c8949
private=${DS41_ARTIFACTS:-/home/rl/.validation}
base="$private/train_smla_v1/opp"
target="$private/train_smla_paged"
lib=vendors/custom_transformer/op_impl/cpu/aicpu_kernel/impl/libtransformer_aicpu_kernels.so
test -s "$base/$lib" || { echo "Missing training library under $base" >&2; exit 1; }
if [[ -e "$target" || -L "$target" ]]; then echo "Will not overwrite $target" >&2; exit 1; fi
git -C "$src" cat-file -e "$rev^{commit}"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
git -C "$src" archive "$rev" | tar -x -C "$work"
series=$(python -B -m hyper_rl.unified_execution.patches train-paged --check "$work")
mapfile -t patches <<< "$series"
git -C "$work" -c core.whitespace=cr-at-eol apply "${patches[@]}"
(
    cd "$work"
    bash build.sh --opkernel_aicpu --soc=ascend910_93 --ops=sparse_flash_mla_metadata,sparse_flash_mla_grad_metadata -j4
    cmake --build build --target cust_aicpu_kernels --parallel 4
)
new="$work/build/libtransformer_aicpu_kernels.so"
for op in SparseFlashMlaMetadata SparseFlashMlaGradMetadata; do
    grep -aFq "$op" "$new" || { echo "Missing $op in $new" >&2; exit 1; }
done
stage=$(mktemp -d "$private/.train-paged.XXXXXXXX")
trap 'rm -rf -- "$work" "$stage"' EXIT
cp -RL "$base" "$stage/opp"
install -m 755 "$new" "$stage/opp/$lib"
sha256sum "$stage/opp/$lib" | cut -d' ' -f1 > "$stage/metadata.sha256"
mv -nT "$stage" "$target"
test ! -d "$stage" || { echo "Concurrent build at $target" >&2; exit 1; }
trap 'rm -rf -- "$work"' EXIT
echo "Built $target. Validate native decode and HP gradients before training."
