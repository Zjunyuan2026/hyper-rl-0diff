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
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
if [[ -f "$src" && "$src" == *.git.tar.gz ]]; then
    python -B -c 'import sys,tarfile
with tarfile.open(sys.argv[1], "r:gz") as archive:
    archive.extractall(sys.argv[2], filter="data")' "$src" "$work"
    src="$work/ops-transformer-0b080751.git"
fi
src=$(realpath "$src")
repo=(git -c "safe.directory=$src" -C "$src")
"${repo[@]}" cat-file -e "$rev^{commit}"
mkdir "$work/source"
# Only PNG documentation figures use LFS at the pinned revision.
GIT_LFS_SKIP_SMUDGE=1 "${repo[@]}" archive "$rev" \
    attention/sparse_flash_mla{,_grad}_metadata/op_kernel_aicpu \
    attention/sparse_flash_mla/op_host/sparse_flash_mla_tiling.cpp \
    attention/sparse_flash_mla/op_kernel/{sparse_flash_mla_kernel_metadata.h,arch35/common/smla_metadata_common.h} \
    attention/sparse_flash_mla_grad/op_kernel/sparse_flash_mla_grad_metadata.h \
    attention/common/op_kernel/aicpu_common.h | tar -x -C "$work/source"
git -C "$work/source" init -q
series=$(python -B -m hyper_rl.unified_execution.patches train-paged --check "$work/source")
mapfile -t patches <<< "$series"
git -C "$work/source" -c core.whitespace=cr-at-eol apply "${patches[@]}"
impl="$base/vendors/custom_transformer/op_impl"
header=sparse_flash_mla/op_kernel/sparse_flash_mla_kernel_metadata.h
cmp "$work/source/attention/$header" "$impl/ai_core/tbe/custom_transformer_impl/ascendc/$header"
python -B -c 'import json,sys
names = set(json.load(open(sys.argv[1])))
if names != {"SparseFlashMlaMetadata", "SparseFlashMlaGradMetadata"}:
    raise SystemExit(f"Unexpected training AICPU operators: {sorted(names)}")' "$impl/cpu/config/cust_aicpu_kernel.json"

# Mirror the pinned AICPU CMake target without building unrelated AICore kernels or fetching dependencies.
cann=${DS41_CANN_ROOT:-/usr/local/Ascend/cann}
cxx="$cann/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++"
includes=()
for dir in "$cann"/{pkg_inc,include}/aicpu_common/context{,/common,/cpu_proto,/utils} \
           "$cann"/include/{experiment,experiment/cce,experiment/msprof,experiment/datagw/aicpu/common,aicpu} \
           "$cann"/{include/toolchain,aarch64-linux/include/toolchain,pkg_inc/base} \
           "$cann"/{pkg_inc,pkg_inc/aicpu,include,include/securec,include/experiment/runtime}; do
    if [[ -d "$dir" ]]; then includes+=("-I$dir"); fi
done
if ! test -f "$cann/include/toolchain/dlog_pub.h" && ! test -f "$cann/aarch64-linux/include/toolchain/dlog_pub.h" &&
   ! test -f "$cann/pkg_inc/base/dlog_pub.h"; then
    dlog=$(find -L "$cann/include" "$cann/pkg_inc" -name dlog_pub.h -print -quit)
    test -n "$dlog" || { echo "Cannot locate dlog_pub.h under $cann" >&2; exit 1; }
    includes+=("-I$(dirname "$dlog")")
fi
libs=()
for name in libaicpu_context.a libbase_ascend_protobuf.a; do
    path="$cann/ops_base/lib64/$name"
    if [[ ! -s "$path" ]]; then path="$cann/lib64/$name"; fi
    libs+=("$path")
done
new="$work/libtransformer_aicpu_kernels.so"
"$cxx" -std=c++17 -O2 -fstack-protector-all -fvisibility-inlines-hidden -fvisibility=hidden \
    -fno-common -fPIC -D_FORTIFY_SOURCE=2 -D_GLIBCXX_USE_CXX11_ABI=1 -Dgoogle=ascend_private \
    -DDISABLE_COMPILE_V1 -DNDEBUG "${includes[@]}" -shared \
    "$work/source"/attention/sparse_flash_mla{,_grad}_metadata/op_kernel_aicpu/*_aicpu.cpp \
    -Wl,--whole-archive "${libs[@]}" -Wl,--no-whole-archive -Wl,-Bsymbolic \
    -Wl,--exclude-libs=libbase_ascend_protobuf.a -s -o "$new"
for op in SparseFlashMlaMetadata SparseFlashMlaGradMetadata; do
    grep -aFq "$op" "$new" || { echo "Missing $op in $new" >&2; exit 1; }
done
stage=$(mktemp -d "$private/.train-paged.XXXXXXXX")
trap 'rm -rf -- "$work" "$stage"' EXIT
cp -RL --preserve=mode "$base" "$stage/opp"
install -m 755 "$new" "$stage/opp/$lib"
sha256sum "$stage/opp/$lib" | cut -d' ' -f1 > "$stage/metadata.sha256"
chmod 644 "$stage/metadata.sha256"
chmod --reference="$base" "$stage"
mv -nT "$stage" "$target"
test ! -d "$stage" || { echo "Concurrent build at $target" >&2; exit 1; }
trap 'rm -rf -- "$work"' EXIT
echo "Built $target. Validate native decode and HP gradients before training."
