#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "${1:?Pass the FLA-NPU source directory}")
catlass=$(realpath "${2:?Pass the CATLASS include directory}")
out=${3:?Pass a new build directory}
cann=${ASCEND_HOME_PATH:?Source CANN set_env.sh first}
asc="$root/fla/ops/ascendc"
src="$asc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel"
(cd "$src" && sha256sum --check "$here/headers.sha256")
mkdir "$out"
mkdir -p "$out/include/arch35"
cp "$src"/chunk_fwd_h_{policy,utils,struct}.h "$out/include/"
cp "$src"/arch35/chunk_fwd_h_{cube,vec}.h "$out/include/arch35/"
patch --batch --fuzz=0 -d "$out/include" -p1 < "$here/summary.patch"
bisheng -x asc --npu-arch=dav-3510 --cce-auto-sync=off -std=c++17 -O2 -fPIC -c "$here/summary.asc" \
    -I"$out/include" -I"$cann/include" -I"$cann/pkg_inc" -I"$asc/common" -I"$catlass" -o "$out/summary.o"
g++ -shared "$out/summary.o" -L"$cann/lib64" -Wl,--no-as-needed \
    -lascendcl -lacl_rt -lascendc_runtime -lc_sec -lpthread -o "$out/libkda_local_maps.so"
cp "$here/FLA-NPU-LICENSE.txt" "$out/"
