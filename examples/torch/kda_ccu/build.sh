#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
# CANN by default. Optionally expose the torch_npu current-stream accessor.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$src/build"}
mkdir -p "$out"
p=${ASCEND_HOME_PATH:?Source the matching CANN environment first}
extra=()
case ${KDA_CCU_TORCH_STREAM:-0} in
    0) ;;
    1)
        module_dir() {
            "${PYTHON:-python3}" -c 'import importlib.util, sys
from pathlib import Path
print(Path(importlib.util.find_spec(sys.argv[1]).origin).parent)' "$1"
        }
        torch_dir=$(module_dir torch)
        npu_dir=$(module_dir torch_npu)
        "${CXX:-c++}" -std=c++17 -fPIC -O2 -I"$p/include" -I"$torch_dir/include" -I"$npu_dir/include" \
            -c "$src/stream.cpp" -o "$out/stream.o"
        extra=("$out/stream.o" -L"$npu_dir/lib" -L"$torch_dir/lib" -ltorch_npu -lc10 -ltorch_cpu -ltorch
               -Wl,-rpath,"$npu_dir/lib:$torch_dir/lib")
        ;;
    *) echo "KDA_CCU_TORCH_STREAM must be 0 or 1" >&2; exit 2 ;;
esac
bisheng -x asc --npu-arch=dav-3510 -std=c++17 -O2 -fPIC -c "$src/transport.asc" \
    -I"$p/include" -I"$p/include/hccl" -I"$p/include/hcomm" -I"$p/include/hcomm/ccu" \
    -I"$p/pkg_inc" -I"$p/pkg_inc/hcomm/ccu" -I"$p/asc/include/comm_api" -o "$out/transport.o"
"${CXX:-c++}" -shared "$out/transport.o" -L"$p/lib64" -Wl,--no-as-needed \
    -lhcomm -lasccomm_ccu -lhccl -lascendcl -lacl_rt -lascendc_runtime -lc_sec -lpthread \
    "${extra[@]}" -o "$out/libkda_ccu.so"
