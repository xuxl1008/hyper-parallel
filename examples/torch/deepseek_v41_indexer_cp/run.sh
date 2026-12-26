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
# Run from the repository root after loading the matching CANN environment.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$here/../../..${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HP_CP_RESULTS="${HP_CP_RESULTS:-$PWD/cp8_results}"
mkdir -p "$HP_CP_RESULTS"
exec 9>"$HP_CP_RESULTS/.cp8.lock"
flock -n 9 || { echo "Another CP8 job is using this output directory" >&2; exit 1; }
python "$here/audit.py"
exec python -m torch.distributed.run --standalone --nproc-per-node=8 "$here/measure.py" "$@"
