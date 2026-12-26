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
"""Refuse shared or unhealthy 950s and any incomplete snapshot."""

from __future__ import annotations

import re
import subprocess


def exclusive(pids: list[int] | None = None) -> bool:
    """Match a healthy 8-card snapshot with an idle host or exactly our eight ranks."""
    try:
        snap = subprocess.check_output(["npu-smi", "info"], timeout=18, text=True)
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        print("NPU snapshot unavailable", type(exc).__name__, flush=True)
        return False
    cards = range(8)
    healthy = {int(i) for i in re.findall(r"^\|\s+(\d+)\s+\|\s+Ascend950\S*\s+\|\s+OK\s+", snap, re.M)}
    rows = [(int(i), int(pid)) for i, pid in re.findall(r"^\|\s+(\d+)\s+\|\s+(\d+)\s+\|", snap, re.M)]
    if healthy != set(cards) or "vllm" in snap.lower():
        return False
    if pids is None:
        return not rows and all(f"No running processes found in NPU {i} " in snap for i in cards)
    return len(pids) == 8 and sorted(rows) == list(zip(cards, pids))


if __name__ == "__main__":
    if not exclusive():
        raise SystemExit("Expected eight idle, healthy Ascend 950 devices. Check npu-smi info.")
