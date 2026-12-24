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
"""Opt-in paired S/M summaries for one Ascend 950 Dual CP layer."""
import ctypes
from pathlib import Path

import torch


class LocalMaps:
    """Launch a prebuilt summary library on the current device stream in eager mode."""

    def __init__(self, library_path: str) -> None:
        """Load the trusted library built from this example before training.

        Args:
            library_path: Path to libkda_local_maps.so on this worker.
        """
        self._library = ctypes.CDLL(str(Path(library_path).resolve(strict=True)))
        self._launch = self._library.LaunchLocalMaps
        self._launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_uint32] * 2 + [ctypes.c_void_p]
        self._launch.restype = ctypes.c_int

    def __call__(self, kg: torch.Tensor, weight: torch.Tensor, value: torch.Tensor,
                 gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the final FP32 states for (U, 0) and (0, I) on folded windows.

        Args:
            kg: Contiguous BF16 keys in [1, folded_heads, tokens, 128] order.
            weight: BF16 WY weights with the same shape.
            value: BF16 WY values with the same shape.
            gate: FP32 cumulative log2 key gates with the same shape.
        """
        if kg.ndim != 4 or kg.shape[0] != 1 or kg.shape[3] != 128:
            raise ValueError("Expected one dense row with 128-wide heads")
        heads, tokens = kg.shape[1:3]
        if not 1 <= heads <= 256 or not 1 <= tokens <= 65536 or tokens % 64:
            raise ValueError("Expected 1-256 folded heads and 1-1024 complete chunks per window")
        tensors = (kg, weight, value, gate)
        for tensor, dtype in zip(tensors, (torch.bfloat16,) * 3 + (torch.float32,)):
            if (tensor.device != kg.device or tensor.dtype != dtype or tensor.shape != kg.shape
                    or not tensor.is_contiguous() or tensor.data_ptr() % 32):
                raise ValueError("Expected matching, contiguous, 32-byte aligned BF16 inputs and FP32 gates")
        if kg.device.type != "npu" or kg.device.index != torch.npu.current_device():
            raise ValueError("Expected inputs on the current NPU")
        if not torch.npu.get_device_name().startswith("Ascend950"):
            raise ValueError("This library requires an Ascend 950")
        eye = torch.eye(128, device=kg.device, dtype=torch.float32).expand(heads, 128, 128).contiguous()
        maps = kg.new_empty((2, heads, 128, 128), dtype=torch.float32)
        ring = kg.new_empty((2, 2, heads, 128, 128))
        scratch = kg.new_empty(44 * 1024 * 1024, dtype=torch.uint8)
        pointers = [x.data_ptr() for x in (*tensors, eye, maps, ring, scratch)]
        stream = torch.npu.current_stream().npu_stream
        if self._launch(*pointers, heads, tokens, stream):
            raise RuntimeError("Invalid Ascend 950 Dual CP launch")
        return maps[0], maps[1]
