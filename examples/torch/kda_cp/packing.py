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
"""Apply a precomputed document permutation in a CPU collator, before CP sharding."""
from collections.abc import Mapping, Sequence
from itertools import accumulate

import torch


def _window_sizes(inputs: torch.Tensor, offsets: torch.Tensor) -> list[int]:
    if inputs.ndim != 2 or inputs.size(0) != 1 or inputs.device.type != "cpu":
        raise ValueError("Apply the document plan to one complete CPU row before sharding")
    if offsets.ndim != 1 or offsets.dtype not in (torch.int32, torch.int64) or offsets.device.type != "cpu":
        raise ValueError("cu_seq_lens must be a one-dimensional CPU integer tensor")
    points = offsets.tolist()
    sizes = [b - a for a, b in zip(points, points[1:])]
    if not sizes or min(sizes) <= 0 or points[0] != 0 or points[-1] != inputs.size(1):
        raise ValueError("Offsets must describe the complete unsharded window")
    return sizes


def reorder_packed_window(batch: Mapping[str, torch.Tensor], order: Sequence[int]) -> dict[str, torch.Tensor]:
    """Move independent complete documents together with their already aligned supervision.

    Args:
        batch: One packed [1, T] CPU row. Targets are shifted within each document with
            cross-document loss disabled. Optional position IDs must restart per document.
        order: Whole-document permutation shared by every source rank for this window.

    Returns:
        A new global row and leading-zero offsets suitable for the packed text batch runtime.
    """
    supported = {"input_ids", "labels", "shift_labels", "loss_mask", "position_ids", "token_valid_mask"}
    if not {"input_ids", "labels", "cu_seq_lens"}.issubset(batch) or set(batch) - supported - {"cu_seq_lens"}:
        raise ValueError("Pack input_ids, labels, cu_seq_lens and supported aligned token fields only")
    inputs, offsets = batch["input_ids"], batch["cu_seq_lens"]
    sizes = _window_sizes(inputs, offsets)
    if any(not isinstance(i, int) or isinstance(i, bool) for i in order) or sorted(order) != list(range(len(sizes))):
        raise ValueError("Each document must occur exactly once")
    output = {}
    for name in supported.intersection(batch):
        value = batch[name]
        if value.shape != inputs.shape or value.device.type != "cpu":
            raise ValueError(f"Expected a complete aligned row for {name}")
        pieces = value.split(sizes, dim=1)
        if name == "position_ids" and any(not torch.equal(piece[0], torch.arange(piece.size(1))) for piece in pieces):
            raise ValueError("Rebuild position_ids from document boundaries before reordering")
        output[name] = torch.cat([pieces[i] for i in order], dim=1)
    output["cu_seq_lens"] = offsets.new_tensor([0, *accumulate(sizes[i] for i in order)])
    return output
