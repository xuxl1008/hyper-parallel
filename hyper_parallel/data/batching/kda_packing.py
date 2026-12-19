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
"""Bounded whole-document rotations for single-row packed KDA text batches."""
from __future__ import annotations

from heapq import nlargest

import torch


def _cost(lengths: list[int], cp_size: int, local: int) -> tuple:
    """Rank candidates by dependencies, bounding fragments, tiles and summary traffic."""
    parts = [0] * cp_size
    tiles = [0] * cp_size
    depth = edges = interiors = tail = head = start = 0
    for length in lengths:
        stop = start + length
        distance = (stop - 1) // local - start // local
        if distance:
            depth = max(depth, distance)
            interiors += distance - 1
            edges += distance * (distance + 1) // 2
            tail = max(tail, local - start % local)
            head = max(head, (stop - 1) % local + 1)
        while start < stop:
            rank = start // local
            end = min(stop, (rank + 1) * local)
            parts[rank] += 1
            tiles[rank] += (end - start + 63) // 64
            start = end
    # The collator also isolates padding at each physical CP cut.
    while start < cp_size * local:
        rank = start // local
        end = (rank + 1) * local
        parts[rank] += 1
        tiles[rank] += (end - start + 63) // 64
        start = end
    score = (bool(interiors), depth, 0 if interiors else tail + head, edges)
    return score, (max(parts), max(tiles), edges, interiors)


def _rotation(lengths: list[int], cp_size: int, local: int, policy: str) -> int:
    """Keep the original row on ties. Try at most eight deterministic starting points."""
    if policy == "remove_transition" and not local < max(lengths) <= 2 * local:
        return 0
    best, bounds = _cost(lengths, cp_size, local)
    if policy == "remove_transition" and not best[0]:
        return 0
    rotation = 0
    for index in nlargest(8, range(len(lengths)), key=lengths.__getitem__):
        if not index:
            continue
        score, cost = _cost(lengths[index:] + lengths[:index], cp_size, local)
        if score < best and all(new <= old for new, old in zip(cost, bounds)):
            rotation, best = index, score
    return 0 if policy == "remove_transition" and best[0] else rotation


def rotate_kda_documents(batch: dict, valid: int, cp_size: int, policy: str) -> None:
    """Reorder only validated, pre-shifted plain text in newly collated CPU buffers.

    Args:
        batch: Padded, single-row token and label tensors with physical offsets.
        valid: Number of original tokens, excluding collator padding.
        cp_size: Number of equal contiguous token partitions before state exchange.
        policy: Either remove_transition or balance.
    """
    if cp_size == 1 or set(batch) != {"input_ids", "labels", "cu_seq_lens"}:
        return
    tokens = batch["input_ids"]
    if tokens.ndim != 2 or tokens.size(0) != 1 or tokens.device.type != "cpu":
        return
    total = tokens.size(1)
    if total % cp_size:
        raise ValueError("KDA packed text width must be divisible by cp_size")
    local = total // cp_size
    boundaries = batch["cu_seq_lens"]
    offsets = boundaries.tolist()
    if valid < total:
        offsets.pop()
    lengths = [end - start for start, end in zip(offsets, offsets[1:])]
    index = _rotation(lengths, cp_size, local, policy)
    if index:
        cut = offsets[index]
        for name in ("input_ids", "labels"):
            row = batch[name][0, :valid]
            row.copy_(torch.cat((row[cut:], row[:cut])))
        offsets = [x - cut for x in offsets[index:]] + [valid - cut + x for x in offsets[1:index + 1]]
    # Never join ignored padding with a real document or a neighboring rank.
    if valid < total:
        offsets.extend(range((valid // local + 1) * local, total + 1, local))
    batch["cu_seq_lens"] = boundaries.new_tensor(offsets)
