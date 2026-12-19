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
"""Experimental exclusive KDA scan with no final neighbor shift."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from ..linear_attention_utils.sequence_layout import PackedSequenceInfo
from .cp_recursive_doubling import KDAStateRecursiveDoubling


@dataclass(frozen=True)
class _Step:
    """Peers in process group order. The two packet widths can differ."""

    destination: int | None
    source: int | None
    send_state: bool
    receive_state: bool
    extend: bool


@lru_cache(maxsize=512)
def _steps(rank: int, first: int, start: int, last: int, direction: int) -> tuple[_Step, ...]:
    """Use the head document for receives and the tail document for sends.

    first/start/last are in physical rank order, measured along direction.
    At distance d, the packet ends on the sender and spans at most d ranks.
    The receiver's exclusive entry combines the nearest d-1 ranks first.
    """
    preceding = (rank - first) * direction
    following = (last - rank) * direction
    before_tail = (rank - start) * direction
    distance = 1
    result = []
    while distance <= max(preceding, following):
        result.append(_Step(
            rank + direction * distance if following >= distance else None,
            rank - direction * distance if preceding >= distance else None,
            before_tail < distance,
            preceding < 2 * distance,
            following >= 2 * distance and before_tail >= distance,
        ))
        distance *= 2
    return tuple(result)


def _routes(info, rank, size, mirror):
    if info is None:
        head_start = tail_start = 0
        head_end = tail_end = size - 1
    else:
        if info.start != rank * info.length or info.global_offsets[-1] != size * info.length:
            raise ValueError("Direct RD requires the packed partition in state group order")
        offsets = info.global_offsets
        left = bisect_right(offsets, info.start) - 1
        right = bisect_left(offsets, info.end) - 1
        head_start, tail_start = offsets[left] // info.length, offsets[right] // info.length
        head_end = (offsets[left + 1] - 1) // info.length
        tail_end = (offsets[right + 1] - 1) // info.length
    forward = _steps(rank, head_start, tail_start, tail_end, 1)
    reverse = _steps(rank, tail_end, head_end, head_start, -1) if mirror else None
    return forward, reverse


class KDAStateDirectRD(KDAStateRecursiveDoubling):
    """Share the existing collective initialization and batched HCCL transport."""

    def __init__(self, group: Any, rank: int, ranks: tuple[int, ...], *, mirror: bool = False) -> None:
        """Initialize the existing transport and select one backward algorithm."""
        super().__init__(group, rank, ranks)
        self.protocol = "direct_rd_mirror" if mirror else "direct_rd"
        self.mirror = mirror

    def bind_sequence(
        self, sequence_info: PackedSequenceInfo | None, *, state_shape: tuple[int, ...],
    ) -> DirectInvocation:
        """Bind the dense or packed routes to this invocation only."""
        routes = _routes(sequence_info, self.rank, self.size, self.mirror)
        return DirectInvocation(self.exchange, state_shape, *routes)


def _append(near_state, near_matrix, far):
    """Compose nearer after farther, keeping the state in the left half."""
    product = near_matrix @ far
    product[..., :near_state.size(-1)].add_(near_state)
    return product


def _accumulate(left, right):
    if left is None:
        return right
    return left if right is None else left + right


class DirectInvocation:
    """Return the state immediately before this rank, never its inclusive exit."""

    allows_absent_summaries = True

    def __init__(self, exchange: Any, shape: tuple[int, ...], forward: tuple[_Step, ...],
                 reverse: tuple[_Step, ...] | None) -> None:
        """Keep only the send and receive plans on the invocation."""
        self.exchange, self.shape = exchange, shape
        self.steps, self.reverse = forward, reverse
        self.needs_state_summary = bool(forward and forward[0].destination is not None)
        self.needs_gradient_summary = bool(forward and forward[0].source is not None)
        self.needs_transition_summary = self.needs_state_summary and not forward[0].send_state

    def _prefix(self, state, matrix, steps, save):
        width = self.shape[-1]
        packed = state if matrix is None else torch.cat((state, matrix), dim=-1)
        entry = None
        cache = [matrix] if save and any(step.extend for step in steps) else []
        for step in steps:
            size = self.shape if step.receive_state else (*self.shape[:-1], 2 * width)
            packet = None
            if step.destination is not None:
                packet = packed[..., :width].contiguous() if step.send_state else packed
            received = self.exchange(packet, step.destination, step.source, size)
            if received is None:
                continue
            if entry is None:
                entry = received
            else:
                transition = entry[..., width:].contiguous()
                if save:
                    cache.append(transition)
                entry = _append(entry[..., :width], transition, received)
            if step.extend:
                packed = _append(state, matrix, entry)
        return entry, tuple(cache)

    def forward(self, state: torch.Tensor | None, matrix: torch.Tensor | None) -> tuple[torch.Tensor | None, tuple]:
        """Cache only the maps used by the selected backward."""
        with torch.autocast(device_type=self.exchange.device.type, enabled=False):
            entry, cache = self._prefix(state, matrix, self.steps, self.reverse is None)
        if self.reverse is not None and matrix is not None:
            cache = (matrix,)
        return entry, cache

    def backward(self, gradient: torch.Tensor | None, cache: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
        """Either scan mirrored affine maps or reverse the actual forward graph."""
        with torch.autocast(device_type=self.exchange.device.type, enabled=False):
            if self.reverse is not None:
                matrix = cache[0].transpose(-1, -2) if cache else None
                return self._prefix(gradient, matrix, self.reverse, False)[0]
            return self._adjoint(gradient, cache)

    def _adjoint(self, entry_grad, cache):
        # A packet may have been sent at several distances. Accumulate all its
        # users before reversing the extension that produced it. Never join
        # head and tail adjoints across an internal document reset.
        packet_grad = local_grad = None
        index = len(cache)
        for level in reversed(range(len(self.steps))):
            step = self.steps[level]
            outgoing = None
            if step.source is not None:
                if step.extend:
                    entry_grad = entry_grad + cache[0].transpose(-1, -2) @ packet_grad
                    local_grad = _accumulate(local_grad, packet_grad)
                    packet_grad = None
                if level == 0:
                    outgoing = entry_grad
                else:
                    index -= 1
                    outgoing = cache[index].transpose(-1, -2) @ entry_grad
            incoming = self.exchange(outgoing, step.source, step.destination, self.shape)
            packet_grad = _accumulate(packet_grad, incoming)
        return _accumulate(packet_grad, local_grad)
