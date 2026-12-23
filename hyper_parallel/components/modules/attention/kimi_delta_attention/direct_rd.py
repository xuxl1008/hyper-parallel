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
"""Exclusive state scan for native KDA, including pruned, asymmetric document boundaries."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

import torch
import torch.distributed as dist

from .cp_recursive_doubling import KDAStateRecursiveDoubling, RDResetPlan


class DirectTransport(Protocol):
    """A caller-owned, stream-ordered transport using global peer IDs."""

    def validate(self, ranks: tuple[int, ...], device: torch.device) -> None:
        """Validate peer connectivity and the submitting stream before posting any receive.

        Args:
            ranks: Ordered global ranks of this state group.
            device: Device used by the local state producer.
        """

    def post(self, source: int, buffer: torch.Tensor) -> None:
        """Offer a writable buffer to the source rank.

        Args:
            source: Global rank writing the remote state.
            buffer: Contiguous destination for one complete state or map.
        """

    def send(self, destination: int, packet: torch.Tensor) -> None:
        """Send once the other endpoint's buffer is available.

        Args:
            destination: Global rank of the receiver.
            packet: Contiguous FP32 state or map to publish.
        """

    def wait(self, source: int) -> None:
        """Order all subsequent consumers after the remote write.

        Args:
            source: Global rank writing the remote state.
        """


@dataclass(frozen=True)
class DirectStep:
    """One exclusive prefix step, in the scan's logical direction."""

    destination: int | None
    source: int | None
    send_state: bool
    receive_state: bool
    extend: bool


def direct_steps(offsets: tuple[int, ...], length: int, rank: int) -> tuple[DirectStep, ...]:
    """Plan incoming head and outgoing tail independently, including partial-rank resets.

    Args:
        offsets: Validated document boundaries in the order of this scan.
        length: Physical tokens per rank.
        rank: Logical rank, already mirrored for reverse scans.
    """
    begin, end = rank * length, (rank + 1) * length
    first = offsets[bisect_right(offsets, begin) - 1] // length
    tail = bisect_left(offsets, end) - 1
    start, last = offsets[tail] // length, (offsets[tail + 1] - 1) // length
    return _plan_steps(rank, first, start, last)


@lru_cache(maxsize=512)
def _plan_steps(rank: int, first: int, start: int, last: int) -> tuple[DirectStep, ...]:
    """Cache the three relevant rank boundaries without retaining or hashing every document."""
    distance = 1
    steps = []
    while rank + distance <= last or rank - distance >= first:
        # When the packet already covers its document prefix, applying it to
        # zero only needs the state half. Never propagate across a local reset.
        steps.append(DirectStep(
            rank + distance if rank + distance <= last else None,
            rank - distance if rank - distance >= first else None,
            rank - start < distance,
            rank - first < 2 * distance,
            rank + 2 * distance <= last and rank - distance >= start,
        ))
        distance *= 2
    return tuple(steps)


def _compose(later: torch.Tensor, earlier: torch.Tensor) -> torch.Tensor:
    width = later.shape[-2]
    result = torch.matmul(later[..., width:].contiguous(), earlier)
    result[..., :width].add_(later[..., :width])
    return result


def _local_prefix(maps, plan, first, exits):
    """Compose the exclusive maps inside a block, in the direction of the current scan."""
    prefix = maps[:-1]
    if len(plan.offsets) > 2:
        # An inactive edge starts the next rank at zero. An internal reset
        # retains only the tail's constant term, even for a full native map.
        prefix = prefix.clone()
        for index, active in enumerate(exits):
            if not active:
                prefix[index].zero_()
            elif not plan.is_transfer_active(first + index):
                prefix[index, ..., maps.size(-2):].zero_()
    distance = 1
    while distance < len(prefix):
        suffix = _compose(prefix[distance:], prefix[:-distance])
        prefix = torch.cat((prefix[:distance], suffix))
        distance *= 2
    return prefix


def _apply_prefix(prefix, entry):
    """Resolve all local entries once the external block entry is available."""
    if entry is not None:
        return torch.cat((entry, _compose(prefix, entry)))
    states = prefix[..., :prefix.size(-2)]
    return torch.cat((torch.zeros_like(states[:1]), states))


def _shard_exchange(data: torch.Tensor, group: Any) -> torch.Tensor:
    output = torch.empty_like(data, memory_format=torch.contiguous_format)
    dist.all_to_all_single(output, data.contiguous(), group=group)
    return output


def _document_shard_width(plan: RDResetPlan, width: int) -> int:
    """Choose a uniform route using only document cuts shared by the whole mesh.

    Args:
        plan: Validated scan in forward or reversed coordinates.
        width: Width of the pre-bound contiguous group, or one for a flat scan.
    """
    if width == 1 or len(plan.offsets) == 2:
        return width
    # Only a cut inside a document spanning at least three ranks can remove
    # redundant inter-group edges. A two-rank document has one narrow edge.
    tokens = plan.local_length
    for cut in range(width * tokens, plan.size * tokens, width * tokens):
        pos = bisect_left(plan.offsets, cut)
        if plan.offsets[pos] != cut:
            first = plan.offsets[pos - 1] // tokens
            last = (plan.offsets[pos] - 1) // tokens
            if last - first >= 2:
                return width
    return 1


class KDAStateDirectRD(KDAStateRecursiveDoubling):
    """Exchange exclusive native affine prefixes without a trailing neighbor shift.

    Only process groups, immutable plans and transport ownership references may
    persist on this object. Receive buffers belong to the current autograd call.
    """

    def __init__(self, group: Any, rank: int, ranks: tuple[int, ...]) -> None:
        """Use individual HCCL requests unless the group opts into batched work."""
        super().__init__(group, rank, ranks)
        self.exchange.batch_p2p = False
        self.transport: DirectTransport | None = None
        self.early = False
        self.shard_group = None
        self.shard_size = 1
        self.document_routing = False
        self.direct_endpoints = False
        self.summary_mode = "native"
        self.parallel_prefix = False
        self.prefix_stream = None

    def configure(self, transport: DirectTransport | None, *, early: bool, shard_group: Any, heads: int,
                  document_routing: bool = False, direct_endpoints: bool | str = False,
                  summary_mode: str = "native", parallel_prefix: bool = False, prefix_stream: Any = None,
                  batch_p2p: bool = False) -> None:
        """Bind precreated resources before the first forward.

        Args:
            transport: Stream-ordered direct transfers, or None for HCCL.
            batch_p2p: Submit a batch of HCCL requests. Must agree across the state group.
            early: Publish receive addresses before producing local maps.
            shard_group: Optional ordered, contiguous block of the state mesh.
            heads: Number of value heads on this state lane.
            document_routing: Choose flat or sharded execution from the global document cuts.
            direct_endpoints: Reuse a single-edge native exit, or select "all_starts" for state-only fan-out.
            summary_mode: Use native maps or the experimental single-sequence "scan" schedule.
            parallel_prefix: Use ordered doubling within a sharded block instead of a serial scan.
            prefix_stream: Optional caller-owned stream for local prefix computation during outer RD.
        """
        if not isinstance(batch_p2p, bool) or (batch_p2p and transport is not None):
            raise ValueError("batch_p2p requires a boolean flag and the HCCL transport")
        if not isinstance(early, bool) or (early and transport is None):
            raise ValueError("Early receive publication requires a direct transport")
        if summary_mode not in ("native", "scan"):
            raise ValueError("Expected summary_mode='native' or 'scan'")
        if not isinstance(parallel_prefix, bool) or (parallel_prefix and shard_group is None):
            raise ValueError("parallel_prefix requires a boolean flag and a shard_group when enabled")
        if prefix_stream is not None and (not parallel_prefix or getattr(prefix_stream, "device", None) != self.device
                                          or not callable(getattr(prefix_stream, "wait_stream", None))):
            raise ValueError("prefix_stream requires parallel_prefix and a stream on the state device")
        if not isinstance(document_routing, bool) or (
                not isinstance(direct_endpoints, bool) and direct_endpoints != "all_starts"):
            raise ValueError("Routing switches require booleans or direct_endpoints='all_starts'")
        peers = self.exchange.peers
        width = 1
        if shard_group is not None:
            local = tuple(dist.get_process_group_ranks(shard_group))
            width = len(local)
            if width < 2 or width & (width - 1) or self.size % width or heads % width:
                raise ValueError("The summary shard size must be a power of two dividing state size and heads")
            start = self.rank // width * width
            if peers[start:start + width] != local:
                raise ValueError("Summary subgroup must be a contiguous ordered block of the state group")
        if transport is not None:
            transport.validate(peers, self.device)
        self.exchange.batch_p2p = batch_p2p
        self.shard_group, self.shard_size = shard_group, width
        self.transport, self.early = transport, early
        self.document_routing, self.direct_endpoints = document_routing, direct_endpoints
        self.summary_mode = summary_mode
        self.parallel_prefix, self.prefix_stream = parallel_prefix, prefix_stream

    def active_width(self, plan: RDResetPlan) -> int:
        """Return the selected group width without changing shared executor state.

        Args:
            plan: Directional document reset plan.
        """
        if self.document_routing:
            return _document_shard_width(plan, self.shard_size)
        return self.shard_size

    def endpoint_allowed(self, plan: RDResetPlan) -> bool:
        """The same zero-entry result can serve all distances when no message needs a transfer.

        Args:
            plan: Directional document reset plan.
        """
        if not self.direct_endpoints or self.active_width(plan) != 1:
            return False
        steps = direct_steps(plan.offsets, plan.local_length, plan.local_rank)
        if len(steps) != 1 and self.direct_endpoints != "all_starts":
            return False
        return bool(steps) and all(step.destination is not None and step.source is None and step.send_state
                                   and not step.extend for step in steps)

    def _route(self, plan, shape, reverse):
        if plan.size != self.size or plan.local_rank != (self.size - 1 - self.rank if reverse else self.rank):
            raise ValueError("State scan plan and communication group disagree")
        width = self.active_width(plan)
        if width > 1:
            if shape[0] != 1 or shape[1] % width:
                raise ValueError("Sharded summaries require physical batch one and divisible heads")
            shape = (1, shape[1] // width, *shape[2:])
        # The plan already uses scan order, including mirrored document offsets in backward.
        steps = direct_steps(plan.offsets, plan.local_length * width, plan.local_rank // width)
        lane = tuple(range(self.rank % width, self.size, width))
        return steps, shape, lane[::-1] if reverse else lane

    def prepare_receives(self, plan: RDResetPlan, shape: tuple, reverse: bool) -> dict | None:
        """Issue distinct receive credits on this call's stream before Prepare, if enabled.

        Args:
            plan: Directional document reset plan.
            shape: Native state shape, including the batch dimension.
            reverse: Use the mirrored logical rank order.
        """
        if not self.early:
            return None
        steps, shape, lane = self._route(plan, shape, reverse)
        self.transport.validate(self.exchange.peers, self.device)
        pending = {}
        for step in steps:
            if step.source is not None:
                peer = self.exchange.peers[lane[step.source]]
                size = shape if step.receive_state else (*shape[:-1], 2 * shape[-1])
                pending[peer] = torch.empty(size, dtype=torch.float32, device=self.device)
                self.transport.post(peer, pending[peer])
        return pending

    def _transfer(self, packet, step, shape, lane, pending):
        destination = lane[step.destination] if step.destination is not None else None
        source = lane[step.source] if step.source is not None else None
        size = shape if step.receive_state else (*shape[:-1], 2 * shape[-1])
        data = None
        if destination is not None:
            data = packet[..., :shape[-1]].contiguous() if step.send_state else packet
        if self.transport is None:
            return self.exchange(data, destination, source, size)

        peers = self.exchange.peers
        received = None
        if source is not None:
            if pending is None:
                received = torch.empty(size, dtype=torch.float32, device=self.device)
                self.transport.post(peers[source], received)
            else:
                received = pending.pop(peers[source])
        if destination is not None:
            self.transport.send(peers[destination], data)
        if source is not None:
            self.transport.wait(peers[source])
        return received

    def _prefix(self, packet, route, pending):
        steps, shape, lane = route
        entry = None
        for step in steps:
            received = self._transfer(packet, step, shape, lane, pending)
            if received is not None:
                entry = received if entry is None else _compose(entry, received)
                if step.extend:
                    packet = _compose(packet, received)
        return entry

    @staticmethod
    def _block_exit(maps, steps, plan, first):
        """Combine only the tail document when a reset cuts the block's transfer."""
        if not steps or steps[0].destination is None:
            return None
        if steps[0].send_state:
            end = (first + len(maps)) * plan.local_length
            tail = plan.offsets[bisect_left(plan.offsets, end) - 1] // plan.local_length - first
            state = maps[tail:tail + 1, ..., :128]
            for index in range(tail + 1, len(maps)):
                state = _compose(maps[index:index + 1], state)
            return state
        total = maps
        while total.shape[0] > 1:
            total = _compose(total[1::2], total[::2])
        return total

    def _parallel_states(self, maps, plan, first, exits, total, route, pending):
        """Keep the transport on its bound stream and overlap only independent local arithmetic."""
        stream = self.prefix_stream
        if stream is None or not route[0]:
            entry = self._prefix(total, route, pending)
            return _apply_prefix(_local_prefix(maps, plan, first, exits), entry)
        current = torch.npu.current_stream(self.device)
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            maps.record_stream(stream)
            prefix = _local_prefix(maps, plan, first, exits)
        entry = self._prefix(total, route, pending)
        current.wait_stream(stream)
        prefix.record_stream(current)
        return _apply_prefix(prefix, entry)

    def _sharded(self, packed, route, shape, reverse, pending, plan):
        width = self.shard_size
        heads = shape[1] // width
        first = plan.local_rank // width * width
        # Every member must take the same collective path, including ranks
        # with neither a consumer nor a producer in an otherwise active block.
        exits = [plan.shift_peers(i)[0] is not None for i in range(first, first + width - 1)]
        if not route[0] and not any(exits):
            return None
        if packed is None:
            packed = torch.zeros((*shape[:-1], 2 * shape[-1]), dtype=torch.float32, device=self.device)
        maps = _shard_exchange(packed.reshape(width, heads, 128, 256), self.shard_group)
        if reverse:
            maps = maps.flip(0)
        total = self._block_exit(maps, route[0], plan, first)
        if self.parallel_prefix:
            states = self._parallel_states(maps, plan, first, exits, total, route, pending)
            ordered = states.flip(0) if reverse else states
            return _shard_exchange(ordered, self.shard_group).view(shape)
        entry = self._prefix(total, route, pending)
        zero = maps.new_zeros((heads, 128, 128))
        states = [zero if entry is None else entry[0]]
        for index, active in enumerate(exits):
            if not active:
                states.append(zero)
            elif plan.is_transfer_active(first + index):
                states.append(_compose(maps[index], states[-1]))
            else:
                states.append(maps[index, ..., :128])
        ordered = torch.stack(states[::-1] if reverse else states)
        result = _shard_exchange(ordered, self.shard_group)
        return result.view(shape)

    def _validate_local_map(self, packed, plan, state_shape):
        state_only = packed is not None and packed.shape == state_shape and state_shape[0] == 1
        if state_only and not self.endpoint_allowed(plan):
            raise ValueError("A native exit requires eligible state-only sends and no incoming dependency")
        expected = state_shape if state_only else (*state_shape[:-1], 256)
        if packed is not None and (packed.shape != expected or not packed.is_contiguous()
                                   or packed.device != self.device or packed.dtype != torch.float32):
            raise ValueError("Expected contiguous FP32 local maps on the state device")
        if packed is None and plan.shift_peers(plan.local_rank)[0] is not None:
            raise ValueError("Missing local map for an active exit")

    def scan_affine(self, packed: torch.Tensor | None, plan: RDResetPlan, state_shape: tuple[int, ...],
                    reverse: bool = False, *, pending: dict | None = None) -> torch.Tensor | None:
        """Produce the external entry in forward order or mirrored backward order.

        Args:
            packed: FP32 state and transfer, the state alone at an eligible exit, or None for no send.
            plan: Validated document plan for this direction.
            state_shape: Native batch, heads, key and value dimensions.
            reverse: True for G/N.
            pending: Invocation-owned preposted receive buffers.
        """
        route = self._route(plan, state_shape, reverse)
        self._validate_local_map(packed, plan, state_shape)
        if self.transport is not None:
            self.transport.validate(self.exchange.peers, self.device)
        with torch.autocast(device_type=self.device.type, enabled=False):
            if len(route[2]) == self.size:
                return self._prefix(packed, route, pending)
            result = self._sharded(packed, route, state_shape, reverse, pending, plan)
            return None if plan.shift_peers(plan.local_rank)[1] is None else result
