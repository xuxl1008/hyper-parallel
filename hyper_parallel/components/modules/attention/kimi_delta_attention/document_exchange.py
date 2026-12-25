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
"""Experimental single-state gather and neighbor exchange on a packed KDA mesh."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from statistics import quantiles
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from hyper_parallel.components.functional import kimi_delta_attention_ascendc as native
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import bind_cp_recompute_cache
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedDocumentInfo, PackedSequenceInfo,
)
from .document_endpoints import _metadata, _pad, endpoint_cut, split_endpoints


@lru_cache(maxsize=128, typed=True)
def packed_state_route(documents: PackedDocumentInfo, length: int, group_size: int) -> str:
    """Select one protocol from the global offsets, independently of the local rank.

    Args:
        documents: All sample boundaries in chronological state-mesh order.
        length: Tokens per rank after sharding.
        group_size: Number of consecutive ranks per host. Sparse gathers stay on one host.
    """
    if (not isinstance(length, int) or isinstance(length, bool) or length < 1
            or not isinstance(group_size, int) or isinstance(group_size, bool) or group_size < 1):
        raise ValueError("Use positive integer shard length and host size")
    size, extra = divmod(documents.offsets[-1], length)
    if extra or size % group_size:
        raise ValueError("Packed routes require equal shards and complete contiguous host groups")
    offsets = documents.offsets
    depth = edges = transitions = 0
    for left, right in zip(offsets, offsets[1:]):
        hops = (right - 1) // length - left // length
        depth = max(depth, hops)
        edges += hops
        transitions += hops * (hops - 1) // 2
    if not edges:
        return "local"
    # The sparse protocol gathers one state row per rank and sends additional
    # transition matrices only to their consumers. Bound the latter traffic.
    on_host = size == group_size and size <= 8
    if depth == 1:
        return "sparse" if on_host and 2 * edges >= size else "neighbor"
    if on_host and depth <= 3 and transitions <= size:
        return "sparse"
    return "neighbor" if depth == 2 else "direct_rd"


@lru_cache(maxsize=128)
def _longest_chain(documents: PackedDocumentInfo, length: int) -> int:
    """Count edges on the longest document, including fragments at both ends."""
    offsets = documents.offsets
    return max((end - 1) // length - start // length for start, end in zip(offsets, offsets[1:]))


@dataclass(frozen=True)
class HeadPacketSchedule:
    """Offline calibration for one post-Ulysses shape and ordered state mesh.

    Entry d gives the head packet count for a longest chain of d edges.
    Supply identical tables on all ranks. Keep a single packet for absent or
    one-hop chains and for depths outside the calibrated range.
    """

    heads: int
    tokens: int
    by_depth: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.by_depth, tuple):
            raise ValueError("Packet counts must be an immutable tuple")
        values = (self.heads, self.tokens, *self.by_depth)
        if any(type(n) is not int or n < 1 for n in values):
            raise ValueError("Calibration dimensions and packet counts must be positive integers")
        if self.by_depth[:2] != (1, 1) or max(self.by_depth) > self.heads:
            raise ValueError("Expected one count per depth, starting with (1, 1) and bounded by local heads")

    @classmethod
    def calibrate(cls, heads: int, tokens: int, ranks: int, samples: dict[int, dict[int, list[float]]],
                  margin: float = 0.005) -> HeadPacketSchedule:
        """Build an offline schedule from paired measurements on one device mesh.

        Args:
            heads: Local heads after Ulysses.
            tokens: Tokens per state rank.
            ranks: State group size.
            samples: Depth to packet count to positive, paired, slowest-rank times.
                Include one packet at every measured depth and at least four repeats.
            margin: Minimum fractional saving and tolerance for preferring fewer packets.

        Returns:
            A shared schedule. Only depths between measured anchors are interpolated.
        """
        if type(ranks) is not int or ranks < 2 or not 0 <= margin < 1:
            raise ValueError("Expected at least two ranks and a fractional margin")
        counts = [1] * ranks
        gains = {}
        for depth, curves in samples.items():
            if type(depth) is not int or not 2 <= depth < ranks or 1 not in curves or len(curves[1]) < 4:
                raise ValueError("Expected multi-hop samples paired with at least four single-packet measurements")
            reference = curves[1]
            gains[depth] = {}
            if any(not isfinite(t) or t <= 0 for t in reference):
                raise ValueError("Single-packet measurements must be finite and positive")
            for packets, times in curves.items():
                if (type(packets) is not int or not 1 <= packets <= heads or len(times) != len(reference)
                        or any(not isfinite(t) or t <= 0 for t in times)):
                    raise ValueError("Invalid packet count or unpaired timing samples")
                savings = [1 - t / base for t, base in zip(times, reference)]
                gains[depth][packets] = quantiles(savings, method="inclusive")[0]
        anchors = sorted(gains)
        for left, right in zip(anchors, anchors[1:]):
            for depth in range(left + 1, right):
                fraction = (depth - left) / (right - left)
                gains[depth] = {k: (1 - fraction) * gains[left][k] + fraction * gains[right][k]
                                for k in gains[left].keys() & gains[right].keys()}
        for depth, scores in gains.items():
            best = max(scores.values())
            choice = min(k for k, saving in scores.items() if saving >= best - margin)
            if scores[choice] > margin:
                counts[depth] = choice
        return cls(heads, tokens, tuple(counts))

    def select(self, info: PackedSequenceInfo | None, heads: int) -> int:
        """Choose once per invocation from the global row, never from local fragment lengths.

        Args:
            info: Packed state-group metadata after any Ulysses exchange.
            heads: Number of local heads in this invocation.
        """
        if (info is None or heads != self.heads or info.length != self.tokens
                or info.global_offsets[-1] != self.tokens * len(self.by_depth)):
            return 1
        return self.by_depth[_longest_chain(info.documents, self.tokens)]


@dataclass(frozen=True)
class DocumentExchange:
    """Experimental packed scan. Choose the same method and policy across the state group."""

    method: str
    policy: bool | str = "auto"
    packet_schedule: HeadPacketSchedule | None = None
    odd_edge_group: Any = None
    p2p_group: Any = None
    prioritize_first_hop: bool = False
    # Each rank owns its own published state. No group leader packs multiple ranks.
    width = 1

    def __post_init__(self):
        if self.method not in ("neighbor", "sparse", "wide"):
            raise ValueError("Expected neighbor, sparse or wide KDA document exchange")
        if not isinstance(self.prioritize_first_hop, bool):
            raise ValueError("prioritize_first_hop must be a boolean")
        if self.method != "neighbor" and (
                self.odd_edge_group is not None or self.p2p_group is not None or self.prioritize_first_hop):
            raise ValueError("P2P groups and first-hop ordering apply only to neighbor exchange")
        if self.packet_schedule is not None and (
                self.method != "neighbor" or not isinstance(self.packet_schedule, HeadPacketSchedule)):
            raise ValueError("HeadPacketSchedule applies only to neighbor exchange")
        endpoint_cut(None, self.policy)

    def edge_groups(self, exchange: Any, path: DocumentPath) -> tuple[Any, Any]:
        """Resolve the two neighboring edges in local mesh order, independent of scan direction."""
        primary = exchange.group if self.p2p_group is None else self.p2p_group
        alternate = self.odd_edge_group
        if alternate is not None and alternate is primary:
            raise ValueError("The odd edge group must differ from the primary P2P group")
        for group in (self.p2p_group, alternate):
            if group is not None and tuple(dist.get_process_group_ranks(group)) != exchange.ranks:
                raise ValueError("P2P groups must have the ordered state mesh ranks")
        if alternate is None:
            return primary, primary
        # The same local edge index must be used by both endpoints in both directions.
        use_odd_recv = path.sources and min(exchange.rank, path.sources[-1]) % 2
        use_odd_send = path.destinations and min(exchange.rank, path.destinations[0]) % 2
        return (alternate if use_odd_recv else primary, alternate if use_odd_send else primary)

    def relay(self, exchange: Any, forward: bool, reference: torch.Tensor) -> _Transaction:
        """Allocate buffers owned by just this direction of one invocation.

        Args:
            exchange: Invocation-scoped group and document metadata.
            forward: True when exchanging H, False when exchanging its adjoint.
            reference: Tensor on the current device.
        """
        return _Transaction(exchange, forward, reference)


@dataclass(frozen=True)
class DocumentPath:
    """Ordered producers for this entry and destinations for this local transition."""

    sources: tuple[int, ...]
    destinations: tuple[int, ...]
    through: bool
    active: bool


@lru_cache(maxsize=128)
def _has_edges(documents: PackedDocumentInfo, length: int) -> bool:
    offsets = documents.offsets
    return any(start // length != (end - 1) // length for start, end in zip(offsets, offsets[1:]))


@lru_cache(maxsize=512)
def _path(documents, length, rank, forward):
    offsets = documents.offsets
    start, end = rank * length, (rank + 1) * length
    first = bisect_right(offsets, start) - 1
    last = bisect_left(offsets, end) - 1
    origin, stop = offsets[first] // length, (offsets[last + 1] - 1) // length
    step = 1 if forward else -1
    if not forward:
        origin, stop = stop, origin
    sources = tuple(range(origin, rank, step))
    targets = tuple(range(rank + step, stop + step, step))
    return DocumentPath(sources, targets, bool(sources and targets and first == last), _has_edges(documents, length))


def document_path(info: PackedSequenceInfo, rank: int, size: int, forward: bool) -> DocumentPath:
    """Determine which control and matrix transfers are needed on an ordered mesh.

    Args:
        info: Real document offsets after Ulysses exchange.
        rank: Local sequence rank.
        size: Number of equal physical shards.
        forward: Scan direction, True for the token order.
    """
    if (not 0 <= rank < size or info.start != rank * info.length
            or info.global_offsets[-1] != size * info.length):
        raise ValueError("Packed KDA exchange requires equal contiguous shards in sequence order")
    return _path(info.documents, info.length, rank, forward)


def _apply(matrix, state, offset):
    with torch.autocast(device_type=state.device.type, enabled=False):
        return torch.matmul(matrix, state) + offset


class _Transaction:
    """Publish one S or G per rank. Only a through rank owns a real transition."""

    def __init__(self, exchange, forward, reference):
        self.path = document_path(exchange.info, exchange.rank, exchange.size, forward)
        self.method = exchange.executor.method
        self.ranks, self.group = exchange.ranks, exchange.group
        self.recv_group, self.send_group = exchange.executor.edge_groups(exchange, self.path)
        # Only a reset decouples the incoming and outgoing documents. Prefer a
        # first hop over a later hop, breaking first-hop ties by local edge parity.
        self.send_first = bool(
            exchange.executor.prioritize_first_hop and self.path.sources and self.path.destinations
            and not self.path.through
            and (len(self.path.sources) > 1 or min(exchange.rank, self.path.destinations[0]) % 2 == 0)
        )
        self.heads = exchange.heads
        self.spec = dict(device=reference.device, dtype=torch.float32)
        self.shape = (1, self.heads, 128, 128)
        self.head_ranges = exchange.head_ranges
        self.pending, self.matrices = [], {}
        self.packet = self.result = self.entry = self.matrix = None
        self.gather_handle = self.recv_handle = None

    @staticmethod
    def scope():
        return nullcontext()

    def _post(self, src):
        tensor = torch.empty(self.shape, **self.spec)
        self.pending.append(dist.irecv(tensor, src=self.ranks[src], group=self.group))
        return tensor

    def offer(self):
        if self.method == "neighbor" and self.path.sources:
            self.entry = torch.empty(self.shape, **self.spec)
            if not self.send_first:
                self._post_neighbor(0)

    def _post_neighbor(self, index):
        begin, end = self.head_ranges[index]
        src = self.ranks[self.path.sources[-1]]
        self.recv_handle = dist.irecv(self.entry[:, begin:end], src=src, group=self.recv_group)

    def _publish_neighbor(self, state, matrix):
        # A packed row has physical batch one. Receive straight into contiguous head views.
        outgoing = state.float().contiguous() if self.path.destinations else None
        self.packet = []
        for index, (begin, end) in enumerate(self.head_ranges):
            if self.path.through:
                self.recv_handle.wait()
                self.recv_handle = None
            if outgoing is not None:
                piece = outgoing[:, begin:end]
                if self.path.through:
                    piece = _apply(matrix[:, begin:end], self.entry[:, begin:end], piece)
                self.packet.append(piece)
                dst = self.ranks[self.path.destinations[0]]
                self.pending.append(dist.isend(piece, dst=dst, group=self.send_group))
            if self.send_first:
                self._post_neighbor(index)
            if self.recv_handle is not None:
                # After a reset the input belongs to another document. Wait only at consumption.
                self.pending.append(self.recv_handle)
                self.recv_handle = None
            # On a shared HCCL stream, posting receive i+1 first can hold back send i.
            if self.path.sources and not self.send_first and index + 1 < len(self.head_ranges):
                self._post_neighbor(index + 1)

    def _join(self):
        for work in self.pending:
            work.wait()
        self.pending.clear()

    def publish(self, state, matrix=None):
        if not self.path.active:
            return
        if self.path.through != (matrix is not None):
            raise ValueError("Exactly the non-reset interior ranks need an affine transition")
        if self.method == "neighbor":
            self._publish_neighbor(state, matrix)
            return
        row = state.float().contiguous() if self.path.destinations else torch.zeros(self.shape, **self.spec)
        if self.method == "wide":
            row = torch.cat((row, matrix if matrix is not None else torch.zeros_like(row)), dim=0)
        self.packet = row
        self.result = row.new_empty((len(self.ranks) * row.shape[0], *row.shape[1:]))
        self.gather_handle = dist.all_gather_into_tensor(self.result, row, group=self.group, async_op=True)
        if self.method == "sparse":
            # All ranks enqueue the same collective first. Only consumers past the
            # first incoming fragment need a matrix, in their actual scan order.
            self.matrices = {src: self._post(src) for src in self.path.sources[1:]}
            if self.path.through:
                self.matrix = matrix.contiguous()
                for dst in self.path.destinations:
                    self.pending.append(dist.isend(self.matrix, dst=self.ranks[dst], group=self.group))

    def consume(self):
        if self.gather_handle is not None:
            self.gather_handle.wait()
        self._join()
        if self.method == "neighbor" or not self.path.sources:
            return self.entry
        stride = self.packet.shape[0]
        first = self.path.sources[0] * stride
        # Saved entries must never retain the full gather buffer.
        state = self.result[first:first + 1].clone()
        for src in self.path.sources[1:]:
            pos = src * stride
            matrix = self.matrices[src] if stride == 1 else self.result[pos + 1:pos + 2]
            state = _apply(matrix, state, self.result[pos:pos + 1])
        return state


def _zero_entry(ops, prepared, metadata, through):
    def scan(value, initial):
        return ops.chunk_fwd_h(
            prepared.kg, prepared.w, value, gk=prepared.gk, initial_state=initial,
            output_final_state=True, use_exp2=True, **metadata)

    hidden, values, final = scan(prepared.u, None)
    transition = None
    if through:
        identity = torch.eye(128, dtype=torch.float32, device=final.device).expand_as(final).contiguous()
        transition = scan(torch.zeros_like(prepared.u), identity)[2]
    return (hidden, values), final[-1:], transition


class _Whole(torch.autograd.Function):
    """Use a single Prepare on ranks without a usable interior cut."""

    @staticmethod
    def forward(ctx, exchange, scale, bound, *inputs):
        ctx.exchange = exchange
        info = exchange.info
        meta = _metadata(info.local_offsets)
        cache, replay = bind_cp_recompute_cache(exchange.reuse_cp_state_on_recompute)
        signature = (exchange.cache_key, "kda:whole", exchange.executor, exchange.ranks, exchange.rank,
                     info.global_offsets, info.start, info.end, inputs[0].shape,
                     inputs[0].dtype, inputs[0].device, scale, bound)
        local = transition = None
        if replay:
            entry, transition = cache.pop(signature)
        else:
            relay = exchange.executor.relay(exchange, True, inputs[0])
            relay.offer()
            if not relay.path.destinations:
                relay.publish(None)
        prepared = native.prepare_kda_native(inputs, scale, bound, meta)
        if not replay:
            if relay.path.destinations:
                local, state, matrix = _zero_entry(native.load_kda_native_ops(), prepared, meta, relay.path.through)
                relay.publish(state, matrix)
                if matrix is not None:
                    transition = matrix.transpose(-1, -2).contiguous()
                if relay.path.sources:
                    local = None
            entry = relay.consume() if relay.path.sources else None
            if cache is not None:
                cache.save(signature, (entry, transition))
        ctx.has_transition = transition is not None
        output = native.finish_kda_native_forward(
            ctx, inputs, prepared, _pad(entry, info.num_sequences, True), scale, bound, meta,
            compress_entry=True, local_scan=local, transition=transition)
        if not replay and not relay.path.sources:
            relay.consume()
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        relay = ctx.exchange.executor.relay(ctx.exchange, False, dy)
        relay.offer()
        if not relay.path.destinations:
            relay.publish(None)
        saved = ctx.saved_tensors
        matrix = None
        if ctx.has_transition:
            saved, matrix = saved[:-1], saved[-1]
        values = native.restore_kda_native_backward(ctx, saved)
        grad, da, dv, dq = native.prepare_kda_native_backward(ctx, values, dy)
        count = ctx.exchange.info.num_sequences
        local = terminal = None
        if relay.path.destinations:
            zero = values[9].new_zeros((count, relay.heads, 128, 128))
            dh, initial_grad, du = native.load_kda_native_ops().chunk_gated_delta_rule_bwd_dhu(
                values[9], values[10], values[7], grad, dv, ctx.scale, 64, gK=values[4],
                h0=zero, dht=None, use_exp2=True, **ctx.native_metadata)
            relay.publish(initial_grad[:1], matrix)
            if not relay.path.sources:
                local = dh, du
            del dh, du, initial_grad, zero
        if relay.path.sources:
            terminal = _pad(relay.consume(), count, False).to(grad.dtype)
        result = native.finish_kda_native_backward(ctx, values, grad, da, dv, dq, terminal, local_scan=local)
        if not relay.path.sources:
            relay.consume()
        return None, None, None, *result


def document_scan(exchange: Any, scale: float, bound: float, inputs: tuple) -> torch.Tensor:
    """Run an explicitly selected packed scan with a shared per-rank split decision.

    Args:
        exchange: Native state invocation with a DocumentExchange executor.
        scale: Attention scale.
        bound: Safe gate bound.
        inputs: Token tensors followed by A_log and dt_bias.
    """
    if exchange.info is None or exchange.size < 2 or exchange.batch_size != 1:
        raise ValueError("Document exchange requires a packed single batch and a CP mesh")
    if exchange.executor.method != "neighbor" and len(exchange.head_ranges) != 1:
        raise ValueError("Document AllGather requires a single state packet")
    cut = endpoint_cut(exchange.info, exchange.executor.policy)
    if cut is not None:
        return split_endpoints(exchange, cut, scale, bound, inputs)
    return _Whole.apply(exchange, scale, bound, *inputs)
