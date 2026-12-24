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
"""Optional two-stage Index K exchange for balanced, uncompressed DSA."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.distributed.context_parallel.index_key_dispatch import (
    IndexKeyPlan, index_key_plan, zigzag_peer_prefixes,
)
from hyper_parallel.distributed.context_parallel.indexer_balance import indexer_task_plan
from hyper_parallel.distributed.context_parallel.sequence_dispatch import (
    AsyncSequenceDispatch, RowIndexCache, RowIndexPlan, async_sequence_dispatch, merge_row_ranges,
)

_ADDRESSES = RowIndexCache(32 * 1024 * 1024)


def _remote_prefixes(signature: tuple, nodes: tuple) -> dict:
    """Union worker and KL demand by source interval and destination node."""
    lengths, size, _, _, mode, block, threshold, *permutation = signature
    order = permutation[0] if permutation else range(size)
    tasks = indexer_task_plan(lengths, size, 1, mode, block, threshold)
    starts = (0, *accumulate(lengths))
    width = starts[-1] // size
    requests = defaultdict(dict)
    for rank, worker in enumerate(order):
        # Only the first local document can require a remote KL prefix.
        owner_start = rank * width
        ends = {bisect_right(starts, owner_start) - 1: owner_start}
        for task in tasks[worker]:
            end = starts[task.document] + task.end
            ends[task.document] = max(ends.get(task.document, 0), end)
        for doc, end in ends.items():
            start = starts[doc]
            while start < end:
                source = start // width
                stop = min((source + 1) * width, end)
                if source != rank:
                    requests[start, nodes[rank]][rank] = stop - start
                start = stop
    return requests


def _local_zigzag_prefixes(signature: tuple, nodes: tuple) -> dict:
    """Read local consumers and this source's sends, without expanding every global task."""
    lengths, size, rank = signature[:3]
    width = sum(lengths) // size
    requests = defaultdict(dict)
    node = nodes[rank]
    peers = tuple(peer for peer, label in enumerate(nodes) if label == node)
    order = signature[7] if len(signature) > 7 else ()
    for peer, prefixes in zigzag_peer_prefixes(lengths, size, peers, order).items():
        for start, end in prefixes:
            while start < end:
                source = start // width
                stop = min(end, (source + 1) * width)
                if source != peer:
                    requests[start, node][peer] = stop - start
                start = stop
    # A direct source route is already split by document and destination.
    route = index_key_plan(*signature).dispatch
    sends = iter(route.send_ranges)
    for peer, remaining in enumerate(route.input_splits):
        while remaining:
            offset, length = next(sends)
            if nodes[peer] != nodes[rank]:
                requests[rank * width + offset, nodes[peer]][peer] = length
            remaining -= length
    return requests


@dataclass(frozen=True)
class _Transfer:
    """Input addresses and peer splits for one phase."""

    rows: RowIndexPlan
    sends: tuple[int, ...]
    receives: tuple[int, ...]


@dataclass(frozen=True)
class IndexKeyRelayPlan:
    """Only cross-node requests share rows. The second phase stays inside each node."""

    cross: _Transfer
    intra: _Transfer
    restore: RowIndexPlan


def _transfer(sends: list, receives: list) -> _Transfer:
    ranges = merge_row_ranges(item for peer in sends for item in peer)
    counts = tuple(sum(length for _, length in peer) for peer in sends)
    return _Transfer(RowIndexPlan(ranges), counts, tuple(receives))


@lru_cache(maxsize=16)
def index_key_relay_plan(signature: tuple, nodes: tuple) -> IndexKeyRelayPlan | None:
    """Plan cross-node unions, on-node distribution and restoration of direct transport order.

    Args:
        signature: Signature of the ordinary IndexKeyPlan, including any worker permutation.
        nodes: Node labels in CP rank order. Non-contiguous groups are allowed.

    Returns:
        None on every rank if no cross-node duplication exists. Otherwise all
        ranks issue both collectives, including ranks with no local payload.
    """
    lengths, size, rank = signature[:3]
    width = sum(lengths) // size
    if signature[3] != 1 or len(nodes) != size or signature[4] == "none":
        raise ValueError("Index K relay requires balanced, uncompressed DSA and one node label per CP rank")
    if len(set(nodes)) in (1, size):
        return None
    # Every worker requests the first row of every paired document. With at
    # least two multi-rank nodes this proves duplication on the entire group.
    if (signature[4] == "zigzag" and max(lengths) >= 2 * size
            and sum(nodes.count(node) > 1 for node in set(nodes)) >= 2):
        requests = _local_zigzag_prefixes(signature, nodes)
    else:
        requests = _remote_prefixes(signature, nodes)
        if not any(len(peers) > 1 and nodes[start // width] != node for (start, node), peers in requests.items()):
            return None

    cross_sends, local_sends = ([[] for _ in nodes] for _ in range(2))
    cross_counts, local_counts = [0] * size, [0] * size
    forwards, output = [], []
    for (start, node), peers in sorted(requests.items()):
        source, offset = divmod(start, width)
        relay = source
        if nodes[source] != node:
            # A longest-prefix consumer already needs every relayed row.
            # Its own copy bypasses phase two, so no rank receives extra rows.
            count = max(peers.values())
            members = tuple(peer for peer, rows in peers.items() if rows == count)
            relay = members[(source + start) % len(members)]
            if rank == source:
                cross_sends[relay].append((offset, count))
            if rank == relay:
                offset = cross_counts[source]
                cross_counts[source] += count
                output.append((source, offset, peers[rank], True))
        for dest, count in peers.items():
            if dest == relay:
                continue
            if rank == relay:
                forwards.append((dest, source, offset, count))
            if rank == dest:
                output.append((relay, local_counts[relay], count, False))
                local_counts[relay] += count

    # A2AV receives are grouped by sender. Cross-node rows are appended to
    # the local shard for forwarding and precede on-node receives for restore.
    cross_offsets = (0, *accumulate(cross_counts))
    for dest, source, offset, count in forwards:
        base = 0 if source == rank else width + cross_offsets[source]
        local_sends[dest].append((base + offset, count))
    local_offsets = tuple(accumulate(local_counts, initial=cross_offsets[-1]))
    restore = merge_row_ranges(
        ((cross_offsets[peer] if cross else local_offsets[peer]) + offset, count)
        for peer, offset, count, cross in output
    )
    return IndexKeyRelayPlan(_transfer(cross_sends, cross_counts), _transfer(local_sends, local_counts),
                             RowIndexPlan(restore))


def _gather(bank: torch.Tensor, rows: RowIndexPlan) -> torch.Tensor:
    if not rows.ranges:
        return bank[:0]
    return bank.index_select(0, _ADDRESSES.get(rows, bank.device))


def _launch(bank: torch.Tensor, transfer: _Transfer, group: Any) -> tuple:
    send = _gather(bank, transfer.rows)
    received = send.new_empty((sum(transfer.receives), *send.shape[1:]))
    work = dist.all_to_all_single(received, send, output_split_sizes=list(transfer.receives),
                                 input_split_sizes=list(transfer.sends), group=group, async_op=True)
    return work, send, received


class IndexKeyRelay:
    """Invocation-local transport with one direct owner adjoint, independent of the relay."""

    def __init__(self, tensor: torch.Tensor, key: IndexKeyPlan, plan: IndexKeyRelayPlan, group: Any) -> None:
        """Submit only the cross-node phase and retain the differentiable local input."""
        self.local = tensor.movedim(1, 0).contiguous()
        self.key, self.plan, self.group = key, plan, group
        self.work, self.send, self.cross = _launch(self.local.detach(), plan.cross, group)
        self.intra = None

    def launch_local(self) -> None:
        """Post the on-node fanout once the cross-node rows are ready."""
        if self.intra is not None:
            raise RuntimeError("Index K on-node forwarding cannot be posted twice")
        self.work.wait()
        self.send = None
        bank = torch.cat((self.local.detach(), self.cross))
        self.work, self.send, self.intra = _launch(bank, self.plan.intra, self.group)

    def wait(self) -> None:
        """Drain the outstanding phase if checkpoint replay exits early."""
        self.work.wait()
        self.send = None

    def wait_with_gradient(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Restore source order and retain only the original KL owner's gradient route."""
        if self.intra is None:
            raise RuntimeError("Index K relay requires on-node distribution before consumption")
        self.wait()
        received = _gather(torch.cat((self.cross, self.intra)), self.plan.restore)
        self.intra = self.cross = None
        return AsyncSequenceDispatch(self.local, None, received, None, self.key.dispatch,
                                     self.group, 1, self.key.gradient).wait_with_gradient()


def launch_index_key_relay(tensor: torch.Tensor, key: IndexKeyPlan, nodes: tuple, group: Any) -> Any:
    """Start a two-stage bank transfer only for duplicate cross-node requests.

    Args:
        tensor: Local BSND Index K bank.
        key: Direct plan with selection and original KL prefix demands.
        nodes: Physical node IDs in CP rank order.
        group: Existing CP process group, shared by both stages.
    """
    plan = index_key_relay_plan(key.signature, nodes)
    if plan is None:
        return async_sequence_dispatch(tensor, 1, key.dispatch, group, gradient=key.gradient)
    if sum(length for _, length in plan.restore.ranges) != sum(key.dispatch.output_splits):
        raise ValueError("Index K relay rows do not match the direct bank")
    return IndexKeyRelay(tensor, key, plan, group)
