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
"""Assign intact equal-row DSA task groups to workers before building either CP route."""

from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate

import numpy as np

from hyper_parallel.distributed.context_parallel.indexer_balance import indexer_task_plan


def _add_range(row: list[int] | np.ndarray, start: int, end: int, width: int) -> None:
    """Count contiguous owner slices, without expanding token addresses."""
    while start < end:
        owner = start // width
        stop = min(end, (owner + 1) * width)
        row[owner] += stop - start
        start = stop


def _worker_demand(assignments: tuple, starts: tuple, width: int) -> tuple:
    """Count Q rows by source and one K prefix per worker and document."""
    size = len(assignments)
    q, k, ends = [], [], []
    for tasks in assignments:
        query, keys = [0] * size, [0] * size
        prefixes = {}
        for task in tasks:
            offset = starts[task.document]
            _add_range(query, offset + task.start, offset + task.end, width)
            prefixes[task.document] = max(prefixes.get(task.document, 0), offset + task.end)
        for doc, stop in prefixes.items():
            _add_range(keys, starts[doc], stop, width)
        q.append(query)
        k.append(keys)
        ends.append(prefixes)
    return np.asarray(q, dtype=np.int64), k, ends


def _zigzag_demand(starts: tuple, size: int, width: int) -> tuple:
    """Count paired and pooled intersections directly, without building all ranks' task lists."""
    q = np.zeros((size, size), dtype=np.int64)
    k = np.zeros_like(q)
    ends = [{} for _ in range(size)]
    workers = np.arange(size, dtype=np.int64)
    capacity = sum((b - a) % (2 * size) for a, b in zip(starts, starts[1:])) // size
    pooled = 0
    for doc, (start, end) in enumerate(zip(starts, starts[1:])):
        chunk, remainder = divmod(end - start, 2 * size)
        first, last = start // width, (end - 1) // width
        cursor = 0
        while cursor < remainder:
            worker = (pooled + cursor) // capacity
            stop = min(remainder, (worker + 1) * capacity - pooled)
            _add_range(q[worker], start + cursor, start + stop, width)
            if not chunk:
                _add_range(k[worker], start, start + stop, width)
                if first != last:
                    ends[worker][doc] = start + stop
            cursor = stop
        pooled += remainder
        if not chunk:
            continue
        # Every worker has a pair. Its trailing chunk determines its full K prefix.
        if first == last:
            q[:, first] += 2 * chunk
            k[:, first] += end - start - workers * chunk
            continue
        front = start + remainder + workers * chunk
        tail_end = end - workers * chunk
        for worker, stop in enumerate(tail_end):
            ends[worker][doc] = int(stop)
        for owner in range(first, last + 1):
            lo, hi = max(start, owner * width), min(end, (owner + 1) * width)
            for left in (front, tail_end - chunk):
                q[:, owner] += np.maximum(0, np.minimum(hi, left + chunk) - np.maximum(lo, left))
            k[:, owner] += np.maximum(0, np.minimum(hi, tail_end) - lo)
    return q, k, ends


def _owner_union(order: tuple, starts: tuple, width: int, keys: list | np.ndarray, ends: list) -> np.ndarray:
    """Only the first document on an owner can need a remote prefix for KL."""
    matrix = []
    for rank, worker in enumerate(order):
        row = keys[worker].copy()
        start = rank * width
        doc = bisect_right(starts, start) - 1
        _add_range(row, ends[worker].get(doc, starts[doc]), start, width)
        matrix.append(row)
    return np.asarray(matrix, dtype=np.int64)


def _traffic(rows: np.ndarray, nodes: np.ndarray | None) -> tuple[int, ...]:
    """Count remote payload and bound the busiest sender, receiver and directed link."""
    np.fill_diagonal(rows, 0)
    peak = max(rows.sum(1).max(), rows.sum(0).max())
    if nodes is None:
        return 0, 0, 0, int(rows.sum()), int(peak), int(rows.max())
    count = int(nodes.max()) + 1
    links = np.zeros((count, count), dtype=np.int64)
    np.add.at(links, (nodes[:, None], nodes[None, :]), rows)
    np.fill_diagonal(links, 0)
    busiest = max(links.sum(1).max(), links.sum(0).max())
    return int(busiest), int(links.sum()), int(links.max()), int(rows.sum()), int(peak), int(rows.max())


def _match(scores: np.ndarray, allowed: np.ndarray) -> tuple[int, ...]:
    """Find the maximum-weight assignment under the original per-rank and link caps."""
    # SciPy is only required by the explicitly enabled CPU placement policy.
    try:
        from scipy.optimize import linear_sum_assignment  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise ImportError("DSA indexer_placement='rank' or 'node' requires scipy on all CP ranks") from exc

    weights = np.where(allowed, scores, -np.inf)
    workers, ranks = linear_sum_assignment(weights, maximize=True)
    return tuple(int(i) for i in workers[np.argsort(ranks)])


@lru_cache(maxsize=32)
def place_indexer_groups(lengths: tuple[int, ...], size: int, mode: str, block: int | None,
                         threshold: int | None, placement: str, node_ids: tuple[int, ...] | None,
                         prefix_keys: bool) -> tuple[int, ...]:
    """Return worker IDs in CP rank order, or an empty tuple to reuse the original routes.

    Args:
        lengths: Uncompressed global packed document lengths.
        size: CP group size.
        mode: Existing balanced selection strategy.
        block: Greedy block size, if applicable.
        threshold: Hybrid long-document threshold.
        placement: Rank affinity or node and rank affinity.
        node_ids: Physical host labels in group order.
        prefix_keys: Include owner and worker demands when Index K uses A2AV.

    Returns:
        A permutation only when it improves payload without increasing any monitored maximum.
    """
    if size == 1 or placement == "none":
        return ()
    starts = (0, *accumulate(lengths))
    width = starts[-1] // size
    if mode == "zigzag":
        q, keys, ends = _zigzag_demand(starts, size, width)
    else:
        assignments = indexer_task_plan(lengths, size, 1, mode, block, threshold)
        q, keys, ends = _worker_demand(assignments, starts, width)
    nodes = np.unique(node_ids, return_inverse=True)[1] if placement == "node" else None
    identity = tuple(range(size))

    def cost(order: tuple) -> tuple:
        queries = _traffic(q[list(order)], nodes)
        bank = _traffic(_owner_union(order, starts, width, keys, ends), nodes) if prefix_keys else (0,) * 6
        return tuple(value for pair in zip(queries, bank) for value in pair)

    base = cost(identity)
    # An overlap larger than the original maximum peer transfer must stay local.
    remote = q.copy()
    np.fill_diagonal(remote, 0)
    large = q > remote.max()
    allowed = (q >= q.diagonal().min()) & (~large.any(axis=1, keepdims=True) | large)
    candidates = [_match(q, allowed)]
    if nodes is not None and nodes.max():
        same_host = q @ (nodes[:, None] == nodes[None, :])
        candidates.append(_match(same_host * (starts[-1] + 1) + q, allowed))
    best, result = base, ()
    for order in dict.fromkeys(candidates):
        if order == identity:
            continue
        trial = cost(order)
        if trial < best and all(after <= before for after, before in zip(trial, base)):
            best, result = trial, order
    return result
