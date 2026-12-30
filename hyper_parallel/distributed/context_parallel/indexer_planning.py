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
"""Optional host-only workload screening and placement for a CSA2 microbatch."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

from hyper_parallel.distributed.context_parallel.compressed_document import (
    compressed_document_offsets, compressed_owner_offsets,
)
from hyper_parallel.distributed.context_parallel.index_key_dispatch import _requested_prefixes
from hyper_parallel.distributed.context_parallel.indexer_balance import (
    _group_work, _merge_tasks, _task_work, _work_prefix, indexer_task_plan,
)


@dataclass(frozen=True)
class IndexerDecision:
    """Rank-independent peak pair counts and the decision for one compression ratio.

    The ideal bound can reject before a concrete candidate exists. A permutation
    lists logical workers in physical CP rank order. Empty denotes identity.
    """

    owner_peak: int
    ideal_peak: int
    candidate_peak: int | None
    final_peak: int | None
    enabled: bool
    swaps: int = 0
    permutation: tuple[int, ...] = ()


def _contiguous_work(lengths: tuple[int, ...], size: int, ratio: int) -> list[int]:
    """Intersect equal shards with documents, restarting causal counts per document."""
    width = sum(lengths) // size
    loads = [0] * size
    offset = 0
    for length in lengths:
        start = 0
        while start < length:
            rank = (offset + start) // width
            end = min(length, (rank + 1) * width - offset)
            loads[rank] += _work_prefix(end, ratio) - _work_prefix(start, ratio)
            start = end
        offset += length
    return loads


def _zigzag_work(lengths: tuple[int, ...], size: int, ratio: int) -> list[int]:
    """Count r1/r2 pairs exactly without expanding documents across ranks."""
    paired = 0
    pool = []
    for length in lengths:
        chunk, remainder = divmod(length, 2 * size)
        # Mirrored one-based positions sum to this odd integer. For r2
        # exactly one member is odd, so floor division distributes over the sum.
        paired += chunk * ((length + remainder + 1) // ratio)
        if remainder:
            pool.append(remainder)
    return [paired + work for work in _contiguous_work(tuple(pool), size, ratio)]


def _by_length(right: tuple, ratio: int, locked: set[int]) -> dict:
    """Index the lighter worker's eligible intervals by length and cost."""
    candidates = defaultdict(list)
    for task in right:
        if task.document not in locked:
            candidates[task.length].append((_task_work(task, ratio), task))
    for items in candidates.values():
        items.sort()
    return candidates


def _exchange(left: tuple, right: tuple, gap: int, ratio: int, locked: set[int]) -> tuple | None:
    """Find one equal-length exchange closest to removing half the load gap."""
    candidates = _by_length(right, ratio, locked)
    best = None
    for task in left:
        items = candidates.get(task.length)
        if not items or task.document in locked:
            continue
        work = _task_work(task, ratio)
        pivot = bisect_left(items, (work - gap // 2,))
        for other_work, other in items[max(0, pivot - 1):pivot + 1]:
            moved = work - other_work
            choice = (abs(gap - 2 * moved), task, other)
            if 0 < moved < gap and (best is None or choice < best):
                best = choice
    if best is None:
        return None
    _, first, second = best
    return (_merge_tasks([second if t == first else t for t in left]),
            _merge_tasks([first if t == second else t for t in right]))


def _refine(groups: tuple, loads: tuple, ratio: int, locked: set[int]) -> tuple:
    """Pair heavy and light workers once. Preserve hybrid pairs and real row counts."""
    order = sorted(range(len(groups)), key=loads.__getitem__)
    result = list(groups)
    swaps = 0
    for index in range(len(order) // 2):
        light, heavy = order[index], order[-1 - index]
        gap = loads[heavy] - loads[light]
        if gap < 2:
            break
        pair = _exchange(groups[heavy], groups[light], gap, ratio, locked)
        if pair is not None:
            result[heavy], result[light] = pair
            swaps += 1
    return tuple(result), swaps


def _query_rows(groups: tuple, boundaries: tuple) -> list[list[int]]:
    """Count logical worker by original owner, including locally retained rows."""
    size = len(groups)
    width = boundaries[-1] // size
    rows = [[0] * size for _ in groups]
    for row, group in zip(rows, groups):
        for task in group:
            start = boundaries[task.document] + task.start
            end = start + task.length
            while start < end:
                owner = start // width
                stop = min(end, (owner + 1) * width)
                row[owner] += stop - start
                start = stop
    return rows


def _key_rows(groups: tuple, boundaries: tuple, ratio: int) -> list[list[int]]:
    """Reuse the dispatch intersections so only the owner/worker prefix union is charged."""
    width = boundaries[-1] // len(groups)
    owners = compressed_owner_offsets(boundaries, ratio, width)
    keys = compressed_document_offsets(boundaries, ratio)
    result = [[0] * len(groups) for _ in groups]
    for dst, tasks in enumerate(groups):
        requests = _requested_prefixes(boundaries, keys, width, owners[dst + 1], tasks, dst, ratio)
        for start, end in requests:
            for src in range(bisect_right(owners, start) - 1, bisect_left(owners, end)):
                if src != dst:
                    result[src][dst] += min(end, owners[src + 1]) - max(start, owners[src])
    return result


def _traffic(rows: list[list[int]], nodes: tuple[int, ...]) -> tuple:
    """Bound total, busiest endpoint and largest directed transfer at both levels."""
    sent, received = [0] * len(rows), [0] * len(rows)
    links = defaultdict(int)
    peak = 0
    for src, row in enumerate(rows):
        for dst, count in enumerate(row):
            if src == dst or not count:
                continue
            sent[src] += count
            received[dst] += count
            peak = max(peak, count)
            if nodes and nodes[src] != nodes[dst]:
                links[nodes[src], nodes[dst]] += count
    outgoing, incoming = defaultdict(int), defaultdict(int)
    for (src, dst), count in links.items():
        outgoing[src] += count
        incoming[dst] += count
    return (max((*outgoing.values(), *incoming.values()), default=0), sum(links.values()),
            max(links.values(), default=0), max(sent + received), sum(sent), peak)


def _match(weights: list[list[int]]) -> tuple[int, ...]:
    """Maximum-weight bipartite assignment with exact integer costs and stable column ties.

    Use the shortest augmenting path form of the Hungarian algorithm. Slot
    zero is the artificial starting column for each new worker. Fixed scan
    order is important because ranks plan independently without a broadcast.
    """
    size = len(weights)
    worker = [0] * (size + 1)
    row_price = [0] * (size + 1)
    col_price = [0] * (size + 1)
    parent = [0] * (size + 1)
    for root in range(1, size + 1):
        worker[0] = root
        free = [True] * (size + 1)
        distance = [float("inf")] * (size + 1)
        col = 0
        while worker[col]:
            free[col] = False
            row = worker[col]
            next_col = 0
            for dst in range(1, size + 1):
                if free[dst]:
                    cost = -weights[row - 1][dst - 1] - row_price[row] - col_price[dst]
                    if cost < distance[dst]:
                        distance[dst], parent[dst] = cost, col
                    # End an augmenting path immediately on an equally good unused rank.
                    if (distance[dst] < distance[next_col]
                            or (distance[dst] == distance[next_col] and worker[next_col] and not worker[dst])):
                        next_col = dst
            delta = distance[next_col]
            for dst in range(size + 1):
                if free[dst]:
                    distance[dst] -= delta
                else:
                    row_price[worker[dst]] += delta
                    col_price[dst] -= delta
            col = next_col
        while col:
            worker[col] = worker[parent[col]]
            col = parent[col]
    return tuple(i - 1 for i in worker[1:])


def _placement_scores(rows: list[list[int]], nodes: tuple[int, ...], caps: tuple) -> tuple:
    """Encode local and node affinities, excluding edges over either traffic cap."""
    width = sum(rows[0])
    minimum, link = width - caps[3], caps[5]
    # One more in-node row outweighs every possible change to self-owned rows.
    scale = width * len(rows) + 1
    forbidden = -scale * (scale + 1)
    rank_scores, node_scores = [], []
    for row in rows:
        hosts = defaultdict(int)
        for node, count in zip(nodes, row):
            hosts[node] += count
        required = [i for i, count in enumerate(row) if count > link]
        if len(required) > 1:
            return [], []
        allowed = [count >= minimum and (not required or required[0] == i) for i, count in enumerate(row)]
        rank_scores.append([v if ok else forbidden for v, ok in zip(row, allowed)])
        node_scores.append([scale * hosts[n] + v if ok else forbidden for n, v, ok in zip(nodes, row, allowed)])
    return rank_scores, node_scores


def _placements(rows: list[list[int]], nodes: tuple[int, ...], caps: tuple) -> tuple:
    """Maximize retained rows within rank and directed-link caps, then try node affinity."""
    rank_scores, node_scores = _placement_scores(rows, nodes, caps)
    if not rank_scores:
        return ()
    orders = [_match(rank_scores)]
    if len(set(nodes)) > 1:
        orders.append(_match(node_scores))
    return tuple(order for order in dict.fromkeys(orders) if order != tuple(range(len(rows)))
                 and all(rank_scores[worker][rank] >= 0 for rank, worker in enumerate(order)))


def _cost(groups: tuple, rows: list, boundaries: tuple, ratio: int, nodes: tuple, prefix: bool) -> tuple:
    """Measure peak work, remote traffic and packing pressure in their own units."""
    segments = [len(group) for group in groups]
    visible = [sum(task.end // ratio for task in group) for group in groups]
    keys = _traffic(_key_rows(groups, boundaries, ratio), nodes) if prefix else ()
    return (max(_group_work(group, ratio) for group in groups), *_traffic(rows, nodes), *keys,
            max(segments), sum(segments), max(visible), sum(visible))


def _alternatives(groups: tuple, lengths: tuple, ratio: int, threshold: int | None, refine: bool) -> list:
    """Always retain the original worker groups for placement and fallback."""
    alternatives = [(groups, 0)]
    if refine:
        locked = {i for i, n in enumerate(lengths) if threshold and n >= max(2 * len(groups), threshold)}
        loads = tuple(_group_work(group, ratio) for group in groups)
        updated, swaps = _refine(groups, loads, ratio, locked)
        if swaps:
            alternatives.append((updated, swaps))
    return alternatives


def _improve(groups: tuple, lengths: tuple, ratio: int, threshold: int | None, refine: bool,
             nodes: tuple, prefix: bool) -> tuple:
    """Consider refinement, placement, and their combination against the same baseline."""
    boundaries = (0, *accumulate(lengths))
    base_rows = _query_rows(groups, boundaries)
    baseline = _cost(groups, base_rows, boundaries, ratio, nodes, prefix)
    best = baseline, groups, 0, ()
    for current, swaps in _alternatives(groups, lengths, ratio, threshold, refine):
        rows = _query_rows(current, boundaries) if swaps else base_rows
        orders = _placements(rows, nodes, baseline[1:7]) if nodes else ()
        if swaps:
            orders = ((), *orders)
        for order in orders:
            assigned = tuple(current[i] for i in order) if order else current
            demand = [rows[i] for i in order] if order else rows
            cost = _cost(assigned, demand, boundaries, ratio, nodes, prefix)
            if cost < best[0] and all(x <= y for x, y in zip(cost, baseline)):
                best = cost, assigned, swaps, order
    return best[1:]


def _validate_inputs(lengths: tuple, size: int, ratio: int, mode: str, refine: bool, nodes: tuple) -> None:
    """Reject layouts for which the work bounds or assignment costs would not apply."""
    if ratio not in (1, 2):
        raise ValueError("CSA2 screening requires compression ratio 1 or 2")
    if size < 1 or not lengths or min(lengths) < 1 or sum(lengths) % size:
        raise ValueError("CSA2 screening requires positive documents and equal query partitions")
    if nodes and len(nodes) != size:
        raise ValueError("Node labels must be in CP rank order")
    if refine and mode not in ("greedy", "hybrid"):
        raise ValueError("Only greedy and hybrid allow interval refinement")


@lru_cache(maxsize=32)
def plan_indexer(lengths: tuple[int, ...], size: int, ratio: int, mode: str, block_size: int | None,
                 threshold: int | None, budget: int | None, refine: bool, nodes: tuple[int, ...],
                 prefix: bool) -> tuple[IndexerDecision, tuple | None]:
    """Select a layout using only validated, globally identical host metadata.

    Args:
        lengths: Natural document lengths in global order.
        size: Number of equal query shards.
        ratio: Compression ratio, one or two.
        mode: Explicit candidate layout.
        block_size: Resolved greedy block size, if applicable.
        threshold: Hybrid minimum document length.
        budget: Required reduction in peak pairs per local query, or None to force the candidate.
        refine: Allow swaps of equal-length intervals outside paired documents.
        nodes: Physical node labels in CP order, empty to preserve group order.
        prefix: Charge the exact Index K prefix union when using variable splits.

    Returns:
        Decision and optional replacement tasks. Unchanged layouts keep their specialized routes.
    """
    _validate_inputs(lengths, size, ratio, mode, refine, nodes)
    owner = _contiguous_work(lengths, size, ratio)
    peak = max(owner)
    ideal = (sum(owner) + size - 1) // size
    limit = None if budget is None else peak - budget * (sum(lengths) // size)
    if limit is not None and ideal >= limit:
        return IndexerDecision(peak, ideal, None, None, False), None

    tasks = None
    if mode == "zigzag":
        before = max(_zigzag_work(lengths, size, ratio))
    else:
        tasks = indexer_task_plan(lengths, size, ratio, mode, block_size, threshold)
        before = max(_group_work(group, ratio) for group in tasks)

    # Placement alone cannot rescue a rejected peak. Refinement can.
    after, swaps, order = before, 0, ()
    if refine or (nodes and (limit is None or before < limit)):
        if tasks is None:
            tasks = indexer_task_plan(lengths, size, ratio, mode, block_size, threshold)
        tasks, swaps, order = _improve(tasks, lengths, ratio, threshold, refine, nodes, prefix)
        after = max(_group_work(group, ratio) for group in tasks)
    enabled = limit is None or after < limit
    decision = IndexerDecision(peak, ideal, before, after, enabled, swaps, order)
    return decision, tasks if enabled and any((swaps, order)) else None
