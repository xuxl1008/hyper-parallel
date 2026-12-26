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
"""Choose whole-document permutations in a CPU collator before CP sharding."""
from collections.abc import Sequence
from itertools import islice
from typing import NamedTuple


class BoundaryCost(NamedTuple):
    """Rank and host crossings ordered by placement preference."""

    host_edges: int
    depth: int
    through: int
    rank_edges: int
    weighted_depth: int


def _cost(lengths, order, shard, host):
    start = hosts = hops = depth = through = weighted = 0
    for index in order:
        end = start + lengths[index]
        edges = (end - 1) // shard - start // shard
        cross = (end - 1) // host - start // host
        hosts += cross
        hops += edges
        depth = max(depth, edges)
        through += max(0, edges - 1)
        # The extra cost of crossing a host is only a placement heuristic.
        weighted = max(weighted, edges + 3 * cross)
        start = end
    return BoundaryCost(hosts, depth, through, hops, weighted)


def _exact_fill(ids, lengths, target):
    # Store the attainable lengths at each step so backtracking finds one subset.
    # Bound the bitset for very large shards and fall back to stable placement.
    if target > 131072 or sum(lengths[i] for i in ids) < target:
        return ()
    mask = (1 << (target + 1)) - 1
    reachable = 1
    previous = []
    for index in ids:
        size = lengths[index]
        if size > target:
            continue
        previous.append((index, reachable))
        reachable |= (reachable << size) & mask
        if reachable >> target:
            take = []
            for doc, before in reversed(previous):
                if not (before >> target) & 1:
                    take.append(doc)
                    target -= lengths[doc]
            return tuple(reversed(take))
    return ()


def _pack(lengths, ids, width, lookahead, long_first=False, *, start=0):
    if long_first:
        ids = sorted(ids, key=lambda i: -lengths[i] if lengths[i] > width else 0)
    remaining = dict.fromkeys(ids)
    total = start
    output = []
    while remaining:
        target = width - total % width
        first = next(iter(remaining))
        candidates = tuple(islice(remaining, lookahead))
        if long_first and lengths[first] > width and target < width:
            candidates = tuple(islice((i for i in remaining if lengths[i] <= target), lookahead))
        if lengths[first] >= width and target == width:
            selected = (first,)
        else:
            selected = _exact_fill(candidates, lengths, target) or (first,)
        for index in selected:
            del remaining[index]
            total += lengths[index]
            output.append(index)
    return tuple(output)


def _best(lengths, original, trials, shard, host):
    best = original
    base = score = _cost(lengths, original, shard, host)
    if not score.rank_edges:
        return best
    for trial in trials:
        cost = _cost(lengths, trial, shard, host)
        if cost < score and all(x <= y for x, y in zip(cost, base)):
            best, score = trial, cost
            if not score.rank_edges:
                break
    return best


def _rank_order(lengths, order, shard, host):
    trials = (_pack(lengths, order, shard, 144, long_first) for long_first in (False, True))
    return _best(lengths, order, trials, shard, host)


def _within_hosts(lengths, order, shard, host):
    # Preserve exact host boundaries. An indivisible long sample can leave
    # several consecutive hosts in one interval.
    output = []
    pending = []
    total = 0
    for index in order:
        pending.append(index)
        total += lengths[index]
        if total % host == 0:
            output.extend(_rank_order(lengths, tuple(pending), shard, host))
            pending.clear()
    return tuple(output)


def _trials(lengths, original, shard, host):
    yield _rank_order(lengths, original, shard, host)
    if not _cost(lengths, original, shard, host).host_edges:
        return
    for ids in (original, original[::-1], sorted(original, key=lambda i: lengths[i] <= host)):
        nodes = _pack(lengths, ids, host, 96)
        yield nodes
        yield _within_hosts(lengths, nodes, shard, host)


def plan_document_order(lengths: Sequence[int], *, tokens_per_rank: int, ranks_per_host: int) -> tuple[int, ...]:
    """Choose a deterministic order for one packed CPU batch.

    Args:
        lengths: Positive lengths of independent, already supervised documents.
            Exclude padding and fragments that depend on another window.
        tokens_per_rank: Physical shard length for Ulysses degree one.
        ranks_per_host: Number of consecutive ranks in one host group.

    Returns:
        Indices for reorder_packed_window, with stable identity on a tie.
    """
    lengths = tuple(lengths)
    values = (*lengths, tokens_per_rank, ranks_per_host)
    if not lengths or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in values):
        raise ValueError("Document lengths, tokens per rank and ranks per host must be positive integers")
    host = tokens_per_rank * ranks_per_host
    if sum(lengths) % host:
        raise ValueError("Use a complete global row with equal shards and complete hosts")
    original = tuple(range(len(lengths)))
    return _best(lengths, original, _trials(lengths, original, tokens_per_rank, host), tokens_per_rank, host)


def _load_bounds(lengths, order, shard, ranks):
    """Count the busiest shard including independent padding at physical boundaries."""
    pieces, tiles = [0] * ranks, [0] * ranks
    triangular = offset = 0
    for i in order:
        end = offset + lengths[i]
        distance = (end - 1) // shard - offset // shard
        triangular += distance * (distance + 1) // 2
        while offset < end:
            rank = offset // shard
            stop = min((rank + 1) * shard, end)
            pieces[rank] += 1
            tiles[rank] += (stop - offset + 63) // 64
            offset = stop
    while offset < ranks * shard:
        rank = offset // shard
        pieces[rank] += 1
        tiles[rank] += (shard - offset % shard + 63) // 64
        offset = (rank + 1) * shard
    return max(pieces), max(tiles), triangular


def plan_guarded_order(lengths: Sequence[int], *, tokens_per_rank: int, ranks: int,
                       eliminate_only: bool = False) -> tuple[int, ...]:
    """Choose an order for independent complete documents before single-host CP padding.

    Args:
        lengths: Real document lengths. Every example must be independently supervised.
        tokens_per_rank: Physical shard length, assuming Ulysses degree one.
        ranks: Number of ranks in the fixed-width packed row.
        eliminate_only: Require removal of all state edges or of the last through
            rank. A shorter chain alone may leave the slowest full scan unchanged.

    Returns:
        Stable permutation. Pad the unused suffix independently at physical rank cuts.
    """
    lengths = tuple(lengths)
    if not isinstance(eliminate_only, bool):
        raise ValueError("eliminate_only must be a boolean")
    if (not lengths or any(type(i) is not int or i <= 0 for i in (*lengths, tokens_per_rank, ranks))
            or sum(lengths) > tokens_per_rank * ranks):
        raise ValueError("Expected positive whole document lengths no larger in total than the packed row")
    order = tuple(range(len(lengths)))
    total = tokens_per_rank * ranks

    def score(candidate):
        cost = _cost(lengths, candidate, tokens_per_rank, total)
        return cost.depth, cost.through, cost.rank_edges

    best = base = score(order)
    max_depth = min(1, base[0] - 1) if eliminate_only else base[0]
    # Even perfectly aligned, one document needs ceil(length / shard) ranks.
    if not base[0] or max(lengths) > (max_depth + 1) * tokens_per_rank:
        return order
    bounds = _load_bounds(lengths, order, tokens_per_rank, ranks)
    chosen = order
    starts = sorted(order, key=lambda i: -lengths[i])[:8]
    candidates = [order[i:] + order[:i] for i in starts if i]
    candidates.extend(_pack(lengths, order, tokens_per_rank, 144, flag) for flag in (False, True))
    for permutation in candidates:
        value = score(permutation)
        if value >= best or value[0] > max_depth or any(a > b for a, b in zip(value, base)):
            continue
        load = _load_bounds(lengths, permutation, tokens_per_rank, ranks)
        if all(a <= b for a, b in zip(load, bounds)):
            best, chosen = value, permutation
            if not best[0]:
                break
    return chosen
