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
"""Plan a bounded whole-document permutation in a CPU bin before CP sharding."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

from examples.torch.kda_cp.document_packing import _pack
from hyper_parallel.data.distributed.indexed_text import pack_indexed_text_samples, split_packed_text_sample


class _Traffic(NamedTuple):
    host_edges: int
    remote_forward: int
    remote_backward: int
    through: int
    edges: int
    sparse_pairs: int
    rd_units: int


@dataclass
class _Profile:
    """Per-row peak loads and additive traffic in state-size units."""

    pieces: list[int]
    tiles: list[int]
    traffic: _Traffic = _Traffic(0, 0, 0, 0, 0, 0, 0)
    hops: int = 0
    tail: int = 0
    head: int = 0

    def add_crossing(self, start, end, shard, width):
        first, last = start // shard, (end - 1) // shard
        distance = last - first
        forward, backward, total = _scan_units(first, last, width)
        cost = self.traffic
        self.traffic = _Traffic(
            cost.host_edges + last // width - first // width,
            cost.remote_forward + forward,
            cost.remote_backward + backward,
            cost.through + distance - 1,
            cost.edges + distance,
            cost.sparse_pairs + distance * (distance + 1) // 2,
            cost.rd_units + total,
        )
        self.hops = max(self.hops, distance)
        self.tail = max(self.tail, (first + 1) * shard - start if distance == 1 else shard)
        self.head = max(self.head, end - last * shard if distance == 1 else shard)

    @property
    def priority(self) -> tuple[int, ...]:
        """Use the larger of the two remote volumes when comparing placements."""
        cost = self.traffic
        return cost.host_edges, max(cost.remote_forward, cost.remote_backward), self.hops, cost.through, cost.edges


def _scan_units(first, last, ranks_per_host):
    # At distance d the first d sources already cover the start of the document.
    # In reverse the last d destinations play that role. A matrix costs one extra state.
    forward = backward = total = 0
    distance = 1
    while first + distance <= last:
        for src in range(first, last - distance + 1):
            dst = src + distance
            units = 1 + int(src - first >= distance)
            total += units
            if src // ranks_per_host != dst // ranks_per_host:
                forward += units
                backward += 1 + int(last - dst >= distance)
        distance *= 2
    return forward, backward, total


def _measure(lengths, order, start, shard, width, ranks, *, pad=False):
    profile = _Profile([0] * ranks, [0] * ranks)
    for index in order:
        end = start + lengths[index]
        if start // shard != (end - 1) // shard:
            profile.add_crossing(start, end, shard, width)
        while start < end:
            rank = start // shard
            stop = min((rank + 1) * shard, end)
            profile.pieces[rank] += 1
            profile.tiles[rank] += (stop - start + 63) // 64
            start = stop
    if pad:
        for rank in range(start // shard, ranks):
            profile.pieces[rank] += 1
            profile.tiles[rank] += (shard - start % shard + 63) // 64
            start = (rank + 1) * shard
    return profile


class _RowBudget:
    """Account for blocks and final padding sharing the same physical rank."""

    def __init__(self, baseline):
        self.baseline = baseline
        self.max_pieces = max(baseline.pieces)
        self.max_tiles = max(baseline.tiles)
        self.pieces = baseline.pieces.copy()
        self.tiles = baseline.tiles.copy()
        self.saved = [0] * len(baseline.traffic)

    def fits(self, before, after, active):
        if (after.hops > self.baseline.hops or after.tail > self.baseline.tail
                or after.head > self.baseline.head):
            return False
        if any(new > old + credit for new, old, credit in zip(after.traffic, before.traffic, self.saved)):
            return False
        return all(self.pieces[r] - before.pieces[r] + after.pieces[r] <= self.max_pieces
                   and self.tiles[r] - before.tiles[r] + after.tiles[r] <= self.max_tiles for r in active)

    def update(self, before, after, active):
        for rank in active:
            self.pieces[rank] += after.pieces[rank] - before.pieces[rank]
            self.tiles[rank] += after.tiles[rank] - before.tiles[rank]
        for index, (old, new) in enumerate(zip(before.traffic, after.traffic)):
            self.saved[index] += old - new


def _best_block(lengths, block, start, shard, width, ranks, budget):
    end = start + sum(lengths[i] for i in block)
    active = range(start // shard, (end - 1) // shard + 1)
    original = best = _measure(lengths, block, start, shard, width, ranks)
    chosen = block
    for target in ((shard, shard * width) if original.traffic.host_edges and width > 1 else (shard,)):
        if not best.traffic.edges:
            break
        for source in (block, block[::-1]):
            order = _pack(lengths, source, target, len(block), start=start)
            trial = _measure(lengths, order, start, shard, width, ranks)
            if trial.priority < best.priority and budget.fits(original, trial, active):
                chosen, best = order, trial
    budget.update(original, best, active)
    return chosen, end


def plan_block_order(lengths: Sequence[int], *, tokens_per_rank: int, ranks: int, ranks_per_host: int,
                     block_size: int = 128) -> tuple[int, ...]:
    """Reorder whole documents within one preselected CPU row, including a partially filled row.

    Args:
        lengths: Sizes of independent, supervised documents, excluding the padding suffix.
        tokens_per_rank: Equal physical shard length at Ulysses degree one.
        ranks: Number of contiguous state ranks in the row.
        ranks_per_host: Consecutive state ranks per host, dividing ranks.
        block_size: Maximum number of documents in each disjoint search block, at most 256.

    Returns:
        Indices in packing order. No document can move outside its original block.
    """
    lengths = tuple(lengths)
    values = (*lengths, tokens_per_rank, ranks, ranks_per_host, block_size)
    if not lengths or any(type(value) is not int or value < 1 for value in values):
        raise ValueError("Document lengths, dimensions and block size must be positive integers")
    if ranks % ranks_per_host or block_size > 256 or sum(lengths) > tokens_per_rank * ranks:
        raise ValueError("Expected complete hosts, block_size <= 256 and a row fitting the physical capacity")
    indices = tuple(range(len(lengths)))
    baseline = _measure(lengths, indices, 0, tokens_per_rank, ranks_per_host, ranks, pad=True)
    if not baseline.traffic.edges or block_size == 1:
        return indices
    budget = _RowBudget(baseline)
    output = []
    start = 0
    for offset in range(0, len(indices), block_size):
        block = indices[offset:offset + block_size]
        chosen, start = _best_block(lengths, block, start, tokens_per_rank, ranks_per_host, ranks, budget)
        output.extend(chosen)
    return tuple(output)


def _check_fields(sample, expected):
    if not isinstance(sample, Mapping) or set(sample) != expected:
        raise ValueError(f"Expected exactly the fields {sorted(expected)}")
    for tensor in sample.values():
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu" or tensor.ndim != 1
                or tensor.dtype not in (torch.int32, torch.int64) or tensor.numel() == 0):
            raise ValueError("Expected nonempty one-dimensional CPU integer tensors")


@dataclass(frozen=True)
class BlockTextPacker:
    """Opt-in split and pack callbacks for independent text with a dedicated PAD ID.

    Args:
        ranks: Number of state ranks in the fixed-width row at Ulysses degree one.
        ranks_per_host: Number of consecutive ranks sharing a host.
        pad_token_id: Dedicated nonnegative source and destination padding ID.
        block_size: Maximum document count for each search block.
    """

    ranks: int
    ranks_per_host: int
    pad_token_id: int
    block_size: int = 128

    def __post_init__(self) -> None:
        if type(self.pad_token_id) is not int or self.pad_token_id < 0:
            raise ValueError("A dedicated nonnegative pad_token_id is required")

    def split(self, sample: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], ...]:
        """Split an independent pre-shifted text record at its explicit document boundaries."""
        _check_fields(sample, {"input_ids", "labels", "cu_seq_lens"})
        return split_packed_text_sample(sample, pad_token_id=self.pad_token_id)

    def pack(self, samples: Sequence[Mapping[str, torch.Tensor]], seq_len: int) -> dict[str, torch.Tensor]:
        """Pack one bin of complete, independently supervised CPU documents into equal shards."""
        if (type(self.ranks) is not int or self.ranks < 1 or type(seq_len) is not int
                or not 0 < seq_len <= torch.iinfo(torch.int32).max or seq_len % self.ranks):
            raise ValueError("Expected a positive int32 row length divisible by ranks")
        shard = seq_len // self.ranks
        for sample in samples:
            _check_fields(sample, {"input_ids", "labels"})
            if sample["input_ids"].shape != sample["labels"].shape or sample["labels"][-1].item() != -100:
                raise ValueError("Expected aligned labels with ignored targets at document ends")
        lengths = tuple(len(sample["input_ids"]) for sample in samples)
        order = plan_block_order(lengths, tokens_per_rank=shard, ranks=self.ranks,
                                 ranks_per_host=self.ranks_per_host, block_size=self.block_size)
        row = pack_indexed_text_samples([samples[i] for i in order], seq_len, pad_token_id=self.pad_token_id)
        end = sum(lengths)
        if end < seq_len:
            # The loss-masked suffix has no state dependency between ranks.
            offsets = row["cu_seq_lens"]
            cuts = list(range((end // shard + 1) * shard, seq_len + 1, shard))
            row["cu_seq_lens"] = torch.cat((offsets[:-1], offsets.new_tensor(cuts)))
        return row
