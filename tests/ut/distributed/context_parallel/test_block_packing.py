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
"""Check whole-document CPU placement against the actual directional Direct RD plans."""
from itertools import accumulate
from random import Random
from unittest import TestCase

import torch

from examples.torch.kda_cp.block_packing import BlockTextPacker, plan_block_order
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_recursive_doubling import build_reset_plan
from hyper_parallel.components.modules.attention.kimi_delta_attention.direct_rd import direct_steps
from hyper_parallel.data.distributed.data_constructor import PackingDataConstructor
from hyper_parallel.data.distributed.indexed_text import collate_indexed_text_sequences
from hyper_parallel.data.distributed.schema import PackingBinPlan, SampleKey


def _boundaries(sizes, shard, ranks):
    points = tuple(accumulate(sizes, initial=0))
    return points + tuple(range((points[-1] // shard + 1) * shard, ranks * shard + 1, shard))


def _scan(points, shard, ranks, width):
    total = remote = 0
    for rank in range(ranks):
        for step in direct_steps(points, shard, rank):
            if step.destination is not None:
                units = 1 if step.send_state else 2
                total += units
                if rank // width != step.destination // width:
                    remote += units
    return total, remote


def _cost(sizes, shard, ranks, width):
    offsets = _boundaries(sizes, shard, ranks)
    reverse = tuple(ranks * shard - end for end in reversed(offsets))
    pairs = tuple(zip(offsets, offsets[1:]))
    hops = [(b - 1) // shard - a // shard for a, b in pairs]
    parts = [[min(b, (r + 1) * shard) - max(a, r * shard) for a, b in pairs
              if a < (r + 1) * shard and b > r * shard] for r in range(ranks)]
    return (
        max(hops), sum(hops), sum(max(0, d - 1) for d in hops), sum(d * (d + 1) // 2 for d in hops),
        sum((b - 1) // (width * shard) - a // (width * shard) for a, b in pairs),
        max(map(len, parts)), max(sum((size + 63) // 64 for size in piece) for piece in parts),
        *_scan(offsets, shard, ranks, width), *_scan(reverse, shard, ranks, width),
    )


class TestBlockPacking(TestCase):
    """Check physical rank and host boundaries on packed CPU rows."""

    def test_independent_costs_in_both_directions(self):
        """Check multi-block placements with padding, ties, uneven fragments and shared ranks."""
        rng = Random(1227)
        changes = 0
        for ranks, width in ((4, 4), (6, 2), (16, 4)):
            for _ in range(80):
                shard = rng.choice((8, 64, 129))
                used = rng.randint(1, ranks * shard)
                ends = sorted(rng.sample(range(1, used), min(used - 1, rng.randint(0, 40)))) + [used]
                sizes = [b - a for a, b in zip([0] + ends, ends)]
                block = rng.choice((1, 3, 8, 16, 128))
                params = dict(tokens_per_rank=shard, ranks=ranks, ranks_per_host=width, block_size=block)
                order = plan_block_order(sizes, **params)
                changes += order != tuple(range(len(sizes)))
                self.assertEqual(sorted(order), list(range(len(sizes))))
                self.assertEqual(order, plan_block_order(sizes, **params))
                self.assertTrue(all(i // block == j // block for i, j in enumerate(order)))
                before = _cost(sizes, shard, ranks, width)
                after = _cost([sizes[j] for j in order], shard, ranks, width)
                for new, old in zip(after, before):
                    self.assertLessEqual(new, old)
        self.assertGreater(changes, 0)

    def test_preselected_bin(self):
        """Keep every ID and pre-shifted target while breaking silent suffix dependencies."""
        packer = BlockTextPacker(ranks=4, ranks_per_host=2, pad_token_id=0)
        record = {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6, 7, 0, 0]),
            "labels": torch.tensor([2, -100, 4, -100, -100, 7, -100, -100, -100]),
            "cu_seq_lens": torch.tensor([0, 2, 5, 7, 9], dtype=torch.int32),
        }
        original = {key: tensor.clone() for key, tensor in record.items()}
        parts = packer.split(record)
        keys = tuple(SampleKey(0, i, i) for i in range(len(parts)))
        worker = PackingDataConstructor(pack_fn=packer.pack, collate_fn=collate_indexed_text_sequences, seq_len=16)
        batch = worker.construct([PackingBinPlan(keys, 7)], dict(zip(keys, parts)))
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 6, 7, 3, 4, 5] + [0] * 9])
        self.assertEqual(batch["labels"].tolist(), [[2, -100, 7, -100, 4, -100, -100] + [-100] * 9])
        self.assertEqual(batch["cu_seq_lens"].dtype, torch.int32)
        offsets = tuple(batch["cu_seq_lens"].tolist())
        self.assertEqual(offsets, (0, 2, 4, 7, 8, 12, 16))
        for direction in (False, True):
            plan = build_reset_plan(offsets, 4, 4, reverse=direction)
            for rank in range(4):
                self.assertEqual(plan.shift_peers(rank), (None, None))
        for key, tensor in original.items():
            self.assertTrue(torch.equal(record[key], tensor))

    def test_stable_cases(self):
        """Preserve ties and never invent a padding document in an already full row."""
        for sizes in ((8, 8), (1, 7, 8), (16,), (9, 7)):
            order = plan_block_order(sizes, tokens_per_rank=8, ranks=2, ranks_per_host=1)
            self.assertEqual(order, tuple(range(len(sizes))))
        packer = BlockTextPacker(2, 2, 0)
        sample = {"input_ids": torch.tensor([4, 3]), "labels": torch.tensor([3, -100])}
        full = packer.pack([sample, sample], 4)
        self.assertEqual(full["cu_seq_lens"].tolist(), [0, 2, 4])
        partial = packer.pack([sample], 8)
        self.assertEqual(partial["cu_seq_lens"].tolist(), [0, 2, 4, 8])

    def test_bad_dimensions(self):
        """Reject oversized rows, invalid topology, booleans and unbounded search."""
        for sizes in ((), (False,), (1.5,), (0, 2), (5, 12)):
            with self.assertRaises(ValueError):
                plan_block_order(sizes, tokens_per_rank=4, ranks=4, ranks_per_host=2)
        for width, cap in ((3, 4), (0, 1), (2, True), (2, 257)):
            with self.assertRaises(ValueError):
                plan_block_order([4], tokens_per_rank=4, ranks=4, ranks_per_host=width, block_size=cap)

    def test_unsafe_supervision(self):
        """Fail closed before dropping aligned fields or moving cross-document targets."""
        packer = BlockTextPacker(4, 2, 0)
        sample = {"input_ids": torch.tensor([1, 2]), "labels": torch.tensor([2, -100])}
        with self.assertRaises(ValueError):
            packer.split(dict(sample, cu_seq_lens=torch.tensor([0, 2]), loss_mask=torch.ones(2)))
        for invalid in (dict(sample, labels=torch.tensor([2, 3])), dict(sample, labels=torch.tensor([-100])),
                        dict(sample, position_ids=torch.arange(2)), dict(sample, input_ids=torch.ones(2))):
            with self.assertRaises(ValueError):
                packer.pack([invalid], 8)
        with self.assertRaises(ValueError):
            packer.pack([sample], 9)
