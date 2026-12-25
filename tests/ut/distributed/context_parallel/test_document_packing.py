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
"""Verify deterministic CPU packing and the per-invocation packed state protocol."""
from itertools import accumulate
import random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from examples.torch.kda_cp.document_packing import plan_document_order, plan_guarded_order
from examples.torch.kda_cp.packing import reorder_packed_window
from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_kimi_delta_attention as kda
from hyper_parallel.components.modules.attention.kimi_delta_attention.document_exchange import packed_state_route
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedDocumentInfo, PackedSequenceInfo,
)


def _crossings(sizes, width):
    offsets = tuple(accumulate(sizes, initial=0))
    return [(end - 1) // width - start // width for start, end in zip(offsets, offsets[1:])]


def _score(sizes):
    ranks, hosts = _crossings(sizes, 16), _crossings(sizes, 64)
    return (sum(hosts), max(ranks), sum(ranks), sum(max(0, r - 1) for r in ranks),
            max(r + 3 * h for r, h in zip(ranks, hosts)))


class TestDocumentPacking(TestCase):
    """Check pre-shard sample placement independently of the compute backend."""

    def test_reversible(self):
        """Move already shifted supervision with the samples and undo the permutation."""
        sizes = (6, 6, 10, 10, 16, 16, 32, 32)
        ids = plan_document_order(sizes, tokens_per_rank=16, ranks_per_host=4)
        self.assertLess(_score([sizes[j] for j in ids])[2], _score(sizes)[2])
        points = torch.tensor(tuple(accumulate(sizes, initial=0)), dtype=torch.int32)
        tokens = torch.arange(sum(sizes)).unsqueeze(0)
        loss = torch.ones_like(tokens, dtype=torch.bool)
        loss[:, points[1:] - 1] = False
        labels = (tokens + 1).masked_fill(~loss, -100)
        batch = dict(input_ids=tokens, cu_seq_lens=points, labels=labels, shift_labels=labels.clone(),
                     position_ids=torch.cat([torch.arange(n) for n in sizes])[None, :],
                     token_valid_mask=torch.ones_like(loss), loss_mask=loss)
        moved = reorder_packed_window(batch, ids)
        self.assertTrue(torch.all(moved["labels"][:, moved["cu_seq_lens"][1:] - 1] == -100))
        restored = reorder_packed_window(moved, tuple(ids.index(i) for i in range(len(ids))))
        for key, value in batch.items():
            torch.testing.assert_close(restored[key], value)

    def test_cost_guard_and_ties(self):
        """Compare every tracked boundary count on adversarial and random layouts."""
        rng = random.Random(1221)
        for size in (4, 8, 16):
            for _ in range(60):
                ends = sorted(rng.sample(range(1, 16 * size), rng.randint(0, 28))) + [16 * size]
                original = [b - a for a, b in zip([0] + ends, ends)]
                ids = plan_document_order(original, tokens_per_rank=16, ranks_per_host=4)
                trial = [original[j] for j in ids]
                self.assertEqual(sorted(ids), list(range(len(ids))))
                self.assertEqual(ids, plan_document_order(original, tokens_per_rank=16, ranks_per_host=4))
                for after, before in zip(_score(trial), _score(original)):
                    self.assertLessEqual(after, before)
                if _score(trial) == _score(original):
                    self.assertEqual(ids, tuple(range(len(ids))))

    def test_eliminate_only(self):
        """Require a local row or removal of the final interior state, including partial rows."""
        for lengths, expected in [((1, 1, 7), 0), ((1, 1, 15), 1), ((1, 8, 9), 1), ((1, 1, 23), 3)]:
            order = plan_guarded_order(lengths, tokens_per_rank=8, ranks=4, eliminate_only=True)
            self.assertEqual(sorted(order), [0, 1, 2])
            self.assertEqual(max(_crossings([lengths[i] for i in order], 8)), expected)
            if expected == max(_crossings(lengths, 8)):
                self.assertEqual(order, (0, 1, 2))
        with self.assertRaises(ValueError):
            plan_guarded_order([33], tokens_per_rank=8, ranks=4)

    def test_bad_rows(self):
        """Reject partial hosts, invalid sequence lengths and booleans."""
        for lengths in ((), (32, 0, 32), (16, 17), (True, 63), (-1, 65), (64.0,)):
            with self.assertRaises(ValueError):
                plan_document_order(lengths, tokens_per_rank=16, ranks_per_host=4)


class TestPackedRouting(TestCase):
    """Every rank uses the same global decision and immutable RD resources."""

    def test_route(self):
        """Exercise all methods and force inter-host fallbacks."""
        for points, group, method in (
                ((0, 4, 8, 12, 16), 4, "local"),
                ((0, 8, 12, 16), 4, "neighbor"),
                ((0, 8, 16), 4, "sparse"),
                ((0, 8, 16), 2, "neighbor"),
                ((0, 16), 4, "sparse"),
                ((0, 16), 2, "direct_rd"),
                ((0, 32), 8, "direct_rd")):
            self.assertEqual(packed_state_route(PackedDocumentInfo(points), 4, group), method)
        for length, group in ((3, 4), (4, 3), (4, 0), (True, 1), (4, True)):
            with self.assertRaises(ValueError):
                packed_state_route(PackedDocumentInfo((0, 16)), length, group)

    def test_per_call_no_rebinding(self):
        """Alternate dense, independent, neighbor and sparse windows on a single layer."""
        rd = Mock(spec=kda.KDAStateDirectRD)
        net = SimpleNamespace(state_size=4, state_cp=rd, state_mesh=object(), cp_rank=1, backend="ascendc",
                              local_state_mode="single", local_segments=2, cache_segment_boundary=False,
                              reuse_cp_state_on_recompute=True, _cp_entry_key=object(), p2p_head_chunks=1,
                              num_v_heads=96, ulysses_size=1, lower_bound=-5., run_local_core=Mock(return_value=7))
        bind = kda.CPKimiDeltaAttentionModule.bind_direct_rd
        run = kda.CPKimiDeltaAttentionModule._run_state_backend
        for size in (0, True, 3):
            with self.assertRaises(ValueError):
                bind(net, document_routing=True, packed_host_size=size)
        with patch.object(kda.dist, "get_process_group_ranks", return_value=[0, 1, 2, 3]):
            with self.assertRaisesRegex(ValueError, "host boundaries"):
                bind(net, document_routing=True, packed_host_size=2, shard_group=object())
        rd.configure.assert_not_called()
        bind(net, document_routing=True, packed_host_size=4)
        inputs = (torch.zeros(1, 4, 96, 128),) * 5
        params = (torch.zeros(96), torch.zeros(96 * 128))
        with patch.object(kda, "ascendc_state_kda") as call:
            for points, expected in ((None, rd), ((0, 8, 16), "sparse"), ((0, 8, 12, 16), "neighbor"), (None, rd)):
                info = None if points is None else PackedSequenceInfo(points, 4, 8)
                run(net, inputs, info, *params)
                selected = call.call_args.kwargs["state_cp"]
                if expected is rd:
                    self.assertIs(selected, rd)
                else:
                    self.assertEqual(selected.method, expected)
                self.assertIs(net.state_cp, rd)
            self.assertEqual(run(net, inputs, PackedSequenceInfo((0, 4, 8, 12, 16), 4, 8), *params), 7)
            with self.assertRaises(ValueError):
                run(net, inputs, PackedSequenceInfo((0, 4, 8, 12, 16), 0, 4), *params)
            bind(net, document_routing=True)
            run(net, inputs, PackedSequenceInfo((0, 8, 16), 4, 8), *params)
            self.assertIs(call.call_args.kwargs["state_cp"], rd)
        self.assertEqual(rd.configure.call_count, 2)
