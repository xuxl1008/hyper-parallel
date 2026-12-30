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
"""CPU checks for CSA2 screening, local improvement and immutable physical routes."""

import unittest
from dataclasses import replace
from itertools import accumulate, permutations, product
from random import Random
from unittest.mock import patch

from hyper_parallel.distributed.context_parallel import indexer_planning as planning
from hyper_parallel.distributed.context_parallel.batch_plan import CPBatchPlanConfig, prepare_cp_batch
from hyper_parallel.distributed.context_parallel.indexer_balance import indexer_task_plan


def _expand(ranges):
    return [start + offset for start, count in ranges for offset in range(count)]


def _visible_keys(lengths, keys, ratio):
    return [set(range(keys[doc], keys[doc] + i // ratio)) for doc, n in enumerate(lengths)
            for i in range(1, n + 1)]


def _selection_rows(routes):
    """Transport original global row IDs by the actual peer splits and local bypass."""
    width = routes[0].query_count
    result = []
    for rank, route in enumerate(routes):
        received = []
        for peer, src in enumerate(routes):
            begin = sum(src.input_splits[:rank])
            count = src.input_splits[rank]
            if count != route.output_splits[peer]:
                raise ValueError("peer splits differ")
            received.extend(peer * width + i for i in _expand(src.send_ranges)[begin:begin + count])
        rows = [-1] * width
        for dst, row in zip(_expand(route.receive_ranges), received, strict=True):
            rows[dst] = row
        for dst, row in zip(_expand(route.local_target_ranges), _expand(route.local_source_ranges), strict=True):
            rows[dst] = rank * width + row
        result.append(rows)
    return result


class TestIndexerPlanning(unittest.TestCase):
    """Exercise both exact arithmetic and communication semantics on CPU."""

    def test_validate_options(self):
        """Only explicit worker candidates accept screening and placement."""
        for extra in ({"min_saved_pairs_per_query": 0}, {"indexer_node_ids": (0, 1)}, {"refine_indexer": True}):
            with self.assertRaises(ValueError):
                CPBatchPlanConfig(2, 0, **extra)
        for extra in ({"min_saved_pairs_per_query": True}, {"min_saved_pairs_per_query": -1},
                      {"refine_indexer": 1}, {"indexer_node_ids": (0,)}, {"indexer_node_ids": (False, 1)}):
            with self.assertRaises(ValueError):
                CPBatchPlanConfig(2, 0, mode="greedy", **extra)
        with self.assertRaises(ValueError):
            CPBatchPlanConfig(2, 0, mode="zigzag", refine_indexer=True)
        nodes = [0, 1]
        cfg = CPBatchPlanConfig(2, 0, mode="zigzag", indexer_node_ids=nodes)
        nodes.reverse()
        self.assertEqual(cfg.indexer_node_ids, (0, 1))

    def test_maximum_weight_and_ties(self):
        """Cross-check small assignment optima and deterministic ordering, including ties."""
        rng = Random(405)
        for size in range(1, 7):
            self.assertEqual(planning._match([[1] * size for _ in range(size)]), tuple(range(size)))
            for _ in range(8):
                scores = [[rng.randrange(-2, 7) * 10**16 + rng.randrange(3) for _ in range(size)]
                          for _ in range(size)]
                order = planning._match(scores)
                self.assertEqual(sorted(order), list(range(size)))
                best = max(sum(scores[w][r] for r, w in enumerate(perm)) for perm in permutations(range(size)))
                self.assertEqual(sum(scores[w][r] for r, w in enumerate(order)), best)
                self.assertEqual(order, planning._match(scores))

    def test_zigzag_exact_without_global_task_list(self):
        """Paired suffixes, leading remainders, odd lengths and all-short packs."""
        for size, ratio in product((1, 2, 3, 8, 64), (1, 2)):
            for docs in ((size * 34,), (1,) * size, (1, 3, 4, 9, size * 35 - 17), (size * 7, size * 6)):
                plan = indexer_task_plan(docs, size, ratio, "zigzag")
                expected = [sum(i // ratio for task in worker for i in range(task.start + 1, task.end + 1))
                            for worker in plan]
                self.assertEqual(planning._zigzag_work(docs, size, ratio), expected)
        with patch.object(planning, "indexer_task_plan", side_effect=AssertionError("expanded global tasks")):
            cfg = CPBatchPlanConfig(8, 0, mode="zigzag", min_saved_pairs_per_query=0)
            result = prepare_cp_batch((65536,), cfg)
            self.assertEqual(result.for_ratio(2).decision.candidate_peak, 134217728)
            self.assertIsNotNone(result.for_ratio(2).worker_route)

    def test_per_ratio_screen_and_ties(self):
        """A single microbatch can keep r2 contiguous and balance r1."""
        cfg = CPBatchPlanConfig(4, 0, ratios=(0, 1, 2), mode="greedy", min_saved_pairs_per_query=7680)
        result = prepare_cp_batch((32768,), cfg)
        self.assertIsNone(result.for_ratio(0).decision)
        self.assertTrue(result.for_ratio(1).decision.enabled)
        self.assertFalse(result.for_ratio(2).decision.enabled)
        self.assertIsNone(result.for_ratio(2).worker_route)
        manual = prepare_cp_batch((32768,), replace(cfg, min_saved_pairs_per_query=None))
        self.assertEqual(result.for_ratio(1).worker_route, manual.for_ratio(1).worker_route)
        with patch.object(planning, "indexer_task_plan", side_effect=AssertionError("bound not applied")):
            tie = prepare_cp_batch((32768,), replace(cfg, ratios=(2,), min_saved_pairs_per_query=6144))
            self.assertIsNone(tie.for_ratio(2).decision.candidate_peak)
            self.assertIsNone(tie.for_ratio(2).worker_route)

    def test_actual_candidate_rejected_after_bound(self):
        """The ideal bound alone cannot account for hybrid fragments."""
        cfg = CPBatchPlanConfig(8, 0, ratios=(2,), mode="hybrid", zigzag_min_length=16384,
                                min_saved_pairs_per_query=7680)
        choice = prepare_cp_batch((34936, 2790, 19726, 8084), cfg).for_ratio(2).decision
        self.assertEqual((choice.owner_peak, choice.ideal_peak, choice.final_peak), (117440512, 52586698, 54875493))
        self.assertFalse(choice.enabled)

    def test_refine_before_final_screen(self):
        """A one-pair improvement should rescue a candidate exactly on the cutoff."""
        lengths = (2, 2, 4, 11, 2, 5, 1, 5)
        for comm in ("all_gather", "all_to_all_v"):
            cfg = CPBatchPlanConfig(4, 0, ratios=(1,), mode="greedy", block_size=2, index_k_comm=comm,
                                    min_saved_pairs_per_query=1, indexer_node_ids=(0,) * 4)
            base = prepare_cp_batch(lengths, cfg).for_ratio(1)
            trial = prepare_cp_batch(lengths, replace(cfg, refine_indexer=True)).for_ratio(1)
            self.assertIsNone(base.worker_route)
            self.assertIsNotNone(trial.worker_route)
            self.assertEqual((trial.decision.owner_peak, trial.decision.candidate_peak, trial.decision.final_peak),
                             (39, 31, 30))
            self.assertEqual(trial.decision.swaps, 1)
            if comm == "all_to_all_v":
                self.assertFalse(base.index_key.balanced)
                self.assertTrue(trial.index_key.balanced)

    def test_group_placement_and_bypass(self):
        """Rank mapping preserves the peak and uniform documents bypass all workers."""
        cfg = CPBatchPlanConfig(4, 0, ratios=(1,), mode="greedy", block_size=2, indexer_node_ids=(4, 4, 7, 7),
                                min_saved_pairs_per_query=0)
        plans = [prepare_cp_batch((16, 16), replace(cfg, rank=r)).for_ratio(1) for r in range(4)]
        self.assertEqual(plans[0].decision.permutation, (0, 2, 1, 3))
        self.assertEqual(plans[0].decision.final_peak, plans[0].decision.candidate_peak)
        for rank, plan in enumerate(plans):
            self.assertEqual(sum(plan.worker_route.input_splits[2:]) if rank < 2
                             else sum(plan.worker_route.input_splits[:2]), 0)
            local = prepare_cp_batch((8,) * 4, replace(cfg, rank=rank)).for_ratio(1)
            self.assertIsNone(local.worker_route)
            self.assertFalse(local.decision.enabled)

    def test_worker_owner_union_and_inverse(self):
        """Rebuild returned Q labels and visible compressed IDs without consulting the planner."""
        for lengths, ratio, mode in product(((4, 11, 7, 6, 1, 3), (21, 3, 8), (1, 19, 58, 2),
                                             (2, 2, 4, 11, 2, 5, 1, 5), (1,) * 16),
                                            (1, 2), ("greedy", "hybrid", "zigzag")):
            with self.subTest(docs=lengths, ratio=ratio, mode=mode):
                self._check_union(lengths, ratio, mode)

    def _check_union(self, lengths, ratio, mode):
        cfg = CPBatchPlanConfig(4, 0, ratios=(ratio,), windows=(), mode=mode,
                                block_size=2 if mode != "zigzag" else None,
                                zigzag_min_length=12 if mode == "hybrid" else None,
                                index_k_comm="all_to_all_v", indexer_node_ids=(0,) * 4,
                                refine_indexer=mode != "zigzag")
        parts = [prepare_cp_batch(lengths, replace(cfg, rank=r)).for_ratio(ratio) for r in range(4)]
        self.assertTrue(all(p.decision == parts[0].decision for p in parts))
        width = sum(lengths) // 4
        rows = _selection_rows([part.worker_route for part in parts])
        self.assertEqual(sorted(i for group in rows for i in group), list(range(sum(lengths))))
        self._check_keys(lengths, ratio, parts, width, rows)

    def _check_keys(self, lengths, ratio, parts, width, rows):
        boundaries = (0, *accumulate(lengths))
        keys = (0, *accumulate(n // ratio for n in lengths))
        visible = _visible_keys(lengths, keys, ratio)
        self.assertEqual(parts[0].decision.final_peak, max(sum(len(visible[i]) for i in group) for group in rows))
        for rank, part in enumerate(parts):
            original = range(rank * width, (rank + 1) * width)
            owner = set().union(*(visible[i] for i in original))
            needed = owner.union(*(visible[i] for i in rows[rank]))
            plan = part.index_key
            self.assertEqual([k for a, b, _ in plan.prefixes for k in range(a, b)], sorted(needed))
            self.assertEqual(list(range(*plan.owner_range[:2])), sorted(owner))
            self.assertEqual(plan.gradient.length, len(owner))
            for peer, other in enumerate(parts):
                expected = sum((boundaries[d] + (k - keys[d] + 1) * ratio - 1) // width == peer
                               for d in range(len(lengths)) for k in range(keys[d], keys[d + 1]) if k in needed)
                self.assertEqual(plan.dispatch.output_splits[peer], expected if peer != rank else 0)
                self.assertEqual(plan.dispatch.output_splits[peer], other.index_key.dispatch.input_splits[rank])
