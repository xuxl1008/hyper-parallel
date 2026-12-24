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
"""Placement of equal-occupancy DSA workers without changing owner gradients."""

from itertools import accumulate
import unittest

import numpy as np

from hyper_parallel.distributed.context_parallel import indexer_balance as balance
from hyper_parallel.distributed.context_parallel import indexer_placement as placement
from hyper_parallel.distributed.context_parallel.batch_plan import CPBatchPlanConfig, prepare_cp_batch
from hyper_parallel.distributed.context_parallel.index_key_dispatch import index_key_plan
from hyper_parallel.distributed.context_parallel.index_key_relay import index_key_relay_plan


class TestIndexerPlacement(unittest.TestCase):
    """Verify the worker permutation is applied to every forward route and no owner adjoint."""

    def test_worker_and_owner_coordinates(self):
        """Check non-contiguous host IDs and exact peer agreement with the uncached task oracle."""
        lengths = (127, 333, 1609, 96, 1931)
        size = 4
        nodes = (0, 1, 0, 1)
        for mode, block, threshold in (("greedy", 128, None), ("zigzag", None, None), ("hybrid", 128, 900)):
            options = (mode, block, threshold)
            tasks = balance.indexer_task_plan(lengths, size, 1, *options)
            for policy, labels in (("rank", None), ("node", nodes)):
                with self.subTest(mode=mode, policy=policy):
                    order = placement.place_indexer_groups(lengths, size, *options, policy, labels, True)
                    if mode == "greedy":
                        self.assertTrue(order)
                    assigned = tuple(tasks[i] for i in order) if order else tasks
                    plans = []
                    for rank in range(size):
                        config = CPBatchPlanConfig(
                            size, rank, ratios=(1,), windows=(), mode=mode, block_size=block,
                            zigzag_min_length=threshold, main_kv_comm="all_to_all_v", index_k_comm="all_to_all_v",
                            placement=policy, node_ids=labels,
                        )
                        plan = prepare_cp_batch(lengths, config).for_ratio(1)
                        original = index_key_plan(lengths, size, rank, 1, *options)
                        self.assertEqual(plan.worker_route, balance._route_from_tasks(assigned, lengths, rank, 1))
                        self.assertEqual(plan.worker_route.query_count, 1024)
                        self.assertEqual(plan.index_key.gradient.route, original.gradient.route)
                        self.assertEqual(plan.index_key.owner_range[:2], original.owner_range[:2])
                        self.assertEqual(bool(order), plan.index_key.signature != original.signature)
                        plan.index_key.map_segments(plan.worker_route.segments)
                        plans.append(plan)
                    for src, source in enumerate(plans):
                        for dst, target in enumerate(plans):
                            self.assertEqual(source.worker_route.input_splits[dst],
                                             target.worker_route.output_splits[src])
                            self.assertEqual(source.index_key.dispatch.input_splits[dst],
                                             target.index_key.dispatch.output_splits[src])

    def test_reject_increased_traffic(self):
        """A better Q-only match may be rejected after accounting for its KL/selection union."""
        args = ((732, 180, 175, 299, 2710), 4, "greedy", 128, None, "rank", None)
        self.assertEqual(placement.place_indexer_groups(*args, True), ())
        self.assertTrue(placement.place_indexer_groups(*args, False))

    def test_zigzag_demand_and_union(self):
        """Compare pooled remainders and mirrored pairs against full materialization."""
        order = (2, 0, 3, 1)
        for lengths in ((1, 3, 4), (3, 29, 2, 5, 17), (6, 1, 5, 8, 12), (32,), (1, 9, 6, 1, 3)):
            starts = (0, *accumulate(lengths))
            width = starts[-1] // 4
            tasks = balance.indexer_task_plan(lengths, 4, 1, "zigzag")
            q, k, ends = placement._worker_demand(tasks, starts, width)
            aq, ak, aends = placement._zigzag_demand(starts, 4, width)
            np.testing.assert_array_equal(aq, q)
            np.testing.assert_array_equal(ak, k)
            np.testing.assert_array_equal(placement._owner_union(order, starts, width, ak, aends),
                                          placement._owner_union(order, starts, width, k, ends))
            for rank in range(4):
                reference = balance._route_from_tasks(tuple(tasks[i] for i in order), lengths, rank, 1)
                self.assertEqual(balance.indexer_route(lengths, 4, rank, 1, "zigzag", worker_order=order), reference)

    def test_placement_requires_unambiguous_topology(self):
        """Mixed ratios, absent topology and duplicate logical workers are unsupported."""
        for overrides in ({"node_ids": None}, {"node_ids": [0]}, {"node_ids": [False, 1]}):
            with self.assertRaisesRegex(ValueError, "indexer_node_ids"):
                CPBatchPlanConfig(2, 0, ratios=(1,), mode="zigzag", placement="node", **overrides)
        with self.assertRaisesRegex(ValueError, "DSA"):
            CPBatchPlanConfig(2, 0, ratios=(1, 2), mode="zigzag", placement="rank")
        for route in (index_key_plan, balance.indexer_route):
            with self.assertRaisesRegex(ValueError, "permutation"):
                route((2, 2), 2, 0, 1, "zigzag", worker_order=(0, 0))


def _read_rows(bank, plan):
    return [row for offset, count in plan.ranges for row in bank[offset:offset + count]]


def _exchange_rows(banks, phases):
    """Simulate sender-ordered A2AV, checking both directions of the split matrix."""
    results = [[] for _ in phases]
    for rank, (bank, phase) in enumerate(zip(banks, phases)):
        send = _read_rows(bank, phase.rows)
        offset = 0
        for peer, count in enumerate(phase.sends):
            if count != phases[peer].receives[rank]:
                raise AssertionError((rank, peer, count, phases[peer].receives[rank]))
            results[peer].extend(send[offset:offset + count])
            offset += count
        if offset != len(send):
            raise AssertionError("All packed rows must be consumed")
    return results


class TestIndexKeyRelay(unittest.TestCase):
    """Check physical-row equality independently of the number or order of nodes."""

    def test_relay_matches_direct(self) -> None:
        """Each cross-node source row is sent at most once per receiving node."""
        cases = (((0, 1, 0, 1), (27, 30, 2, 69)), ((4, 4, 6, 3, 6, 4), (1, 9, 61, 2, 23)))
        for nodes, lengths in cases:
            size = len(nodes)
            width = sum(lengths) // size
            order = tuple(reversed(range(size)))
            for mode, block, threshold in (("greedy", 5, None), ("hybrid", 7, 40), ("zigzag", None, None)):
                with self.subTest(mode=mode, nodes=nodes):
                    keys = [index_key_plan(lengths, size, rank, 1, mode, block, threshold, order)
                            for rank in range(size)]
                    routes = [index_key_relay_plan(key.signature, nodes) for key in keys]
                    self.assertTrue(all(routes))
                    local = [list(range(i * width, (i + 1) * width)) for i in range(size)]
                    cross = _exchange_rows(local, [plan.cross for plan in routes])
                    intra = _exchange_rows([x + y for x, y in zip(local, cross)], [plan.intra for plan in routes])
                    for node in set(nodes):
                        rows = [v for i, received in enumerate(cross) if nodes[i] == node for v in received]
                        self.assertEqual(len(rows), len(set(rows)))
                    for i, (key, route) in enumerate(zip(keys, routes)):
                        self.assertTrue(all(nodes[i] != nodes[j] or not n for j, n in enumerate(route.cross.sends)))
                        self.assertTrue(all(nodes[i] == nodes[j] or not n for j, n in enumerate(route.intra.sends)))
                        restored = _read_rows(cross[i] + intra[i], route.restore)
                        restored[key.dispatch.local_output_start:key.dispatch.local_output_start] = local[i]
                        self.assertEqual(restored, [v for a, b, _ in key.prefixes for v in range(a, b)])
                        start, end, offset = key.owner_range
                        self.assertEqual(restored[offset:offset + end - start], list(range(start, end)))

    def test_group_wide_fallback(self) -> None:
        """A local-only bank or one rank per node needs no second phase."""
        for rank in range(4):
            key = index_key_plan((1,) * 32, 4, rank, 1, "zigzag")
            for nodes in ((0, 0, 1, 1), (4, 4, 4, 4), (0, 1, 2, 3)):
                self.assertIsNone(index_key_relay_plan(key.signature, nodes))
