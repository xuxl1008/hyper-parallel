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
from tests.common.mark_utils import arg_mark


class TestIndexerPlacement(unittest.TestCase):
    """Verify the worker permutation is applied to every forward route and no owner adjoint."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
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

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_reject_increased_traffic(self):
        """A better Q-only match may be rejected after accounting for its KL/selection union."""
        args = ((732, 180, 175, 299, 2710), 4, "greedy", 128, None, "rank", None)
        self.assertEqual(placement.place_indexer_groups(*args, True), ())
        self.assertTrue(placement.place_indexer_groups(*args, False))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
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

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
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
