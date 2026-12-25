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
"""One CP group on a single host. Keep communication mode fixed across variants."""

from __future__ import annotations

from typing import Any, Callable

from hyper_parallel.distributed.context_parallel.batch_plan import (
    CPBatchPlan,
    CPBatchPlanConfig,
    prepare_cp_batch,
)


def boundary_layout(name: str, width: int) -> tuple[int, ...]:
    """Pack a variable-length tail, with the same raw Q total on eight ranks."""
    # Determined using only worker peak counts for greedy, hybrid and zigzag.
    units = {8192: (182, 194, 211, 223), 16384: (118, 123, 132, 136)}[width]
    tail = units[int(name.removeprefix("band"))] * width // 64
    whole, extra = divmod(8 * width - tail, width)
    return (width,) * whole + ((extra,) if extra else ()) + (tail,)


def lengths(kind: str, width: int, size: int = 8) -> tuple[int, ...]:
    """Return global document lengths for a CP8 case with width queries per rank."""
    if width not in (8192, 16384) or size != 8:
        raise ValueError("Expected 8192 or 16384 queries on each of eight ranks")
    if kind.startswith("band"):
        return boundary_layout(kind, width)
    if kind.startswith("hold"):
        # Fixed, disjoint from the calibration shapes. 128 units per sample.
        groups = [
            [24, 8, 32, 48, 16],
            [80, 16, 32],
            [20, 20, 20, 20, 20, 20, 8],
            [4, 6, 10, 96, 12],
            [32, 52, 44],
            [15, 83, 6, 9, 7, 8],
            [64, 64],
            [1, 1, 1, 1, 1, 1, 1, 1, 120],
            [24, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ]
        unit = width * size // 128
        return tuple(t * unit for t in groups[int(kind[4:])])
    if kind == "long":
        return (width * size,)
    if kind == "local":
        return (width,) * size
    if kind == "short":
        return (2048,) * (width * size // 2048)
    if kind == "tail":
        return (width // 4,) * size + (3 * width * size // 4,)
    if kind == "front":
        return (3 * width * size // 4,) + (width // 4,) * size
    if kind == "pair":
        return (2 * width,) * (size // 2)
    if kind == "mix":
        unit = size * width // 64
        return tuple(unit * i for i in [3, 5, 1, 2, 9, 3, 1, 2, 1, 6, 31])
    raise ValueError(kind)


def plans(docs: tuple[int, ...], rank: int, alg: str, prefix: bool) -> dict[str, CPBatchPlan]:
    """Prepare every variant on the CPU before timing a device case."""
    comm = "all_to_all_v" if prefix else "all_gather"
    specs = {}
    for variant in (
        "none",
        "force",
        "gate",
        "place",
        "refine",
        "early",
        "partial",
        "both",
        "gate5",
        "gate5_place",
        "gate55",
    ):
        mode = "none" if variant == "none" else alg
        use_placement = variant in ("place", "refine", "early", "partial", "both", "gate5_place")
        budget = None
        if variant not in ("none", "force"):
            budget = {"gate5": 6400, "gate5_place": 6400, "gate55": 7040}.get(variant, 7680)
        args = CPBatchPlanConfig(
            8,
            rank,
            ratios=(2,),
            windows=(128,),
            mode=mode,
            block_size=2048 if mode in ("hybrid", "greedy") else None,
            zigzag_min_length=16384 if mode == "hybrid" else None,
            index_k_comm=comm,
            main_kv_comm=comm,
            min_saved_pairs_per_query=budget,
            refine_indexer=(variant == "refine" and mode != "zigzag"),
            indexer_node_ids=(0,) * 8 if use_placement else None,
        )
        specs[variant] = prepare_cp_batch(docs, args)
    return specs


def configure(module: Any, plan: CPBatchPlan, early: bool = False, partial: Callable | None = None) -> None:
    """Reuse the same weights while switching plans between synchronized rounds."""
    config = plan.config
    module.indexer_load_balance = module.indexer.balance_mode = config.mode
    module.indexer_balance_block_size = module.indexer.balance_block_size = config.block_size
    module.indexer_zigzag_min_length = module.indexer.zigzag_min_length = config.zigzag_min_length
    module.main_kv_comm = config.main_kv_comm
    module.index_k_comm = module.indexer.index_k_comm = config.index_k_comm
    module.enable_early_indexer_dispatch(early)
    module.indexer.set_worker_partial_rotary_mul(partial)
