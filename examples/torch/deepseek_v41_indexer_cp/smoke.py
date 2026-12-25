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
"""CPU-only preparation and verification of the CP8 device experiment."""

from __future__ import annotations

import csv
import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from audit import exclusive
from policies import boundary_layout, configure, lengths, plans

from hyper_parallel.distributed.context_parallel.indexer_planning import plan_indexer


def checks() -> None:
    """Verify that incomplete, busy and unhealthy snapshots fail closed."""
    idle = "".join(
        f"|   {r}   | Ascend950DT | OK    |\nNo running processes found in NPU {r} .\n" for r in range(8)
    )
    pids = list(range(400, 408))
    busy = idle + "".join(f"|  {r}   |   {pid}   | train |\n" for r, pid in enumerate(pids))
    with patch("audit.subprocess.check_output", return_value=idle):
        assert exclusive() and not exclusive(pids)
    with patch("audit.subprocess.check_output", return_value=busy):
        assert not exclusive() and exclusive(pids)
    with patch("audit.subprocess.check_output", return_value=busy + "| 7 | 99 | user |\n"):
        assert not exclusive(pids)
    with patch("audit.subprocess.check_output", return_value=idle.replace("OK", "Error", 1)):
        assert not exclusive()


def compare(docs: tuple[int, ...], alg: str, prefix: bool) -> Iterator[dict]:
    """Check per-rank decision and split agreement. Report rows moved without counting self copies."""
    variants = [plans(docs, r, alg, prefix) for r in range(8)]
    for tag in variants[0]:
        spec = [p[tag] for p in variants]
        plan = [s.for_ratio(2) for s in spec]
        decision = plan[0].decision
        assert all(p.decision == decision for p in plan)
        q = [p.worker_route for p in plan]
        enabled = q[0] is not None
        assert all((x is not None) == enabled for x in q)
        if decision:
            assert enabled == decision.enabled
        blank = SimpleNamespace(
            indexer=SimpleNamespace(set_worker_partial_rotary_mul=lambda kernel: None),
            enable_early_indexer_dispatch=lambda flag: None,
        )
        configure(blank, spec[0])
        assert blank.indexer.balance_mode == spec[0].config.mode
        legs = []
        for routes in [q, [p.index_key.dispatch if p.index_key else None for p in plan]]:
            if routes[0] is None:
                legs.extend((0, 0))
                continue
            for rank, route in enumerate(routes):
                assert route.input_splits[rank] == 0
                for dst, peer in enumerate(routes):
                    assert route.input_splits[dst] == peer.output_splits[rank]
            legs.extend(
                (
                    sum(sum(x.input_splits) for x in routes),
                    max(max(sum(x.input_splits), sum(x.output_splits)) for x in routes),
                )
            )
        if tag in ("partial", "early", "both"):
            assert all(d[tag] == d["place"] for d in variants)
        yield {
            "alg": alg,
            "comm": "prefix" if prefix else "ag",
            "variant": tag,
            "active": int(enabled),
            "swap": decision.swaps if decision else 0,
            "permute": int(bool(decision and decision.permutation)),
            "q": legs[0],
            "max_q": legs[1],
            "k": legs[2] if prefix else "",
            "max_k": legs[3] if prefix else "",
        }


def main() -> None:
    """Write route counts and decisions near the example thresholds."""
    out = Path(os.environ.get("HP_CP_RESULTS", "cp8_results"))
    out.mkdir(exist_ok=True, parents=True)
    checks()
    rows = []
    for alg in ("greedy", "zigzag", "hybrid"):
        for prefix in (False, True):
            for width in (8192, 16384):
                for name in (
                    "long",
                    "mix",
                    "tail",
                    "pair",
                    "local",
                    "front",
                    "hold1",
                    "hold4",
                    "hold6",
                    "hold8",
                ):
                    docs = tuple(lengths(name, width, 8))
                    assert sum(docs) == 8 * width
                    for row in compare(docs, alg, prefix):
                        rows.append({"width": width, "case": name, **row})
    bands = []
    for w in (8192, 16384):
        for band in range(4):
            docs = boundary_layout(f"band{band}", w)
            for alg in ("greedy", "hybrid", "zigzag"):
                for prefix in (False, True):
                    cases = {s["variant"]: s for s in compare(docs, alg, prefix)}
                    d = plans(docs, 0, alg, prefix)["gate5"].for_ratio(2).decision
                    if d.final_peak is None:
                        d, _ = plan_indexer(
                            docs,
                            8,
                            2,
                            alg,
                            2048 if alg != "zigzag" else None,
                            16384 if alg == "hybrid" else None,
                            None,
                            False,
                            (),
                            prefix,
                        )
                    ratio = (d.owner_peak - d.final_peak) / (w * 1280)
                    assert all(
                        cases[mode]["active"] == int(ratio > threshold)
                        for mode, threshold in [("gate5", 5), ("gate55", 5.5), ("gate", 6)]
                    )
                    assert cases["gate5"]["active"] - cases["gate"]["active"] == int(band in (1, 2))
                    bands.append(
                        {
                            "width": w,
                            "band": band,
                            "alg": alg,
                            "prefix": int(prefix),
                            "docs": docs,
                            "R": ratio,
                            "gate5": cases["gate5"]["active"],
                            "gate55": cases["gate55"]["active"],
                            "gate6": cases["gate"]["active"],
                            "place5": cases["gate5_place"]["q"],
                        }
                    )
    with (out / "boundary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=bands[0])
        w.writeheader()
        w.writerows(bands)
    with (out / "cp8_routes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("CP8 tested", len(rows), "plans", len(rows) * 8, "rank plans")
    print("Threshold checks", len(bands), "Output", out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    main()
