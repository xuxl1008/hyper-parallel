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
"""Report the slowest rank per round and paired differences across interleaved methods."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections.abc import Iterator
from pathlib import Path
from statistics import median

EXTRA_PAIRS = (
    ("force", "gate"),
    ("gate", "place"),
    ("place", "refine"),
    ("place", "early"),
    ("place", "partial"),
    ("place", "both"),
    ("early", "both"),
    ("partial", "both"),
    ("gate", "gate5"),
    ("gate", "gate55"),
    ("place", "gate5_place"),
)


def quantile(data: list[float], f: float) -> float:
    """Interpolate between observations in a sorted sample."""
    ordered = sorted(data)
    index = (len(data) - 1) * f
    i = int(index)
    return ordered[i] + (index - i) * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i])


def stats(base: list[float], test: list[float]) -> dict:
    """Use matched rounds so that both variants see the same time drift."""
    gain = [a - b for a, b in zip(base, test, strict=True)]
    rng = random.Random(554)
    boot = [median(rng.choices(gain, k=len(gain))) for _ in range(3000)]
    return {
        "n": len(gain),
        "base_ms": median(base),
        "test_ms": median(test),
        "p90_ms": quantile(test, 0.90),
        "paired_ms": median(gain),
        "low_ms": quantile(boot, 0.025),
        "high_ms": quantile(boot, 0.975),
        "wins": sum(x > 0 for x in gain),
    }


def comparisons(methods: dict, diagnose: bool) -> Iterator[tuple[str, str]]:
    """Include direct comparisons to isolate the cost of individual changes."""
    default = "actual" if diagnose else "none"
    yield from ((default, s) for s in methods if s != default)
    if not diagnose:
        yield from ((a, b) for a, b in EXTRA_PAIRS if a in methods and b in methods)
        yield from ((s.removesuffix("_sid"), s) for s in methods if s.endswith("_sid"))


def validate(all_ranks: list[dict]) -> dict:
    """Reject missing, repeated, stale or incomplete results before aggregating."""
    if len(all_ranks) != 8 or not all(
        r["rank"] == i and r["cp"] == 8 and r["det"] == 0 for i, r in enumerate(all_ranks)
    ):
        raise ValueError("Expected eight ordered rank files with determinism disabled")
    first = all_ranks[0]
    args = first["args"]
    for rank in all_ranks:
        if rank["args"] != args or rank["pids"] != first["pids"]:
            raise ValueError("Files belong to different runs")
        if [f"{case['local']}:{case['kind']}" for case in rank["tests"]] != args["cases"].split(","):
            raise ValueError("Incomplete or shuffled case list")
        for case in rank["tests"]:
            if set(case["data"]) != set(args["modes"].split(",")):
                raise ValueError("Inconsistent method list")
            for entry in case["data"].values():
                samples = entry["samples"]
                width = 1 if args["diagnose"] else 5
                if len(samples) != args["reps"] or any(
                    len(s) != width or not all(map(math.isfinite, s)) for s in samples
                ):
                    raise ValueError("Missing or invalid timing samples")
    return args


def rows(all_ranks: list[dict]) -> Iterator[dict]:
    """Compare total latency, peak memory and numerical errors relative to the owner."""
    args = validate(all_ranks)
    for cases in zip(*(r["tests"] for r in all_ranks), strict=True):
        src = cases[0]
        if any(case["docs"] != src["docs"] or case["plans"] != src["plans"] for case in cases):
            raise ValueError("Ranks disagree on document layout or planning")

        def slowest(tag: str, column: int) -> list[float]:
            """Take each round’s maximum across all CP ranks."""
            samples = [r["data"][tag]["samples"] for r in cases]
            return [max(x[column] for x in batch) for batch in zip(*samples, strict=True)]

        for a, b in comparisons(src["data"], args["diagnose"]):
            tag = b.removesuffix("_sid")
            decision = src["plans"].get(tag)
            enabled = decision["enabled"] if decision else tag != "none"
            row = {
                "local": src["local"],
                "layout": src["kind"],
                "base": a,
                "variant": b,
                "worker": enabled,
                **stats(slowest(a, 0), slowest(b, 0)),
                "topk_slots": sum(r["data"][b]["diff"][0] for r in cases),
            }
            if args["diagnose"]:
                row.update(
                    plan="place" if src["placement"] else "force",
                    out_rel=max(r["data"][b]["out_rel"] for r in cases),
                )
            else:
                paths = src["data"][b]["paths"]
                if paths["worker"] != enabled or any(r["data"][b]["paths"] != paths for r in cases):
                    raise ValueError("Inconsistent execution paths across ranks")
                row.update(paths)
                row.update(
                    peak_mib=max(slowest(b, 4)),
                    delta_peak_mib=max(slowest(b, 4)) - max(slowest(a, 4)),
                    fwd_ms=median(slowest(b, 1)),
                    bwd_ms=median(slowest(b, 2)),
                    wall_ms=median(slowest(b, 3)),
                    out_rel=max(r["data"][b]["rel"]["out"] for r in cases),
                    max_grad_rel=max(
                        max(v for k, v in r["data"][b]["rel"].items() if k != "out") for r in cases
                    ),
                )
            yield row


def main() -> None:
    """Read all eight JSON files from the output directory and write a single CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    name = parser.parse_args().name
    if not name.isidentifier():
        parser.error("Use the same run identifier passed to --name")
    root = Path(os.environ.get("HP_CP_RESULTS", "cp8_results"))
    group = [json.loads((root / f"{name}_r{i}.json").read_text(encoding="utf-8")) for i in range(8)]
    if group[0]["args"]["name"] != name:
        raise ValueError("Unexpected run identifier")
    table = list(rows(group))
    path = root / f"{name}_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    print(path, "cases", len(group[0]["tests"]), "comparisons", len(table))
    if any(row["topk_slots"] for row in table):
        print("WARNING: TopK differs from the reference. Review numerical errors before using timings.")


if __name__ == "__main__":
    main()
