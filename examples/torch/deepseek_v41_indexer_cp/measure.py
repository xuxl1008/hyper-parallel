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
"""Single-host Ascend 950 CP8 measurements. Use run.sh for the idle-device preflight."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu
from audit import exclusive
from layer import ablate, full, make_layer, synchronize
from policies import lengths, plans
from torch.distributed.device_mesh import init_device_mesh

from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    compressed_sparse_attention2 as csa,
)
from hyper_parallel.components.ops import ops
from hyper_parallel.distributed.context_parallel.cp_context import CPContext


def kernel() -> Callable:
    """Require the explicitly selected ops-transformer wrapper and a matching op API symbol."""
    custom = import_module("cann_ops_transformer")
    wrapper = import_module("cann_ops_transformer.ops.posembedding.inplace_partial_rotary_mul")

    if not Path(custom.__file__).resolve().is_relative_to(Path(os.environ["HP_ROPE_PYTHON"]).resolve()):
        raise RuntimeError("Unexpected ops-transformer Python package")
    library = ctypes.CDLL(os.environ["HP_ROPE_OPAPI"])
    if not hasattr(library, "aclnnInplacePartialRotaryMul"):
        raise RuntimeError("Missing aclnnInplacePartialRotaryMul")
    return wrapper.inplace_partial_rotary_mul


def parse_args() -> argparse.Namespace:
    """Select a paired experiment before allocating any device tensors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="New run identifier for the eight JSON files")
    parser.add_argument("--alg", choices=["greedy", "hybrid", "zigzag"], default="greedy")
    parser.add_argument(
        "--cases", default="8192:long,8192:mix,16384:long,16384:mix,8192:local,8192:pair,8192:tail"
    )
    parser.add_argument(
        "--modes", help="Start with none. Add partial,both only with an installed ops-transformer"
    )
    parser.add_argument("--prefix", action="store_true", help="Use prefix A2Av for both banks")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--diagnose", action="store_true", help="Forward only with fixed worker projection outputs"
    )
    group.add_argument("--boundary", action="store_true", help="Sweep layouts near the example thresholds")
    group.add_argument(
        "--split-id", action="store_true", help="Compare a separate process group for TopK IDs"
    )
    parser.add_argument("--early", action="store_true", help="Enable early dispatch for --diagnose")
    parser.add_argument("--warm", type=int, default=5)
    parser.add_argument("--reps", type=int, default=21)
    args = parser.parse_args()
    if args.early and not args.diagnose:
        parser.error("Use --early only with --diagnose")
    if args.modes and (args.split_id or args.diagnose or args.boundary):
        parser.error("The selected experiment has a fixed variant list")
    if not args.name.isidentifier() or args.warm < 0 or args.reps < 1:
        parser.error("Use an identifier for --name, --warm >= 0 and --reps >= 1")
    if args.split_id:
        args.modes = "none,force,force_sid,place,place_sid,early,early_sid"
    elif args.boundary:
        args.modes = "none,force,gate5,gate55,gate,gate5_place,place"
        args.cases = ",".join(f"{w}:band{i}" for w in (8192, 16384) for i in range(4))
    elif args.diagnose:
        args.modes = "actual,skip_gemm,skip_rope,skip_both,copy_gemm,copy_rope"
    else:
        if args.modes is None:
            args.modes = (
                "none,force,gate,place,early"
                if args.alg == "zigzag"
                else "none,force,gate,place,refine,early"
            )
        methods = args.modes.split(",")
        allowed = {
            "none",
            "force",
            "gate",
            "place",
            "refine",
            "early",
            "partial",
            "both",
            "gate5",
            "gate55",
            "gate5_place",
        }
        if args.alg == "zigzag":
            allowed.discard("refine")
        if (
            methods[0] != "none"
            or len(set(methods)) != len(methods)
            or len(methods) < 2
            or set(methods) - allowed
        ):
            parser.error("Specify none followed by distinct variants valid for this algorithm")
    for case in args.cases.split(","):
        width, kind = case.split(":")
        if sum(lengths(kind, int(width))) != 8 * int(width):
            parser.error(f"Invalid document lengths for {case}")
    return args


def check_ownership(ctx: CPContext, pids: list[int]) -> None:
    """Fail all ranks together if the host is no longer exclusive."""
    synchronize()
    valid = torch.ones(1, device="npu", dtype=torch.int32)
    if ctx.rank == 0 and not exclusive(pids):
        valid.zero_()
    dist.broadcast(valid, 0)
    if not valid.item():
        raise RuntimeError("Device check failed. Discard this case.")
    synchronize()


def run_cases(
    ctx: CPContext, args: argparse.Namespace, output: Path, id_group: dist.ProcessGroup | None
) -> None:
    """Persist a case only after both device checks and the backend check pass."""
    if torch_npu.npu._get_deterministic_level() != 0 or torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Performance measurements require deterministic execution to be disabled")
    pids = [None] * 8
    dist.all_gather_object(pids, os.getpid())
    check_ownership(ctx, pids)
    ops.set_backends({"dsa_indexer": "cann", "dsa_indexer_kl": "cann", "deepseek_sparse_attention": "cann"})
    op = kernel() if set(args.modes.split(",")) & {"both", "partial"} else None
    net = make_layer(ctx)
    raw = {"args": vars(args), "rank": ctx.rank, "cp": ctx.size, "pids": pids, "det": 0, "tests": []}
    for pair in args.cases.split(","):
        length, kind = pair.split(":")
        width = int(length)
        docs = lengths(kind, width)
        spec = plans(docs, ctx.rank, args.alg, args.prefix)
        check_ownership(ctx, pids)
        if args.diagnose:
            test = ablate(ctx, net, docs, width, kind, spec, args)
        else:
            test = full(ctx, net, docs, width, kind, spec, args, op, id_group)
        check_ownership(ctx, pids)
        if ("dsa_indexer", "compressed_causal_topk", "cann") not in ops.used_backends():
            raise RuntimeError("Expected CANN compressed_causal_topk")
        test["plans"] = {
            k: asdict(v.for_ratio(2).decision) if v.for_ratio(2).decision else None for k, v in spec.items()
        }
        raw["tests"].append(test)
        output.write_text(json.dumps(raw, allow_nan=False), encoding="utf-8")
        if not ctx.rank:
            print("Completed", pair, flush=True)


def main() -> None:
    """Launch one CP group and optionally one return-only HCCL group."""
    args = parse_args()
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    if int(os.environ["WORLD_SIZE"]) != 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        raise RuntimeError("Expected one host with eight processes")
    root = Path(os.environ.get("HP_CP_RESULTS", "cp8_results"))
    root.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    if any((root / f"{args.name}_r{i}.json").exists() for i in range(8)):
        raise FileExistsError("Use a new --name or HP_CP_RESULTS directory")
    output = root / f"{args.name}_r{rank}.json"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    id_group = None
    try:
        ctx = CPContext(init_device_mesh("npu", (8,), mesh_dim_names=("cp",)))
        if args.split_id:
            id_group = dist.new_group(list(range(8)), backend="hccl")

        # Some CANN builds expect a tensor rather than an nn.Parameter. Keep identical storage and gradients.
        attention = csa.deepseek_sparse_attention_compressed_banks

        def with_view(
            query: torch.Tensor,
            key: torch.Tensor,
            compressed: torch.Tensor,
            ids: torch.Tensor,
            sinks: torch.Tensor,
            **kw: Any,
        ) -> torch.Tensor:
            """Preserve the parameter storage while passing a differentiable view."""
            view = sinks.view_as(sinks)
            assert view.requires_grad == sinks.requires_grad and view.data_ptr() == sinks.data_ptr()
            return attention(query, key, compressed, ids, view, **kw)

        with patch.object(csa, "deepseek_sparse_attention_compressed_banks", with_view):
            run_cases(ctx, args, output, id_group)
    finally:
        if id_group is not None:
            dist.destroy_process_group(id_group)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
