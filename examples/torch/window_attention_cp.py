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
"""Compare single-layer CP training schedules on Ascend.

Run with torchrun --standalone --nproc-per-node=4 examples/torch/window_attention_cp.py
The timing excludes optimizer, DP/CP parameter reduction and input generation.
"""

import argparse
import os
from collections.abc import Callable
from contextlib import nullcontext
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # pylint: disable=unused-import

from hyper_parallel import init_device_mesh
from hyper_parallel.components import ops as operators
from hyper_parallel.components.modules import GroupedQueryAttention, MultiLatentAttention
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.context_parallel.cp_context import CPContext


def _layer(family, method, args, mesh, device):
    torch.manual_seed(97)
    config = SimpleNamespace(
        hidden_size=args.hidden_size, num_attention_heads=args.heads, num_key_value_heads=args.kv_heads, head_dim=128,
        q_lora_rank=args.q_lora_rank, kv_lora_rank=args.kv_lora_rank, qk_nope_head_dim=128,
        qk_rope_head_dim=64, v_head_dim=128,
        sliding_window=None if family == "ring" else args.window, dtype=torch.bfloat16,
    )
    context = {"cp_size": mesh.size()}
    if method.endswith("_native"):
        method = method.removesuffix("_native")
        config.swa_a2av_native = True
    if family == "gqa" and method.endswith("_aligned"):
        method = method.removesuffix("_aligned")
        config.swa_align_kv = True
    if family == "mla":
        context["tp_size"] = getattr(args, "tp_size", 1)
        strategy = "expanded_ulysses" if method.startswith("expanded") else "latent_kv_head"
        layer = MultiLatentAttention(config=config, context=context, strategy=strategy, ulysses_degree=1,
                                     kv_exchange=method.split("/", 1)[1], overlap=args.overlap)
    else:
        options = {"kv_cp_size": mesh.size(), "kv_cp_strategy": method}
        if method == "ulysses":
            options = {"ulysses_cp_size": mesh.size()}
        if family == "ring":
            options = {"ring_cp_size": mesh.size()}
        layer = GroupedQueryAttention(config=config, context=context, fuse_qkv=False,
                                      cp_comm_overlap=args.overlap, **options)
    layer = layer.to(device)
    if context.get("tp_size", 1) > 1:
        model = torch.nn.Module()
        model.self_attn = layer
        model.config = config
        config.model_type = "deepseek_v3"
        config.architectures = ["DeepseekV3ForCausalLM"]
        plan = ShardingPlanner().plan(model, args.job_mesh, tp_size=args.tp_size, cp_size=mesh.size(),
                                      sequence_parallel=False)
        model, _ = apply_sharding_plan(model, plan, args.job_mesh)
        if model.self_attn.num_heads * args.tp_size != args.heads:
            raise RuntimeError("TP head ownership was not applied")
        return model.self_attn
    layer.bind_parallel(SimpleNamespace(cp_context=CPContext(mesh)))
    return layer


def capture_profile(step: Callable, ranks: list[int], path: Path) -> None:
    """Capture a separate continuous window without timing barriers in the active steps.

    Args:
        step: Callable running one layer or optimizer step on every rank.
        ranks: Global ranks for which to collect a Level1 trace.
        path: Output directory for this method.
    """
    profiler = torch_npu.profiler
    rank = dist.get_rank()
    capture = nullcontext()
    if rank in ranks:
        target = path / f"rank_{rank}"
        target.mkdir(parents=True, exist_ok=True)
        config = profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1)
        capture = profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=2, active=5, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(str(target)),
            experimental_config=config, record_shapes=True,
        )
    dist.barrier()
    torch.npu.synchronize()
    with capture as trace:
        for _ in range(7):
            step()
            if trace is not None:
                trace.step()
    torch.npu.synchronize()
    dist.barrier()


def _measure(layer, x, grad, options, args, method):
    def step():
        layer.zero_grad(set_to_none=True)
        x.grad = None
        out = layer(x, **options)[0]
        out.backward(grad)
        return out.detach()

    for _ in range(args.warmup):
        step()
    layer.zero_grad(set_to_none=True)
    x.grad = None
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    samples = []
    for _ in range(args.repeat):
        dist.barrier()
        torch.npu.synchronize()
        start = perf_counter()
        output = step()
        torch.npu.synchronize()
        samples.append((perf_counter() - start) * 1000)
        del output
    peak = (torch.npu.max_memory_allocated() - baseline) / 2**20
    values = torch.tensor([*samples, peak], device=x.device)
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    measurements = values.tolist()
    p95 = sorted(measurements[:-1])[ceil(0.95 * args.repeat) - 1]
    if args.profile_dir is not None:
        capture_profile(step, args.profile_ranks, args.profile_dir / method)
    return median(measurements[:-1]), p95, measurements[-1], step(), x.grad.detach()


def _bench(args, family, mesh, device, padding, round_id):
    methods = {
        "gqa": ("allgather", "ulysses", "window_a2av", "window_p2p"),
        "mla": ("latent/all_gather", "latent/window_a2av", "latent/window_p2p",
                "expanded/window_a2av", "expanded/window_p2p"),
        "ring": ("bsnd", "pruned_tnd"),
    }[family]
    if args.tp_size > 1:
        methods = tuple(method for method in methods if "window_" in method)
    if args.methods:
        if family == "gqa":
            methods += ("window_a2av_aligned", "window_p2p_aligned", "window_a2av_native")
        if family == "mla":
            methods += ("latent/window_a2av_native", "expanded/window_a2av_native")
        if not set(args.methods).issubset(methods) or len(set(args.methods)) != len(args.methods):
            raise ValueError(f"Choose distinct {family} methods from {methods}")
        methods = args.methods
    if round_id % 2 == 0:
        methods = [methods[0], *reversed(methods[1:])]
    length, total = args.local_length, args.local_length * mesh.size()
    valid = total - round(total * padding)
    if valid < 1:
        raise ValueError("At least one valid input token is required")
    torch.manual_seed(11 + mesh.get_local_rank())
    x = torch.randn(1, length, args.hidden_size, dtype=torch.bfloat16).to(device).requires_grad_()
    grad = torch.randn(x.shape, dtype=x.dtype).to(device) / args.tp_size
    local_valid = max(0, min(length, valid - mesh.get_local_rank() * length))
    grad[:, local_valid:] = 0
    position = torch.arange(length, dtype=torch.float32) + mesh.get_local_rank() * length
    dim = 64 if family == "mla" else 128
    angles = position[:, None] * torch.linspace(0.01, 0.1, dim // 2)[None]
    positions = tuple(t.repeat(1, 2)[None].to(device=device, dtype=x.dtype) for t in (angles.cos(), angles.sin()))
    reference = None
    weight_reference = None
    for method in methods:
        layer = _layer(family, method, args, mesh, device)
        options = {"position_embeddings": positions}
        if method != "bsnd":
            options["actual_seq_len"] = (valid, total) if valid < total else (total,)
        if "window_" in method and valid < total:
            options["window_valid_ranges"] = ((0, valid),)
        ms, p95, peak, output, dx = _measure(layer, x, grad, options, args, method)
        if family == "mla" and (output.dtype != torch.bfloat16 or dx.dtype != torch.bfloat16
                                or any(p.dtype != torch.bfloat16 for p in layer.parameters())):
            raise RuntimeError("MLA benchmark requires BF16 parameters, output and input gradients")
        logical_dx = dx.float()
        if args.tp_size > 1:
            dist.all_reduce(logical_dx, group=args.job_mesh["tp"].get_group())
        current = (output[:, :local_valid].float(), logical_dx)
        if reference is None:
            reference = current
        errors = torch.stack([(value - ref).norm() / ref.norm().clamp_min(1e-6)
                              for value, ref in zip(current, reference)])
        if args.check_gradients:
            # Parameter ownership can differ across CP schedules. Compare the global SUMs.
            weights = []
            for name, parameter in layer.named_parameters():
                gradient = parameter.grad.float()
                dist.all_reduce(gradient, group=mesh.get_group())
                if args.tp_size > 1 and name.startswith(("linear_qkv.", "q_a_layernorm.", "kv_a_layernorm.")):
                    dist.all_reduce(gradient, group=args.job_mesh["tp"].get_group())
                weights.append(gradient)
            if weight_reference is None:
                weight_reference = weights
            relative = torch.stack([(g - ref).norm() / ref.norm().clamp_min(1e-6)
                                    for g, ref in zip(weights, weight_reference)])
            errors = torch.cat([errors, relative.max().view(1)])
            del weights, gradient
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        if not dist.get_rank():
            print(f"{family} {method} cp={mesh.size()} local={length} valid={valid} W={layer.sliding_window} "
                  f"heads={args.heads} kv={args.kv_heads if family != 'mla' else args.heads} "
                  f"hidden={args.hidden_size} tp={args.tp_size} dtype=bf16 reference={methods[0]} "
                  f"round={round_id} median_max_ms={ms:.3f} "
                  f"p95_max_ms={p95:.3f} peak_delta_MiB={peak:.1f} effective_tokens_s={valid * 1000 / ms:.1f} "
                  f"weight_max_L2={float(errors[2]) if args.check_gradients else None} "
                  f"relative_L2_y_dx={errors[:2].tolist()}", flush=True)
        if not (errors < 0.05).all():
            raise AssertionError(f"{family} {method} disagrees with {methods[0]}")
        del layer, output, dx


def main() -> None:
    """Benchmark identical weights, input shards, RoPE, upstream gradients and valid tokens."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["gqa", "mla", "ring", "all"], default="all")
    parser.add_argument("--local-length", type=int, default=2048)
    parser.add_argument("--window", type=int, default=257)
    parser.add_argument("--windows", nargs="+", type=int, help="Run several window widths on the same process groups")
    parser.add_argument("--tp-size", type=int, default=1, help="Physical TP degree for neighbor MLA, CP is world/TP")
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, help="Default is heads * 128")
    parser.add_argument("--q-lora-rank", type=int, default=256)
    parser.add_argument("--kv-lora-rank", type=int, default=128)
    parser.add_argument("--methods", nargs="+", help="Subset of one family's methods, first is the numerical reference")
    parser.add_argument("--check-gradients", action="store_true", help="Check reduced parameter gradients after timing")
    parser.add_argument("--profile-dir", type=Path, help="Separate Level1 trace after timing each method")
    parser.add_argument("--profile-ranks", nargs="+", type=int, default=[0])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--padding", type=float, nargs="+", default=[0.0])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.hidden_size is None:
        args.hidden_size = args.heads * 128
    if min(args.hidden_size, args.q_lora_rank, args.kv_lora_rank) <= 0:
        parser.error("hidden size and projection ranks must be positive")
    if args.methods and args.family == "all":
        parser.error("select one --family for --methods")
    if args.profile_dir and (args.rounds != 1 or args.family == "all" or len(args.padding) != 1):
        parser.error("profiling requires one family, one padding value and one round")
    if args.rounds < 1 or args.heads < 1 or args.kv_heads < 1 or args.heads % args.kv_heads:
        parser.error("require positive rounds and head counts with whole KV groups")
    windows = args.windows or [args.window]
    if args.profile_dir and len(windows) > 1:
        parser.error("use a single window width for profiling")
    if args.tp_size < 1 or args.heads % args.tp_size or (args.tp_size > 1 and args.family != "mla"):
        parser.error("TP must divide the heads and requires --family mla when greater than 1")
    if args.repeat < 1 or args.warmup < 1 or any(not 1 <= w <= args.local_length + 1 for w in windows):
        parser.error("require positive repeat, warmup and a window of at most local-length + 1")
    if any(not 0 <= p < 1 for p in args.padding) or (any(args.padding) and args.family == "ring"):
        parser.error("padding fractions in [0,1) can be measured with --family gqa or mla")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        cp, remainder = divmod(dist.get_world_size(), args.tp_size)
        if cp < 2 or remainder:
            parser.error("this example requires at least two CP ranks")
        if args.profile_dir and any(r < 0 or r >= dist.get_world_size() for r in args.profile_ranks):
            parser.error("profile ranks must be global CP ranks")
        if args.tp_size > 1:
            args.job_mesh = init_device_mesh("npu", (cp, args.tp_size), mesh_dim_names=("cp", "tp"))
            mesh = args.job_mesh["cp"]
        else:
            mesh = init_device_mesh("npu", (cp,), mesh_dim_names=("cp",))
        operators.ops.set_backends({"attention": "torch_npu"})
        for family in (("gqa", "mla", "ring") if args.family == "all" else (args.family,)):
            for padding in args.padding:
                if family != "ring" or padding == 0:
                    for width in windows:
                        args.window = width
                        for round_id in range(1, args.rounds + 1):
                            _bench(args, family, mesh, device, padding, round_id)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
