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
"""CP8 Full-layer training step and worker projection ablations on fixed inputs."""

from __future__ import annotations

import gc
import math
import random
import time
from argparse import Namespace
from contextlib import nullcontext
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import patch

import torch
import torch.distributed as dist
from policies import configure
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

from hyper_parallel.components.losses.aux_loss import set_aux_loss_scale
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    SharedCompressedAttentionState,
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.cp_compressed_sparse_attention2 import (
    CPCompressedSparseAttention2,
)
from hyper_parallel.components.ops import ops
from hyper_parallel.distributed.context_parallel.batch_plan import CPBatchPlan
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding


def make_layer(ctx: CPContext) -> CPCompressedSparseAttention2:
    """Use a single BF16 ratio-2 Full layer with a differentiable KL branch."""
    loss = 0.001
    settings = {
        "vocab_size": 129280,
        "hidden_size": 5120,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "q_lora_rank": 1280,
        "num_experts_per_tok": 2,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "max_position_embeddings": 262144,
        "layer_types": ["sliding_attention"] * 4,
        "mlp_layer_types": ["moe"] * 4,
        "compress_rates": {"compressed_sparse_attention": 2, "heavily_compressed_attention": 2},
        "compress_rope_theta": 10000.0,
        "sliding_window": 128,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "rms_norm_eps": 1e-6,
        "use_cache": False,
        "partial_rotary_factor": 0.125,
    }
    cfg = DeepseekV4Config.from_dict(settings)
    cfg.v41_compress_ratios = [0, 0, 2, 2]
    cfg.v41_kv_source_layer_ids = [2]
    cfg.v41_index_source_layer_ids = [2, 3]
    cfg.v41_candidate_source_layer_id = -1
    cfg.v41_indexer_loss_coeff = loss
    cfg.v41_vision_enabled = False
    torch.manual_seed(998)
    module = CPCompressedSparseAttention2(config=cfg, layer_idx=2).bfloat16()
    module.sinks.data = module.sinks.data.float()
    with torch.no_grad():
        for name, v in module.named_parameters():
            if name.endswith("sinks"):
                v.copy_(torch.linspace(-2, 2, v.numel()))
            elif v.ndim == 1:
                v.fill_(1)
            else:
                v.normal_(0, 0.012)
    module = module.npu().train()
    module.bind_parallel(ParallelBinding(MeshBinding(SimpleNamespace(tp_size=1)), ctx))
    set_aux_loss_scale(torch.tensor(1.0, device="npu"))
    assert module.indexer.loss_coeff == loss
    return module


def synchronize() -> None:
    """Align ranks before the start event, outside the measured interval."""
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def compare(ids: torch.Tensor, reference: torch.Tensor) -> list[int]:
    """Count changed slots, changed rows and validity changes, including padded slots."""
    changed = ids != reference
    return [int(changed.sum()), int(changed.any(-1).sum()), int(((ids < 0) != (reference < 0)).sum())]


def inputs(
    ctx: CPContext, module: CPCompressedSparseAttention2, docs: tuple[int, ...], width: int, kind: str
) -> tuple:
    """Build fixed random activations with document-relative positions on this rank."""
    pos = torch.cat([torch.arange(n) for n in docs])[ctx.rank * width : (ctx.rank + 1) * width][None]
    phase = pos.float()[:, :, None] * 10000.0 ** (-torch.arange(32).float() / 32)
    positions = pos.npu()
    emb = {name: (phase.cos().npu(), phase.sin().npu()) for name in ("main", "compress")}
    packed = None
    if kind != "long":
        bounds = torch.tensor([0, *accumulate(docs)])
        packed = SharedCompressedPackedSequence(bounds, ctx.rank * width, width, width * ctx.size).prepare(
            positions.device, (0, 1, 2)
        )
    torch.manual_seed(ctx.rank + 93)
    hidden = torch.randn(
        (1, width, module.config.hidden_size), dtype=torch.bfloat16, device="npu", requires_grad=True
    )
    return hidden, emb, positions, packed


def train_step(
    module: CPCompressedSparseAttention2,
    batch: tuple,
    plan: CPBatchPlan,
    grad: torch.Tensor,
    middle: Any = None,
) -> tuple:
    """Run a complete attention forward and backward without an optimizer update."""
    hidden, emb, positions, packed = batch
    state = SharedCompressedAttentionState()
    out = module(
        hidden,
        emb,
        positions,
        None,
        shared_attention_state=state,
        packed_seq_params=packed,
        cp_batch_plan=plan,
    )[0]
    if middle is not None:
        middle.record()
    out.backward(grad)
    return out.detach(), state


def check_step(
    module: CPCompressedSparseAttention2, batch: tuple, plan: CPBatchPlan, grad: torch.Tensor
) -> tuple:
    """Keep detached gradients for the owner reference even after zero_grad."""
    out, state = train_step(module, batch, plan, grad)
    values = {
        "out": out,
        "dx": batch[0].grad,
        "dq": module.indexer.q_b_proj.weight.grad,
        "dk": module.indexer.wk.weight.grad,
        "dw": module.indexer.weights_proj.weight.grad,
        "kv": module.kv_proj.weight.grad,
        "sinks": module.sinks.grad,
    }
    return state.require_topk_indices(2, 2).detach(), values


def compare_step(result: tuple, reference: tuple) -> dict:
    """Measure each variant relative to the owner baseline before collecting times."""
    ids, values = result
    reference_ids, ref = reference
    change = compare(ids, reference_ids)
    rel = {
        k: float((v.float() - ref[k].float()).norm() / ref[k].float().norm().clamp_min(1e-18))
        for k, v in values.items()
    }
    norms = {k: float(v.float().norm()) for k, v in values.items()}
    if not all(math.isfinite(v) and v > 0 for v in norms.values()) or not all(
        math.isfinite(v) for v in rel.values()
    ):
        raise RuntimeError(f"Invalid output or gradient norms {norms}, errors {rel}")
    return {"diff": change, "rel": rel, "norm": norms, "samples": []}


def measure_step(
    module: CPCompressedSparseAttention2, batch: tuple, plan: CPBatchPlan, grad: torch.Tensor, events: list
) -> list[float]:
    """Return event timings, wall time and incremental allocated memory in MiB."""
    synchronize()
    start, middle, end = events
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    t = time.perf_counter()
    start.record()
    result = train_step(module, batch, plan, grad, middle)
    end.record()
    torch.npu.synchronize()
    wall_ms = (time.perf_counter() - t) * 1000
    peak = (torch.npu.max_memory_allocated() - baseline) / 1048576
    del result
    return [start.elapsed_time(end), start.elapsed_time(middle), middle.elapsed_time(end), wall_ms, peak]


def _checked_paths(
    module: CPCompressedSparseAttention2, batch: tuple, plan: CPBatchPlan, grad: torch.Tensor
) -> tuple:
    """Record actual dispatch and rotation during the untimed check, including gate fallbacks."""
    paths = {"worker": False, "early": False, "partial": False}
    dispatch = module.indexer._launch_selection
    defer = module._can_defer_compression
    rotate = module.indexer._worker_partial_rotary_mul

    def _dispatch(*args, **kwargs):
        paths["worker"] = True
        return dispatch(*args, **kwargs)

    def _defer(*args, **kwargs):
        paths["early"] = defer(*args, **kwargs)
        return paths["early"]

    def _rotate(*args, **kwargs):
        paths["partial"] = True
        return rotate(*args, **kwargs)

    with (
        patch.object(module.indexer, "_launch_selection", _dispatch),
        patch.object(module, "_can_defer_compression", _defer),
        patch.object(module.indexer, "_worker_partial_rotary_mul", _rotate if rotate is not None else None),
    ):
        result = check_step(module, batch, plan, grad)
    if paths["worker"] != (plan.for_ratio(2).worker_route is not None):
        raise RuntimeError("Execution and host plan disagree on worker dispatch")
    return result, paths


def full(
    ctx: CPContext,
    module: CPCompressedSparseAttention2,
    docs: tuple[int, ...],
    width: int,
    kind: str,
    spec: dict,
    args: Namespace,
    op: Callable | None,
    id_group: dist.ProcessGroup | None = None,
) -> dict:
    """Compare identical weights with only the execution plan and requested schedule varied."""
    batch = inputs(ctx, module, docs, width, kind)
    grad = torch.randn_like(batch[0]) * 0.001
    modes = args.modes.split(",")
    dispatch = module.indexer._launch_selection
    split = False

    def launch(*a, **kw):
        receipt = dispatch(*a, **kw)
        if split:
            receipt.group = id_group
        return receipt

    def prepare(name):
        nonlocal split
        split = name.endswith("_sid")
        tag = name.removesuffix("_sid")
        plan = spec[tag]
        configure(module, plan, tag in ("early", "both"), op if tag in ("partial", "both") else None)
        batch[0].grad = None
        module.zero_grad(set_to_none=True)
        return plan

    # Keep the default launcher untouched outside the independent-return experiment.
    with patch.object(module.indexer, "_launch_selection", launch) if id_group is not None else nullcontext():
        data = {}
        reference = None
        for name in modes:
            plan = prepare(name)
            result, paths = _checked_paths(module, batch, plan, grad)
            if name == "none":
                reference = result
            data[name] = compare_step(result, reference)
            data[name]["paths"] = paths
            del result
        del reference
        gc.collect()
        events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
        rng = random.Random(996)
        for step in range(-args.warm, args.reps):
            order = modes.copy()
            rng.shuffle(order)
            for name in order:
                plan = prepare(name)
                sample = measure_step(module, batch, plan, grad, events)
                if step >= 0:
                    data[name]["samples"].append(sample)
    module.zero_grad(set_to_none=True)
    return {"local": width, "kind": kind, "docs": docs, "ops": ops.used_backends(), "data": data}


def ablate(
    ctx: CPContext,
    module: CPCompressedSparseAttention2,
    docs: tuple[int, ...],
    width: int,
    kind: str,
    spec: dict,
    args: Namespace,
) -> dict:
    """Fixed task IDs. Keep stream dependencies. Never train or report memory on cached activations."""
    plan = spec["place"] if spec["place"].for_ratio(2).worker_route is not None else spec["force"]
    configure(module, plan, args.early, None)
    x, emb, positions, packed = inputs(ctx, module, docs, width, kind)
    project, rotate = module.indexer.q_b_proj.forward, module.indexer._apply_worker_rope
    cached = {}
    calls = []

    def proj(qr):
        if torch.is_grad_enabled():
            return project(qr)
        if mode == "fill":
            calls.append("worker")
        if mode in ("skip_gemm", "skip_both", "copy_gemm"):
            return cached["gemm"].clone() if mode == "copy_gemm" else cached["gemm"]
        v = project(qr)
        if mode == "fill":
            cached["gemm"] = v.detach().clone()
        return v

    def rope(q, c, s):
        assert not torch.is_grad_enabled()
        if mode in ("skip_rope", "skip_both", "copy_rope"):
            return cached["rope"].clone() if mode == "copy_rope" else cached["rope"]
        v = rotate(q, c, s)
        if mode == "fill":
            cached["rope"] = v.detach().clone()
        return v

    def call():
        state = SharedCompressedAttentionState()
        out = module(
            x,
            emb,
            positions,
            None,
            shared_attention_state=state,
            packed_seq_params=packed,
            cp_batch_plan=plan,
        )[0]
        return state.require_topk_indices(2, 2), out.detach()

    module.indexer.q_b_proj.forward = proj
    module.indexer._apply_worker_rope = rope
    try:
        mode = "fill"
        ref = call()
        assert len(calls) == 1 and set(cached) == {"gemm", "rope"}
        methods = ["actual", "skip_gemm", "skip_rope", "skip_both", "copy_gemm", "copy_rope"]
        data = {k: {"samples": []} for k in methods}
        for mode in methods:
            ids, out = call()
            data[mode]["diff"] = compare(ids, ref[0])
            data[mode]["out_rel"] = float(
                (out.float() - ref[1].float()).norm() / ref[1].float().norm().clamp_min(1e-20)
            )
            assert data[mode]["diff"][0] == 0 and data[mode]["out_rel"] < 1.0e-4
        del ids, out, ref
        a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        rng = random.Random(7432)
        for i in range(-args.warm, args.reps):
            rng.shuffle(methods)
            for mode in methods:
                synchronize()
                a.record()
                res = call()
                b.record()
                torch.npu.synchronize()
                if i >= 0:
                    data[mode]["samples"].append([a.elapsed_time(b)])
                del res
        return {
            "local": width,
            "kind": kind,
            "docs": docs,
            "data": data,
            "early": args.early,
            "placement": (plan is spec["place"]),
            "ops": ops.used_backends(),
        }
    finally:
        module.indexer.q_b_proj.forward = project
        module.indexer._apply_worker_rope = rotate
