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
"""Exercise the real V4.1 Full -> Reindex -> Reuse attention stack on localhost."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from itertools import accumulate, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.checkpoint import DefaultDeviceType
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

from hyper_parallel.components.losses.aux_loss import set_aux_loss_scale
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    SharedCompressedAttentionState,
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.cp_compressed_sparse_attention2 import (
    CPCompressedSparseAttention2,
)
from hyper_parallel.core.activation_memory.api import checkpoint_wrapper
from hyper_parallel.distributed.context_parallel.batch_plan import (
    CPBatchPlanConfig,
    prepare_cp_batch,
)
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding
from tests.common.rms_norm_reference import rms_norm_reference


def make_layers(ctx: CPContext, r: int, mode: str, comm: str, main: str) -> torch.nn.ModuleList:
    """Build identical small FP32 Full, Reindex and Reuse layers for each run."""
    settings = {
        "vocab_size": 64,
        "hidden_size": 32,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "q_lora_rank": 16,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "layer_types": ["sliding_attention"] * 3,
        "mlp_layer_types": ["moe"] * 3,
        "swiglu_limit": 1.5,
        "sliding_window": 4,
        "o_groups": 2,
        "o_lora_rank": 8,
        "index_n_heads": 2,
        "index_head_dim": 8,
        "index_topk": 3,
        "partial_rotary_factor": 0.5,
    }
    cfg = DeepseekV4Config.from_dict(settings)
    cfg.v41_compress_ratios = [r, r, r]
    cfg.v41_kv_source_layer_ids = [0]
    cfg.v41_index_source_layer_ids = [0, 1]
    cfg.v41_candidate_source_layer_id = -1
    cfg.v41_indexer_loss_coeff = 0.01
    torch.manual_seed(197)
    layers = torch.nn.ModuleList()
    for i in range(3):
        module = CPCompressedSparseAttention2(
            config=cfg,
            layer_idx=i,
            indexer_load_balance=mode,
            indexer_balance_block_size=2 if mode in ("greedy", "hybrid") else None,
            indexer_zigzag_min_length=12 if mode == "hybrid" else None,
            index_k_comm=comm,
            main_kv_comm=main,
        )
        with torch.no_grad():
            for name, w in module.named_parameters():
                if "norm" in name and w.ndim == 1:
                    w.fill_(1.0)
                else:
                    w.normal_(0, 0.11)
        module.enable_early_indexer_dispatch(True)
        module.bind_parallel(ParallelBinding(MeshBinding(SimpleNamespace(tp_size=1)), ctx))
        layers.append(module.train())
    return layers


def check(
    ctx: CPContext,
    docs: tuple[int, ...],
    ratio: int,
    mode: str,
    comm: str,
    main: str,
    budget: int,
    id_group: dist.ProcessGroup | None = None,
) -> dict:
    """Check unmoved owners, exact IDs, all parameter gradients and checkpoint replay."""
    local_rows = sum(docs) // ctx.size
    torch.manual_seed(8751 + ctx.rank)
    x = torch.randn((1, local_rows, 32))
    dy = torch.randn_like(x)
    seq = torch.cat([torch.arange(d) for d in docs])[ctx.rank * local_rows : (ctx.rank + 1) * local_rows][
        None
    ]
    phase = seq[:, :, None] * 10000.0 ** (-torch.arange(4).float() / 4)
    emb = {k: (phase.cos(), phase.sin()) for k in ("main", "compress")}
    packed = SharedCompressedPackedSequence(
        torch.tensor([0, *accumulate(docs)]), ctx.rank * local_rows, local_rows, local_rows * ctx.size
    )
    packed = packed.prepare(x.device, (ratio,))
    spec = CPBatchPlanConfig(
        ctx.size,
        ctx.rank,
        ratios=(ratio,),
        windows=(4,),
        mode=mode,
        block_size=2 if mode != "zigzag" else None,
        zigzag_min_length=12 if mode == "hybrid" else None,
        index_k_comm=comm,
        main_kv_comm=main,
        min_saved_pairs_per_query=budget,
        refine_indexer=mode != "zigzag",
        indexer_node_ids=(0,) * ctx.size,
    )
    batch = prepare_cp_batch(docs, spec)
    decision = batch.for_ratio(ratio).decision

    def run(candidate, plan, recompute=False):
        layers = make_layers(ctx, ratio, candidate, comm, main)
        state = SharedCompressedAttentionState()
        count = []

        def record(fn):
            def counted(*args, **kwargs):
                count.append(True)
                receipt = fn(*args, **kwargs)
                if id_group is not None:
                    receipt.group = id_group
                return receipt

            return counted

        hidden = x.clone().requires_grad_()
        t = hidden
        values = {}
        for i, module in enumerate(layers):
            if i < 2:
                module.indexer._launch_selection = record(module.indexer._launch_selection)
                if recompute:
                    module.indexer.enable_selection_exclude()
            wrapped = checkpoint_wrapper(module) if recompute else module
            t = wrapped(
                t, emb, seq, None, shared_attention_state=state, packed_seq_params=packed, cp_batch_plan=plan
            )[0]
            values["out" + str(i)] = t.detach()
            if i < 2:
                values["idx" + str(i)] = state.require_topk_indices(i, i).detach()
        t.backward(dy)
        assert len(count) == (2 if plan is not None and decision.enabled else 0), (count, decision)
        values["dx"] = hidden.grad
        values.update({name: w.grad for name, w in layers.named_parameters() if w.grad is not None})
        assert "0.indexer.wk.weight" in values and "1.indexer.q_b_proj.weight" in values
        assert values["0.indexer.wk.weight"].abs().max() > 0
        return values

    ref = run("none", None)
    max_diffs = []
    for checkpoint in (False, True):
        opt = run(mode, batch, checkpoint)
        assert ref.keys() == opt.keys()
        delta = 0.0
        for k, reference in ref.items():
            if k.startswith("idx"):
                assert torch.equal(opt[k], reference)
            torch.testing.assert_close(opt[k], reference, atol=1.0e-6, rtol=1.0e-5, msg=lambda s: k + " " + s)
            delta = max(delta, (reference - opt[k]).abs().max().item())
        max_diffs.append(delta)
    value = torch.tensor(max_diffs, dtype=torch.float64)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return {
        "r": ratio,
        "layout": docs,
        "mode": mode,
        "comm": comm,
        "main": main,
        "decision": vars(decision),
        "tensors": len(ref),
        "max_abs_diff": value[0].item(),
        "checkpoint_max_diff": value[1].item(),
    }


def worker(rank: int, size: int, store: str) -> None:
    """Compare the same packed sequences across all local Gloo ranks."""
    dist.init_process_group(
        "gloo", init_method=store, rank=rank, world_size=size, timeout=timedelta(seconds=50)
    )
    try:
        ctx = CPContext(init_device_mesh("cpu", (size,), mesh_dim_names=("cp",)))
        set_aux_loss_scale(torch.tensor(1.0))
        DefaultDeviceType.set_device_type("cpu")
        id_group = dist.new_group(list(range(size)), backend="gloo") if os.getenv("SPLIT_ID") == "1" else None
        rows = []
        with patch(
            "hyper_parallel.components.modules.common.rms_norm._rms_norm", side_effect=rms_norm_reference
        ):
            for r, comm, main in product(
                (1, 2), ("all_gather", "all_to_all_v"), ("all_gather", "all_to_all_v")
            ):
                for mode, docs, budget in [
                    ("greedy", (4, 11, 7, 6, 1, 3), 0),
                    ("greedy", (16, 16), 0),
                    ("greedy", (8, 8, 8, 8), 0),
                    ("zigzag", (32,), 2),
                    ("hybrid", (21, 3, 8), 0),
                    ("greedy", (32,), 100),
                    ("greedy", (2, 2, 4, 11, 2, 5, 1, 5), 1),
                    ("greedy", (1, 19, 58, 2), 10),
                ]:
                    if size == 8:
                        # Keep eight local rows per rank for the standard 32-row CP4 inputs.
                        docs = tuple(d * 2 for d in docs) if len(docs) < 4 else docs * 2
                        if mode == "hybrid":
                            docs = (41, 15, 8)
                    result = check(ctx, docs, r, mode, comm, main, budget, id_group)
                    if rank == 0:
                        rows.append(result)
        if rank == 0:
            root = Path(os.environ.get("HP_CP_RESULTS", "cp8_results"))
            root.mkdir(exist_ok=True, parents=True)
            suffix = "_sid" if id_group is not None else ""
            output = root / f"gloo{size}{suffix}.json"
            output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(
                output,
                "cases",
                len(rows),
                "enabled",
                sum(row["decision"]["enabled"] for row in rows),
                "max_abs",
                max(max(row["max_abs_diff"], row["checkpoint_max_diff"]) for row in rows),
                flush=True,
            )
        if id_group is not None:
            dist.destroy_process_group(id_group)
    finally:
        dist.destroy_process_group()


def run_local() -> None:
    """Run all local ranks with a private file rendezvous."""
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with TemporaryDirectory() as tmp:
        size = int(os.environ.get("GLOO_CP_SIZE", "4"))
        assert size in (4, 8)
        torch.multiprocessing.start_processes(
            worker, (size, "file://" + tmp + "/gloo"), nprocs=size, start_method="fork"
        )


if __name__ == "__main__":
    run_local()
