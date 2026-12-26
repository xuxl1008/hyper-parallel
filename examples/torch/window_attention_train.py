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
"""Compare mixed Qwen3 training steps with identical synthetic documents on Ascend.

Run with torchrun --standalone --nproc-per-node=4 examples/torch/window_attention_train.py
Each step includes two microbatches, global supervised-token normalization,
CP gradient summation and AdamW on FP32 master parameters. Inputs are prebuilt.
"""

import argparse
import json
import os
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from hyper_parallel import init_device_mesh
from hyper_parallel.components import ops as operators
from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.batching.get_batch import TextParallelBatch
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM


_VOCAB = 4096
_CASES = ("fixed/ulysses", "fixed/window_a2av", "fixed/window_p2p",
          "packed/ulysses", "packed/window_a2av", "packed/window_p2p")
_EXTRA_CASES = ("fixed/window_a2av_native", "packed/window_a2av_native",
                "physical/window_p2p", "physical/window_a2av_native",
                "ordered/window_p2p", "ordered/window_a2av_native")


def _documents(valid, seed, lengths=None):
    generator = torch.Generator().manual_seed(seed)
    first, second = valid * 5 // 9, valid * 2 // 7
    documents = []
    for size in lengths or (first, second, valid - first - second):
        tokens = torch.randint(1, _VOCAB, (size,), generator=generator)
        # Shift inside each original document. The prompt still contributes K/V.
        targets = torch.roll(tokens, -1)
        targets[:4] = -100
        targets[-1] = -100
        documents.append({"input_ids": tokens, "labels": targets, "token_valid_mask": torch.ones_like(tokens).bool()})
    return documents


def _batches(args, case, device):
    layout, strategy = case.split("/")
    size = 1 if layout == "unsharded" else dist.get_world_size()
    collate = TextPackingCollator(alignment_size=size, pad_to_length=args.capacity if layout == "fixed" else None,
                                  cp_size=size, swa_window=args.window if layout == "ordered" else None)
    runtime = TextParallelBatch(
        mesh_context=SimpleNamespace(sequence_parallel=False), device=device, tokenizer=None, data_config={},
        pp_shared_data=False, source_type="online", attention_mode="compressed", reset_position_ids=True,
        runtime_input_adapter=PackedAttentionRuntime(window_padding=strategy != "ulysses" and layout != "physical"),
        dataloader_context=DataLoaderParallelContext(cp_world_size=size, cp_rank=dist.get_rank() % size),
    )
    result = []
    for seed in (47, 83):
        batch = collate(_documents(args.valid, seed, args.lengths))
        boundaries = batch["cu_seq_lens"].tolist()
        inputs, loss = runtime(iter([batch]))
        # Both schedules use global document boundaries. Bypass HF's square mask builder on the baseline.
        if strategy == "ulysses":
            inputs["attention_mask"] = {"full_attention": None, "sliding_attention": None}
        inputs.pop("labels")
        shifted = inputs.pop("shift_labels")
        targets = shifted.masked_fill(loss["loss_mask"] == 0, -100)
        result.append((inputs, targets))
    count = sum((targets != -100).sum() for _, targets in result)
    if size > 1:
        dist.all_reduce(count)
    if int(count) != 2 * (args.valid - 5 * (len(args.lengths) if args.lengths else 3)):
        raise ValueError("The packed targets changed the supervised-token count")
    return result, int(count), boundaries


def _model(mesh, device, strategy, window):
    torch.manual_seed(134)
    width = 128 if device.type == "cpu" else 1024
    config = Qwen3Config(
        vocab_size=_VOCAB, hidden_size=width, intermediate_size=2 * width, num_hidden_layers=4,
        num_attention_heads=16, num_key_value_heads=4, head_dim=width // 16, use_cache=False,
        layer_types=["full_attention"] + ["sliding_attention"] * 3, use_sliding_window=True,
        sliding_window=window, attn_implementation="eager", tie_word_embeddings=False,
    )
    config.ulysses_cp_size = 1 if mesh is None else mesh.size()
    config.cp_comm_overlap = True
    if strategy != "ulysses":
        config.swa_cp_strategy = strategy.removesuffix("_native")
        config.swa_a2av_native = strategy.endswith("_native")
    model = Qwen3ForCausalLM(config, context={"cp_size": config.ulysses_cp_size})
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    model.to(device=device, dtype=dtype).train()
    if mesh is not None:
        binding = SimpleNamespace(cp_context=CPContext(mesh))
        for layer in model.model.layers:
            layer.self_attn.bind_parallel(binding)
    return model


def _run_case(args, case, mesh, device):
    if case.startswith("unsharded/"):
        mesh = None
    size = 1 if mesh is None else mesh.size()
    synchronize = torch.get_device_module(device).synchronize
    batches, count, boundaries = _batches(args, case, device)
    model = _model(mesh, device, case.split("/")[1], args.window)
    params = tuple(model.parameters())
    master = torch.nn.Parameter(torch.cat([p.detach().flatten() for p in params]).float())
    optimizer = torch.optim.AdamW([master], lr=1e-4, foreach=False)
    sizes = [p.numel() for p in params]

    def train():
        model.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        total = master.new_zeros(())
        for inputs, targets in batches:
            logits = model(**inputs).logits
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="sum") / count
            loss.backward()
            total += loss.detach()
        master.grad = torch.cat([p.grad.flatten() for p in params]).float()
        if size > 1:
            dist.all_reduce(total)
            dist.all_reduce(master.grad)
        optimizer.step()
        with torch.no_grad():
            for param, part in zip(params, master.split(sizes)):
                param.copy_(part.view_as(param))
        return total

    # Check the first update separately. All schedules start from the same seed and optimizer state.
    initial = master.detach().clone()
    first_loss = train()
    gradient = master.grad.clone()
    update = master.detach() - initial
    for _ in range(args.warmup):
        train()
    synchronize()
    durations, submitted, losses = [], [], []
    for _ in range(args.repeat):
        dist.barrier()
        synchronize()
        start = perf_counter()
        losses.append(train())
        submitted.append(1000 * (perf_counter() - start))
        synchronize()
        durations.append(1000 * (perf_counter() - start))
    # Host return includes blocking calls in train(). The slowest submitter and
    # the last rank to finish the step need not be the same worker.
    samples = torch.tensor([durations, submitted], device=device)
    dist.all_reduce(samples, op=dist.ReduceOp.MAX)
    values, host_times = samples.tolist()
    elapsed = median(values)
    metrics = {
        "case": case, "cp": size, "window": args.window, "device": device.type, "cu_seq_lens": boundaries,
        "physical": batches[0][0]["input_ids"].shape[1] * size, "valid": args.valid,
        "supervised": count, "p50_ms": elapsed, "p95_ms": sorted(values)[ceil(args.repeat * 0.95) - 1],
        "host_return_p50_ms": median(host_times),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "valid_tokens_s": 2000 * args.valid / elapsed, "first_loss": float(first_loss),
        "last_loss": float(losses[-1]), "warmup": args.warmup, "repeat": args.repeat,
    }
    snapshots = (torch.stack([first_loss, *losses]), gradient, update, master.detach() - initial)
    if args.profile_dir is not None:
        # Load the optional torch_npu profiler only on the Ascend trace path.
        if __package__:
            from .window_attention_cp import capture_profile
        else:
            from window_attention_cp import capture_profile
        capture_profile(train, args.profile_ranks, args.profile_dir / case.replace("/", "_"))
    return metrics, snapshots


def _compare(args, mesh, device, round_id):
    cases = list(args.cases)
    if round_id % 2 == 0:
        cases[1:] = reversed(cases[1:])
    if device.type == "cpu":
        cases.insert(0, "unsharded/ulysses")
    reference = None
    for case in cases:
        metrics, actual = _run_case(args, case, mesh, device)
        if reference is None:
            reference = actual
        differences = torch.stack([(x - ref).norm() / ref.norm().clamp_min(1e-8)
                                   for x, ref in zip(actual, reference)])
        dist.all_reduce(differences, op=dist.ReduceOp.MAX)
        metrics["relative_l2_loss_grad_update_final_delta"] = differences.tolist()
        metrics["reference"] = cases[0]
        metrics["round"] = round_id
        flipped = actual[1] * reference[1] < 0
        metrics["grad_sign_flip_fraction"] = float(flipped.float().mean())
        delta_squared = (actual[2] - reference[2]).square()
        metrics["update_error_share_sign_flips"] = float(
            (delta_squared * flipped).sum() / delta_squared.sum().clamp_min(1e-20))
        if dist.get_rank() == 0:
            print("TRAIN " + json.dumps(metrics), flush=True)
        if not torch.isfinite(differences).all() or differences[0] > 0.01 or differences[1] > 0.05:
            raise AssertionError(f"Unstable loss or first gradient for {case}")
        if device.type == "cpu" and (differences[1] > 1e-4 or differences[2] > 1e-3):
            raise AssertionError(f"FP32 gradient or parameter update disagrees with CP1 for {case}")
        del actual


def main() -> None:
    """Train matched full/SWA configurations and compare losses, gradients and parameter updates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="npu")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--capacity", type=int, default=32768)
    parser.add_argument("--valid", type=int, default=24573)
    parser.add_argument("--lengths", nargs="+", type=int, help="Document sizes overriding --valid, minimum 6 each")
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--cases", choices=_CASES + _EXTRA_CASES, nargs="+", default=_CASES)
    parser.add_argument("--deterministic", action="store_true",
                        help="Require deterministic PyTorch kernels for the numerical control")
    parser.add_argument("--profile-dir", type=Path, help="Capture five extra optimizer steps after measurement")
    parser.add_argument("--profile-ranks", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    if args.lengths:
        if min(args.lengths) < 6:
            parser.error("each document needs at least six tokens")
        args.valid = sum(args.lengths)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    if args.profile_dir and (args.device != "npu" or args.rounds != 1 or len(set(args.cases)) != len(args.cases)):
        parser.error("profiling requires one Ascend round with distinct cases")
    if args.device == "cpu" and args.capacity > 2048:
        parser.error("for the CPU FP32 check use --capacity 512 --valid 381 --window 32")
    device = torch.device("cpu")
    if args.device == "npu":
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
    dist.init_process_group("gloo" if device.type == "cpu" else "hccl")
    try:
        size = dist.get_world_size()
        if size < 2 or 16 % size or args.capacity % size:
            parser.error("CP must divide the 16 query heads and the physical capacity")
        if args.profile_dir and any(r < 0 or r >= size for r in args.profile_ranks):
            parser.error("profile ranks must be global CP ranks")
        if min(args.repeat, args.rounds) < 1 or args.warmup < 0 or not 64 <= args.valid <= args.capacity:
            parser.error("invalid iteration count or valid token budget")
        if not 1 <= args.window <= ceil(args.valid / size) + 1:
            parser.error("the compact shard must be long enough for one-hop exchange")
        mesh = init_device_mesh(device.type, (size,), mesh_dim_names=("cp",))
        if device.type == "npu":
            operators.ops.set_backends({"attention": "torch_npu"})
        for round_id in range(1, args.rounds + 1):
            _compare(args, mesh, device, round_id)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
