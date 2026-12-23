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
"""Run Direct RD HCCL checks once before training, outside the model's forward path."""
import argparse
import os
import secrets
from datetime import timedelta

import torch
import torch.distributed as dist

from hyper_parallel.components.modules.attention.kimi_delta_attention.direct_rd import KDAStateDirectRD
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo


def _check_parameters(rd, heads, repeats):
    # Validate configuration collectively before any participant posts an unmatched P2P.
    options = [heads, repeats, rd.shard_size, int(rd.document_routing),
               int(rd.exchange.batch_p2p), int(rd.transport is not None)]
    local = torch.tensor([*options, secrets.randbelow(1 << 23)], device=rd.device, dtype=torch.int32)
    peers = [torch.empty_like(local) for _ in range(rd.size)]
    dist.all_gather(peers, local, group=rd.exchange.group)
    values = torch.stack(peers).tolist()
    if any(row[:-1] != options for row in values):
        raise ValueError("All ranks must check the same Direct RD configuration")
    if rd.transport is not None or rd.size <= rd.shard_size or heads % rd.shard_size or min(heads, repeats) < 1:
        raise ValueError("Use HCCL, positive repeats, divisible heads and at least two outer RD participants")
    return values[0][-1]


@torch.no_grad()
def check_direct_rd(rd: KDAStateDirectRD, heads: int, repeats: int = 5) -> int:
    """Check dense and pruned edges in both directions on the bound state group.

    Call once on every rank in the same order. No optimizer, RNG or model state is updated.

    Args:
        rd: Configured Direct RD instance from the bound layer.
        heads: Head count per state rank, before any summary sharding.
        repeats: Number of times to rotate through the document layouts.

    Returns:
        Number of verified receives across all ranks. Corruption aborts the whole group.
    """
    seed = _check_parameters(rd, heads, repeats)
    length = 128
    end = rd.size * length
    cuts = ((0, end), (0, *range(43, end, length), end), (0, length, end))
    checks = []
    sequence = 0
    for _ in range(repeats):
        for offsets in cuts:
            info = PackedSequenceInfo(offsets, rd.rank * length, (rd.rank + 1) * length)
            for reverse in (False, True):
                plan = rd.directional_plan(info, length, reverse)
                steps, shape, lane = rd._route(plan, (1, heads, 128, 128), reverse)
                # Use the same phase numbers even on ranks that skip a suffix of the scan.
                for level, step in enumerate(steps):
                    stamp = seed + (sequence + level) * rd.size
                    outgoing = None
                    if step.destination is not None:
                        outgoing = _pattern(shape, step.send_state, stamp + rd.rank, rd.device)
                    incoming = rd._transfer(outgoing, step, shape, lane, None)
                    if step.source is not None:
                        expected = _pattern(shape, step.receive_state, stamp + lane[step.source], rd.device)
                        checks.append((incoming == expected).all())
                sequence += len(rd.distances)
    correct = torch.stack(checks).int().sum(dtype=torch.int32) if checks else 0
    total = torch.tensor([len(checks), len(checks)], device=rd.device, dtype=torch.int32)
    total[1] -= correct
    dist.all_reduce(total, group=rd.exchange.group)
    count, errors = total.tolist()
    if not count or errors:
        raise RuntimeError(f"Direct RD transport failed with {errors} corrupt receives out of {count}")
    return count


def _pattern(shape, state_only, stamp, device):
    # Include the element position to detect head, row and column permutations.
    width = 128 if state_only else 256
    numel = shape[1] * shape[2] * width
    values = torch.arange(numel, dtype=torch.int32, device=device)
    return values.add_(stamp % (1 << 23)).remainder_(1 << 24).float().view(*shape[:-1], width)


def main():
    """Exercise a flat world group. Use check_direct_rd directly for a bound subgroup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=96)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-p2p", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        rd = KDAStateDirectRD(dist.group.WORLD, dist.get_rank(), tuple(range(dist.get_world_size())))
        rd.initialize_group()
        rd.configure(None, early=False, shard_group=None, heads=args.heads, batch_p2p=args.batch_p2p)
        count = check_direct_rd(rd, args.heads, args.repeats)
        if rd.rank == 0:
            print(f"Direct RD verified {count} receives with batch_p2p={args.batch_p2p}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
