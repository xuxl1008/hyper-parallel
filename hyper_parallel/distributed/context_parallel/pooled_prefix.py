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
"""Combined causal prefix exchange for raw and pooled sparse-attention banks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.core.utils.communication import (
    _is_tracing_or_compiling, differentiable_all_to_all_single_async, wait_async_tensor,
)
from hyper_parallel.distributed.context_parallel.sequence_dispatch import document_prefix_route


def validate_prefix_group(context: Any) -> None:
    """Check the peer order assumed by both the raw and pooled prefix dispatchers.

    Args:
        context: Bound sequence-parallel group and logical mesh.
    """
    ranks = getattr(context.mesh, "rank_list", None)
    if ranks is not None and context.size > 1:
        if tuple(ranks) != tuple(dist.get_process_group_ranks(context.mesh.get_group())):
            raise ValueError("Sparse prefix_a2av requires matching process group and mesh rank order")


@dataclass
class PooledPrefix:
    """A single B1 exchange with variable row counts and a local bypass for both banks."""

    local: tuple[torch.Tensor, ...]
    received: torch.Tensor | None
    send: torch.Tensor | None
    splits: tuple[tuple[int, ...], ...]
    raw_shapes: tuple[torch.Size, ...]
    features: tuple[int, ...]
    waited: bool = False

    def wait(self) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Restore per-bank document order, including empty remote backward edges."""
        if self.waited:
            raise RuntimeError("A pooled prefix handle cannot be waited twice")
        self.waited = True
        banks = self.local
        if self.received is not None:
            payload = self.received if _is_tracing_or_compiling() else wait_async_tensor(self.received)
            sizes = [count for peer in self.splits for count in peer]
            pieces = payload.split(sizes)
            self.send = None
            banks = tuple(torch.cat([*(part.view(-1, bank.shape[1]) for part in pieces[i::2]), bank])
                          for i, bank in enumerate(banks))
        main, pooled = banks
        raw = tuple(tensor.reshape(1, main.shape[0], *shape[2:])
                    for tensor, shape in zip(main.split(self.features, -1), self.raw_shapes))
        return raw, pooled.unsqueeze(0)


def launch_pooled_prefix(raw: tuple[torch.Tensor, ...], pooled: torch.Tensor,
                         boundaries: tuple[int, ...], ratio: int, context: Any) -> PooledPrefix:
    """Send the two banks in one autograd operation, without capacity padding.

    Args:
        raw: Co-located B1 source KV tensors, each shaped [1, local_length, ...].
        pooled: Completed blocks owned by their last token, with shape [blocks, features].
        boundaries: Global document offsets starting with zero.
        ratio: Raw tokens per complete block.
        context: Bound CP context in sequence order.
    """
    length = raw[0].shape[1]
    routes = tuple(document_prefix_route(boundaries, length, context.size, context.rank, r) for r in (1, ratio))
    if raw[0].shape[0] != 1 or pooled.ndim != 2 or pooled.shape[0] != routes[1].local_length:
        raise ValueError("Pooled prefix exchange requires B1 and the exact source-owned block count")
    flat = tuple(tensor.flatten(2) for tensor in raw)
    banks = (torch.cat(flat, -1).squeeze(0), pooled)
    shapes = tuple(tensor.shape for tensor in raw)
    features = tuple(tensor.shape[-1] for tensor in flat)
    if not any(route.needs_exchange for route in routes):
        return PooledPrefix(banks, None, None, (), shapes, features)
    # Every remote interval precedes the consumer's complete local shard.
    # Packing both banks in peer order keeps the backward collective order fixed.
    pieces, inputs, outputs = [], [], []
    for peer in range(context.size):
        rows = tuple(bank.narrow(0, route.send_offsets[peer], route.input_splits[peer]).reshape(-1)
                     for bank, route in zip(banks, routes))
        pieces.extend(rows)
        inputs.append(sum(part.numel() for part in rows))
        outputs.append(tuple(route.output_splits[peer] * bank.shape[1] for bank, route in zip(banks, routes)))
    send = torch.cat(pieces)
    group = context.mesh.get_group()
    counts = [sum(peer) for peer in outputs]
    # Empty slices have no non-view gradient consumer to trigger a lazy wait.
    if send.requires_grad and send.numel() == 0 and not _is_tracing_or_compiling():
        send.register_hook(wait_async_tensor)
    received = differentiable_all_to_all_single_async(send, inputs, counts, group)
    return PooledPrefix(banks, received, send, tuple(outputs), shapes, features)
