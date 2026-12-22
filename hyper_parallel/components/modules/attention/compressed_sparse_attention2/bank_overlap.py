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
"""Order the two shared CSA2 gradient collectives around independent backward work."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.distributed.context_parallel.sequence_dispatch import launch_dispatch_gradient


@dataclass
class _GatherGradient:
    """An asynchronous reduce-scatter with the same owner padding as compressed gather."""

    output: torch.Tensor
    count: int
    send: torch.Tensor
    handle: Any

    def wait(self):
        """Drop only the local owner's padding, including the zero-owner case."""
        self.handle.wait()
        return self.output[:self.count]


def _reverse_gather(grad, counts, rank, group):
    """Restore the owner slots of a compact sequence-first gradient."""
    capacity = max(counts)
    if min(counts) == capacity:
        send = grad.contiguous()
    else:
        send = grad.new_zeros((capacity * len(counts), *grad.shape[1:]))
        cursor = 0
        for owner, count in enumerate(counts):
            if count:
                send.narrow(0, owner * capacity, count).copy_(grad.narrow(0, cursor, count))
                cursor += count
    output = grad.new_empty((capacity, *grad.shape[1:]))
    handle = dist.reduce_scatter_tensor(output, send, group=group, async_op=True)
    return _GatherGradient(output, counts[rank], send, handle)


@dataclass
class BankGradient:
    """One shared bank's inverse operation, scoped to one producer invocation."""

    name: str
    group: Any
    rank: int
    counts: tuple[int, ...]
    route: Any = None
    pending: Any = None

    def launch(self, grad: torch.Tensor) -> None:
        """All consumers have contributed to the same autograd output at this point."""
        if self.pending is not None:
            raise RuntimeError("A shared bank gradient is already in flight")
        rows = grad.movedim(1, 0)
        if self.route is not None:
            self.pending = launch_dispatch_gradient(rows, self.route, self.group)
        else:
            self.pending = _reverse_gather(rows, self.counts, self.rank, self.group)

    def finish(self) -> torch.Tensor:
        """Return the original local bank gradient at the producer boundary."""
        if self.pending is None:
            raise RuntimeError("Missing shared bank gradient launch")
        result = self.pending.wait()
        self.pending = None
        return result.movedim(0, 1).contiguous()


class _Producer(torch.autograd.Function):
    """The empty dependency orders the wait after the independent query projection."""

    @staticmethod
    def forward(ctx, query_residual, owner, inverse):
        ctx.inverse = inverse
        return query_residual, owner.new_empty(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dqr, dependency):
        del dependency
        return dqr, ctx.inverse.finish(), None


class _Consumer(torch.autograd.Function):
    """Release the query branch only after submitting the accumulated inverse."""

    @staticmethod
    def forward(ctx, query, bank, dependency, inverse):
        del dependency
        ctx.inverse = inverse
        return query, bank

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dq, dbank):
        ctx.inverse.launch(dbank)
        return dq, None, dbank.new_empty(0), None


class SharedBankOverlap:
    """Full-layer schedule connecting both detached transports to their original owners.

    The main consumer follows auxiliary loss attachment. The index consumer
    precedes it. Autograd thus runs main launch, KLGrad, index launch, query
    projection backward, and finally the waits. Reuse layers need no hooks.
    """

    def __init__(self, qr: torch.Tensor, compressed: torch.Tensor, route: Any,
                 counts: tuple[int, ...], context: Any) -> None:
        """Bind local main KV and borrow the existing context-parallel group."""
        group = context.mesh.get_group()
        self.main = BankGradient("main", group, context.rank, counts, route)
        self.index = BankGradient("index", group, context.rank, counts)
        self.qr, self.main_dependency = _Producer.apply(qr, compressed, self.main)
        self.index_dependency = None
        self.query = None

    def bind_index(self, key: torch.Tensor) -> torch.Tensor:
        """Attach the true local index projection before main Q expansion."""
        self.qr, self.index_dependency = _Producer.apply(self.qr, key, self.index)
        return key.detach()

    def expose_index(self, bank: torch.Tensor) -> torch.Tensor:
        """Publish the very same differentiable K to Full and Reindex."""
        self.query, bank = _Consumer.apply(self.query, bank.detach(), self.index_dependency, self.index)
        return bank

    def expose_main(self, query: torch.Tensor, bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Publish the main KV once the Full layer's auxiliary loss is attached."""
        return _Consumer.apply(query, bank.detach(), self.main_dependency, self.main)
