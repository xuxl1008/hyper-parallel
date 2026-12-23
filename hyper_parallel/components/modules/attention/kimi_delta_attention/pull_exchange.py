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
"""Experimental Ascend SDMA neighbor transport for native states and document scans."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import NativeStateExchange
from hyper_parallel.core.context_parallel.onesided import StatePullArena
from .document_exchange import DocumentExchange, document_path


def _begin(exchange, arena, forward, source, target):
    if (exchange.ranks != arena.ranks or exchange.group is not arena.group
            or (exchange.batch_size, exchange.heads, 128, 128) != arena.state_shape):
        raise ValueError("State-pull group or state shape mismatch")
    if forward:
        exchange.pull_lease = arena.retain_autograd()
    elif hasattr(exchange, "pull_lease"):
        exchange.pull_lease.check()
    return arena.begin(int(not forward), source, target)


def _join(exchange, transfer):
    entry = transfer.wait_input()
    transfer.finish()
    if transfer.direction and hasattr(exchange, "pull_lease"):
        exchange.pull_lease.complete()
    return entry


@dataclass(frozen=True)
class PullState:
    """Full native S/M and G/N producers, with independent transfer packet count."""

    arena: StatePullArena
    batch_reset: bool = False
    width = 1
    protocol = "sdma_pull"


class PullExchange(NativeStateExchange):
    """Use the ordinary TND plan and recompute cache. Only the relay changes."""

    def receive(self, reference: torch.Tensor, forward: bool) -> Any:
        """Reserve an invocation in the same order on all ranks, including isolated ones."""
        self._state_device = reference.device
        if forward and self._bind_checkpoint_entry(reference):
            return None
        return _begin(self, self.executor.arena, forward, self.peer(forward, True) is not None,
                      self.peer(forward, False) is not None)

    def _exchange_uncached(self, ops, packed, reception, forward, count):
        arena = self.executor.arena
        if reception.sends:
            data = packed.reshape(1, self.heads, 128, 256)
            through = reception.receives and (self.info is None or self.info.num_sequences == 1)
            state = data[..., :128].contiguous()
            matrix = data[..., 128:].contiguous() if through else None
            # This driver consumes immediately. In a split document scan, the
            # consumer can be much later, so its read must remain separate.
            reception.publish_group(state, matrix, 0, arena.packets,
                                    read_after_publish=self.executor.batch_reset and reception.receives and not through)
        entry = _join(self, reception)
        if entry is None:
            entry = torch.zeros(arena.state_shape, dtype=torch.float32, device=self._state_device)
        return entry, None, None


@dataclass(frozen=True, kw_only=True)
class PullDocuments(DocumentExchange):
    """One logical document state, transported as one or more head packets."""

    arena: StatePullArena
    early: bool = False
    sync_source: bool = True
    read_after: str = "consume"

    def __post_init__(self):
        super().__post_init__()
        if self.packet_schedule is not None:
            raise ValueError("State pull uses the fixed packet layout of its arena")
        if self.read_after not in ("offer", "publish", "consume") or (self.early and self.read_after == "consume"):
            raise ValueError("Invalid state-pull read dependency")
        if self.method != "neighbor":
            raise ValueError("SDMA pull supports neighbor states only")

    def relay(self, exchange: NativeStateExchange, forward: bool, reference: torch.Tensor) -> _PullTransaction:
        """Create a transfer for the current document plan and direction."""
        return _PullTransaction(exchange, forward)


class _PullTransaction:
    def __init__(self, exchange, forward):
        self.exchange = exchange
        self.forward = forward
        self.heads = exchange.heads
        self.arena = exchange.executor.arena
        self.path = document_path(exchange.info, exchange.rank, exchange.size, forward)

    @staticmethod
    def scope() -> nullcontext:
        """The arena owns the relay stream independently of the caller's scope."""
        return nullcontext()

    def offer(self) -> None:
        """Reserve the next slot before scheduling any local work."""
        self.tx = _begin(self.exchange, self.arena, self.forward, bool(self.path.sources),
                         bool(self.path.destinations))

    def publish(self, state: torch.Tensor | None, matrix: torch.Tensor | None = None) -> None:
        """Forward a continuous state or publish an independent document endpoint."""
        if self.path.through != (matrix is not None):
            raise ValueError("Only through ranks apply an incoming transition")
        if self.path.destinations:
            transition = None if matrix is None else matrix.float().contiguous()
            self.tx.publish_group(state.float().contiguous(), transition, 0, self.arena.packets)
            # Keep credit checks ahead of the large local epilogue. The event
            # covers only publication, never arrival of a different document.
            if self.exchange.executor.sync_source and not self.path.through:
                self.arena.caller_stream.wait_event(self.tx.last_event)
        self._gate_read("publish")
        if self.exchange.executor.early:
            self.tx.enqueue_input()

    def _gate_read(self, stage):
        # A wait enqueued by the host can run ahead of the caller's independent
        # work. A device event bounds its start without delaying through ranks.
        if (self.path.sources and not self.path.through and self.exchange.executor.read_after == stage):
            ready = torch.npu.Event()
            ready.record()
            self.arena.relay_stream.wait_event(ready)

    def consume(self) -> torch.Tensor | None:
        """Join the incoming state only when the local recurrence is ready."""
        self._gate_read("consume")
        return _join(self.exchange, self.tx)
