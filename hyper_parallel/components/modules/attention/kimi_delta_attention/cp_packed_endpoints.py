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
"""Schedule the two independent ends of packed documents across a state-only exchange."""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from ..linear_attention_utils.sequence_layout import PackedSequenceInfo


class _PendingEntry:
    """Own the two collective buffers until the compute stream waits for the result."""

    def __init__(self, cp: Any, state: torch.Tensor | None, forward: bool) -> None:
        self.wanted = cp.needs_gradient_summary if forward else cp.needs_state_summary
        if state is None:
            state = torch.zeros((0 if cp.sparse else 1, *cp.shape[1:]), device=cp.device, dtype=torch.float32)
        self.send = state
        group = cp.executor.group
        self.peer = None
        if cp.sparse:
            sends, receives = cp.plan.send_counts, cp.plan.recv_counts
            if not forward:
                sends, receives = receives, sends
            self.recv = state.new_empty((sum(receives), *cp.shape[1:]))
            self.handle = dist.all_to_all_single(
                self.recv, state, list(receives), list(sends), group=group, async_op=True)
        else:
            self.peer = cp.executor.rank + (-1 if forward else 1)
            self.recv = state.new_empty((cp.executor.size, *cp.shape[1:]))
            self.handle = dist.all_gather_into_tensor(self.recv, state, group=group, async_op=True)

    def wait(self) -> torch.Tensor | None:
        """Do not pin the entire AllGather output through backward."""
        self.handle.wait()
        if not self.wanted:
            return None
        if self.peer is None:
            return self.recv
        return self.recv[self.peer:self.peer + 1].clone()


def _fragments(info, send, forward):
    """Split only at a real reset. A rank without a sender prepares its entire interval."""
    if not send:
        return None, (info, slice(None))
    cut = info.start + (info.tail.start if forward else info.head.stop)
    first = info.interval(info.start, cut), slice(None, cut - info.start)
    last = info.interval(cut, info.end), slice(cut - info.start, None)
    return (last, first) if forward else (first, last)


class _Outputs:
    """Materialize packed outputs once and cast directly into their token/chunk slices."""

    def __init__(self, info: PackedSequenceInfo, chunk_size: int, device: torch.device, split: bool) -> None:
        self.length = info.length
        self.split = split
        self.chunks = len(info.materialize(device, chunk_size).chunk_indices) if split else 0
        self.values = {}

    def put(self, name: str, span: slice, tensor: torch.Tensor, *, dtype: torch.dtype | None = None,
            by_chunk: bool = False) -> torch.Tensor:
        """Return the bounded target slice or adopt the only piece without a copy."""
        dtype = tensor.dtype if dtype is None else dtype
        if not self.split:
            self.values[name] = tensor.to(dtype)
            return self.values[name]
        length = self.chunks if by_chunk else self.length
        if name not in self.values:
            self.values[name] = tensor.new_empty((1, length, *tensor.shape[2:]), dtype=dtype)
        start = 0 if span.start is None else length - tensor.size(1)
        view = self.values[name].narrow(1, start, tensor.size(1))
        view.copy_(tensor)
        return view


def tail_first(
    cp: Any, ops: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, gate: torch.Tensor,
    beta: torch.Tensor, scale: float, chunk_size: int, safe_gate: bool, info: PackedSequenceInfo,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Reuse the tail's actual terminal state, then prepare the prefix during communication."""
    tail, rest = _fragments(info, cp.needs_state_summary, True)
    split = tail is not None
    outputs = _Outputs(info, chunk_size, query.device, split)
    # Bound the FP32 cast workspace by the larger piece. The compute stream
    # finishes the local recurrence before reusing these slots for the output.
    scratch = []
    if split:
        length = max(tail[0].length, rest[0].length)
        scratch = [query.new_empty((1, length, *query.shape[2:]), dtype=torch.float32) for _ in range(3)]

    def cast(tensor, slot):
        if not scratch:
            return tensor.float()
        return scratch[slot].view(-1)[:tensor.numel()].view_as(tensor).copy_(tensor)

    def prepare(piece):
        doc, span = piece
        meta = doc.materialize(query.device, chunk_size)
        w, u, _, kg, aqk, akk = ops.chunk_kda_fwd_intra(
            q=query[:, span], k=key[:, span], v=value[:, span], gk=gate[:, span], beta=beta[:, span],
            scale=scale, chunk_size=chunk_size, safe_gate=safe_gate, disable_recompute=False, **meta.kwargs())
        return doc, span, meta, w, u, kg, aqk, akk

    def recurrence(doc, span, meta, w, u, kg, aqk, akk, *, entry=None, final=False):
        states, updated, terminal = ops.chunk_gated_delta_rule_fwd_h(
            k=cast(kg, 0), w=cast(w, 1), u=cast(u, 2), gk=gate[:, span], initial_state=doc.first_state(entry),
            output_final_state=final, chunk_size=chunk_size, **meta.kwargs(), chunk_offsets=meta.chunk_offsets)
        return (span, meta, states, updated, aqk, akk), terminal

    def finish(span, meta, states, updated, aqk, akk):
        result = ops.chunk_gla_fwd_o_gk(
            q=cast(query[:, span], 0), v=updated, g=gate[:, span], A=cast(aqk, 1), h=states,
            scale=scale, chunk_size=chunk_size, **meta.kwargs())
        outputs.put("y", span, result, dtype=value.dtype)
        outputs.put("aqk", span, aqk)
        outputs.put("akk", span, akk)

    outgoing = None
    if tail is not None:
        partial, outgoing = recurrence(*prepare(tail), final=True)
    pending = _PendingEntry(cp, outgoing, True)
    del outgoing
    try:
        if tail is not None:
            finish(*partial)
            del partial
        prepared = prepare(rest)
    finally:
        entry = pending.wait()
    del pending
    partial, _ = recurrence(*prepared, entry=entry)
    del prepared
    finish(*partial)
    return outputs.values["y"], outputs.values["aqk"], outputs.values["akk"], entry


def head_first(
    ctx: Any, ops: Any, query: torch.Tensor, key: torch.Tensor, qg: torch.Tensor, kg: torch.Tensor,
    w: torch.Tensor, u: torch.Tensor, gate: torch.Tensor, aqk: torch.Tensor, grad_output: torch.Tensor,
    entry: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    """Use the first document's actual dH0, then prepare the remainder while it travels."""
    cp, info, chunk_size = ctx.state_cp, ctx.sequence_info, ctx.chunk_size
    head, rest = _fragments(info, cp.needs_gradient_summary, False)
    outputs = _Outputs(info, chunk_size, query.device, head is not None)

    def prepare(piece, initial):
        doc, span = piece
        meta = doc.materialize(query.device, chunk_size)
        h, updated, _ = ops.chunk_gated_delta_rule_fwd_h(
            k=kg[:, span], w=w[:, span], u=u[:, span].float(), gk=gate[:, span],
            initial_state=doc.first_state(initial), output_final_state=False, chunk_size=chunk_size,
            **meta.kwargs(), chunk_offsets=meta.chunk_offsets)
        outputs.put("h", span, h, dtype=query.dtype, by_chunk=True)
        updated = outputs.put("updated", span, updated, dtype=query.dtype)
        del h
        da, dv = ops.chunk_kda_bwd_dav(
            q=query[:, span], k=key[:, span], v=updated, do=grad_output[:, span], A=aqk[:, span],
            scale=ctx.scale, chunk_size=chunk_size, **meta.kwargs())
        outputs.put("da", span, da)
        return dv, meta

    def consume(piece, initial, terminal_grad, dv, meta):
        doc, span = piece
        dh, dh0, dv_out = ops.chunk_gated_delta_rule_bwd_dhu(
            q=qg[:, span], k=kg[:, span], w=w[:, span], gk=gate[:, span], h0=initial,
            dht=doc.last_state(terminal_grad), do=grad_output[:, span], dv=dv, scale=ctx.scale,
            chunk_size=chunk_size, **meta.kwargs(), chunk_offsets=meta.chunk_offsets)
        outputs.put("dh", span, dh, by_chunk=True)
        outputs.put("dv", span, dv_out)
        return dh0

    outgoing = None
    if head is not None:
        outgoing = consume(head, entry, None, *prepare(head, entry))
    pending = _PendingEntry(cp, outgoing, False)
    del outgoing
    try:
        prepared = prepare(rest, None)
    finally:
        terminal_grad = pending.wait()
    del pending
    consume(rest, None, terminal_grad, *prepared)
    return tuple(outputs.values[key] for key in ("h", "updated", "da", "dh", "dv"))
