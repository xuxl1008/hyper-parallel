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
"""Publish independent document exits before processing the other local fragments."""
from __future__ import annotations

from bisect import bisect_right
from contextlib import nullcontext
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import torch
from torch.autograd.function import once_differentiable

from hyper_parallel.components.functional import kimi_delta_attention_ascendc as native
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import bind_cp_recompute_cache
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedSequenceInfo, local_chunk_metadata,
)


@lru_cache(maxsize=128)
def _preserve_group_scan(documents, length):
    # When both outer fragments are short, separate launches can cost more
    # than the independent work they expose around a full intermediate shard.
    for a, b in zip(documents.offsets, documents.offsets[1:]):
        first, last = a // length, (b - 1) // length
        if last - first >= 2:
            if first == 0 and last == (documents.offsets[-1] - 1) // length:
                return True
            head, tail = (first + 1) * length - a, b - last * length
            if 2 * (head + tail) <= length:
                return True
    # Mixed local decisions can strand a peer waiting for an unsplit producer.
    # Use the same fallback on every rank when several independent documents
    # leave both small endpoints with no balanced cut in the middle half.
    offsets = documents.offsets
    for start in range(0, offsets[-1] - length + 1, length):
        end = start + length
        first = bisect_right(offsets, start)
        last = bisect_right(offsets, end - 1)
        if last - first < 3 or offsets[first - 1] == start or offsets[last] == end:
            continue
        combined = offsets[first] - start + end - offsets[last - 1]
        if 4 * combined <= length and all(2 * abs(2 * (p - start) - length) > length
                                          for p in offsets[first:last]):
            return True
    return False


def endpoint_cut(info: PackedSequenceInfo | None, policy: bool | str = True) -> int | tuple[int, int] | None:
    """Select real reset points without synchronizing any ranks.

    Args:
        info: Physical interval after any Ulysses exchange.
        policy: True for the midpoint, "auto" for conservative selection,
            "chain" to publish long chains early, "three" for separate boundary documents.

    Returns:
        One or two local cuts, or None to retain the existing scan.
    """
    if not isinstance(policy, bool) and policy not in ("auto", "chain", "three"):
        raise ValueError("Unknown KDA document endpoint policy")
    if not policy or info is None or not (info.continues_previous or info.continues_next):
        return None
    cuts = info.local_offsets[1:-1]
    if not cuts:
        return None
    if policy == "three" and len(cuts) > 1:
        return cuts[0], cuts[-1]
    midpoint = min(cuts, key=lambda p: abs(2 * p - info.length))
    if policy == "auto":
        length = info.length
        if _preserve_group_scan(info.documents, length):
            return None
        head, tail = cuts[0], length - cuts[-1]
        if len(cuts) == 2 and 4 * max(head, tail) <= length and min(head, tail) >= 64:
            return cuts[0], cuts[-1]
        return midpoint
    if policy != "chain":
        return midpoint
    # With uniform contiguous shards, a middle rank in the same document cannot
    # relay its packet until this endpoint publishes. Minimize its releasing half.
    length = info.length
    left_chain = info.continues_previous and info.preceding_sample_tokens > length
    following = (info.global_offsets[bisect_right(info.global_offsets, info.end)] - info.end
                 if info.continues_next else 0)
    right_chain = info.continues_next and following > length
    if left_chain != right_chain:
        return cuts[0] if left_chain else cuts[-1]
    if min(midpoint, length - midpoint) < max(64, length // 16):
        return None
    return midpoint


def _metadata(offsets):
    return local_chunk_metadata(offsets, offsets[-1]) if len(offsets) > 2 else {}


def _pad(entry, count, first):
    if entry is None or count == 1:
        return entry
    zeros = entry.new_zeros((count - 1, *entry.shape[1:]))
    return torch.cat((entry, zeros) if first else (zeros, entry))


class _Relay:
    """Offer credit before preparation. Only the first and last fragments cross ranks."""

    def __init__(self, exchange, forward, reference):
        chain = exchange.executor
        self.transport = chain.transport
        self.packets = chain.packets
        self.heads = exchange.heads
        self.transport.validate(exchange.ranks, reference.device)
        plan = exchange.plans[not forward]
        if plan.is_transfer_active(plan.local_rank):
            raise ValueError("Cannot split a continuous document at an artificial boundary")
        peers = exchange.ranks if forward else exchange.ranks[::-1]
        dst, src = plan.shift_peers(plan.local_rank)
        self.dst = None if dst is None else peers[dst]
        self.src = None if src is None else peers[src]
        self.entry = None if src is None else reference.new_empty((1, exchange.heads, 128, 128), dtype=torch.float32)

    def scope(self):
        hook = getattr(type(self.transport), "packet_scope", None)
        return nullcontext() if hook is None else hook(self.transport, self.packets, False)

    def offer(self):
        if self.src is not None:
            self.transport.post(self.src, self.entry)

    def publish(self, state):
        if self.dst is not None:
            for index, packet in enumerate(state.float().contiguous().chunk(self.packets, dim=1)):
                self.transport.send(self.dst, packet, index)

    def consume(self):
        if self.src is not None:
            for index in range(self.packets):
                self.transport.wait(self.src, index)
        return self.entry


def _new_relay(exchange, forward, reference):
    factory = getattr(getattr(exchange, "executor", None), "relay", _Relay)
    return factory(exchange, forward, reference)


def _finish(inputs, prepared, initial, scale, bound, metadata, scan=None):
    # One outer save_for_backward must see both sets of tensors, including checkpoint hooks.
    saved = []
    part = SimpleNamespace(save_for_backward=lambda *values: saved.extend(values))
    output = native.finish_kda_native_forward(
        part, inputs, prepared, initial, scale, bound, metadata, compress_entry=True, local_scan=scan)
    del part.save_for_backward
    return output, part, saved


def _run_left_backward(ctx, tensors, grad, relay):
    values = native.restore_kda_native_backward(ctx, tensors)
    grad, da, dv, dq = native.prepare_kda_native_backward(ctx, values, grad.contiguous())
    ops = native.load_kda_native_ops()
    count = len(ctx.native_metadata.get("cu_seqlens", (0, 1))) - 1
    # The native kernel requires a matching h0 to return the boundary gradient.
    zero = values[9].new_zeros((count, relay.heads, 128, 128))
    dh, initial_grad, du = ops.chunk_gated_delta_rule_bwd_dhu(
        values[9], values[10], values[7], grad, dv, ctx.scale, 64, gK=values[4],
        h0=zero, dht=None, use_exp2=True, **ctx.native_metadata)
    relay.publish(initial_grad[:1])
    return native.finish_kda_native_backward(ctx, values, grad, da, dv, dq, None, local_scan=(dh, du))


class _Endpoints(torch.autograd.Function):
    """Reuse the independent zero-entry forward and zero-terminal backward scans."""

    @staticmethod
    def forward(ctx, exchange, cut, scale, bound, *inputs):
        info = exchange.info
        lo, hi = cut if isinstance(cut, tuple) else (cut, cut)
        ctx.exchange, ctx.lo, ctx.hi = exchange, lo, hi
        offsets = info.local_offsets
        left_meta = _metadata(tuple(p for p in offsets if p <= lo))
        right_meta = _metadata(tuple(p - hi for p in offsets if p >= hi))
        left = tuple(t[:, :lo] for t in inputs[:5]) + inputs[5:]
        right = tuple(t[:, hi:] for t in inputs[:5]) + inputs[5:]
        cache, replay = bind_cp_recompute_cache(exchange.reuse_cp_state_on_recompute)
        signature = (exchange.cache_key, "kda:document", exchange.ranks, exchange.rank, info.global_offsets,
                     info.start, info.end, cut, inputs[0].shape, inputs[0].dtype, inputs[0].device, scale, bound)
        relay = None if replay else _new_relay(exchange, True, inputs[0])
        with nullcontext() if replay else relay.scope():
            if replay:
                entry, = cache.pop(signature)
            else:
                relay.offer()
            prepared = native.prepare_kda_native(right, scale, bound, right_meta)
            scan = None
            if not replay:
                ops = native.load_kda_native_ops()
                hidden, values, final = ops.chunk_fwd_h(
                    prepared.kg, prepared.w, prepared.u, gk=prepared.gk,
                    initial_state=None, output_final_state=True, use_exp2=True, **right_meta)
                relay.publish(final[-1:])
                scan = hidden, values
                del hidden, values, final
            y1, ctx.right, saved1 = _finish(right, prepared, None, scale, bound, right_meta, scan)
            del prepared, scan
            saved_middle = []
            outputs = [y1]
            if lo < hi:
                middle = tuple(t[:, lo:hi] for t in inputs[:5]) + inputs[5:]
                meta = _metadata(tuple(p - lo for p in offsets if lo <= p <= hi))
                prepared = native.prepare_kda_native(middle, scale, bound, meta)
                y_mid, ctx.middle, saved_middle = _finish(middle, prepared, None, scale, bound, meta)
                del prepared
                outputs.insert(0, y_mid)
            prepared = native.prepare_kda_native(left, scale, bound, left_meta)
            if not replay:
                entry = relay.consume()
                if cache is not None:
                    cache.save(signature, (entry,))
        initial = _pad(entry, len(left_meta.get("cu_seqlens", (0, 1))) - 1, True)
        y0, ctx.left, saved0 = _finish(left, prepared, initial, scale, bound, left_meta)
        ctx.left_count = len(saved0)
        ctx.right_start = len(saved0) + len(saved_middle)
        ctx.save_for_backward(*saved0, *saved_middle, *saved1)
        return torch.cat((y0, *outputs), dim=1)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        relay = _new_relay(ctx.exchange, False, dy)
        with relay.scope():
            relay.offer()
            first = _run_left_backward(ctx.left, saved[:ctx.left_count], dy[:, :ctx.lo], relay)
            if ctx.lo < ctx.hi:
                mid = native.restore_kda_native_backward(ctx.middle, saved[ctx.left_count:ctx.right_start])
                inputs = native.prepare_kda_native_backward(ctx.middle, mid, dy[:, ctx.lo:ctx.hi].contiguous())
                middle = native.finish_kda_native_backward(ctx.middle, mid, *inputs, None)
                del mid, inputs
            right = native.restore_kda_native_backward(ctx.right, saved[ctx.right_start:])
            grad, da, dv, dq = native.prepare_kda_native_backward(ctx.right, right, dy[:, ctx.hi:].contiguous())
            terminal = relay.consume()
        if terminal is not None:
            count = len(ctx.right.native_metadata.get("cu_seqlens", (0, 1))) - 1
            terminal = _pad(terminal, count, False).to(grad.dtype)
        last = native.finish_kda_native_backward(ctx.right, right, grad, da, dv, dq, terminal)
        parts = (first, middle, last) if ctx.lo < ctx.hi else (first, last)
        tokens = tuple(torch.cat([part[i] for part in parts], dim=1) for i in range(5))
        params = tuple(sum((part[i] for part in parts[1:]), first[i]) for i in (5, 6))
        return None, None, None, None, *tokens, *params


def split_endpoints(exchange: Any, cut: int | tuple[int, int], scale: float, bound: float,
                    inputs: tuple) -> torch.Tensor:
    """Apply the paired forward and backward on a rank containing a real reset.

    Args:
        exchange: Invocation-scoped rank and packet metadata.
        cut: One or two local boundaries chosen by endpoint_cut.
        scale: Attention scale.
        bound: Safe-gate lower bound.
        inputs: Query, key, value, raw gate and beta, A_log and dt_bias.
    """
    return _Endpoints.apply(exchange, cut, scale, bound, *inputs)
