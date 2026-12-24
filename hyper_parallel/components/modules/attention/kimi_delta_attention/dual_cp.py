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
"""Chunk-aligned KDA windows sharing one rank-level affine exchange."""
from __future__ import annotations

from typing import Any, Callable

import torch

from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import NativeStateExchange
from .direct_rd import KDAStateDirectRD


SEGMENT_MODES = ("dual_cp", "dual_cp_scan")
SegmentScan = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def validate_local_schedule(mode: str, segments: int, protocol: str, cache_boundary: bool, reuse: bool) -> None:
    """Check the same local scheduling constraints for family and direct construction.

    Args:
        mode: Local state production strategy.
        segments: Number of ordered windows per rank.
        protocol: Rank-level state algorithm.
        cache_boundary: Retain the internal window boundaries during checkpoint replay.
        reuse: Retain the external CP entry.
    """
    if mode not in ("single", "two_segments", *SEGMENT_MODES, "split_backward"):
        raise ValueError("Expected single, dual_cp, dual_cp_scan, two_segments or split_backward")
    if (not isinstance(segments, int) or segments not in (2, 4, 8, 16)
            or (segments != 2 and mode not in SEGMENT_MODES)):
        raise ValueError("Use dual_cp or dual_cp_scan for a configurable segment count of 2, 4, 8 or 16")
    if mode != "single" and protocol != "direct_rd":
        raise ValueError("Local KDA segmentation requires direct_rd")
    if not isinstance(cache_boundary, bool) or (
            cache_boundary and (mode not in (*SEGMENT_MODES, "two_segments") or not reuse)):
        raise ValueError("cache_segment_boundary requires forward segmentation and CP entry reuse")


def _entries(maps: torch.Tensor, incoming: torch.Tensor | None) -> torch.Tensor:
    """Apply the first K-1 maps in scan order, starting at the rank entry."""
    state = maps.new_zeros((*maps.shape[1:-1], 128)) if incoming is None else incoming[0]
    entries = [state]
    for affine in maps.unbind(0):
        state = torch.bmm(affine[..., 128:].contiguous(), state) + affine[..., :128].contiguous()
        entries.append(state)
    return torch.stack(entries)


def _combine(maps: torch.Tensor) -> torch.Tensor:
    """Tree-reduce adjacent maps in chronological or already reversed order."""
    while maps.shape[0] > 1:
        earlier, later = maps[::2], maps[1::2]
        maps = torch.matmul(later[..., 128:].contiguous(), earlier)
        maps[..., :128].add_(later[..., :128])
    return maps


class SegmentedStateExchange(NativeStateExchange):
    """Reuse the direct RD rank scan and checkpoint lifecycle for multiple local windows."""

    def __init__(self, mesh: Any, executor: KDAStateDirectRD | None, tokens: int, heads: int, *,
                 reuse: bool, cache_key: object, cache_boundary: bool, backward_only: bool = False,
                 segments: int = 2, scan: bool = False, segment_scan: SegmentScan | None = None) -> None:
        """Split one dense document at a native chunk boundary before any communication."""
        if scan and backward_only:
            raise ValueError("Dual CP scan requires both forward and backward segments")
        if segment_scan is not None and (not scan or not callable(segment_scan)):
            raise ValueError("A segment scan must be a callable used with dual_cp_scan")
        if mesh is not None and not isinstance(executor, KDAStateDirectRD):
            raise ValueError("Dual CP requires direct_rd")
        if mesh is None and (executor is not None or backward_only):
            raise ValueError("A local-only scan requires full segmentation without an external executor")
        if not isinstance(segments, int) or segments not in (2, 4, 8, 16):
            raise ValueError("Dual CP supports 2, 4, 8 or 16 segments")
        if tokens < segments * 64 or tokens % (segments * 64) or segments * heads > 256:
            raise ValueError("Dual CP requires T divisible by 64 * segments and H * segments <= 256")
        if cache_boundary and (backward_only or not reuse):
            raise ValueError("Boundary caching requires forward segments and CP entry reuse")
        super().__init__(mesh, executor, None, tokens, heads, reuse_cp_state_on_recompute=reuse,
                         cache_key=(cache_key, cache_boundary, backward_only, segments,
                                    getattr(executor, "shard_size", 1)),
                         algorithm="kda_dual_cp_scan" if scan else "kda_dual_cp")
        self.scan = scan
        self.segment_scan = segment_scan
        self.segments = segments
        self.window = tokens // segments
        self.cache_boundary = cache_boundary
        self.backward_only = backward_only

    def _fold(self, tensor: torch.Tensor) -> torch.Tensor:
        # Preserve head-major order. The windows are independent only during local summary production.
        return tensor.reshape(1, self.heads * self.segments, self.window, 128)

    def _ordered(self, summary: torch.Tensor) -> torch.Tensor:
        return summary.reshape(self.heads, self.segments, 128, 256).transpose(0, 1).contiguous()

    def _exchange_uncached(self, ops, packed, reception, forward, count):
        if self.backward_only:
            return super()._exchange_uncached(ops, packed, reception, forward, count)
        # The endpoint still needs its own first window, even if it has no downstream consumer.
        with torch.autocast(device_type=self._state_device.type, enabled=False):
            combined = _combine(packed) if self.needs_summary(forward) else None
            entry = None
            if self.size > 1:
                entry, _, _ = super()._exchange_uncached(ops, combined, reception, forward, count)
            if not forward or self.cache_boundary:
                entry = _entries(packed[:-1], entry)
        return entry, None, None

    def _forward_scans(self, ops, prepared, replay):
        """Fold independent segment summaries into the native head dimension."""
        kg, weight, value, gate = map(self._fold, (prepared.kg, prepared.w, prepared.u, prepared.gk))

        def _unfold(tensor):
            return tensor.reshape(self.heads, self.segments, 128, 128).transpose(0, 1)

        def _last(u, initial):
            final = ops.chunk_fwd_h(kg, weight, u, gk=gate, initial_state=initial,
                                    output_final_state=True, use_exp2=True)[2]
            return _unfold(final)

        if replay:
            state = _last(value, None)
            transition = self.local_transition.flip(0).transpose(-1, -2)
        else:
            if self.segment_scan is None:
                state = _last(value, None)
                identity = torch.eye(128, device=state.device, dtype=torch.float32)
                identity = identity.expand(1, self.heads * self.segments, 128, 128).contiguous()
                transition = _last(torch.zeros_like(value), identity)
            else:
                shift, matrix = self.segment_scan(kg, weight, value, gate)
                for tensor in (shift, matrix):
                    if (not isinstance(tensor, torch.Tensor) or tensor.device != kg.device
                            or tensor.dtype != torch.float32 or tensor.shape != (kg.shape[1], 128, 128)):
                        raise ValueError("Segment scan must return two local FP32 [folded_heads, 128, 128] tensors")
                state, transition = _unfold(shift), _unfold(matrix)
            # Keep exactly one compact reverse map per segment. The entry cache snapshots it at exchange.
            self.local_transition = transition.transpose(-1, -2).flip(0).contiguous()
        return torch.cat((state, transition), -1)

    def _reverse_scans(self, ops, inputs, scale, transition):
        """Obtain G from a zero-terminal Dhu and compose with the saved M transpose."""
        if transition is None:
            raise RuntimeError("Dual CP scan backward needs the forward transitions")
        gate, query, key, weight, grad, dv = map(self._fold, inputs)
        initial = query.new_zeros((1, self.heads * self.segments, 128, 128))
        entry = ops.chunk_gated_delta_rule_bwd_dhu(
            query, key, weight, grad, dv, scale, 64, gK=gate, h0=initial, dht=None, use_exp2=True)[1]
        state = entry.reshape(self.heads, self.segments, 128, 128).transpose(0, 1).flip(0)
        return torch.cat((state.float(), transition), -1)

    def initial_states(self, ops: Any, prepared: Any, reception: tuple) -> torch.Tensor:
        """Reuse saved entries. Compact replay rebuilds K-1 windows locally without communication.

        Args:
            ops: Bound Ascend C stage operators.
            prepared: Local forward tensors from the KDA prepare stage.
            reception: Receive buffers and handles owned by this invocation.
        """
        replay = self._replay_entry is not None
        maps = None
        if self.scan and not (replay and self.cache_boundary):
            maps = self._forward_scans(ops, prepared, replay)
        elif not replay:
            summary = ops.pre_process_fwd_kernel_merged(
                self._fold(prepared.kg), self._fold(prepared.w), self._fold(prepared.u),
                gk=self._fold(prepared.gk), cu_seqlens=(0, self.window))
            maps = self._ordered(summary)
        incoming, _, _ = self.exchange(ops, maps, reception, True, self.rank)
        if self.cache_boundary:
            return incoming
        if self.scan:
            first = maps[:-1]
        elif replay and self.segments == 2:
            summary = ops.pre_process_fwd_kernel_merged(
                prepared.kg, prepared.w, prepared.u, gk=prepared.gk, cu_seqlens=(0, self.window))
            first = summary.reshape(1, self.heads, 128, 256)
        elif replay:
            def _prefix(tensor):
                return tensor[:, :, :-self.window].reshape(1, self.heads * (self.segments - 1), self.window, 128)

            summary = ops.pre_process_fwd_kernel_merged(
                _prefix(prepared.kg), _prefix(prepared.w), _prefix(prepared.u),
                gk=_prefix(prepared.gk), cu_seqlens=(0, self.window))
            first = summary.reshape(self.heads, self.segments - 1, 128, 256).transpose(0, 1).contiguous()
        else:
            first = maps[:-1]
        with torch.autocast(device_type=first.device.type, enabled=False):
            return _entries(first, incoming)

    def terminal_states(self, ops: Any, inputs: tuple, scale: float, reception: tuple,
                        transition: torch.Tensor | None = None) -> torch.Tensor | None:
        """Scan G/N in reverse order. A single local Dhu only needs the rank's last terminal.

        Args:
            ops: Bound Ascend C stage operators.
            inputs: Backward operands in head-major order.
            scale: KDA attention scale.
            reception: Receive buffers and handles owned by this invocation.
            transition: Reverse-ordered segment transitions saved by the scan path.
        """
        gk, qg, kg, weights, grad, dv = inputs
        maps = None
        if self.scan:
            maps = self._reverse_scans(ops, inputs, scale, transition)
        elif not self.backward_only or self.needs_summary(False):
            summary = ops.pre_process_bwd_kernel_merged(
                self._fold(qg), self._fold(kg), self._fold(weights), self._fold(grad), self._fold(dv),
                scale, 64, gk=self._fold(gk.to(qg.dtype)), cu_seqlens=(0, self.window))
            maps = self._ordered(summary).flip(0)
            if self.backward_only:
                with torch.autocast(device_type=maps.device.type, enabled=False):
                    maps = _combine(maps)
        terminal, _, _ = self.exchange(ops, maps, reception, False, self.size - self.rank - 1)
        if terminal is None:
            return None
        return (terminal if self.backward_only else terminal.flip(0)).to(qg.dtype)
