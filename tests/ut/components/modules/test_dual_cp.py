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
"""CPU checks for dense two-window state algebra, replay boundaries and optional KDA gate."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules import KimiDeltaAttention
from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_recursive_doubling as rd
from hyper_parallel.components.modules.attention.kimi_delta_attention import kimi_delta_attention as local
from hyper_parallel.components.modules.attention.kimi_delta_attention.direct_rd import KDAStateDirectRD
from hyper_parallel.components.modules.attention.kimi_delta_attention.dual_cp import SegmentedStateExchange
from hyper_parallel.components.modules.attention.linear_attention_utils import cp_state_exchange as state


def _scan(cache_both, rank=1, tokens=128, heads=2, backward_only=False, use_scan=False):
    peers = (0, 1, 2)
    wire = Mock(size=3, rank=rank, device=torch.device("cpu"), peers=peers)
    with patch.object(rd, "_RoundExchange", return_value=wire):
        executor = KDAStateDirectRD(None, rank, peers)
    mesh = Mock(rank_list=peers)
    mesh.get_local_rank.return_value = rank
    mesh.size.return_value = len(peers)
    mesh.get_group.return_value = "dummy"
    executor.scan_affine = Mock(return_value=torch.full((1, heads, 128, 128), 5.0))
    return SegmentedStateExchange(mesh, executor, tokens, heads, reuse=True,
                                  cache_key="layer", cache_boundary=cache_both, backward_only=backward_only,
                                  scan=use_scan)


def _maps():
    # Different per-head shifts catch segment/head inversions. The maps do not commute.
    eye = torch.eye(128)
    return torch.stack([torch.cat((eye * offset, eye * scale), -1)
                        for offset, scale in ((1, 2), (4, 4), (6, 7), (9, 9))])


class TestDualCP(unittest.TestCase):
    """Exercise the real checkpoint cache and bound rank-level exchange with a mocked transport."""

    def test_compact_and_full_restore(self):
        """Feature: Local KDA schedules.
        Description: Replay a checkpoint with one or all window entries cached.
        Expectation: Only compact replay recomputes the first half and neither mode revisits the network.
        """
        for both in (False, True):
            cache = state._CPEntryCache()
            raw = torch.arange(2 * 128 * 128).reshape(1, 2, 128, 128).float()
            prepared = SimpleNamespace(kg=raw, w=raw, u=raw, gk=raw)
            ops = Mock()
            ops.pre_process_fwd_kernel_merged.side_effect = [_maps(), _maps()[::2]]
            scan = _scan(both)
            with patch.object(state, "bind_cp_recompute_cache", return_value=(cache, False)):
                initial = scan.initial_states(ops, prepared, scan.receive(raw, True))
            self.assertEqual(ops.pre_process_fwd_kernel_merged.call_args.args[0].shape, (1, 4, 64, 128))
            self.assertEqual(initial.shape, (2, 2, 128, 128))
            self.assertEqual(initial[1, :, 0, 0].tolist(), [11., 41.])
            merged = scan.executor.scan_affine.call_args.args[0]
            self.assertEqual(merged[0, :, 0, 0].tolist(), [8., 63.])
            self.assertEqual(merged[0, :, 0, 128].tolist(), [8., 63.])
            self.assertEqual(cache.entries[0][1][0].shape[0], 2 if both else 1)
            replay = _scan(both)
            with patch.object(state, "bind_cp_recompute_cache", return_value=(cache, True)):
                restored = replay.initial_states(ops, prepared, replay.receive(raw, True))
            torch.testing.assert_close(restored, initial, rtol=0, atol=0)
            self.assertFalse(cache.entries)
            self.assertEqual(ops.pre_process_fwd_kernel_merged.call_count, 1 if both else 2)
            replay.executor.scan_affine.assert_not_called()

    def test_reversed_transfer_and_endpoints(self):
        """Feature: Local KDA schedules.
        Description: Compose two known affine gradients and inspect the terminal states.
        Expectation: Compose G/N in reverse order while passing dHT in physical sequence order.
        """
        raw = torch.ones(1, 2, 128, 128)
        ops = Mock()
        ops.pre_process_bwd_kernel_merged.return_value = _maps()
        scan = _scan(False)
        end = scan.terminal_states(ops, (raw,) * 6, 0.5, scan.receive(raw, False))
        self.assertEqual(end[:, 0, 0, 0].tolist(), [24., 5.])
        self.assertEqual(end[:, 1, 0, 0].tolist(), [54., 5.])
        call = scan.executor.scan_affine.call_args
        self.assertTrue(call.kwargs["reverse"])
        self.assertEqual(call.args[0][0, :, 0, 0].tolist(), [9., 69.])
        edge = _scan(False, rank=0)
        edge.terminal_states(ops, (raw,) * 6, 0.5, edge.receive(raw, False))
        self.assertIsNone(edge.executor.scan_affine.call_args.args[0])

    def test_local_segment_prefix_and_reverse(self):
        """Feature: Local KDA schedules.
        Description: Evaluate several local windows with no external executor.
        Expectation: A pure Ulysses lane has a zero external entry and retains all true internal boundaries.
        """
        for parts in (2, 4, 8, 16):
            scan = SegmentedStateExchange(None, None, 64 * parts, 1, reuse=False, cache_key=None,
                                          cache_boundary=False, segments=parts)
            raw = torch.ones(1, 1, 64 * parts, 128)
            eye = torch.eye(128)
            maps = torch.stack([torch.cat((eye * i, eye), dim=-1) for i in range(1, parts + 1)])
            ops = Mock()
            ops.pre_process_fwd_kernel_merged.return_value = maps
            ops.pre_process_bwd_kernel_merged.return_value = maps
            prepared = SimpleNamespace(kg=raw, w=raw, u=raw, gk=raw)
            start = scan.initial_states(ops, prepared, scan.receive(raw, True))
            end = scan.terminal_states(ops, (raw,) * 6, 1., scan.receive(raw, False))
            self.assertEqual(start[:, 0, 0, 0].tolist(), [sum(range(i + 1)) for i in range(parts)])
            self.assertEqual(end[:, 0, 0, 0].tolist(), [sum(range(i + 2, parts + 1)) for i in range(parts)])

    def test_segment_scan_and_replay(self):
        """Feature: Dual CP scan summaries.
        Description: Use two distinct heads, a non-symmetric transfer and a nonzero remote entry.
        Expectation: Reverse consumes M transpose and replay never repeats the transition scan or network.
        """
        for both in (False, True):
            cache = state._CPEntryCache()
            raw = torch.ones(1, 2, 128, 128)
            prepared = SimpleNamespace(kg=raw, w=raw, u=raw, gk=raw)
            maps = _maps().view(1, 4, 128, 256)
            shift, matrix = maps.split(128, dim=-1)
            matrix[0, :, 0, 1] = torch.arange(1, 5)
            ops = Mock()
            ops.chunk_fwd_h.side_effect = [(None, None, shift), (None, None, matrix), (None, None, shift)]
            ops.chunk_gated_delta_rule_bwd_dhu.return_value = None, shift, None
            first = _scan(both, use_scan=True)
            with patch.object(state, "bind_cp_recompute_cache", return_value=(cache, False)):
                entries = first.initial_states(ops, prepared, first.receive(raw, True))
            self.assertEqual(entries[1, :, 0, 0].tolist(), [16., 56.])
            call = ops.chunk_fwd_h.call_args_list[1]
            torch.testing.assert_close(call.args[2], torch.zeros(1, 4, 64, 128))
            torch.testing.assert_close(call.kwargs["initial_state"], torch.eye(128).expand(1, 4, 128, 128))
            replay = _scan(both, use_scan=True)
            with patch.object(state, "bind_cp_recompute_cache", return_value=(cache, True)):
                restored = replay.initial_states(ops, prepared, replay.receive(raw, True))
            torch.testing.assert_close(restored, entries, rtol=0, atol=0)
            self.assertEqual(ops.chunk_fwd_h.call_count, 2 if both else 3)
            replay.executor.scan_affine.assert_not_called()
            transition = replay.local_transition
            expected = matrix.reshape(2, 2, 128, 128).transpose(0, 1).flip(0).transpose(-1, -2)
            torch.testing.assert_close(transition, expected)
            self.assertTrue(transition.is_contiguous())
            terminal = replay.terminal_states(ops, (raw,) * 6, 0.5, replay.receive(raw, False), transition)
            self.assertEqual(terminal[0, :, 1, 0].tolist(), [30., 65.])
            self.assertIsNone(ops.chunk_gated_delta_rule_bwd_dhu.call_args.kwargs["dht"])
            ops.pre_process_bwd_kernel_merged.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "forward transitions"):
                replay.terminal_states(ops, (raw,) * 6, 0.5, (None, None))

    def test_segment_scan_provider(self):
        """Feature: Paired local state and transition production.
        Description: Replace the two native scans only on the initial forward pass.
        Expectation: Segment order and adjoints survive compact replay and no second network call is needed.
        """
        raw = torch.ones(1, 2, 128, 128)
        prepared = SimpleNamespace(kg=raw, w=raw, u=raw, gk=raw)
        shift, matrix = _maps().split(128, dim=-1)
        matrix[:, 0, 1] = torch.arange(1, 5)
        provider = Mock(return_value=(shift, matrix))
        cache, ops = state._CPEntryCache(), Mock()
        first = _scan(False, use_scan=True)
        first.segment_scan = provider
        with patch.object(state, "bind_cp_recompute_cache", return_value=(cache, False)):
            entries = first.initial_states(ops, prepared, first.receive(raw, True))
        self.assertEqual(provider.call_args.args[0].shape, (1, 4, 64, 128))
        self.assertEqual(entries[1, :, 0, 0].tolist(), [16., 56.])
        ops.chunk_fwd_h.assert_not_called()
        replay = _scan(False, use_scan=True)
        replay.segment_scan = provider
        ops.chunk_fwd_h.return_value = None, None, shift
        with patch.object(state, "bind_cp_recompute_cache", return_value=(cache, True)):
            restored = replay.initial_states(ops, prepared, replay.receive(raw, True))
        torch.testing.assert_close(restored, entries, rtol=0, atol=0)
        provider.assert_called_once()
        ops.chunk_fwd_h.assert_called_once()
        replay.executor.scan_affine.assert_not_called()
        expected = matrix.reshape(2, 2, 128, 128).transpose(0, 1).flip(0).transpose(-1, -2)
        torch.testing.assert_close(replay.local_transition, expected)
        for invalid in (matrix.bfloat16(), matrix[:2], matrix.unsqueeze(0)):
            provider.return_value = shift, invalid
            with self.assertRaisesRegex(ValueError, "folded_heads"):
                first._forward_scans(ops, prepared, False)

    def test_backward_only(self):
        """Feature: Local KDA schedules.
        Description: Run the segmented backward summary with an unsegmented forward.
        Expectation: Split G/N only and preserve a single terminal for the original Dhu.
        """
        ops = Mock()
        ops.pre_process_bwd_kernel_merged.return_value = _maps()
        raw = torch.ones(1, 2, 128, 128)
        scan = _scan(False, backward_only=True)
        incoming = scan.terminal_states(ops, (raw,) * 6, 0.5, scan.receive(raw, False))
        self.assertEqual(incoming.shape, (1, 2, 128, 128))
        self.assertEqual(scan.executor.scan_affine.call_args.args[0][0, :, 0, 0].tolist(), [9., 69.])
        edge = _scan(False, rank=0, backward_only=True)
        edge.terminal_states(ops, (raw,) * 6, 0.5, edge.receive(raw, False))
        self.assertEqual(ops.pre_process_bwd_kernel_merged.call_count, 1)
        self.assertIsNone(edge.executor.scan_affine.call_args.args[0])
        with self.assertRaisesRegex(ValueError, "Boundary caching requires forward segments"):
            _scan(True, backward_only=True)

    def test_guards(self):
        """Feature: Local KDA schedules.
        Description: Select incompatible segmentation options and unsupported input shapes.
        Expectation: Invalid window alignment and incompatible schedules must fail before communication.
        """
        for tokens, heads in ((127, 2), (192, 2), (256, 129)):
            with self.assertRaisesRegex(ValueError, "divisible"):
                _scan(False, tokens=tokens, heads=heads)
        for flags in ({"local_state_mode": "two_segments"}, {"local_state_mode": True},
                      {"cache_segment_boundary": True},
                      {"local_state_mode": "two_segments", "state_cp_method": "direct_rd",
                       "cache_segment_boundary": True}):
            with self.assertRaises(ValueError):
                KimiDeltaAttention(hidden_size=32, num_heads=2, backend="ascendc", context={"cp_size": 8}, **flags)

    def test_gate_parameter_and_semantics(self):
        """Feature: Local KDA schedules.
        Description: Compare the fused gate with the original sigmoid RMS normalization.
        Expectation: Reuse weight names and epsilon with sigmoid activation, leaving the source unchanged.
        """
        source = KimiDeltaAttention(hidden_size=32, num_heads=2, rms_norm_eps=1.e-5)
        layer = KimiDeltaAttention(module=source, fused_output_gate=True)
        self.assertEqual(list(source.state_dict()), list(layer.state_dict()))
        self.assertIs(layer.o_norm.weight, source.o_norm.weight)
        self.assertFalse(source.o_norm.fused_output_gate)
        x = torch.randn(1, 16, 2, 128)
        gate = torch.randn_like(x)
        op = Mock(return_value=x)
        with patch.object(local, "_fla_rms_norm_gated", return_value=op):
            self.assertIs(layer.o_norm(x, gate), x)
        op.assert_called_once_with(x, gate, layer.o_norm.weight, None, activation="sigmoid", eps=1.e-5)
