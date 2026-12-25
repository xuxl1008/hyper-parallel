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
"""CPU tests for direct state scheduling and document boundaries."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules import KimiDeltaAttention
from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_kimi_delta_attention as kda
from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_recursive_doubling as rd
from hyper_parallel.components.modules.attention.kimi_delta_attention import direct_rd
from hyper_parallel.components.modules.attention.kimi_delta_attention.direct_rd import (
    KDAStateDirectRD, direct_steps,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import NativeStateExchange


def _mock_exchange(rank, n):
    peers = tuple(range(3, 3 + 2 * n, 2))
    exchange = Mock(rank=rank, size=n, group=None, device=torch.device("cpu"), peers=peers)
    with patch.object(rd, "_RoundExchange", return_value=exchange):
        return KDAStateDirectRD(None, rank, peers), exchange


def _executor(rank, n):
    return _mock_exchange(rank, n)[0]


class TestScanSummaries(unittest.TestCase):
    """Check opt-in scans, independent document fragments and the cached adjoint."""

    def test_direct_transport_submission(self):
        """Feature: Direct RD transport selection.
        Description: Use independent send and receive shapes with nonconsecutive global peers.
        Expectation: Both requests are posted before waiting, and batch submission is opt-in.
        """
        executor = _executor(1, 3)
        self.assertFalse(executor.exchange.batch_p2p)
        executor.configure(None, early=False, shard_group=None, heads=1, batch_p2p=True)
        self.assertTrue(executor.exchange.batch_p2p)
        with self.assertRaisesRegex(ValueError, "batch_p2p"):
            executor.configure(Mock(), early=False, shard_group=None, heads=1, batch_p2p=True)
        requests = []
        exchange = rd._RoundExchange.__new__(rd._RoundExchange)
        exchange.device, exchange.peers = torch.device("cpu"), (3, 5, 7)
        exchange.size, exchange.group, exchange.batch_p2p = 3, None, False

        def post(tensor, group, **peer):
            requests.append((peer, tensor.shape[-1]))
            return Mock(wait=lambda: requests.append("done"))

        with patch.object(rd.dist, "irecv", post), patch.object(rd.dist, "isend", post):
            result = exchange(torch.ones(4), 2, 0, (2,))
        self.assertEqual(result.shape, (2,))
        self.assertEqual(requests, [({"src": 3}, 2), ({"dst": 7}, 4), "done", "done"])

    @staticmethod
    def _exchange(rank, batch=1):
        executor = _executor(rank, 3)
        mesh = SimpleNamespace(rank_list=executor.exchange.peers, get_local_rank=lambda: rank,
                               size=lambda: 3, get_group=lambda: None)
        executor.configure(None, early=False, shard_group=None, heads=1, summary_mode="scan")
        return NativeStateExchange(mesh, executor, None, 64, 1, algorithm="kda:scan", batch_size=batch)

    def test_scan_is_opt_in(self):
        """Reject invalid or incompatible options before the first collective."""
        executor = _executor(1, 3)
        self.assertEqual(executor.summary_mode, "native")
        with self.assertRaisesRegex(ValueError, "summary_mode"):
            executor.configure(None, early=False, shard_group=None, heads=1, summary_mode="other")
        layer = SimpleNamespace(state_cp=executor, local_state_mode="single", backend="triton")
        with self.assertRaisesRegex(ValueError, "ascendc"):
            kda.CPKimiDeltaAttentionModule.bind_direct_rd(layer, summary_mode="scan")
        layer.backend, layer.local_state_mode = "ascendc", "dual_cp"
        with self.assertRaisesRegex(ValueError, "single"):
            kda.CPKimiDeltaAttentionModule.bind_direct_rd(layer, summary_mode="scan")
        self.assertFalse(kda._scan_summaries(self._exchange(1, batch=2)))

    def test_scan_origin_and_replay(self):
        """Only a real zero-input producer may reuse the endpoint scan."""
        for reverse in (False, True):
            exchange = self._exchange(2 if reverse else 0)
            self.assertTrue(kda._direct_exit(exchange, not reverse))
            self.assertFalse(kda._direct_exit(exchange, reverse))
            self.assertFalse(kda._direct_exit(self._exchange(1), not reverse))
        origin = self._exchange(0)
        origin._replay_entry = (None,)
        self.assertFalse(kda._direct_exit(origin, True))

    def test_forward_map_and_reverse_adjoint(self):
        """Use a nonsymmetric transform to detect a missing transpose or nonzero second input."""
        exchange = self._exchange(1)
        eye = torch.eye(128).view(1, 1, 128, 128)
        matrix = eye.roll(1, -1)
        value = torch.arange(128.).expand_as(eye)
        prepared = SimpleNamespace(kg=eye, w=matrix, u=value, gk=eye)

        def _forward(key, weights, update, *, initial_state, **_kwargs):
            self.assertIs(key, prepared.kg)
            state = update if initial_state is None else update + weights @ initial_state
            return None, None, state

        ops = SimpleNamespace(chunk_fwd_h=_forward)
        packet = kda._scan_forward_map(exchange, ops, prepared, {})
        torch.testing.assert_close(packet, torch.cat((value, matrix), -1))
        torch.testing.assert_close(exchange.local_transition, matrix.mT)
        self.assertTrue(exchange.local_transition.is_contiguous())
        exchange.exchange = Mock(return_value=(None, None, None))
        ctx = SimpleNamespace(exchange=exchange, head=(0, 64), suffix=1, native_metadata={}, scale=1.)
        ops.chunk_gated_delta_rule_bwd_dhu = Mock(return_value=(eye, value, eye))
        kda._exchange_native_gradient(ctx, ops, (eye,) * 6, None, exchange.local_transition)
        reverse = exchange.exchange.call_args.args[1]
        torch.testing.assert_close(reverse, torch.cat((value, matrix.mT), -1))
        self.assertIsNone(ops.chunk_gated_delta_rule_bwd_dhu.call_args.kwargs["dht"])
        with self.assertRaisesRegex(RuntimeError, "Missing forward transition"):
            kda._exchange_native_gradient(ctx, ops, (eye,) * 6, None)

    def test_reset_cuts_the_transition(self):
        """A split rank publishes only its tail state and its first fragment's gradient."""
        exchange = self._exchange(1)
        tokens = torch.ones(1, 1, 64, 128)
        prepared = SimpleNamespace(kg=tokens, w=tokens, u=tokens, gk=tokens)
        states = torch.arange(2.).reshape(2, 1, 1, 1).expand(2, 1, 128, 128)
        for cut, forward_length, backward_length in ((13, 64, 13), (32, 64, 32), (51, 13, 64)):
            metadata = kda.local_chunk_metadata((0, cut, 64), 64)
            ops = SimpleNamespace(chunk_fwd_h=Mock(return_value=(None, None, states)))
            packet = kda._reset_tail_map(exchange, ops, prepared, metadata, (cut, 64))
            self.assertEqual(ops.chunk_fwd_h.call_count, 1)
            self.assertEqual(ops.chunk_fwd_h.call_args.args[0].shape[2], forward_length)
            torch.testing.assert_close(packet[..., :128], states[-1:])
            torch.testing.assert_close(packet[..., 128:], torch.zeros_like(states[-1:]))
            self.assertIsNone(exchange.local_transition)
            exchange.exchange = Mock(return_value=(None, None, None))
            ctx = SimpleNamespace(exchange=exchange, head=(0, cut), suffix=1, native_metadata=metadata, scale=1.)
            ops.chunk_gated_delta_rule_bwd_dhu = Mock(return_value=(tokens, states.flip(0), tokens))
            kda._exchange_native_gradient(ctx, ops, (tokens,) * 6, None)
            self.assertEqual(ops.chunk_gated_delta_rule_bwd_dhu.call_args.args[0].shape[2], backward_length)
            torch.testing.assert_close(exchange.exchange.call_args.args[1], packet)


class TestDirectRD(unittest.TestCase):
    """Check wire widths, reversed ranks, retained call state and resource binding."""

    def test_edges_and_widths(self):
        """Feature: Document-aware Direct RD.
        Description: Enumerate layouts and scan directions through CP256.
        Expectation: Every directed operation has one compatible peer, even for a head/tail split.
        """
        for n in (2, 3, 5, 6, 8, 16, 256):
            for offsets in ((0, 64 * n), tuple(range(0, 64 * n + 1, 64)),
                            (0, 17, 63, 94, (n - 1) * 64 + 33, n * 64)):
                sent, expected = {}, {}
                for rank in range(n):
                    for i, step in enumerate(direct_steps(offsets, 64, rank)):
                        if step.destination is not None:
                            self.assertEqual(step.destination - rank, 1 << i)
                            sent[rank, step.destination] = step.send_state
                        if step.source is not None:
                            expected[step.source, rank] = step.receive_state
                self.assertEqual(sent, expected)
                if len(offsets) == 2:
                    self.assertEqual(len(sent), sum(n - 2 ** i for i in range((n - 1).bit_length())))
                if len(offsets) == n + 1 and offsets[1] == 64:
                    self.assertFalse(sent)

    def test_no_cross_document_state(self):
        """Feature: Document-aware Direct RD.
        Description: Route a document ending inside a rank followed by an unrelated document.
        Expectation: A reset inside rank one splits its incoming and outgoing documents.
        """
        steps = direct_steps((0, 77, 256), 64, 1)
        self.assertEqual((steps[0].source, steps[0].destination), (0, 2))
        self.assertTrue(steps[0].send_state and steps[0].receive_state)
        self.assertFalse(steps[0].extend)
        self.assertIsNone(steps[1].source)

    def test_sharded_suffix_and_mirrored_route(self):
        """Feature: Document-aware Direct RD.
        Description: Evaluate a reset within a summary subgroup in both directions.
        Expectation: The first group consumes its own tail after an interior reset in either direction.
        """
        shape = (1, 4, 128, 128)
        maps = torch.zeros((4, 1, 128, 256))
        maps[..., :128] = torch.arange(1, 5).view(4, 1, 1, 1)
        maps[..., 128:] = 2 * torch.eye(128)
        for reverse in (False, True):
            executor = _executor(7 if reverse else 0, 8)
            executor.shard_size = 4
            plan = rd.build_reset_plan((0, 77, 435, 512), 64, 8, executor.rank, reverse=reverse)
            steps, split, lane = executor._route(plan, shape, reverse)
            self.assertEqual(split, (1, 1, 128, 128))
            self.assertEqual(lane, (7, 3) if reverse else (0, 4))
            self.assertTrue(steps[0].send_state)
            packet = executor._block_exit(maps, steps, plan, 0)
            torch.testing.assert_close(packet, torch.full(split, 18.))

    def test_sharded_local_resets(self):
        """Feature: Document-aware Direct RD.
        Description: Merge a subgroup containing a rank with two unrelated boundary fragments.
        Expectation: A rank with both an incoming head and a fresh outgoing tail must not bridge them.
        """
        maps = torch.zeros((4, 1, 128, 256))
        maps[..., :128] = torch.arange(1, 5).view(4, 1, 1, 1)
        maps[..., 128:] = 2 * torch.eye(128)
        for reverse in (False, True):
            executor = _executor(1 if reverse else 2, 4)
            executor.shard_size = 4
            offsets = (0, 64, 179, 256) if reverse else (0, 77, 192, 256)
            plan = rd.build_reset_plan(offsets, 64, 4, executor.rank, reverse=reverse)
            source = maps.flip(0) if reverse else maps
            target = KDAStateDirectRD.__module__ + "._shard_exchange"
            with patch(target, side_effect=[source, torch.full((4, 1, 128, 128), 2.)]) as exchange:
                result = executor.scan_affine(None, plan, (1, 4, 128, 128), reverse)
            entries = exchange.call_args_list[-1].args[0]
            expected = torch.tensor([0., 1., 2., 0.])
            torch.testing.assert_close(entries[:, 0, 0, 0], expected.flip(0) if reverse else expected)
            torch.testing.assert_close(result, torch.full_like(result, 2.))

    def test_ordered_prefix_with_resets(self):
        """Feature: Parallel in-block prefix.
        Description: Compare noncommuting maps to the serial recurrence for packed and continuous blocks.
        Expectation: Directional cuts clear the correct terms without modifying the exchanged maps.
        """
        rng = torch.Generator().manual_seed(87)
        for width in (2, 4, 8):
            maps = torch.randn((width, 2, 4, 8), dtype=torch.float64, generator=rng)
            saved = maps.clone()
            for reverse in (False, True):
                for offsets in ((0, 1024), (0, 65, 128, 314, 711, 768, 1024)):
                    plan = rd.build_reset_plan(offsets, 64, 16, reverse=reverse)
                    for first in range(0, 16, width):
                        ranks = range(first, first + width - 1)
                        exits = [plan.shift_peers(i)[0] is not None for i in ranks]
                        entry = None
                        if plan.shift_peers(first)[1] is not None:
                            entry = torch.randn((1, 2, 4, 4), dtype=maps.dtype, generator=rng)
                        zero = torch.zeros_like(maps[0, ..., :4])
                        expected = [entry[0] if entry is not None else zero]
                        for idx, active in enumerate(exits):
                            value = maps[idx, ..., :4]
                            if active and plan.is_transfer_active(first + idx):
                                value = value + maps[idx, ..., 4:] @ expected[-1]
                            expected.append(value if active else zero)
                        prefix = direct_rd._local_prefix(maps, plan, first, exits)
                        actual = direct_rd._apply_prefix(prefix, entry)
                        torch.testing.assert_close(actual, torch.stack(expected))
                        torch.testing.assert_close(maps, saved)

    def test_prefix_configuration(self):
        """Feature: Prefix stream binding.
        Description: Select a tree before binding a subgroup or supply an incompatible stream.
        Expectation: Invalid configurations fail before any receive, and rebinding restores serial defaults.
        """
        executor = _executor(0, 8)
        with self.assertRaisesRegex(ValueError, "shard_group"):
            executor.configure(None, early=False, shard_group=None, heads=8, parallel_prefix=True)
        with self.assertRaisesRegex(ValueError, "prefix_stream"):
            executor.configure(None, early=False, shard_group=None, heads=8, prefix_stream=Mock())
        with patch("torch.distributed.get_process_group_ranks", return_value=executor.exchange.peers[:4]):
            group = Mock()
            executor.configure(None, early=False, shard_group=group, heads=8, parallel_prefix=True)
            self.assertTrue(executor.parallel_prefix)
            executor.configure(None, early=False, shard_group=group, heads=8)
            self.assertFalse(executor.parallel_prefix)
            self.assertIsNone(executor.prefix_stream)

    def test_sharded_disconnected_group(self):
        """Feature: Document-aware Direct RD.
        Description: Supply a packed group without a single active dependency.
        Expectation: All ranks in a fully independent block can skip both collectives.
        """
        for rank in range(4):
            executor = _executor(rank, 8)
            executor.shard_size = 4
            plan = rd.build_reset_plan((0, 64, 128, 192, 256, 512), 64, 8, rank)
            with patch(KDAStateDirectRD.__module__ + "._shard_exchange") as exchange:
                self.assertIsNone(executor.scan_affine(None, plan, (1, 4, 128, 128)))
            exchange.assert_not_called()

    def test_incoming_maps_and_reverse_topology(self):
        """Feature: Document-aware Direct RD.
        Description: Combine an incoming affine map with a known earlier state.
        Expectation: Apply earlier intervals on the right and translate peers only once.
        """
        shape = (1, 1, 128, 128)
        for reverse in (False, True):
            executor, wire = _mock_exchange(0 if reverse else 3, 4)
            plan = executor.directional_plan(None, 64, reverse)
            latest = torch.cat((torch.full(shape, 3.), torch.eye(128).view(*shape) * 2), dim=-1)
            wire.side_effect = [latest, torch.full(shape, 5.)]
            actual = executor.scan_affine(None, plan, shape, reverse)
            torch.testing.assert_close(actual, torch.full(shape, 13.))
            calls = wire.call_args_list
            self.assertEqual([c.args[2] for c in calls], [1, 2] if reverse else [2, 1])
            self.assertEqual([c.args[3][-1] for c in calls], [256, 128])

    def test_prepost_and_replay_are_invocation_local(self):
        """Feature: Document-aware Direct RD.
        Description: Run two pending invocations and a checkpoint replay.
        Expectation: Check explicit wait, call-owned pending maps and a cached checkpoint hit.
        """
        executor = _executor(1, 2)
        transport = Mock()
        transport.post.side_effect = lambda peer, x: x.fill_(peer)
        executor.configure(transport, early=True, shard_group=None, heads=1)
        mesh = SimpleNamespace(rank_list=executor.exchange.peers, get_local_rank=lambda: 1,
                               size=lambda: 2, get_group=lambda: None)
        state = NativeStateExchange(mesh, executor, None, 64, 1)
        ref = torch.empty(1)
        first = state.receive(ref, True)
        self.assertEqual(set(first[1]), {3})
        actual, _, _ = state.exchange(None, None, first, True, 1)
        self.assertFalse(first[1])
        transport.wait.assert_called_once_with(3)
        torch.testing.assert_close(actual, torch.full_like(actual, 3.))
        with patch.object(state, "_bind_checkpoint_entry", return_value=True):
            self.assertEqual(state.receive(ref, True), (None, None))
        self.assertEqual(transport.post.call_count, 1)

    def test_exclusive_round_count_and_last_transfer(self):
        """Feature: Document-aware Direct RD.
        Description: Compare per-round payloads for several state sizes.
        Expectation: Direct RD drops the neighbor shift and the terminal transfer matrix independently.
        """
        for size in (2, 3, 4, 5, 8, 16, 256):
            for span in range(1, size + 1):
                offsets = (0, 64 * span) if size == span else (0, 64 * span, 64 * size)
                for reverse in (False, True):
                    base = size - span if reverse else 0
                    ends = tuple(size * 64 - v for v in reversed(offsets)) if reverse else offsets
                    plans = [direct_steps(ends, 64, base + i) for i in range(span)]
                    self.assertEqual(max(map(len, plans)), (span - 1).bit_length())
                    for plan in plans:
                        if len(plan) == (span - 1).bit_length() and plan and plan[-1].destination is not None:
                            self.assertTrue(plan[-1].send_state)
                    if span >= 4:
                        self.assertFalse(plans[1][0].send_state)

    def test_state_only_fan_out(self):
        """Feature: Document-aware Direct RD.
        Description: Inspect peers and buffer addresses on both ends of an eight-rank chain.
        Expectation: A zero-entry origin can send its native state to several doubling peers.
        """
        shape = (1, 2, 128, 128)
        state = torch.full(shape, 3.)
        for reverse in (False, True):
            for local in range(8):
                rank = 7 - local if reverse else local
                executor, wire = _mock_exchange(rank, 8)
                plan = executor.directional_plan(None, 64, reverse)
                executor.configure(None, early=False, shard_group=None, heads=2, direct_endpoints="all_starts")
                self.assertEqual(executor.endpoint_allowed(plan), local == 0)
                if local == 0:
                    wire.return_value = None
                    self.assertIsNone(executor.scan_affine(state, plan, shape, reverse))
                    calls = wire.call_args_list
                    self.assertEqual([c.args[1] for c in calls], [6, 5, 3] if reverse else [1, 2, 4])
                    for call in calls:
                        self.assertEqual(call.args[0].data_ptr(), state.data_ptr())

    def test_document_routing_is_uniform_and_call_local(self):
        """Feature: Document-aware Direct RD.
        Description: Alternate short and long windows on a bound executor.
        Expectation: All ranks must select the same collectives, including in reversed scans.
        """
        cases = [
            ((0, 1024), 8),
            ((0, 512, 1024), 1),
            ((0, 500, 525, 1024), 1),
            ((0, 448, 577, 1024), 8),
            ((0, 447, 576, 1024), 8),
            ((0, 448, 576, 1024), 1),
            ((0, 1024), 8),
        ]
        for rank in range(16):
            executor = _executor(rank, 16)
            start = rank // 8 * 8
            group = executor.exchange.peers[start:start + 8]
            with patch("torch.distributed.get_process_group_ranks", return_value=group):
                executor.configure(None, early=False, shard_group=Mock(), heads=96, document_routing=True)
            for offsets, expected in cases:
                for reverse in (False, True):
                    plan = rd.build_reset_plan(offsets, 64, 16, rank, reverse=reverse)
                    self.assertEqual(executor.active_width(plan), expected)
                    self.assertEqual(executor.shard_size, 8)

    def test_native_exit_guards(self):
        """Feature: Document-aware Direct RD.
        Description: Try a native exit with and without a dependency on another rank.
        Expectation: Only an independent one-edge sender can substitute its local H or dH0.
        """
        shape = (1, 2, 128, 128)
        payload = torch.full(shape, 3.)
        for reverse in (False, True):
            rank = 1 if reverse else 0
            executor, wire = _mock_exchange(rank, 2)
            plan = executor.directional_plan(None, 64, reverse)
            wire.return_value = None
            with self.assertRaisesRegex(ValueError, "native exit"):
                executor.scan_affine(payload, plan, shape, reverse)
            executor.configure(None, early=False, shard_group=None, heads=2, direct_endpoints=True)
            self.assertTrue(executor.endpoint_allowed(plan))
            self.assertIsNone(executor.scan_affine(payload, plan, shape, reverse))
            wire.assert_called_once()
            sent, dst, src, _ = wire.call_args.args
            self.assertEqual((dst, src), (1 - rank, None))
            self.assertEqual(sent.data_ptr(), payload.data_ptr())
            torch.testing.assert_close(sent, payload)
            executor.shard_size = 2
            self.assertFalse(executor.endpoint_allowed(plan))

        for rank, offsets in [(1, (0, 77, 192)), (0, (0, 192)), (2, (0, 192)), (0, (0, 64, 192))]:
            executor, wire = _mock_exchange(rank, 3)
            executor.configure(None, early=False, shard_group=None, heads=2, direct_endpoints=True)
            plan = rd.build_reset_plan(offsets, 64, 3, rank)
            self.assertFalse(executor.endpoint_allowed(plan))
            with self.assertRaisesRegex(ValueError, "native exit"):
                executor.scan_affine(payload, plan, shape)
            wire.assert_not_called()

    def test_resources_must_match(self):
        """Feature: Document-aware Direct RD.
        Description: Bind a transport and subgroups with invalid parameters.
        Expectation: Reject unsupported placements before publishing a remote buffer.
        """
        executor = _executor(1, 4)
        for key in ("document_routing", "direct_endpoints"):
            with self.assertRaisesRegex(ValueError, "booleans"):
                executor.configure(None, early=False, shard_group=None, heads=8, **{key: 1})
        with self.assertRaisesRegex(ValueError, "direct transport"):
            executor.configure(None, early=True, shard_group=None, heads=8)
        with patch("torch.distributed.get_process_group_ranks", return_value=[3, 7]):
            with self.assertRaisesRegex(ValueError, "contiguous"):
                executor.configure(None, early=False, shard_group=Mock(), heads=8)
        with patch("torch.distributed.get_process_group_ranks", return_value=[3, 5]):
            with self.assertRaisesRegex(ValueError, "heads"):
                executor.configure(None, early=False, shard_group=Mock(), heads=3)
        with self.assertRaisesRegex(ValueError, "Ascend C"):
            KimiDeltaAttention(hidden_size=16, num_heads=4, context={"cp_size": 4},
                               backend="triton", state_cp_method="direct_rd")
