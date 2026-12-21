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
"""Mocked one-sided KDA packets, reset semantics and transport initialization."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_recursive_doubling as rd
from hyper_parallel.components.modules.attention.kimi_delta_attention import pull_exchange as pull
from hyper_parallel.components.modules.attention.kimi_delta_attention.ccu_transport import KDACcuTransport
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kimi_delta_attention import (
    CPKimiDeltaAttentionModule,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.onesided import KDAOneSided
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo


def _chain(rank, packets=4, summary_mode="native"):
    ranks = (3, 5, 7)
    mesh = Mock(rank_list=ranks)
    mesh.get_local_rank.return_value = rank
    wire = Mock(device=torch.device("cpu"), peers=ranks, rank=rank, size=3)
    transport = Mock()
    transport.post.side_effect = lambda _, tensor: tensor.fill_(2.)
    with patch.object(rd, "_RoundExchange", return_value=wire):
        return KDAOneSided(mesh, transport, 8, packets, summary_mode=summary_mode)


class TestOneSided(TestCase):
    """A state packet may depend on the head document only if the tail has not reset."""

    def test_pull_event_order(self):
        """Publish reset exits before local compute. Through ranks relay without either extra event."""
        ranks = (2, 3, 7)
        arena = Mock(ranks=ranks, state_shape=(1, 4, 128, 128), packets=4)
        mesh = Mock(rank_list=ranks)
        mesh.get_group.return_value = arena.group
        layer = SimpleNamespace(state_mesh=mesh, backend="ascendc", state_cp_method="p2p", local_state_mode="single",
                                p2p_head_chunks=1, num_v_heads=4, ulysses_size=1)
        bind = CPKimiDeltaAttentionModule.bind_state_pull
        bind(layer, arena, batch_reset=True)
        self.assertTrue(layer.state_cp.batch_reset)
        with self.assertRaises(ValueError):
            bind(layer, arena, summary_mode="scan", batch_reset=True)
        bind(layer, arena, summary_mode="scan")
        state = torch.zeros(arena.state_shape)
        for forward in (True, False):
            for through in (True, False):
                arena.reset_mock()
                offsets = (0, 192) if through else (0, 96, 192)
                exchange = SimpleNamespace(executor=layer.state_cp, ranks=ranks, group=arena.group, batch_size=1,
                                           rank=1, size=3, heads=4, info=PackedSequenceInfo(offsets, 64, 128))
                tx = layer.state_cp.relay(exchange, forward, state)
                with patch.object(pull.torch, "npu", create=True) as npu:
                    tx.offer()
                    tx.publish(state, state if through else None)
                    arena.relay_stream.wait_event.assert_not_called()
                    if through:
                        arena.caller_stream.wait_event.assert_not_called()
                    else:
                        arena.caller_stream.wait_event.assert_called_once_with(arena.begin.return_value.last_event)
                    tx.consume()
                    if through:
                        npu.Event.assert_not_called()
                    else:
                        arena.relay_stream.wait_event.assert_called_once_with(npu.Event.return_value)
                    arena.begin.return_value.finish.assert_called_once()

    def test_packet_order_and_resets(self):
        """Feature: One-sided KDA transport.
        Description: Simulate head packets across a reset and across a continuous sequence.
        Expectation: Check the posted full receive, global peer order and per-packet update.
        """
        shape = (1, 8, 128, 128)
        shift = torch.arange(8).float().reshape(1, 8, 1, 1).expand(shape)
        packed = torch.cat((shift, torch.eye(128).expand(shape)), -1)
        for reverse in (False, True):
            for reset in (False, True):
                scan = _chain(1)
                offsets = (0, 97, 192) if reset else (0, 192)
                plan = rd.build_reset_plan(offsets, 64, 3, 1, reverse=reverse)
                result = scan.scan_affine(packed, plan, shape, reverse)
                src, dst = (7, 3) if reverse else (3, 7)
                torch.testing.assert_close(result, torch.full(shape, 2.))
                scan.transport.post.assert_called_once_with(src, result)
                calls = scan.transport.method_calls
                expected = ["send"] * 4 + ["wait"] * 4 if reset else ["wait", "send"] * 4
                self.assertEqual([call[0] for call in calls[-8:]], expected)
                for index, call in enumerate(scan.transport.send.call_args_list):
                    peer, packet, part = call.args
                    self.assertEqual((peer, part), (dst, index))
                    value = shift[:, index * 2:index * 2 + 2]
                    torch.testing.assert_close(packet, value if reset else value + 2.)

    def test_scan_state_only_exit(self):
        """Feature: Scanned one-sided origins.
        Description: Offer only the constant term at an internal reset and on a continuous span.
        Expectation: Publish all reset packets before waiting and reject missing dependent maps before posting.
        """
        shape = (1, 8, 128, 128)
        state = torch.randn(shape)
        with self.assertRaisesRegex(ValueError, "summary_mode"):
            _chain(1, summary_mode="other")
        for reverse in (False, True):
            scan = _chain(1, 4, "scan")
            plan = rd.build_reset_plan((0, 75, 192), 64, 3, 1, reverse=reverse)
            self.assertTrue(scan.endpoint_allowed(plan))
            received = scan.scan_affine(state, plan, shape, reverse)
            torch.testing.assert_close(received, torch.full_like(received, 2.))
            calls = scan.transport.method_calls
            order = ["post"] + ["send"] * 4 + ["wait"] * 4
            self.assertEqual([call[0] for call in calls[-9:]], order)
            packets = [call.args[1] for call in scan.transport.send.call_args_list]
            torch.testing.assert_close(torch.cat(packets, dim=1), state)
            scan.transport.reset_mock()
            plan = rd.build_reset_plan((0, 192), 64, 3, 1, reverse=reverse)
            with self.assertRaisesRegex(ValueError, "summary"):
                scan.scan_affine(state, plan, shape, reverse)
            scan.transport.post.assert_not_called()

    def test_disconnected_and_bad_packets(self):
        """Feature: One-sided KDA transport.
        Description: Try a fully local document and unsupported packet sizes.
        Expectation: A reset at both cuts skips device traffic, and invalid packets fail before posting.
        """
        for packets in (0, True, 3, 9):
            with self.assertRaisesRegex(ValueError, "packets"):
                _chain(1, packets)
        scan = _chain(1)
        independent = rd.build_reset_plan((0, 64, 128, 192), 64, 3, 1)
        self.assertIsNone(scan.scan_affine(None, independent, (1, 8, 128, 128)))
        with self.assertRaisesRegex(ValueError, "summary"):
            scan.scan_affine(None, scan.directional_plan(None, 64), (1, 8, 128, 128))
        scan.transport.post.assert_not_called()
        scan.transport.send.assert_not_called()

    def test_ccu_control_group(self):
        """Feature: One-sided KDA transport.
        Description: Pass a non-Gloo bootstrap group to the CCU provider.
        Expectation: Reject an incompatible control plane before loading the optional bridge.
        """
        with patch("torch.distributed.get_backend", return_value="hccl"):
            with self.assertRaisesRegex(ValueError, "Gloo"):
                KDACcuTransport(None, "unused")
