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
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules.attention.kimi_delta_attention import ccu_transport as ccu
from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_recursive_doubling as rd
from hyper_parallel.components.modules.attention.kimi_delta_attention.ccu_transport import KDACcuTransport
from hyper_parallel.components.modules.attention.kimi_delta_attention.onesided import KDAOneSided


def _chain(rank, packets=4, summary_mode="native"):
    ranks = (3, 5, 7)
    mesh = Mock(rank_list=ranks)
    mesh.get_local_rank.return_value = rank
    wire = Mock(device=torch.device("cpu"), peers=ranks, rank=rank, size=3)
    transport = Mock()
    transport.post.side_effect = lambda _, tensor: tensor.fill_(2.)
    with patch.object(rd, "_RoundExchange", return_value=wire):
        return KDAOneSided(mesh, transport, 8, packets, summary_mode=summary_mode)


def _provider():
    provider = KDACcuTransport.__new__(KDACcuTransport)
    provider._api = Mock()
    provider._api.move_on_channel.return_value = 0
    provider._cpp_stream = None
    provider._device = torch.device("cpu")
    provider._stream = 55
    provider._peers = (3, 5, 7)
    provider._rank = 1
    provider._side = Mock(npu_stream=91)
    provider._legacy = provider._inside_scan = provider._defer = False
    provider._async_send = True
    provider._threshold = 1024
    provider._quarters = 3
    provider._packets = 1
    provider._posted = {}
    provider._held = []
    return provider


class TestScheduledCCU(TestCase):
    """Check stream and credit lifetimes without initializing an accelerator."""

    def setUp(self):
        npu = patch.object(torch, "npu", create=True)
        self.main = npu.start().current_stream.return_value
        self.addCleanup(npu.stop)
        self.main.device = torch.device("cpu")
        self.main.stream_id = 55
        self.main.npu_stream = 71

    def test_cpp_stream_keeps_auxiliary_handle(self):
        """Feature: Optional torch_npu stream lookup.
        Description: Simulate fresh main stream handles while a large packet uses two channels.
        Expectation: Every main submission drains the queue. The helper retains its own stream.
        """
        transport = _provider()
        transport._cpp_stream = Mock(side_effect=range(100, 105))
        data = torch.zeros(256)
        transport.post(3, data)
        transport.send(7, data)
        transport.wait(3)
        handles = [item.args[-2] for item in transport._api.move_on_channel.call_args_list]
        self.assertEqual(handles, [100, 101, 91, 102, 103, 104])

    def test_adaptive_packet_selection(self):
        """Feature: Message-size dispatch.
        Description: Offer two different sizes in advance and consume the smaller one first.
        Expectation: Each active channel gets one offer, a disjoint fragment and one matching wait.
        """
        t = _provider()
        large, small = torch.zeros(256), torch.zeros(128)
        t.post(3, large)
        t.post(7, small)
        t.send(7, small)
        t.wait(7)
        t.send(3, large)
        t.wait(3)
        calls = [item.args for item in t._api.move_on_channel.call_args_list]
        self.assertEqual([(x[0], x[1], x[-1]) for x in calls],
                         [(0, 0, 0), (0, 0, 1), (0, 2, 0), (1, 2, 0), (2, 2, 0),
                          (1, 0, 1), (1, 0, 0), (2, 0, 0), (2, 0, 1)])
        self.assertEqual(calls[5][3:7], (large.data_ptr() + 768, 256, 768, 91))
        self.assertEqual(calls[6][3:7], (large.data_ptr(), 768, 0, 71))
        self.main.wait_stream.assert_called_once_with(t._side)
        self.assertFalse(t._posted)

    def test_chain_packet_size_and_join(self):
        """Feature: Overlap independent packet writes.
        Description: Split one large state into small packets in a real chain schedule.
        Expectation: Only the intermediate rank uses deferred sends. All packets join before returning.
        """
        for reset in (True, False):
            t = _provider()
            t._threshold = 256 * 1024
            scan = _chain(1)
            scan.transport = t
            offsets = (0, 97, 192) if reset else (0, 192)
            plan = rd.build_reset_plan(offsets, 64, 3, 1)
            shape = (1, 8, 128, 128)
            with patch.object(torch, "empty", side_effect=torch.zeros):
                scan.scan_affine(torch.zeros(1, 8, 128, 256), plan, shape)
            calls = [item.args for item in t._api.move_on_channel.call_args_list]
            self.assertEqual(len(calls), 9)
            self.assertTrue(all(item[-1] == 0 for item in calls))
            sends = [item for item in calls if item[0] == 1]
            self.assertEqual([item[-2] for item in sends], [71 if reset else 91] * 4)
            self.assertEqual([item[5] for item in sends], [131072 * i for i in range(4)])
            self.assertEqual(t._side.wait_stream.call_count, 0 if reset else 4)
            self.assertEqual(self.main.wait_stream.call_count, 0 if reset else 1)
            self.assertFalse(t._held or t._posted or t._inside_scan)

    def test_order_and_exception_cleanup(self):
        """Feature: Protect in-flight packet storage.
        Description: Fail after a deferred send and reject a wait without credit.
        Expectation: Join the helper even on exceptions and reject invalid settings.
        """
        t = _provider()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with t.packet_scope(2, True):
                t.send(7, torch.zeros(64))
                self.assertEqual(len(t._held), 1)
                raise RuntimeError("abort")
        self.main.wait_stream.assert_called_once_with(t._side)
        self.assertFalse(t._held or t._inside_scan)
        with self.assertRaisesRegex(RuntimeError, "offer"):
            t.wait(3)
        for args in ((1, 1024, 3), (True, -1, 3), (True, None, 4), (True, True, 3)):
            with self.assertRaises(ValueError):
                ccu._check_policy(*args)
        self.assertEqual(ccu._split_bytes(1025, 1024, 3), 1025)


class TestOneSided(TestCase):
    """A state packet may depend on the head document only if the tail has not reset."""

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
