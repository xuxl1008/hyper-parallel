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
"""Regression tests for independent head packets at a packed document cut."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import NativeStateExchange
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo


class TestPacketRelease(unittest.TestCase):
    """Check the order and lifetime of reset and through packets without a process group."""

    def _run_exchange(self, offsets, forward, batch, chunks):
        mesh = SimpleNamespace(rank_list=(1, 3, 5), get_group=lambda: None, size=lambda: 3, get_local_rank=lambda: 1)
        info = PackedSequenceInfo(offsets, 64, 128)
        exchange = NativeStateExchange(mesh, None, info, 64, 5, chunks, batch_size=batch)
        events = []
        posted = []
        expected = torch.empty((batch, 5, 128, 128))
        for i, (begin, end) in enumerate(exchange.head_ranges):
            expected[:, begin:end].fill_(i + 2)

        def post(target, src, group):
            self.assertEqual(src, 1 if forward else 5)
            self.assertTrue(target.is_contiguous())
            events.append('post')
            marker = len(posted) + 2
            posted.append(marker)
            target.fill_(float('nan'))

            def wait():
                events.append('receive')
                target.fill_(marker)

            return SimpleNamespace(wait=wait)

        def send(payload, dst, group):
            self.assertEqual(dst, 5 if forward else 1)
            self.assertTrue(payload.is_contiguous())
            events.append('send')
            return SimpleNamespace(wait=lambda: events.append('drain'))

        packed = torch.ones(batch, 5, 128, 256)
        with patch("torch.distributed.irecv", post), patch("torch.distributed.isend", send):
            reception = exchange.receive(packed, forward)
            entry, sends, payloads = exchange.exchange(None, packed, reception, forward, 0)
        if offsets == (0, 96, 192):
            self.assertEqual(events, ['post', 'send'] * chunks + ['receive'] * chunks)
            outgoing = torch.ones_like(expected)
        else:
            self.assertEqual(events, ['post', 'receive', 'send'] * chunks)
            outgoing = 128 * expected + 1
        self.assertTrue(torch.equal(entry, expected))
        self.assertTrue(torch.equal(torch.cat(payloads, dim=1), outgoing))
        sends.wait()
        self.assertEqual(events[-chunks:], ['drain'] * chunks)

    def test_reset(self):
        """Send every independent tail before consuming the arriving document."""
        for forward in (True, False):
            for batch in (1, 2):
                for chunks in (1, 3, 5):
                    with self.subTest(forward=forward, batch=batch, chunks=chunks):
                        self._run_exchange((0, 96, 192), forward, batch, chunks)

    def test_through(self):
        """A through packet must always wait for the input before its update."""
        for forward in (True, False):
            for batch in (1, 2):
                for chunks in (1, 3, 5):
                    with self.subTest(forward=forward, batch=batch, chunks=chunks):
                        self._run_exchange((0, 192), forward, batch, chunks)

    def test_disconnected_edges(self):
        """Exact cuts must not create unmatched requests in either direction."""
        mesh = SimpleNamespace(rank_list=(1, 3, 5), get_group=lambda: None, size=lambda: 3, get_local_rank=lambda: 1)
        reference = torch.ones(2, 5, 128, 256)
        for forward in (True, False):
            for cuts in [(64,), (128,), (64, 128)]:
                with self.subTest(forward=forward, cuts=cuts):
                    info = PackedSequenceInfo((0, *cuts, 192), 64, 128)
                    exchange = NativeStateExchange(mesh, None, info, 64, 5, 3, batch_size=2)
                    receive = (64 if forward else 128) not in cuts
                    send = (128 if forward else 64) not in cuts
                    with patch("torch.distributed.irecv") as recv_op, patch("torch.distributed.isend") as send_op:
                        reception = exchange.receive(reference, forward)
                        _, sends, payloads = exchange.exchange(None, reference if send else None, reception, forward, 0)
                    self.assertEqual(recv_op.call_count, 3 if receive else 0)
                    self.assertEqual(recv_op.return_value.wait.call_count, recv_op.call_count)
                    self.assertEqual(send_op.call_count, 3 if send else 0)
                    self.assertEqual(len(payloads), send_op.call_count)
                    self.assertEqual(sends is not None, send)
                    if send:
                        sends.wait()
                        self.assertEqual(send_op.return_value.wait.call_count, 3)
