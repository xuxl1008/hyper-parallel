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
"""Unit tests for native packed state exchange in both scan directions."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from examples.torch.kda_cp.document_packing import plan_document_order
from examples.torch.kda_cp.packing import reorder_packed_window
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import (
    NativeStateAllGather, NativeStateExchange, _gather_depth, native_state_intervals,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo


class TestPackedExchange(unittest.TestCase):
    """Test collective shape agreement and the packet dependencies at real resets."""

    def tearDown(self):
        _gather_depth.cache_clear()

    @staticmethod
    def _exchange(offsets, rank, packets=None):
        size = offsets[-1] // 64
        mesh = SimpleNamespace(rank_list=tuple(range(size)), get_group=lambda: None,
                               get_local_rank=lambda: rank, size=lambda: size)
        info = PackedSequenceInfo(offsets, rank * 64, (rank + 1) * 64)
        executor = NativeStateAllGather(None, rank, size) if packets is None else None
        return NativeStateExchange(mesh, executor, info, 64, 5, packets or 1)

    @staticmethod
    def _invoke(exchange, forward, ops=None):
        data = torch.ones(1, 5, 128, 256)
        _, _, prefix, suffix = native_state_intervals(exchange.info, 64, exchange.rank, exchange.size)
        reception = exchange.receive(data, forward)
        summary = data if exchange.needs_summary(forward) else None
        return exchange.exchange(ops, summary, reception, forward, prefix if forward else suffix)

    def test_all_local(self):
        """No document crosses a cut, even though one rank owns multiple documents."""
        for rank in range(3):
            exchange = self._exchange((0, 32, 64, 128, 192), rank)
            with patch.object(exchange.executor, "gather_packed") as gather:
                for forward in (True, False):
                    self.assertFalse(exchange.needs_summary(forward))
                    self.assertEqual(self._invoke(exchange, forward), (None, None, None))
                gather.assert_not_called()

    def test_one_hop(self):
        """Every rank gathers the same narrow rows, including an isolated rank."""
        rows = torch.arange(4, dtype=torch.float32).view(4, 1, 1, 1, 1).expand(4, 1, 5, 128, 128).contiguous()
        for rank in range(4):
            exchange = self._exchange((0, 96, 192, 256), rank)
            for forward in (True, False):
                with patch.object(exchange.executor, "gather_packed", return_value=rows) as gather:
                    entry, _, _ = self._invoke(exchange, forward)
                gather.assert_called_once()
                row, = gather.call_args.args
                self.assertEqual(row.shape, rows[0].shape)
                self.assertTrue(row.is_contiguous())
                self.assertEqual(bool(row.any()), rank in ((0, 1) if forward else (1, 2)))
                if rank in ((1, 2) if forward else (0, 1)):
                    torch.testing.assert_close(entry, rows[rank - 1 if forward else rank + 1])
                    self.assertIsNone(entry._base)
                else:
                    self.assertIsNone(entry)

    def test_mixed_depth(self):
        """An unrelated one-hop chain must still contribute a wide row when a long document exists."""
        for rank in range(5):
            exchange = self._exchange((0, 192, 320), rank)
            for forward in (True, False):
                ops = Mock()
                with patch.object(exchange.executor, "gather_packed") as gather:
                    gather.side_effect = lambda x: x.repeat(5, 1, 1, 1, 1)
                    self._invoke(exchange, forward, ops)
                row, = gather.call_args.args
                self.assertEqual(row.shape, (1, 5, 128, 256))
                self.assertEqual(bool(row.any()), rank in ((0, 1, 3) if forward else (1, 2, 4)))
                self.assertEqual(ops.merge_state.called, rank in ((1, 2, 4) if forward else (0, 1, 3)))

    def test_before_sharding(self):
        """Recompute both protocols' dependencies from the collator's new global boundaries."""
        offsets = torch.tensor([0, 32, 160, 192, 256])
        inputs = torch.arange(256).unsqueeze(0)
        labels = inputs + 1
        labels[:, offsets[1:] - 1] = -100
        batch = {"cu_seq_lens": offsets, "input_ids": inputs, "labels": labels}
        order = plan_document_order(offsets.diff().tolist(), tokens_per_rank=64, ranks_per_host=2)
        placed = reorder_packed_window(batch, order)
        old = tuple(offsets.tolist())
        new = tuple(placed["cu_seq_lens"].tolist())
        start = new[order.index(1)]
        self.assertEqual(start % 128, 0)
        self.assertEqual(placed["labels"][0, start + 127].item(), -100)
        for rank in range(4):
            self.assertEqual(self._exchange(old, rank).gather_depth, 2)
            self.assertEqual(self._exchange(new, rank).gather_depth, 1)
            relay = self._exchange(new, rank, packets=3)
            for forward in (True, False):
                first = start // 64
                sender, receiver = (first, first + 1) if forward else (first + 1, first)
                self.assertEqual(relay.needs_summary(forward), rank == sender)
                self.assertEqual(relay.peer(forward, receiving=True), sender if rank == receiver else None)

    def test_dense_unchanged(self):
        """Without document metadata keep full maps and the ordinary prefix merge."""
        mesh = SimpleNamespace(rank_list=(0, 1), get_group=lambda: None, get_local_rank=lambda: 1, size=lambda: 2)
        executor = NativeStateAllGather(None, 1, 2)
        exchange = NativeStateExchange(mesh, executor, None, 64, 5)
        ops = Mock()
        with patch.object(executor, "gather_packed") as gather:
            gather.side_effect = lambda x: x.repeat(2, 1, 1, 1, 1)
            self._invoke(exchange, True, ops)
        self.assertEqual(gather.call_args.args[0].shape, (1, 5, 128, 256))
        ops.merge_state.assert_called_once()

    def test_invalid_shard(self):
        """Reject an inconsistent physical shard before selecting a collective width."""
        with self.assertRaisesRegex(ValueError, "equal contiguous shards"):
            self._exchange((0, 71, 191), 0)

    def test_missing_producer(self):
        """A real sender may never silently substitute a zero row."""
        exchange = self._exchange((0, 128), 0)
        with self.assertRaisesRegex(ValueError, "Missing an outgoing"):
            exchange.exchange(None, None, (None, None), True, 0)

    def test_reset_packet_order(self):
        """A reset publishes every independent packet, a through rank waits for each packet."""
        for offsets in ((0, 96, 192), (0, 192)):
            for forward in (True, False):
                exchange = self._exchange(offsets, 1, packets=3)
                events = []

                def receive(buffer, **_):
                    buffer.fill_(2)
                    return SimpleNamespace(wait=lambda: events.append("wait"))

                def send(buffer, **_):
                    events.append("send")
                    self.assertTrue(buffer.is_contiguous())
                    return SimpleNamespace(wait=lambda: events.append("drain"))

                with patch("torch.distributed.irecv", receive), patch("torch.distributed.isend", send):
                    entry, sends, payloads = self._invoke(exchange, forward)
                if len(offsets) == 3:
                    self.assertEqual(events, ["send"] * 3 + ["wait"] * 3)
                else:
                    self.assertEqual(events, ["wait", "send"] * 3)
                self.assertTrue(torch.all(entry == 2))
                outgoing = torch.cat(payloads, dim=1)
                self.assertTrue(torch.all(outgoing == (1 if len(offsets) == 3 else 257)))
                sends.wait()
                self.assertEqual(events[-3:], ["drain"] * 3)
