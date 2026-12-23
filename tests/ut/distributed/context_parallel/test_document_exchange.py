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
"""Check packed sparse affine scans without an accelerator or process group."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from hyper_parallel.components.modules.attention.kimi_delta_attention.document_exchange import (
    DocumentExchange, HeadPacketSchedule, document_path,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.document_endpoints import endpoint_cut
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import NativeStateExchange
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedDocumentInfo, PackedSequenceInfo,
)


class TestDocumentExchange(TestCase):
    """Direction-specific control edges and matrix consumers."""

    def test_packet_schedule(self):
        """Feature: Calibrated packet counts for document P2P.
        Description: Vary offsets, shape and rank, including an edge exactly at a shard boundary.
        Expectation: All ranks use the same count. Uncalibrated shapes retain one packet.
        """
        plan = HeadPacketSchedule(12, 8, (1, 1, 2, 4))
        for offsets, chosen in (((0, 16, 32), 1), ((0, 17, 32), 2), ((0, 7, 25, 32), 4)):
            shared = PackedDocumentInfo(offsets)
            for start in range(0, 32, 8):
                info = PackedSequenceInfo(shared, start, start + 8)
                self.assertEqual(plan.select(info, 12), chosen)
                self.assertEqual(plan.select(info, 6), 1)
        self.assertEqual(plan.select(PackedSequenceInfo((0, 64), 0, 16), 12), 1)
        self.assertEqual(plan.select(None, 12), 1)
        with self.assertRaises(ValueError):
            DocumentExchange("sparse", packet_schedule=plan)
        for entries in ((1, 2, 2), (1, 1, 13), (1, 1, False)):
            with self.assertRaises(ValueError):
                HeadPacketSchedule(12, 8, entries)
        samples = {2: {1: [10.] * 4, 2: [10.] * 4, 4: [10.] * 4},
                   4: {1: [10.] * 4, 2: [8.] * 4, 4: [7.99] * 4}}
        self.assertEqual(HeadPacketSchedule.calibrate(12, 8, 6, samples).by_depth, (1, 1, 1, 2, 2, 1))
        samples[4][2][0] = float("nan")
        with self.assertRaises(ValueError):
            HeadPacketSchedule.calibrate(12, 8, 6, samples)

    def test_neighbor_packets(self):
        """Feature: Unequal head packets on a real document cut.
        Description: Emulate both directions on a non-contiguous three-rank mesh.
        Expectation: Only through ranks wait before sending. Every handle is drained.
        """
        mesh = SimpleNamespace(rank_list=(0, 2, 4), get_group=lambda: None, get_local_rank=lambda: 1, size=lambda: 3)
        for forward in (True, False):
            for through in (True, False):
                sends, receives, completed = [], [], []

                def post(buffer, src, group):
                    receives.append(src)
                    return Mock(wait=lambda: (buffer.fill_(3), completed.append(src)))

                def send(buffer, dst, group):
                    self.assertEqual(completed.count(0 if forward else 4), len(sends) + 1 if through else 0)
                    sends.append(buffer)
                    return Mock(wait=lambda: completed.append(dst))

                info = PackedSequenceInfo((0, 12) if through else (0, 6, 12), 4, 8)
                executor = DocumentExchange("neighbor")
                exchange = NativeStateExchange(mesh, executor, info, 4, 5, 3)
                state = torch.ones(1, 5, 128, 128)
                relay = executor.relay(exchange, forward, state)
                with patch.object(dist, "irecv", post), patch.object(dist, "isend", send):
                    relay.offer()
                    relay.publish(state, torch.eye(128).expand_as(state) if through else None)
                    self.assertTrue(torch.equal(relay.consume(), 3 * state))
                self.assertEqual(receives, [0 if forward else 4] * 3)
                self.assertEqual(sorted(completed), [0, 0, 0, 4, 4, 4])
                self.assertEqual([v.size(1) for v in sends], [1, 2, 2])
                self.assertTrue(torch.equal(torch.cat(sends, dim=1), state * (4 if through else 1)))

    def test_exhaustive(self):
        """Feature: Sparse routing under arbitrary real resets.
        Description: Enumerate all small packed topologies and build each document's chain independently.
        Expectation: Every expected receive has one matching send. Only through ranks produce transitions.
        """
        for size in range(2, 6):
            for mask in range(1 << (2 * size - 1)):
                off = (0, *(i for i in range(1, size * 2) if mask & (1 << (i - 1))), size * 2)
                docs = PackedDocumentInfo(off)
                for forward in (True, False):
                    incoming, outgoing, through = {}, {}, set()
                    for a, b in zip(off, off[1:]):
                        chain = tuple(range(a // 2, (b - 1) // 2 + 1))
                        if not forward:
                            chain = chain[::-1]
                        through.update(chain[1:-1])
                        for i, rank in enumerate(chain):
                            if i:
                                incoming[rank] = chain[:i]
                            if i < len(chain) - 1:
                                outgoing[rank] = chain[i + 1:]
                    for rank in range(size):
                        info = PackedSequenceInfo(docs, 2 * rank, 2 * rank + 2)
                        path = document_path(info, rank, size, forward)
                        self.assertEqual(path.active, bool(incoming))
                        self.assertEqual(path.sources, incoming.get(rank, ()))
                        self.assertEqual(path.destinations, outgoing.get(rank, ()))
                        self.assertEqual(path.through, rank in through)
                        self.assertEqual(path.sources[1:], tuple(i for i in path.sources if i in through))

    def test_shape_guards(self):
        """Feature: Validation before submitting work.
        Description: Use a nonempty offset that disagrees with the mesh and invalid method names.
        Expectation: Errors are raised on the CPU before any collective is submitted.
        """
        with self.assertRaises(ValueError):
            document_path(PackedSequenceInfo((0, 2048), 0, 1024), 1, 2, True)
        with self.assertRaises(ValueError):
            DocumentExchange("missing")
        with self.assertRaises(ValueError):
            DocumentExchange("neighbor", "bad")

    def test_auto(self):
        """Feature: Automatic plan guard.
        Description: Contrast a narrow long chain, two short ends around one body and balanced halves.
        Expectation: Preserve original, select three parts, or split at the middle, respectively.
        """
        cases = (
            ((0, 1024, 1920, 3200, 4096), None), ((0, 1152, 1920, 4096), (128, 896)),
            ((0, 1536, 4096), 512), ((0, 1024, 2048, 4096), None),
        )
        for offsets, result in cases:
            info = PackedSequenceInfo(offsets, 1024, 2048)
            self.assertEqual(endpoint_cut(info, "auto"), result)
