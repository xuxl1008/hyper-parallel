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
"""Exercise packed early publication without a process group or an Ascend device."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import torch

from hyper_parallel.components.modules.attention.kimi_delta_attention import document_endpoints as ep
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_recursive_doubling import build_reset_plan
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo


class TestDocumentEndpoints(TestCase):
    """Cross-rank delivery contracts for independent KDA fragments."""

    def test_real_cuts(self):
        """Feature: Endpoint selection.
        Description: Include one-token edges, a through rank and fully disconnected fragments.
        Expectation: Only real internal resets on connected ranks can lead to early publication.
        """
        for offsets, expected in (
            ((0, 65, 192), 1), ((0, 127, 192), 63), ((0, 80, 97, 106, 192), 33),
            ((0, 192), None), ((0, 64, 73, 128, 192), None), ((0, 64, 96, 192), 32),
        ):
            info = PackedSequenceInfo(offsets, 64, 128)
            self.assertEqual(ep.endpoint_cut(info), expected)

    def test_reverse_peers(self):
        """Feature: Stateful packet exchange.
        Description: Run a real three-rank plan in both directions, with nonconsecutive physical ranks.
        Expectation: One credit precedes both sends. Only then can either input wait execute.
        """
        wire = Mock()
        wire.post.side_effect = lambda _, buf: buf.fill_(13.)
        plans = tuple(build_reset_plan((0, 96, 192), 64, 3, 1, reverse=r) for r in (False, True))
        dummy = SimpleNamespace(executor=SimpleNamespace(transport=wire, packets=2),
                                heads=2, ranks=(1, 4, 7), plans=plans)
        state = torch.randn(1, 2, 128, 128)
        for forward, src, dst in ((True, 1, 7), (False, 7, 1)):
            wire.reset_mock()
            relay = ep._Relay(dummy, forward, state)
            with relay.scope():
                relay.offer()
                relay.publish(state)
                incoming = relay.consume()
            self.assertEqual([name for name, _, _ in wire.mock_calls],
                             ["validate", "post", "send", "send", "wait", "wait"])
            self.assertEqual([args[0] for _, args, _ in wire.mock_calls[1:]], [src, dst, dst, src, src])
            self.assertTrue(torch.equal(incoming, torch.full_like(state, 13.)))
            self.assertTrue(torch.equal(torch.cat([call.args[1] for call in wire.send.call_args_list], 1), state))

    def test_gradient_boundary(self):
        """Feature: Reverse boundary placement.
        Description: Add two zero entries for independent local samples.
        Expectation: Only the first forward or last backward sample sees the remote tensor.
        """
        state = torch.ones(1, 2, 3, 3)
        self.assertIsNone(ep._pad(None, 3, True))
        self.assertIs(ep._pad(state, 1, False), state)
        self.assertEqual(ep._pad(state, 3, True).sum((1, 2, 3)).tolist(), [18., 0., 0.])
        self.assertEqual(ep._pad(state, 3, False).sum((1, 2, 3)).tolist(), [0., 0., 18.])

    def test_auto_chain_priority(self):
        """Feature: Adaptive endpoint scheduling.
        Description: Reverse a long right chain and compare with an aligned two-rank document.
        Expectation: A through rank pulls the corresponding cut toward the boundary in either direction.
        """
        offsets = (0, 1024, 1536, 1920, 3200, 4096)
        right = PackedSequenceInfo(offsets, 1024, 2048)
        left = PackedSequenceInfo(tuple(4096 - x for x in reversed(offsets)), 2048, 3072)
        self.assertEqual(ep.endpoint_cut(right), 512)
        self.assertEqual(ep.endpoint_cut(right, "chain"), 896)
        self.assertEqual(ep.endpoint_cut(left, "chain"), 128)
        aligned = PackedSequenceInfo((0, 1536, 1920, 3072, 4096), 1024, 2048)
        self.assertEqual(ep.endpoint_cut(aligned, "chain"), 512)

    def test_third_segment_is_independent(self):
        """Feature: Expose the independent body of packed records.
        Description: Include a tiny edge, two middle documents, a through rank and disconnected records.
        Expectation: Both cuts are true resets. An empty middle reduces to the original two-part schedule.
        """
        for offsets, expected in (
            ((0, 1025, 1300, 2024, 3072), (1, 1000)), ((0, 1060, 3072), 36),
            ((0, 1024, 1030, 1100, 2048, 3072), None), ((0, 3072), None),
        ):
            info = PackedSequenceInfo(offsets, 1024, 2048)
            self.assertEqual(ep.endpoint_cut(info, "three"), expected)
            self.assertIsNone(ep.endpoint_cut(info, False))
        tiny = PackedSequenceInfo((0, 1025, 3000, 3072), 1024, 2048)
        self.assertIsNone(ep.endpoint_cut(tiny, "chain"))
        for bad in ("mid", 1, 0, None):
            with self.assertRaises(ValueError):
                ep.endpoint_cut(tiny, bad)

    def test_group_fallback(self):
        """Feature: Cost guard shared by endpoints in the same packed group.
        Description: Two small endpoints surround multiple documents with no balanced cut.
        Expectation: Both the unbalanced rank and adjacent ranks preserve the original scan.
        """
        offsets = (0, 512, 1070, 1210, 1900, 2400, 3072)
        for rank in range(3):
            info = PackedSequenceInfo(offsets, rank * 1024, (rank + 1) * 1024)
            self.assertIsNotNone(ep.endpoint_cut(info))
            self.assertIsNone(ep.endpoint_cut(info, "auto"))

    def test_global_chain_keeps_original_scan(self):
        """Feature: Long-chain guard.
        Description: One sample spans every rank although both ends contain independent tokens.
        Expectation: Auto bypasses endpoint splitting on both ends, explicit splitting remains available.
        """
        for rank in (0, 3):
            info = PackedSequenceInfo((0, 512, 3584, 4096), rank * 1024, (rank + 1) * 1024)
            self.assertEqual(ep.endpoint_cut(info, True), 512)
            self.assertIsNone(ep.endpoint_cut(info, "auto"))
