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
from unittest import TestCase

from hyper_parallel.components.modules.attention.kimi_delta_attention.document_exchange import (
    DocumentExchange, document_path,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.document_endpoints import endpoint_cut
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedDocumentInfo, PackedSequenceInfo,
)


class TestDocumentExchange(TestCase):
    """Direction-specific control edges and matrix consumers."""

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
