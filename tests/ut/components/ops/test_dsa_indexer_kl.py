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

"""Native dsa_indexer_kl forward and gradient precision contracts."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.ops.impl.dsa import indexer_kl as implementation
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestDsaIndexerKlPrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_cann_large_logits_preserve_log_domain_loss_and_fused_gradients(self) -> None:
        """The kernel's clipped scalar must not cap a student's very unlikely keys."""
        query = torch.tensor([[[1.0]], [[1.0]]], requires_grad=True)
        key = torch.tensor([[[0.0]], [[100.0]]], requires_grad=True)
        weights = torch.ones(2, 1, requires_grad=True)
        teacher = torch.zeros_like(query)
        stats = torch.zeros(1, 2, 1), torch.ones(1, 2, 1)
        ends = torch.tensor([2], dtype=torch.int32)
        rope = torch.zeros(2, 1, 1)
        indices = torch.tensor([[[0, -1]], [[0, 1]]], dtype=torch.int32)
        # Explicit kernel gradients are already correct even when its scalar
        # loss is capped by the probability floor. Use distinct VJPs as sentinels.
        for dense in (False, True):
            with self.subTest(dense=dense):
                for tensor in (query, key, weights):
                    tensor.grad = None
                def fused_loss(*_args, **_kwargs):
                    return query.sum() * 2 + key.sum() * 3 + weights.sum() * 5

                if dense:
                    with patch.object(implementation, "dsa_dense_indexer_lse", return_value=stats), patch.object(
                        implementation, "dsa_dense_indexer_kl_loss", side_effect=fused_loss,
                    ):
                        loss = implementation._cann_dense_kl(
                            query, key, weights, teacher, teacher, *stats, rope, rope, ends, ends,
                            scale=1.0, loss_coeff=1.0,
                        )
                else:
                    with patch.object(implementation, "fused_packed_kl", side_effect=fused_loss):
                        loss = implementation._cann_packed_kl(
                            query, key, weights, teacher, teacher, indices, *stats, rope, rope,
                            ends, ends, 1.0, 1.0,
                        )
                expected = (torch.logaddexp(torch.tensor(0.0), torch.tensor(100.0)) - 50 - torch.log(
                    torch.tensor(2.0),
                )) / 2
                torch.testing.assert_close(loss, expected)
                (loss * 0.7).backward()
                for tensor, gradient in ((query, 2), (key, 3), (weights, 5)):
                    torch.testing.assert_close(tensor.grad, torch.full_like(tensor, gradient * 0.7))

    def test_stable_scalar_single_head_gather(self) -> None:
        """Check noncontiguous K/ID views, invalid interior IDs, repeats and right-aligned causality."""
        for heads in (1, 2):
            with self.subTest(heads=heads):
                key = torch.randn(11, heads, 6)[1::2, :, ::2]
                ids = torch.tensor([[4, -1, 0, 2, 7, 0], [1, 3, 2, 3, 4, 4]], dtype=torch.int32)
                ids = ids[:, None, ::2].expand(-1, heads, -1)
                end = torch.tensor([2, 4])
                reference = implementation.selected_packed_keys(key, ids, causal_end=end)
                with torch.no_grad():
                    result = implementation._selected_kl_keys(key, ids, causal_end=end)
                torch.testing.assert_close(result, reference, rtol=0, atol=0)

    def test_short_document_read_addresses_are_masked(self) -> None:
        """Use a full invalid row, interior holes and repeated real keys without mutating TopK."""
        ids = torch.tensor([[[-1, 0, -1, 2, 2, 8]], [[1, -1, 0, -1, 1, 2]]], dtype=torch.int32)
        original = ids.clone()
        key = torch.randn(3, 1, 4)
        end = torch.tensor([-1, 1])
        with torch.no_grad():
            actual, valid = implementation._selected_kl_keys(key, ids, causal_end=end)
        expected, mask = implementation.selected_packed_keys(key, ids, causal_end=end)
        self.assertTrue(torch.equal(mask, valid))
        self.assertTrue(torch.equal(actual[valid], expected[mask]))
        self.assertTrue(torch.equal(ids, original))
        with torch.enable_grad():
            result = implementation._selected_kl_keys(key.requires_grad_(), ids, causal_end=end)
        torch.testing.assert_close(result, (expected, mask), rtol=0, atol=0)

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("dsa_indexer_kl", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)
