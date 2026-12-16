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
"""Check masked FP32 exponents against token-wise KDA recurrence."""
import unittest

import torch

from hyper_parallel.components.functional.kimi_delta_attention import (
    torch_chunk_kda, torch_kda_state_summary, torch_recurrent_kda,
)


def _check_strong_decay(summary: bool) -> None:
    generator = torch.Generator().manual_seed(123)
    shape = (1, 64, 1, 4)
    operands = [torch.randn(shape, generator=generator).mul_(0.2) for _ in range(3)]
    operands.extend((torch.full(shape, -3.0), torch.full(shape[:-1], 0.4)))
    for x in operands:
        x.requires_grad_()
    initial = torch.randn(1, 1, 4, 4, generator=generator)
    expected_y, expected_h = torch_recurrent_kda(*operands, initial_state=initial, output_final_state=True)
    if summary:
        offset, matrix = torch_kda_state_summary(*operands)
        actual = offset + matrix @ initial
        expected, inputs = expected_h, operands[1:]
    else:
        actual, _ = torch_chunk_kda(*operands, initial_state=initial)
        expected, inputs = expected_y, operands
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    reference = torch.autograd.grad(expected.sum(), inputs)
    for grad, ref in zip(torch.autograd.grad(actual.sum(), inputs), reference):
        torch.testing.assert_close(grad, ref, rtol=1e-5, atol=1e-6)


class TestStrongDecay(unittest.TestCase):
    """Check both consumers of the lower triangular decay matrix."""

    def test_chunk_decay(self):
        """Feature: KDA chunk gradients.
        Description: Force a large exponent in an unused position.
        Expectation: The output and input gradients match the recurrence.
        """
        _check_strong_decay(False)

    def test_summary_decay(self):
        """Feature: KDA affine summaries.
        Description: Apply a map formed under strong decay to a nonzero initial state.
        Expectation: The final state and input gradients match the recurrence.
        """
        _check_strong_decay(True)
