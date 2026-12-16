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
"""Unit checks for KDA paired autograd without any accelerator or distributed setup."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.modules import KimiDeltaAttention
from hyper_parallel.components.modules.attention.kimi_delta_attention.ulysses_pipeline import overlap_kda_inputs


class _Immediate:
    def __init__(self, records, data):
        self.records = records
        self.data = data
        self.done = False

    def wait(self) -> torch.Tensor:
        """Return the received tensor exactly once."""
        if self.done:
            raise RuntimeError("Repeated wait")
        self.records.append("wait")
        self.done = True
        return self.data


class TestUlyssesPipeline(unittest.TestCase):
    """Verify layout and gradient dependencies with a loopback collective."""

    def test_reverse_backward_with_two_in_flight(self):
        """Feature: Overlapped Ulysses.
        Description: Run two inputs and backpropagate in reverse order.
        Expectation: Each branch uses one forward and one inverse transfer, including beta.
        """
        trace = []

        def _loopback(output, send, **kwargs):
            self.assertTrue(kwargs["async_op"])
            output.copy_(send)
            trace.append("send")
            return _Immediate(trace, output)

        layer = KimiDeltaAttention(hidden_size=16, num_heads=4, head_k_dim=8, head_v_dim=8)
        layer.ulysses_size = 2
        layer.ulysses_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: None)
        layer.use_short_conv = False
        with patch("torch.distributed.all_to_all_single", side_effect=_loopback):
            batch = [torch.randn(2, 7, 16, requires_grad=True) for _ in range(2)]
            outputs = [overlap_kda_inputs(layer, x) for x in batch]
            for (inputs, gate), x in zip(reversed(outputs), reversed(batch)):
                self.assertEqual(inputs[0].shape, (2, 14, 2, 8))
                self.assertEqual(inputs[-1].shape, (2, 14, 2))
                loss = sum(z.square().sum() for z in (*inputs, gate))
                loss.backward()
                expected = x.detach().requires_grad_()
                dense = (*layer.convolve_inputs(layer.project_inputs(expected), None),
                         *layer.project_state_gates(expected), layer.project_output_gate(expected))
                gradient, = torch.autograd.grad(sum(z.square().sum() for z in dense), expected)
                torch.testing.assert_close(x.grad, gradient)
        self.assertEqual(trace, (["send"] * 5 + ["wait"] * 5) * 4)

    def test_explicit_degree_required(self):
        """Feature: Overlapped Ulysses.
        Description: Request overlap without specifying a valid Ulysses degree.
        Expectation: Implicit pure-U preserves the original post-exchange convolution order.
        """
        for degree in (1, None):
            with self.assertRaisesRegex(ValueError, "overlap_ulysses"):
                KimiDeltaAttention(hidden_size=16, num_heads=4, context={"cp_size": 4},
                                   ulysses_degree=degree, overlap_ulysses=True)
