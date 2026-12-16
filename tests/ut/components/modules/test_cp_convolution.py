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
"""CPU checks of the packed halo VJP without loading native kernels or distributed services."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.functional import linear_attention_convolution as functional
from hyper_parallel.components.modules.attention.linear_attention_utils import cp_convolution as conv
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo


def _prepare(x, weight, bias, info, halo, dilation):
    del bias, dilation
    return functional._with_history(x, halo, info, weight.shape[-1])


def _forward(x, weight, bias, offsets):
    del bias, offsets
    return x * 2, (x, weight, x, None)


def _backward(saved, dy, has_bias):
    del has_bias
    # Nonzero prefix gradients expose left/right padding errors independently of local convolution math.
    dx = dy * 2
    dx[dy == 0] = 3
    return dx, torch.ones_like(saved[1]), None


class TestCPConvolution(unittest.TestCase):
    """Check halo packing, document resets, input gradient isolation and mesh ordering."""

    def test_disconnected_documents_skip_collectives(self):
        """Feature: Causal convolution boundaries.
        Description: Compare windows with and without a remote active document edge.
        Expectation: Use a global decision even when this rank has no producer and no consumer.
        """
        x = torch.randn(1, 8, 16, requires_grad=True)
        layer = nn.Conv1d(16, 16, 4, groups=16, bias=False)
        mesh = SimpleNamespace(rank_list=[0, 1, 2])
        for points, active in (((0, 3, 8, 16, 24), False), ((0, 3, 8, 24), True)):
            info = PackedSequenceInfo(points, 0, 8)
            with patch.object(conv, "run_causal_short_conv", return_value=x) as local, \
                    patch.object(conv._AscendCHalo, "apply", return_value=(x,)) as distributed:
                conv.causal_convolutions_with_halo((x,), (layer,), mesh, 0, 3, info, "ascendc", optimize_halo=True)
            self.assertEqual(distributed.called, active)
            self.assertEqual(local.called, not active)

    def test_suffix_and_tail(self):
        """Feature: Causal convolution boundaries.
        Description: Check the native gradient path on a short fragment.
        Expectation: Short packed histories are right aligned and contributions affect only the local tail.
        """
        layers = [nn.Conv1d(c, c, 4, groups=c, bias=False) for c in (2, 3, 4)]
        for prefix in range(4):
            info = PackedSequenceInfo((0, 8 - prefix, 24), 8, 16)
            inputs = [torch.randn(1, 8, c, requires_grad=True) for c in (2, 3, 4)]
            mesh = SimpleNamespace(rank_list=[1, 0, 2])
            sent = []

            def _transfer(x, *args, reverse=False):
                if reverse:
                    sent.append(x.clone())
                    return torch.full_like(x, 7)
                return torch.zeros_like(x)

            with patch.object(conv, "prepare_ascendc_conv", _prepare), \
                 patch.object(conv, "ascendc_conv_forward", _forward), \
                 patch.object(conv, "ascendc_conv_backward", _backward), \
                 patch.object(conv, "_exchange_previous_rank_halo", _transfer):
                out = conv.causal_convolutions_with_halo(
                    tuple(inputs), tuple(layers), mesh, 1, 3, info, "ascendc", optimize_halo=True)
                seeds = [torch.ones_like(t) for t in out]
                torch.autograd.backward(out, seeds)
            self.assertEqual(len(sent), 1)
            expected = torch.zeros(1, 3, 9)
            expected[:, 3 - prefix:] = 3
            torch.testing.assert_close(sent[0], expected)
            for x, y, seed in zip(inputs, out, seeds):
                torch.testing.assert_close(y, x * 2)
                expected_grad = torch.full_like(x, 2)
                expected_grad[:, -3:] += 7
                torch.testing.assert_close(x.grad, expected_grad)
                torch.testing.assert_close(seed, torch.ones_like(seed))

    def test_reverse_in_group_order(self):
        """Feature: Causal convolution boundaries.
        Description: Simulate a group whose rank order differs from chronological order.
        Expectation: Translate a reversed chronological pair to group slots, including zero-split endpoints.
        """
        mesh = SimpleNamespace(rank_list=[4, 0, 2], get_group=lambda: "group")
        data = torch.ones(2, 3, 7)
        for rank, send, recv in ((0, [0, 0, 0], [3, 0, 0]), (1, [0, 0, 3], [0, 3, 0]),
                                 (2, [3, 0, 0], [0, 0, 0])):
            with patch.object(conv.dist, "get_process_group_ranks", return_value=[0, 2, 4]), \
                 patch.object(conv.communication, "differentiable_all_to_all_single",
                              return_value=torch.ones(sum(recv), 2, 7)) as collective:
                result = conv._exchange_previous_rank_halo(data, mesh, rank, 3, reverse=True)
            self.assertEqual(collective.call_args.args[1:], (send, recv))
            self.assertEqual(collective.call_args.args[0].shape, (sum(send), 2, 7))
            torch.testing.assert_close(result, data if rank < 2 else torch.zeros_like(data))
