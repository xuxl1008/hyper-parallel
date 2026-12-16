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
from hyper_parallel.components.modules.attention.linear_attention_utils.layer_adapter import validate_backend_options
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo


def _prepare(x, weight, bias, info, halo, dilation):
    del bias, dilation
    return functional._with_history(x, halo, info, weight.shape[-1])


def _forward(x, weight, bias, offsets):
    del bias, offsets
    return x * 2, (x, weight, x, None)


def _backward(saved, dy, bias, backend):
    del bias, backend
    # Nonzero prefix gradients expose left/right padding errors independently of local convolution math.
    dx = dy * 2
    dx[dy == 0] = 3
    return dx, torch.ones_like(saved[1]), None


class TestCPConvolution(unittest.TestCase):
    """Check halo packing, document resets, input gradient isolation and mesh ordering."""

    def test_joint_backend_is_explicit(self):
        """Feature: Mixed convolution backends.
        Description: Select the joint backward and simulate a version without y_linear.
        Expectation: Only convolution accepts this name and missing support fails explicitly.
        """
        backend = "ascendc_triton_bwd"
        self.assertEqual(validate_backend_options({"conv_backend": backend}), "eager")
        with self.assertRaises(ValueError):
            validate_backend_options({"backend": backend})
        functional._joint_triton_kernel.cache_clear()
        self.addCleanup(functional._joint_triton_kernel.cache_clear)
        with patch("hyper_parallel.components.ops._dependency.import_fla_module") as load:
            load.return_value = SimpleNamespace(_launch_bwd_coregrid=lambda x: x)
            with self.assertRaisesRegex(RuntimeError, "y_linear"):
                functional._joint_triton_kernel()

    def test_joint_backward_operands(self):
        """Feature: Joint SiLU and convolution gradients.
        Description: Run the local autograd boundary for a dense batch and a flattened packed input.
        Expectation: Reuse preactivation storage, preserve offsets and restore source weight layout.
        """
        for batch, offsets in ((2, None), (1, (0, 2, 7))):
            x = torch.randn(batch, 7, 16, requires_grad=True)
            w = torch.randn(16, 1, 4, requires_grad=True)
            bias = torch.randn(16, requires_grad=True) if offsets else None
            cpu = torch.tensor(offsets) if offsets else None
            raw = x.flatten(0, 1) if offsets else x
            y = torch.randn_like(raw)
            operands = (raw, w[:, 0].t().contiguous(), y, cpu)
            dx, dw = torch.randn_like(x), torch.randn(16, 4)
            db = torch.randn_like(bias) if bias is not None else None
            dy = torch.randn(batch, 16, 7).transpose(1, 2)
            with patch.object(functional, "ascendc_conv_forward", return_value=(y.view_as(x), operands)), \
                    patch.object(functional, "_joint_triton_kernel") as get_kernel:
                launch = get_kernel.return_value
                launch.return_value = dx, dw, db, None
                out = functional._AscendCConvolution.apply(x, w, bias, offsets, "ascendc_triton_bwd")
                out.backward(dy)
            kw = launch.call_args.kwargs
            self.assertEqual(kw["activation"], "silu")
            self.assertEqual(kw["y_linear"].data_ptr(), y.data_ptr())
            self.assertEqual(kw["y_linear"].shape, x.shape)
            self.assertTrue(kw["dy"].is_contiguous())
            torch.testing.assert_close(kw["dy"], dy)
            torch.testing.assert_close(kw["x"], x)
            torch.testing.assert_close(kw["weight"], w[:, 0])
            torch.testing.assert_close(kw["bias"], bias)
            torch.testing.assert_close(kw["cu_seqlens_cpu"], cpu)
            torch.testing.assert_close(kw["cu_seqlens"], cpu.int() if offsets else None)
            torch.testing.assert_close(x.grad, dx)
            torch.testing.assert_close(w.grad, dw[:, None])
            if bias is not None:
                torch.testing.assert_close(bias.grad, db)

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
        for backend in functional.ASCENDC_CONV_BACKENDS:
            with self.subTest(backend=backend):
                self._check_suffix_and_tail(backend)

    def _check_suffix_and_tail(self, backend):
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
                 patch.object(conv, "joint_conv_backward", side_effect=_backward) as backward, \
                 patch.object(conv, "_exchange_previous_rank_halo", _transfer):
                out = conv.causal_convolutions_with_halo(
                    tuple(inputs), tuple(layers), mesh, 1, 3, info, backend, optimize_halo=True)
                seeds = [torch.ones_like(t) for t in out]
                torch.autograd.backward(out, seeds)
            self.assertEqual([call.args[-1] for call in backward.call_args_list], [backend] * 3)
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
