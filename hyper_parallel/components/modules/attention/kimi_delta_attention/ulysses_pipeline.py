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
"""Interleave independent KDA projections with paired Ulysses transfers."""
from __future__ import annotations

from typing import Any

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from hyper_parallel.components.modules.attention.linear_attention_utils.cp_convolution import (
    causal_convolutions_with_halo,
)
from hyper_parallel.distributed.context_parallel.collectives import async_ulysses_seq_to_head_launch
from hyper_parallel.distributed.context_parallel.ulysses_overlap import (
    UlyssesInputA2AState, launch_input_a2a,
)


class _ConsumeInputs(torch.autograd.Function):
    """Wait after the output gate and launch the inverse transfers before its backward."""

    @staticmethod
    def forward(ctx: Any, output_gate: torch.Tensor, slots: tuple[UlyssesInputA2AState, ...]) -> tuple:
        """Consume the five ready inputs in Q, K, V, gate, beta order.

        Args:
            output_gate: Token-local gate projected while the transfers run.
            slots: One communication handle per input projection.
        """
        ctx.slots = slots
        inputs = []
        for slot in slots:
            inputs.append(slot.forward_a2a_handle.wait())
            slot.forward_a2a_handle = None
        return *inputs, output_gate.view_as(output_gate)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *gradients: torch.Tensor) -> tuple:
        """Enqueue inverse exchanges in reverse producer order, then release the output gate.

        Args:
            gradients: Input and output gate gradients in forward order.
        """
        for slot, gradient in zip(reversed(ctx.slots), reversed(gradients[:-1])):
            if slot.needs_send_grad:
                slot.backward_a2a_handle = async_ulysses_seq_to_head_launch(gradient, 2, 1, slot.mesh)
        return gradients[-1], None


def overlap_kda_inputs(layer: Any, hidden: torch.Tensor) -> tuple:
    """Compute and exchange the five dense inputs with per-invocation handles.

    Args:
        layer: A bound KDA layer with explicit pre-exchange convolution.
        hidden: Batch-major input awaiting full first-order training backward.

    Returns:
        Head-local operands and the token-local output gate.
    """
    slots = tuple(UlyssesInputA2AState(layer.ulysses_mesh) for _ in range(5))
    projections = (layer.q_proj, layer.k_proj, layer.v_proj)
    for index, projection in enumerate(projections):
        value = projection(hidden)
        if layer.use_short_conv:
            conv = (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)[index]
            value, = causal_convolutions_with_halo(
                (value,), (conv,), layer.cp_context.mesh, layer.cp_rank, layer.cp_size, backend=layer.conv_backend)
        else:
            value = F.silu(value)
        hidden = launch_input_a2a(value, hidden, slots[index], overlap_backward=True)
    gate, beta = layer.project_state_gates(hidden)
    hidden = launch_input_a2a(gate, hidden, slots[3], overlap_backward=True)
    hidden = launch_input_a2a(beta, hidden, slots[4], overlap_backward=True)
    *inputs, output_gate = _ConsumeInputs.apply(layer.project_output_gate(hidden), slots)
    return layer.shape_inputs(tuple(inputs), layer.ulysses_size), output_gate
