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
"""Overlap the two owner-bound DSA gradients with the independent student KL VJP."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.components import ops
from hyper_parallel.components.attention_layout import ContiguousOutputGradient
from hyper_parallel.distributed.context_parallel.sequence_dispatch import SequenceDispatchRoute

from .deferred_kl import student_gradients


def _start_inverse(gradient: torch.Tensor, route: SequenceDispatchRoute, group: Any,
                   waits: ExitStack) -> tuple[torch.Tensor, torch.Tensor]:
    """Return gradients to local bypass and packed send in their original row order."""
    first = route.local_output_start
    last = first + route.local_length
    rows = gradient.movedim(1, 0)
    local = rows[first:last]
    remote = rows[:first] if last == rows.size(0) else torch.cat((rows[:first], rows[last:]))
    send = remote.contiguous()
    received = send.new_empty((sum(route.input_splits), *send.shape[1:]))
    handle = dist.all_to_all_single(
        received, send, output_split_sizes=list(route.input_splits), input_split_sizes=list(route.output_splits),
        group=group, async_op=True,
    )
    # Keep both buffers alive through wait even if the next launch or KL fails.
    waits.callback(_finish_inverse, handle, send, received)
    return local, received


def _finish_inverse(handle: Any, _send: torch.Tensor, _received: torch.Tensor) -> None:
    """Drain this request before returning a gradient to autograd."""
    handle.wait()


class _AttentionWithReverseDispatch(torch.autograd.Function):
    """Keep launch, independent work and both waits in a single first-order backward."""

    @staticmethod
    def forward(ctx: Any, metadata: tuple, indices: torch.Tensor, q_ends: torch.Tensor, k_ends: torch.Tensor,
                *tensors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Save only tensors managed by the enclosing checkpoint, without a nested SFA graph."""
        ctx.route, ctx.group, ctx.kl_args = metadata
        output, maximum, total = ops.deepseek_sparse_attention_absorbed(
            *tensors[:4], indices, ctx.kl_args[2], q_ends, k_ends, pad_output=False,
        )
        ctx.save_for_backward(*tensors[:7], indices, q_ends, k_ends, output, maximum, total)
        return output, output.new_zeros((), dtype=torch.float32)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor, seed: torch.Tensor) -> tuple:
        """Submit reverse RoPE K and latent KV before computing the student gradients."""
        q, k, qr, kr, iq, ik, weights, indices, q_ends, k_ends, output, maximum, total = ctx.saved_tensors
        dq, dk, dqr, dkr = ops.deepseek_sparse_attention_absorbed_grad(
            q, k, qr, kr, indices, ctx.kl_args[2], q_ends, k_ends, output, maximum, total, grad.contiguous(),
        )
        with ExitStack() as waits:
            rotary = _start_inverse(dkr, ctx.route, ctx.group, waits)
            latent = _start_inverse(dk, ctx.route, ctx.group, waits)
            teacher = tuple(t.detach().flatten(0, 1) for t in (q, k, qr, kr))
            operands = (iq, ik, weights, *teacher[:2], indices, maximum.detach(), total.detach(), *teacher[2:])
            student = student_gradients(operands, ctx.kl_args, seed)
        return None, None, None, None, dq, None, dqr, None, *student, *latent, *rotary


@dataclass(frozen=True)
class MainKVDispatch:
    """Per-call links to differentiable pack operations, without retaining transport handles."""

    route: SequenceDispatchRoute
    group: Any
    links: tuple[torch.Tensor, ...]

    def attention(self, main: tuple, students: tuple, topk: torch.Tensor, lengths: tuple,
                  kl_args: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace only the inverse collective, retaining the original local and pack gradients."""
        q, k, qr, kr = main
        output, aux = _AttentionWithReverseDispatch.apply(
            (self.route, self.group, kl_args), topk, *lengths, q, k.detach(), qr, kr.detach(),
            *students, *self.links,
        )
        return ContiguousOutputGradient.apply(output), aux
