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
"""Checkpoint scheduling and opt-in metrics for the packed DSA auxiliary loss."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.components import ops
from hyper_parallel.core.activation_memory.recompute_state import is_recomputing


@dataclass
class DSAKLMetric:
    """A rank-local, coefficient-weighted KL mean, before the upstream backward scale."""

    layer: int | None
    rows: int
    value: torch.Tensor | None = None


_DSA_KL_METRICS: ContextVar[list[DSAKLMetric] | None] = ContextVar("dsa_kl_metrics", default=None)


@contextmanager
def capture_dsa_kl() -> Iterator[list[DSAKLMetric]]:
    """Collect sparse DSA calls in forward order within one microbatch.

    Read entries after backward. A pending entry has no value until its KL
    kernel runs. Replay cannot register a second call. No collective is issued.
    """
    records: list[DSAKLMetric] = []
    token = _DSA_KL_METRICS.set(records)
    try:
        yield records
    finally:
        _DSA_KL_METRICS.reset(token)


def register_dsa_kl_metric(layer: int | None, rows: int) -> DSAKLMetric | None:
    """Reserve one slot when a caller requested metrics for this forward."""
    if torch.compiler.is_compiling():
        return None
    records = _DSA_KL_METRICS.get()
    if records is None or is_recomputing():
        return None
    record = DSAKLMetric(layer, rows)
    records.append(record)
    return record


def student_gradients(operands: tuple, metadata: tuple, seed: torch.Tensor) -> tuple:
    """Evaluate an isolated student VJP, requesting a stable loss only for a registered metric."""
    q_ends, k_ends, scale, coefficient, record = metadata
    if record is None:
        return ops.dsa_indexer_kl_packed_grad(*operands, q_ends, k_ends, scale, coefficient, seed)
    students = tuple(value.detach().requires_grad_() for value in operands[:3])
    with torch.enable_grad():
        loss = ops.dsa_indexer_kl_packed(*students, *operands[3:], q_ends, k_ends, scale, coefficient)
    record.value = loss.detach()
    return torch.autograd.grad(loss, students, grad_outputs=seed)


class _DeferredSparseKL(torch.autograd.Function):
    """Supply only the internal auxiliary gradient edge until checkpoint backward."""

    @staticmethod
    def forward(ctx: Any, metadata: tuple, *operands: torch.Tensor) -> torch.Tensor:
        """Let checkpoint hooks restore all tensor operands, including the detached teacher."""
        ctx.kl_arguments = metadata
        ctx.save_for_backward(*operands)
        return operands[0].new_zeros((), dtype=torch.float32)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, seed: torch.Tensor) -> tuple:
        """Use the same OpSelect loss and return gradients only to the three student inputs."""
        gradients = student_gradients(ctx.saved_tensors, ctx.kl_arguments, seed)
        return None, *gradients, *((None,) * 7)


def deferred_kl_edge(
    operands: tuple[torch.Tensor, ...], query_ends: tuple[int, ...], key_ends: tuple[int, ...],
    scale: float, coefficient: float, record: DSAKLMetric | None,
) -> torch.Tensor:
    """Build an internal loss edge for aux_loss_auto_scale. This is not the public KL value."""
    if not operands[0].size(0):
        raise ValueError("DSA KL requires at least one valid query token")
    return _DeferredSparseKL.apply((query_ends, key_ends, scale, coefficient, record), *operands)
