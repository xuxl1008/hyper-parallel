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
"""Shared halo exchange scheduling before local causal convolution."""
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch import nn
from torch.autograd.function import once_differentiable

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.utils import communication
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedSequenceInfo, plan_packed_summary_exchange,
)
from hyper_parallel.components.functional.linear_attention_convolution import (
    ASCENDC_CONV_BACKENDS, ascendc_conv_forward, joint_conv_backward, prepare_ascendc_conv, run_causal_short_conv,
)


def _validate_halo_inputs(backend, projected, convolutions):
    if backend not in ASCENDC_CONV_BACKENDS or len(projected) != len(convolutions) or any(
            conv.dilation != (1,) for conv in convolutions):
        raise ValueError("Optimized convolution halos require matching Ascend C inputs with dilation=1")


def _halo_width(convolutions):
    halo_widths = {
        (conv.kernel_size[0] - 1) * conv.dilation[0] for conv in convolutions
    }
    if len(halo_widths) != 1:
        raise ValueError("Linear attention CP requires Q/K/V ShortConv halo widths to match.")
    return halo_widths.pop()


def causal_convolutions_with_halo(
    projected: tuple[torch.Tensor, ...],
    convolutions: tuple[nn.Conv1d, ...],
    cp_mesh: DeviceMesh,
    cp_rank: int,
    cp_size: int,
    sequence_info: Optional[PackedSequenceInfo] = None,
    backend: str = "eager",
    optimize_halo: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run causal depthwise convolutions with one packed halo exchange.

    Args:
        projected: Token-aligned projections before causal convolution.
        convolutions: Causal convolution modules corresponding to the projections.
        cp_mesh: Sequence-ordered CP device mesh.
        cp_rank: Rank index within the CP mesh.
        cp_size: Number of ranks in the CP mesh.
        sequence_info: Immutable document metadata for this local token interval.
        backend: Explicit local operator implementation to dispatch.
        optimize_halo: Return Ascend C gradients directly to the preceding rank's boundary.
    """
    halo_width = _halo_width(convolutions)
    if halo_width == 0 or cp_size == 1:
        return tuple(
            run_causal_short_conv(tensor, convolution, sequence_info=sequence_info, backend=backend)
            for tensor, convolution in zip(projected, convolutions)
        )
    if projected[0].shape[1] < halo_width:
        raise ValueError(
            "Linear attention CP ShortConv requires local_seq_len >= halo width, got "
            f"{projected[0].shape[1]} < {halo_width}."
        )

    if optimize_halo:
        _validate_halo_inputs(backend, projected, convolutions)
        # Local resets alone cannot suppress an all-to-all. All ranks must agree
        # that no document crosses a cut, including peers outside this rank's neighborhood.
        if sequence_info is not None and not plan_packed_summary_exchange(sequence_info, cp_rank, cp_size).active:
            return tuple(
                run_causal_short_conv(tensor, convolution, sequence_info=sequence_info, backend=backend)
                for tensor, convolution in zip(projected, convolutions)
            )
        return _AscendCHalo.apply(
            cp_mesh, cp_rank, cp_size, sequence_info, halo_width, backend, *projected,
            *(conv.weight for conv in convolutions), *(conv.bias for conv in convolutions))
    channel_sizes = [tensor.shape[-1] for tensor in projected]
    packed_tail = torch.cat(
        [tensor[:, -halo_width:, :] for tensor in projected],
        dim=-1,
    ).contiguous()
    packed_halo = _exchange_previous_rank_halo(
        packed_tail,
        cp_mesh,
        cp_rank,
        cp_size,
    )
    halos = torch.split(packed_halo, channel_sizes, dim=-1)
    return tuple(
        run_causal_short_conv(tensor, convolution, halo, sequence_info=sequence_info, backend=backend)
        for tensor, halo, convolution in zip(projected, halos, convolutions)
    )


def _exchange_previous_rank_halo(
    tail: torch.Tensor,
    cp_mesh: DeviceMesh,
    cp_rank: int,
    cp_size: int,
    *,
    reverse: bool = False,
) -> torch.Tensor:
    """Send a causal-convolution halo only to the next CP rank.

    Args:
        tail: Trailing tokens to exchange with the adjacent sequence rank.
        cp_mesh: Sequence-ordered CP device mesh.
        cp_rank: Rank index within the CP mesh.
        cp_size: Number of ranks in the CP mesh.
        reverse: Send gradients in reverse chronological order on the same process group.
    """
    if cp_size == 1:
        return torch.zeros_like(tail)

    cp_group = cp_mesh.get_group()
    group_ranks = tuple(int(rank) for rank in dist.get_process_group_ranks(cp_group))
    rank_list = tuple(int(rank) for rank in cp_mesh.rank_list)
    if reverse:
        rank_list = rank_list[::-1]
        cp_rank = cp_size - 1 - cp_rank
    rank_to_group_index = {rank: index for index, rank in enumerate(group_ranks)}
    halo_width = tail.shape[1]

    input_splits = [0] * cp_size
    exchange_input = tail.permute(1, 0, 2).contiguous()
    if cp_rank < cp_size - 1:
        input_splits[rank_to_group_index[rank_list[cp_rank + 1]]] = halo_width
    else:
        exchange_input = exchange_input[:0]

    output_splits = [0] * cp_size
    if cp_rank > 0:
        output_splits[rank_to_group_index[rank_list[cp_rank - 1]]] = halo_width

    exchange_output = communication.differentiable_all_to_all_single(
        exchange_input,
        input_splits,
        output_splits,
        group=cp_group,
    )
    if cp_rank == 0:
        return torch.zeros_like(tail) + exchange_output.sum().to(tail.dtype) * 0
    return exchange_output.permute(1, 0, 2).contiguous()


class _AscendCHalo(torch.autograd.Function):
    """Differentiate the packed halo and its native convolutions in one operation."""

    @staticmethod
    def forward(ctx: Any, mesh: DeviceMesh, rank: int, size: int, info: Optional[PackedSequenceInfo],
                width: int, backend: str, *branches: Optional[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Exchange one packed tail and save per-branch native backward operands.

        Args:
            mesh: Chronologically ordered devices.
            rank: Local mesh index.
            size: Number of mesh ranks.
            info: Optional packed sequence metadata.
            width: History length in tokens.
            backend: Selected joint SiLU and convolution backend.
            branches: Inputs followed by weights and optional biases.
        """
        count = len(branches) // 3
        inputs, weights, biases = branches[:count], branches[count:2 * count], branches[2 * count:]
        tail = torch.cat([x[:, -width:] for x in inputs], dim=-1).contiguous()
        history = _exchange_previous_rank_halo(tail, mesh, rank, size)
        channels = [x.shape[-1] for x in inputs]
        saved, outputs = [], []
        for x, weight, bias, halo in zip(inputs, weights, biases, history.split(channels, dim=-1)):
            # The custom backward explicitly sends zeros at a reset. There is
            # no need to concatenate an empty prefix to keep a gradient edge.
            if info is not None and not info.continues_previous:
                halo = None
            extended, offsets, prefix = prepare_ascendc_conv(x, weight, bias, info, halo, 1)
            y, operands = ascendc_conv_forward(extended, weight, bias, offsets)
            saved.extend((*operands, bias))
            outputs.append(y[:, prefix:])
        ctx.save_for_backward(*saved)
        ctx.route = mesh, rank, size, width, prefix
        ctx.backend = backend
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *gradients: torch.Tensor) -> tuple:
        """Reverse one packed exchange and accumulate only into freshly allocated dX.

        Args:
            gradients: Output gradient for each convolution branch.
        """
        mesh, rank, size, width, prefix = ctx.route
        saved = ctx.saved_tensors
        dxs, dws, dbs = [], [], []
        for index, grad in enumerate(gradients):
            if prefix:
                zeros = grad.new_zeros((grad.shape[0], prefix, grad.shape[-1]))
                grad = torch.cat((zeros, grad), dim=1)
            operands = saved[5 * index:5 * (index + 1)]
            dx, dw, db = joint_conv_backward(operands[:-1], grad, operands[-1], ctx.backend)
            dxs.append(dx)
            dws.append(dw)
            dbs.append(db)

        # A packed document can begin inside the previous rank's tail. Align its valid suffix
        # on the right and send zeros for positions belonging to a different document.
        channels = [dx.shape[-1] for dx in dxs]
        if prefix == width:
            send = torch.cat([dx[:, :prefix] for dx in dxs], dim=-1)
        else:
            send = dxs[0].new_zeros((dxs[0].shape[0], width, sum(channels)))
            if prefix:
                send[:, -prefix:].copy_(torch.cat([dx[:, :prefix] for dx in dxs], dim=-1))
        received = _exchange_previous_rank_halo(send, mesh, rank, size, reverse=True)
        if rank < size - 1:
            for dx, update in zip(dxs, received.split(channels, dim=-1)):
                dx[:, -width:].add_(update)
        return (None, None, None, None, None, None, *(dx[:, prefix:] for dx in dxs), *dws, *dbs)
