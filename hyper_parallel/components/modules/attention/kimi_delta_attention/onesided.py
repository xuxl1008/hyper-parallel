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
"""Optional packetized neighbor exchange for Ascend C KDA."""
from __future__ import annotations

from typing import Any, Protocol

import torch

from .cp_recursive_doubling import KDAStateRecursiveDoubling, RDResetPlan


class PacketTransport(Protocol):
    """Stream-ordered one-sided writes to global rank IDs, including completion signaling."""

    def validate(self, ranks: tuple[int, ...], device: torch.device) -> None:
        """Validate the CP topology and stream before any rank publishes a receive credit.

        Args:
            ranks: Ordered global ranks of this state group.
            device: Device used by the local state producer.
        """

    def post(self, source: int, buffer: torch.Tensor) -> None:
        """Offer a complete receive buffer to the upstream peer.

        Args:
            source: Global rank writing the remote state.
            buffer: Contiguous destination for one complete state or map.
        """

    def send(self, destination: int, packet: torch.Tensor, index: int) -> None:
        """Write the indexed packet to the downstream buffer in stream order.

        Args:
            destination: Global rank of the receiver.
            packet: Contiguous FP32 state or map to publish.
            index: Zero-based packet number within this transfer.
        """

    def wait(self, source: int, index: int) -> None:
        """Wait for the indexed write to be visible to subsequent stream operations.

        Args:
            source: Global rank writing the remote state.
            index: Zero-based packet number within this transfer.
        """


class KDAOneSided(KDAStateRecursiveDoubling):
    """Reuse the document reset plan and invocation cache for a packetized linear chain."""

    protocol = "onesided_chain"

    def __init__(self, mesh: Any, transport: PacketTransport, heads: int, packets: int, *,
                 summary_mode: str = "native", document_endpoints: bool | str = False) -> None:
        """Bind a shared transport and validate equal-width head packets before training."""
        if not isinstance(packets, int) or isinstance(packets, bool) or not 1 <= packets <= 8 or heads % packets:
            raise ValueError("One-sided KDA requires 1 to 8 packets dividing the local head count")
        if summary_mode not in ("native", "scan"):
            raise ValueError("Expected summary_mode='native' or 'scan'")
        super().__init__(mesh.get_group(), mesh.get_local_rank(), tuple(mesh.rank_list))
        transport.validate(self.exchange.peers, self.device)
        self.transport = transport
        self.packets = packets
        self.heads = heads
        if not isinstance(document_endpoints, bool) and document_endpoints not in ("auto", "chain", "three"):
            raise ValueError("Expected a bool or auto, chain or three for document_endpoints")
        if document_endpoints and summary_mode != "scan":
            raise ValueError("document_endpoints requires one-sided scan summaries")
        self.document_endpoints = document_endpoints
        self.summary_mode = summary_mode
        self.direct_endpoints = summary_mode == "scan"

    def endpoint_allowed(self, plan: RDResetPlan) -> bool:
        """Accept a state-only packet at a document origin, including an internal reset.

        Args:
            plan: Directional document boundaries for the current call.
        """
        return self.direct_endpoints and not plan.is_transfer_active(plan.local_rank)

    def _packet_route(self, packed, plan, state_shape, reverse):
        if state_shape != (1, self.heads, 128, 128):
            raise ValueError("One-sided KDA needs batch one and 128 by 128 FP32 states")
        if plan.size != self.size or plan.local_rank != (self.size - 1 - self.rank if reverse else self.rank):
            raise ValueError("One-sided KDA rank and reset plan disagree")
        peers = self.exchange.peers
        self.transport.validate(peers, self.device)
        lane = peers[::-1] if reverse else peers
        dst, src = plan.shift_peers(plan.local_rank)
        narrow = packed is not None and packed.shape == state_shape and self.endpoint_allowed(plan)
        if dst is not None and (packed is None or (not narrow and packed.shape != (1, self.heads, 128, 256))
                                or packed.dtype != torch.float32 or packed.device != self.device):
            raise ValueError("Missing or invalid one-sided KDA summary")
        return lane, dst, src

    def scan_affine(self, packed: torch.Tensor | None, plan: RDResetPlan, state_shape: tuple[int, ...],
                    reverse: bool = False) -> torch.Tensor | None:
        """Read each packet before updating its heads. A reset disconnects the two local fragments.

        Args:
            packed: Local S/M or G/N, absent on a rank without an exit.
            plan: Directional document boundaries.
            state_shape: Single-batch FP32 state layout.
            reverse: Whether to follow the backward dependency chain.
        """
        lane, dst, src = self._packet_route(packed, plan, state_shape, reverse)
        receive = None
        if src is not None:
            receive = torch.empty(state_shape, dtype=torch.float32, device=self.device)
            self.transport.post(lane[src], receive)
        propagate = src is not None and dst is not None and plan.is_transfer_active(plan.local_rank)
        state = packed[..., :128].contiguous() if dst is not None else None
        transfer = packed[..., 128:].contiguous() if propagate else None
        width = self.heads // self.packets
        if src is not None and dst is not None and not propagate:
            # Credit is already posted. The outgoing document starts on this rank, so
            # waiting for the incoming document here would serialize independent chains.
            for index, packet in enumerate(state.chunk(self.packets, dim=1)):
                self.transport.send(lane[dst], packet, index)
            for index in range(self.packets):
                self.transport.wait(lane[src], index)
            return receive
        with torch.autocast(device_type=self.device.type, enabled=False):
            for index in range(self.packets):
                block = slice(index * width, (index + 1) * width)
                if src is not None:
                    self.transport.wait(lane[src], index)
                if dst is not None:
                    packet = state[:, block]
                    if propagate:
                        packet = torch.matmul(transfer[:, block], receive[:, block]) + packet
                    self.transport.send(lane[dst], packet, index)
        return receive
