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
"""Opt-in Ascend 950 CCU Direct transport. No vendor runtime is loaded on import."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


def _check(status: int) -> None:
    if status:
        raise RuntimeError(f"KDA CCU transport failed with status {status}")


def _load_bridge(path: str) -> Any:
    library = ctypes.CDLL(str(Path(path).resolve(strict=True)))
    library.root_bytes.argtypes = []
    library.bootstrap.argtypes = [ctypes.c_void_p]
    if hasattr(library, "init_channels"):
        library.init_channels.argtypes = ([ctypes.c_void_p] + [ctypes.c_int] * 3
                                          + [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int])
        library.move_on_channel.argtypes = [ctypes.c_int] * 3 + [ctypes.c_uint64] * 3 + [ctypes.c_void_p, ctypes.c_uint]
    else:
        library.init_lanes.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4
        library.move_packet.argtypes = [ctypes.c_int] * 3 + [ctypes.c_uint64] * 3
    if hasattr(library, "drained_stream"):
        library.drained_stream.argtypes = []
        library.drained_stream.restype = ctypes.c_void_p
    library.close_lanes.argtypes = []
    return library


def _split_bytes(length: int, threshold: int | None, quarters: int) -> int:
    """Return bytes on lane zero. Split only large packets with two aligned fragments."""
    if threshold is None or length < threshold or length % 128:
        return length
    return (length // 4) * quarters


def _check_policy(async_send, dual_threshold_bytes, first_quarters):
    if not isinstance(async_send, bool):
        raise ValueError("async_send must be boolean")
    if dual_threshold_bytes is not None and (type(dual_threshold_bytes) is not int or dual_threshold_bytes <= 0):
        raise ValueError("dual_threshold_bytes must be a positive byte count or None")
    if type(first_quarters) is not int or first_quarters not in (1, 2, 3):
        raise ValueError("first_quarters must be 1, 2 or 3")


class KDACcuTransport:
    """One caller-owned CCU communicator per process, shared across layers on one NPU stream.

    All members of the control group construct and close the transport in matching order.
    Keep this object alive through checkpoint replay and the last backward.
    """

    def __init__(self, control_group: Any, library_path: str, *, layer: int = 1, async_send: bool = False,
                 dual_threshold_bytes: int | None = None, first_quarters: int = 3) -> None:
        """Bind an explicitly built bridge to the current NPU and ordered host group.

        Args:
            control_group: Gloo group spanning two to eight devices on the same UB fabric.
            library_path: Path to the trusted libkda_ccu.so built by examples/torch/kda_ccu.
            layer: HCCL rank-graph layer containing UB CTP links.
            async_send: Overlap intermediate chain writes with the next packet's update.
            dual_threshold_bytes: Split packets at least this large over two IO dies. None uses one channel.
            first_quarters: Quarters of each split packet assigned to channel zero.
        """
        if dist.get_backend(control_group) != "gloo":
            raise ValueError("CCU bootstrap needs a Gloo control group")
        self._group = control_group
        self._peers = tuple(dist.get_process_group_ranks(control_group))
        rank = dist.get_rank(control_group)
        if not 2 <= len(self._peers) <= 8 or not 0 <= rank < len(self._peers):
            raise ValueError("The CCU bridge requires membership in a two to eight rank control group")
        config = [None] * len(self._peers)
        dist.all_gather_object(config, (layer, async_send, dual_threshold_bytes, first_quarters), group=control_group)
        if any(option != config[0] or tuple(map(type, option)) != tuple(map(type, config[0])) for option in config):
            raise ValueError("CCU policy must agree across the control group")
        _check_policy(async_send, dual_threshold_bytes, first_quarters)
        if not isinstance(layer, int) or isinstance(layer, bool) or layer < 0:
            raise ValueError("Expected a non-negative HCCL graph layer")
        self._rank = rank
        self._device = torch.device("npu", torch.npu.current_device())
        self._stream = torch.npu.current_stream().stream_id
        self._api = _load_bridge(library_path)
        self._cpp_stream = getattr(self._api, "drained_stream", None)
        self._legacy = not hasattr(self._api, "init_channels")
        if self._legacy and (async_send or dual_threshold_bytes is not None):
            raise RuntimeError("Rebuild libkda_ccu.so for explicit streams and multiple channels")
        self._async_send = async_send
        self._threshold = dual_threshold_bytes
        self._quarters = first_quarters
        self._side = torch.npu.Stream() if async_send or dual_threshold_bytes is not None else None
        self._packets = 1
        self._inside_scan = self._defer = False
        self._held = []
        self._posted = {}
        root = ctypes.create_string_buffer(self._api.root_bytes())
        if rank == 0:
            _check(self._api.bootstrap(root))
        data = [root.raw if rank == 0 else None]
        dist.broadcast_object_list(data, src=self._peers[0], group=control_group)
        root.raw = data[0]
        if self._legacy:
            status = self._api.init_lanes(root, rank, len(self._peers), layer, 1)
        else:
            peers = [i for i in range(len(self._peers)) if abs(rank - i) in (1, 2, 4)]
            targets = (ctypes.c_int * len(peers))(*peers)
            width = 1 if dual_threshold_bytes is None else 2
            status = self._api.init_channels(root, rank, len(self._peers), layer, targets, len(peers), width)
        if status:
            raise RuntimeError(f"Cannot initialize CCU channels (status {status}). Check UB CTP connectivity "
                               "and set HCCL_OP_EXPANSION_MODE=CCU_SCHED before launching the workers.")
        dist.barrier(group=control_group)

    def validate(self, ranks: tuple[int, ...], device: torch.device) -> None:
        """Reject unsupported stream or mesh mappings before the first receive credit.

        Args:
            ranks: Ordered global ranks of this state group.
            device: Device used by the local state producer.
        """
        if self._api is None or device != self._device or self._stream != torch.npu.current_stream().stream_id:
            raise RuntimeError("CCU transport is closed or on a different NPU stream")
        if len(set(ranks)) != len(ranks) or self._peers[self._rank] not in ranks:
            raise ValueError("Invalid CCU state group membership")
        local = tuple(self._peers.index(rank) for rank in ranks)
        for distance in (1, 2, 4):
            if any(abs(a - b) not in (1, 2, 4) for a, b in zip(local, local[distance:])):
                raise ValueError("CCU peers must be reachable at distances 1, 2 or 4")

    @contextmanager
    def packet_scope(self, packets: int, propagate: bool):
        """Keep submitted packets alive until the bound stream has joined the send stream.

        Args:
            packets: Number of equal packets sharing a single receive credit.
            propagate: Whether this rank updates the incoming document before sending.
        """
        if self._inside_scan or self._posted:
            raise RuntimeError("Finish the previous CCU exchange before starting a packet scan")
        if type(packets) is not int or not 1 <= packets <= 8:
            raise ValueError("Expected one to eight CCU packets")
        self._inside_scan = True
        self._packets = packets
        self._defer = self._async_send and packets > 1 and propagate
        try:
            yield
        finally:
            if self._held:
                torch.npu.current_stream().wait_stream(self._side)
                self._held.clear()
            self._packets = 1
            self._inside_scan = self._defer = False

    def _main_handle(self, main):
        # The optional bridge drains only the bound current stream. The helper has its own handle.
        return main.npu_stream if self._cpp_stream is None else self._cpp_stream()

    def _submit_write(self, local, index, data, main):
        length = data.nbytes
        first = _split_bytes(length, self._threshold, self._quarters)
        offset = index * length
        ptr = data.data_ptr()
        move = self._api.move_on_channel
        if first != length:
            # Both fragments must complete before the temporary can be reused.
            self._side.wait_stream(main)
            try:
                _check(move(1, local, index, ptr + first, length - first, offset + first, self._side.npu_stream, 1))
                _check(move(1, local, index, ptr, first, offset, self._main_handle(main), 0))
            finally:
                main.wait_stream(self._side)
        elif self._defer:
            self._held.append(data)
            self._side.wait_stream(main)
            _check(move(1, local, index, ptr, length, offset, self._side.npu_stream, 0))
        else:
            _check(move(1, local, index, ptr, length, offset, self._main_handle(main), 0))

    def _move(self, operation: int, peer: int, index: int, data: torch.Tensor | None) -> None:
        if self._api is None or self._stream != torch.npu.current_stream().stream_id:
            raise RuntimeError("CCU requires an open transport on the bound stream")
        local = self._peers.index(peer)
        if abs(local - self._rank) not in (1, 2, 4) or not 0 <= index < 8:
            raise ValueError("Invalid CCU peer or packet number")
        if data is None:
            pointer = length = 0
        else:
            if data.dtype != torch.float32 or not data.is_contiguous() or data.device != self._device:
                raise ValueError("CCU requires contiguous FP32 packets on the bound device")
            pointer, length = data.data_ptr(), data.nbytes
        if self._legacy:
            _check(self._api.move_packet(operation, local, index, pointer, length, index * length))
            return
        # Access npu_stream after the preceding producer, flushing the PyTorch submission queue.
        main = torch.npu.current_stream()
        if main.device != self._device:
            raise RuntimeError("Wrong NPU device")
        if operation == 1:
            self._submit_write(local, index, data, main)
            return
        if operation == 0:
            if local in self._posted or not length or length % self._packets:
                raise ValueError("Invalid or outstanding CCU receive")
            size = length // self._packets
            lanes = 1 if _split_bytes(size, self._threshold, self._quarters) == size else 2
            self._posted[local] = (lanes, 0)
        else:
            lanes, expected = self._posted.get(local, (0, -1))
            if index != expected:
                raise RuntimeError("A CCU wait requires an offer and ordered packet indices")
        for lane in range(lanes):
            stream = self._main_handle(main)
            _check(self._api.move_on_channel(operation, local, index, pointer, length, 0, stream, lane))
        if operation == 2:
            if index + 1 == self._packets:
                del self._posted[local]
            else:
                self._posted[local] = (lanes, index + 1)

    def post(self, source: int, buffer: torch.Tensor) -> None:
        """Offer the full receive buffer once per transfer.

        Args:
            source: Global rank writing the remote state.
            buffer: Contiguous destination for one complete state or map.
        """
        self._move(0, source, 0, buffer)

    def send(self, destination: int, packet: torch.Tensor, index: int = 0) -> None:
        """Write an equal-size packet and signal completion in stream order.

        Args:
            destination: Global rank of the receiver.
            packet: Contiguous FP32 state or map to publish.
            index: Zero-based packet number within this transfer.
        """
        self._move(1, destination, index, packet)

    def wait(self, source: int, index: int = 0) -> None:
        """Order consumers after the requested packet's notification.

        Args:
            source: Global rank writing the remote state.
            index: Zero-based packet number within this transfer.
        """
        self._move(2, source, index, None)

    def close(self) -> None:
        """Collectively release channels after all KDA uses of this provider."""
        if self._api is not None:
            torch.npu.synchronize(self._device)
            dist.barrier(group=self._group)
            _check(self._api.close_lanes())
            self._api = None
