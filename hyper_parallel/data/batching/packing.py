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
"""Select and combine samples for multimodal packing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from functools import lru_cache
from itertools import permutations
from typing import Any

import torch

from hyper_parallel.data.constants import DEFAULT_FIELD_PACK_DIMS, PACKING_METADATA_FIELDS
from hyper_parallel.data.dataset_logging import get_dataset_logger

logger = get_dataset_logger(__name__)


class PackingSelector(ABC):
    """Define the pre-packing seam over prepared sample metadata."""

    @abstractmethod
    def get_sample_cost(self, sample: Mapping[str, Any]) -> int:
        """Return the scheduling cost retained with one candidate sample."""
        raise NotImplementedError

    @abstractmethod
    def select_samples_to_pack(
            self,
            samples: Sequence[Mapping[str, Any]],
            token_budget: int,
    ) -> Sequence[int]:
        """Return indices of candidates that form the next packed sequence."""
        raise NotImplementedError


class FirstFitPackingSelector(PackingSelector):
    """Select candidates in source order until the token budget is full."""

    def get_sample_cost(self, sample: Mapping[str, Any]) -> int:
        """Use packing metadata without undercounting already encoded tokens."""
        sample_cost = sample.get("packing_length")

        if sample_cost is None:
            sample_cost = self._get_input_length(sample)

        resolved_cost = int(sample_cost)

        if resolved_cost <= 0:
            raise ValueError("Packing sample cost must be positive")

        if sample.get("packing_length") is not None and sample.get("input_ids") is not None:
            resolved_cost = max(resolved_cost, self._get_input_length(sample))

        return resolved_cost

    def select_samples_to_pack(
            self,
            samples: Sequence[Mapping[str, Any]],
            token_budget: int,
    ) -> Sequence[int]:
        """Select the next ordered first-fit group from the candidate buffer."""

        if not samples:
            raise ValueError("Packing candidate buffer is empty")

        selected_indices = []
        selected_cost = 0
        for sample_index, sample in enumerate(samples):
            sample_cost = self.get_sample_cost(sample)
            sample_fits = selected_cost + sample_cost <= token_budget

            if sample_fits:
                selected_indices.append(sample_index)
                selected_cost += sample_cost

        return selected_indices

    @staticmethod
    def _get_input_length(sample: Mapping[str, Any]) -> int:
        """Derive sequence length from a fully encoded sample."""
        if "input_ids" not in sample:
            raise ValueError("Packing samples must provide packing_length or input_ids")

        input_ids = sample["input_ids"]
        input_shape = getattr(input_ids, "shape", None)
        if input_shape is not None:
            input_length = int(input_shape[-1])
            return input_length

        if not isinstance(input_ids, Sequence) or isinstance(input_ids, (str, bytes)):
            raise TypeError("Packing input_ids must be a tensor or sequence")

        input_length = len(input_ids)
        if input_ids and isinstance(input_ids[0], Sequence):
            input_length = len(input_ids[0])
        return input_length


def _window_cost(lengths, shard, window):
    """Count visible pairs, history, active CP cuts and document fragments on the busiest shard."""
    def area(n):
        width = min(n, window)
        return width * (width + 1) // 2 + (n - width) * window

    peak = pairs = history = edges = offset = fragments = most_fragments = 0
    for length in lengths:
        start = 0
        while start < length:
            end = min(length, start + shard - offset)
            pairs += area(end) - area(start)
            fragments += 1
            offset += end - start
            start = end
            if offset == shard:
                peak = max(peak, pairs)
                most_fragments = max(most_fragments, fragments)
                offset = pairs = fragments = 0
                if end < length:
                    history += min(end, window - 1)
                    edges += 1
    return max(peak, pairs), history, edges, max(most_fragments, fragments)


def _window_candidates(lengths, shard):
    """Search tiny rows exactly, then bound candidate count for larger rows."""
    source = tuple(range(len(lengths)))
    if len(source) <= 5:
        yield from permutations(source)
        return
    ascending = tuple(sorted(source, key=lengths.__getitem__))
    yield ascending
    yield ascending[::-1]
    yield source[::-1]
    # Try longest fits first to complete a shard, without unbounded quadratic scans.
    if len(source) <= 128:
        remaining = list(ascending)
        ordered = []
        used = 0
        while remaining:
            space = shard - used
            pos = next((i for i in range(len(remaining) - 1, -1, -1) if lengths[remaining[i]] <= space), -1)
            index = remaining.pop(pos)
            ordered.append(index)
            used = (used + lengths[index]) % shard
        yield tuple(ordered)
        for i in range(min(16, len(source) - 1)):
            yield source[:i] + (i + 1, i) + source[i + 2:]


def window_document_order(lengths: tuple[int, ...], shard: int, window: int) -> tuple[int, ...]:
    """Reorder independent documents within an already selected text row for one-hop causal SWA.

    Args:
        lengths: Unpadded document lengths in source order.
        shard: Physical length on each CP rank after batch alignment.
        window: Causal width including the query itself.

    Returns:
        Source indices. Require fewer active cuts with no increase in total history,
        peak visible pairs or peak fragment count. Equal-cost layouts keep source order.
    """
    if not lengths or any(type(n) is not int or n <= 0 for n in (shard, window, *lengths)):
        raise ValueError("Expected positive integer lengths, CP shard and window")
    return _cached_window_order(lengths, shard, window)


@lru_cache(maxsize=128)
def _cached_window_order(lengths, shard, window):
    # A bool and an int can share the same tuple key. Validate before looking up the cache.
    order = tuple(range(len(lengths)))
    if len(order) == 1 or sum(lengths) <= shard or window == 1 or window - 1 > shard:
        return order
    peak, total, edges, most_fragments = _window_cost(lengths, shard, window)
    if not edges:
        return order
    best = (edges, total, peak)
    for candidate in _window_candidates(lengths, shard):
        busy, rows, cuts, fragments = _window_cost((lengths[i] for i in candidate), shard, window)
        if (cuts < edges and busy <= peak and rows <= total and fragments <= most_fragments
                and (cuts, rows, busy) < best):
            order, best = candidate, (cuts, rows, busy)
    return order


class SamplePacker:
    """Combine selected encoded samples into one packed sample."""

    def __init__(self, field_pack_dims: Mapping[str, int] | None = None) -> None:
        """Configure the concatenation dimension of model fields.

        Args:
            field_pack_dims: Optional additions or overrides to the default
                token-last and modality-first field rules.
        """
        self.field_pack_dims = dict(DEFAULT_FIELD_PACK_DIMS)
        if field_pack_dims is not None:
            self.field_pack_dims.update(field_pack_dims)

    def pack_selected_samples(
            self,
            samples: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        """Concatenate one selected group and emit its sequence boundaries."""
        if not samples:
            raise ValueError("samples must contain at least one encoded model sample")

        packed_sample = {}
        sample_fields = set()
        for sample in samples:
            sample_fields.update(sample)

        for field in sample_fields:
            if field in PACKING_METADATA_FIELDS:
                continue

            if field.endswith("_token_starts"):
                packed_sample[field] = self._pack_token_starts(field, samples)
                continue

            field_values = []
            for sample in samples:
                if field in sample:
                    field_values.append(sample[field])

            packed_value = self._pack_field(field, field_values)
            packed_sample[field] = packed_value

        packed_sample["cu_seq_lens"] = self._build_sequence_boundaries(samples)
        return packed_sample

    def _pack_field(self, field: str, values: Sequence[Any]) -> Any:
        """Pack one field using its configured or inferred leading dimension."""
        if not values:
            raise ValueError(f"Cannot pack empty field {field!r}")

        pack_dim = self.field_pack_dims.get(field, 0)
        if all(isinstance(value, torch.Tensor) for value in values):
            packed_value = torch.cat(values, dim=pack_dim)
            return packed_value

        if field in self.field_pack_dims:
            tensor_values = []
            for value in values:
                tensor_values.append(torch.as_tensor(value))
            packed_value = torch.cat(tensor_values, dim=pack_dim)
            return packed_value

        if all(isinstance(value, Sequence) and not isinstance(value, (str, bytes)) for value in values):
            packed_items = []
            for value in values:
                packed_items.extend(value)
            return packed_items

        if len(values) == 1:
            return values[0]

        raise TypeError(f"Field {field!r} requires a model-specific SamplePacker rule")

    @staticmethod
    def _pack_token_starts(
            field: str,
            samples: Sequence[Mapping[str, Any]],
    ) -> torch.Tensor:
        """Move sample-local modality starts into the packed token coordinate."""
        packed_starts = []
        sequence_offset = 0
        for sample in samples:
            if field in sample:
                token_starts = torch.as_tensor(sample[field])
                packed_starts.append(token_starts + sequence_offset)

            input_ids = sample.get("input_ids")

            if input_ids is None:
                raise ValueError(f"Packing {field!r} requires input_ids in every sample")

            sequence_offset += int(torch.as_tensor(input_ids).shape[-1])

        if not packed_starts:
            raise ValueError(f"Cannot pack empty field {field!r}")

        packed_token_starts = torch.cat(packed_starts, dim=0)
        return packed_token_starts

    @staticmethod
    def _build_sequence_boundaries(
            samples: Sequence[Mapping[str, Any]],
    ) -> torch.Tensor:
        """Build cumulative text boundaries for packed attention isolation."""
        cumulative_lengths = [0]
        input_ids_reference = None
        for sample in samples:
            if "input_ids" not in sample:
                raise ValueError("Every packed sample must contain input_ids")

            input_ids = sample["input_ids"]

            if input_ids_reference is None and isinstance(input_ids, torch.Tensor):
                input_ids_reference = input_ids

            input_shape = getattr(input_ids, "shape", None)

            if input_shape is not None:
                sequence_length = int(input_shape[-1])
            else:
                sequence_length = len(input_ids)

            if sequence_length <= 0:
                raise ValueError("Packed samples must contain at least one token")

            sample_boundaries = sample.get("cu_seq_lens")
            local_boundaries = ([0, sequence_length] if sample_boundaries is None
                                else torch.as_tensor(sample_boundaries).reshape(-1).tolist())

            if not local_boundaries or local_boundaries[0] != 0 or local_boundaries[-1] != sequence_length:
                raise ValueError("Sample cu_seq_lens must cover the complete input_ids")

            sequence_offset = cumulative_lengths[-1]
            cumulative_lengths.extend(sequence_offset + boundary for boundary in local_boundaries[1:])

        if input_ids_reference is None:
            sequence_boundaries = torch.tensor(cumulative_lengths, dtype=torch.int32)
        else:
            sequence_boundaries = input_ids_reference.new_tensor(
                cumulative_lengths,
                dtype=torch.int32,
            )

        return sequence_boundaries


__all__ = ["FirstFitPackingSelector", "PackingSelector", "SamplePacker"]
