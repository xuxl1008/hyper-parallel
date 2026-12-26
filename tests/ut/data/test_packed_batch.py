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
"""Packed logical batches preserve document, target and image coordinates through CP."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.data.batching.build_collate_fn import build_online_text_collate_fn
from hyper_parallel.data.batching.get_batch import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.batching.packing import window_document_order
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed.encoder_parallel.batch_input import EncoderParallelInputAdapter
from hyper_parallel.models.deepseek_v41.data.image_processor import image_token_types
from hyper_parallel.models.deepseek_v41.data.processor import DeepseekV41Runtime
from hyper_parallel.models.deepseek_v41.components.vision_attention import build_deepseek_v41_work_items


class TestPackedBatchFlattening(unittest.TestCase):
    """Logical rows keep their tokens, positions and supervision through CP/TP."""

    def test_window_ordering_preserves_documents_and_alignment(self) -> None:
        """Use the same selected documents but cut the row at a document boundary."""
        mesh = SimpleNamespace(cp_size=2, tp_size=2)
        ordered = build_online_text_collate_fn(mesh, pad_to_length=False, swa_window=4)
        default = build_online_text_collate_fn(mesh, pad_to_length=False)
        samples = [{"input_ids": torch.full((length,), value), "labels": torch.full((length,), value + 10)}
                   for value, length in enumerate((3, 7, 5))]
        original = default(samples)
        result = ordered(samples)
        self.assertEqual(original["cu_seq_lens"].tolist(), [0, 3, 10, 15, 16])
        self.assertEqual(result["cu_seq_lens"].tolist(), [0, 3, 8, 15, 16])
        self.assertEqual(result["input_ids"][0, :15].tolist(), [0] * 3 + [2] * 5 + [1] * 7)
        torch.testing.assert_close(result["labels"][0, :15], result["input_ids"][0, :15] + 10)
        self.assertEqual(result["labels"][0, -1].item(), -100)
        rows = ordered.order_for_window([samples, samples[:1]])
        self.assertIs(rows[1][0], samples[0])
        self.assertIs(rows[0][1], samples[2])
        self.assertEqual(default(samples)["cu_seq_lens"].tolist(), [0, 3, 10, 15, 16])

    def test_window_ordering_uses_real_cuts(self) -> None:
        """Preserve source order on ties, wide windows and already aligned layouts."""
        self.assertEqual(window_document_order((13651, 7020, 3902), 6144, 2048), (0, 1, 2))
        lengths = (1024, 1536, 2048, 2560, 5120, 4608, 4096, 3584)
        self.assertEqual(window_document_order(lengths, 6144, 2048), (4, 0, 5, 1, 6, 2, 7, 3))
        self.assertEqual(window_document_order((13651, 7020, 3902), 3072, 2048), (0, 1, 2))
        for width in (1, 3, 10):
            self.assertEqual(window_document_order((3, 5, 7), 8, width), (0, 1, 2))
        with self.assertRaisesRegex(ValueError, "positive"):
            window_document_order((3, 0), 4, 3)
        self.assertEqual(window_document_order((1, 2), 4, 3), (0, 1))
        for invalid in ((True, 2), (1, 2.0)):
            with self.assertRaises(ValueError):
                window_document_order(invalid, 4, 3)

    @staticmethod
    def _runtime(context, *, reset=False, shifted=True):
        return TextParallelBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", tokenizer=None,
            data_config={"labels_are_shifted": shifted}, pp_shared_data=False, source_type="online",
            attention_mode="compressed", reset_position_ids=reset, dataloader_context=context,
            runtime_input_adapter=DeepseekV41Runtime(
                include_position_ids=False, include_image_sequence_start=False,
            ),
        )

    def test_window_padding_across_cp_tp(self) -> None:
        """Keep global intervals, masked prompts and separate physical batch rows on every shard."""
        tokens = torch.arange(16).view(2, 8)
        valid = (tokens >= 2) & (tokens < 13)
        labels = tokens.clone()
        labels[0, 3] = -100
        batch = {"input_ids": tokens, "labels": labels, "cu_seq_lens": torch.tensor([0, 5, 8, 16]),
                 "token_valid_mask": valid, "loss_mask": torch.full_like(tokens, 0.25, dtype=torch.float)}
        adapter = PackedAttentionRuntime(window_padding=True)
        self.assertIn("window_valid_ranges", adapter.runtime_input_fields())
        self.assertNotIn("window_valid_ranges", PackedAttentionRuntime().runtime_input_fields())
        for rank in (0, 1):
            wire = []
            source = DataLoaderParallelContext(cp_world_size=2, cp_rank=rank, tp_world_size=2, tp_rank=0,
                                               tp_group=object())
            peer = DataLoaderParallelContext(cp_world_size=2, cp_rank=rank, tp_world_size=2, tp_rank=1,
                                             tp_group=source.tp_group, build_on_rank=lambda: False)
            for context in (source, peer):
                runtime = self._runtime(context)
                runtime.runtime_input_adapter = adapter

                def broadcast(tensor, group_src, group):
                    self.assertIs(group, source.tp_group)
                    self.assertEqual(group_src, 0)
                    if context is source:
                        wire.append(tensor.clone())
                    else:
                        tensor.copy_(wire.pop(0))

                with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast", side_effect=broadcast):
                    model, loss = runtime(iter([batch]) if context is source else None)
                self.assertEqual(model["window_valid_ranges"], ((2, 8), (0, 5)))
                self.assertEqual(model["cu_seq_lens_q"], (0, 5, 8, 16))
                self.assertEqual(model["cu_seq_lens_q"], model["cu_seq_lens_k"])
                self.assertIsNone(model["attention_mask"])
                local = slice(rank * 4, rank * 4 + 4)
                torch.testing.assert_close(model["input_ids"], tokens[:, local])
                expected = (valid & (labels >= 0)).float() * 0.25
                torch.testing.assert_close(loss["loss_mask"], expected[:, local])
            self.assertFalse(wire)

    def test_window_padding_requires_explicit_validity(self) -> None:
        """Supervision alone cannot identify the padding interval."""
        runtime = self._runtime(DataLoaderParallelContext())
        runtime.runtime_input_adapter = PackedAttentionRuntime(window_padding=True)
        batch = {"input_ids": torch.arange(8)[None], "labels": torch.full((1, 8), -100),
                 "cu_seq_lens": torch.tensor([0, 8])}
        with self.assertRaisesRegex(ValueError, "token_valid_mask"):
            runtime(iter([batch]))

    def test_multiple_rows_keep_documents_positions_and_masks_across_cp_tp(self):
        """Check arbitrary logical B and CP boundaries crossing rows and odd documents."""
        for batch_size, cp_size, position_mode in (
                (1, 1, "row"), (2, 2, "document"), (3, 4, "row"), (3, 2, "explicit")):
            batch = {
                "input_ids": torch.arange(batch_size * 12).reshape(batch_size, 12),
                "labels": torch.arange(batch_size * 12).reshape(batch_size, 12) + 1,
                "cu_seq_lens": torch.tensor([0] + [row * 12 + end for row in range(batch_size)
                                                   for end in (3, 10, 12)], dtype=torch.int32),
                "token_valid_mask": torch.tensor([[True] * 10 + [False] * 2]).expand(batch_size, -1),
                "loss_mask": torch.full((batch_size, 12), 0.5),
            }
            batch["labels"][:, 9:] = -100
            source_batch = dict(batch)
            expected_positions = torch.arange(12).expand(batch_size, -1)
            if position_mode == "document":
                expected_positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 0, 1]]).expand(batch_size, -1)
            elif position_mode == "explicit":
                expected_positions = batch["input_ids"] * 2 + 17
                source_batch["position_ids"] = expected_positions
            length = batch_size * 12 // cp_size
            for cp_rank in range(cp_size):
                with self.subTest(batch_size=batch_size, cp_size=cp_size, cp_rank=cp_rank,
                                  positions=position_mode):
                    wire = []
                    source = DataLoaderParallelContext(cp_world_size=cp_size, cp_rank=cp_rank,
                                                       tp_world_size=2, tp_rank=0, tp_group=object())
                    receiver = DataLoaderParallelContext(cp_world_size=cp_size, cp_rank=cp_rank,
                                                         tp_world_size=2, tp_rank=1, tp_group=source.tp_group,
                                                         build_on_rank=lambda: False)
                    reset = position_mode == "document"
                    with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast",
                               side_effect=lambda tensor, wire=wire, **_: wire.append(tensor.clone())):
                        sent = self._runtime(source, reset=reset)(iter([source_batch]))
                    with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast",
                               side_effect=lambda tensor, wire=wire, **_: tensor.copy_(wire.pop(0))):
                        received = self._runtime(receiver, reset=reset)(None)
                    self.assertFalse(wire)
                    interval = slice(cp_rank * length, (cp_rank + 1) * length)
                    for pair in (sent, received):
                        model, loss = dict(pair[0]), dict(pair[1])
                        self.assertEqual(loss.get("logical_batch_size", 1), batch_size)
                        self.assertNotIn("logical_batch_size", model)
                        torch.testing.assert_close(
                            model["input_ids"], batch["input_ids"].reshape(1, -1)[:, interval])
                        torch.testing.assert_close(
                            model["position_ids"], expected_positions.reshape(1, -1)[:, interval])
                        torch.testing.assert_close(
                            model["shift_labels"], batch["labels"].reshape(1, -1)[:, interval])
                        expected_mask = (model["shift_labels"] >= 0).float() * 0.5
                        torch.testing.assert_close(loss["loss_mask"], expected_mask)
                        packed = model["packed_seq_params"]
                        torch.testing.assert_close(packed.cu_seq_lens, batch["cu_seq_lens"])
                        self.assertEqual(packed.local_query_start, cp_rank * length)
                        self.assertEqual(packed.global_sequence_length, batch_size * 12)
            self.assertEqual(batch["input_ids"].shape, (batch_size, 12))
            self.assertNotIn("position_ids", batch)

    def test_unshifted_labels_shift_within_original_rows_before_cp(self):
        """Keep next-token targets crossing CP boundaries and ignore original row ends."""
        batch = {"input_ids": torch.arange(24).reshape(3, 8), "labels": torch.arange(24).reshape(3, 8),
                 "cu_seq_lens": torch.tensor([0, 8, 16, 24], dtype=torch.int32),
                 "loss_mask": torch.full((3, 8), 0.25)}
        expected = torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100, 9, 10, 11, 12,
                                  13, 14, 15, -100, 17, 18, 19, 20, 21, 22, 23, -100]])
        for cp_rank in range(4):
            context = DataLoaderParallelContext(cp_world_size=4, cp_rank=cp_rank)
            runtime = self._runtime(context, shifted=False)
            runtime.eod_mask_loss = True
            runtime.tokenizer = SimpleNamespace(eod=9)
            model, loss = runtime(iter([batch]))
            torch.testing.assert_close(model["shift_labels"], expected[:, cp_rank * 6:(cp_rank + 1) * 6])
            mask = ((model["shift_labels"] >= 0) & (model["shift_labels"] != 9)).float() * 0.25
            torch.testing.assert_close(loss["loss_mask"], mask)

    def test_missing_row_boundary_is_rejected_before_cp(self):
        """Flattening must not silently merge two independent batch rows."""
        batch = {"input_ids": torch.ones(3, 4, dtype=torch.long), "labels": torch.ones(3, 4, dtype=torch.long),
                 "cu_seq_lens": torch.tensor([0, 12], dtype=torch.int32)}
        with self.assertRaisesRegex(ValueError, "row boundary"):
            self._runtime(DataLoaderParallelContext())(iter([batch]))


class TestPackedOmniBatch(unittest.TestCase):
    """Keep media, supervision and sample counts aligned when B rows become one."""

    @staticmethod
    def _batch(batch_size):
        tokens = torch.arange(batch_size * 16).reshape(batch_size, 16)
        types = torch.full_like(tokens, -1)
        types[0, :8] = types[-1, 8:] = image_token_types(2, 2)
        return {
            "input_ids": tokens, "labels": tokens.clone(),
            "cu_seq_lens": torch.arange(batch_size * 2 + 1, dtype=torch.int32) * 8,
            "token_types": types, "loss_mask": torch.ones_like(tokens, dtype=torch.float),
            "stream_loss_mask": torch.ones_like(tokens), "token_valid_mask": torch.ones_like(tokens, dtype=torch.bool),
            "pixel_values": torch.randn(8, 3, 2, 2), "image_patch_offsets": torch.tensor([0, 4, 8]),
            "image_vit_grid_hw": torch.tensor([[2, 2], [2, 2]]),
            "image_llm_grid_hw": torch.tensor([[2, 2], [2, 2]]),
            "image_batch_indices": torch.tensor([0, batch_size - 1]), "image_token_starts": torch.tensor([0, 8]),
        }

    def test_media_and_targets_before_cp_and_encoder_planning(self):
        """Multiple rows keep image order, local targets and independent document intervals."""
        for batch_size, cp_size in ((2, 1), (2, 2), (3, 4)):
            batch = self._batch(batch_size)
            expected_targets = torch.full_like(batch["labels"], -100)
            expected_targets[:, :-1] = batch["labels"][:, 1:]
            for cp_rank in range(cp_size):
                with self.subTest(batch=batch_size, cp=cp_size, rank=cp_rank):
                    context = DataLoaderParallelContext(cp_world_size=cp_size, cp_rank=cp_rank)
                    recorded = []

                    def preflight(value, record=recorded.append):
                        items = build_deepseek_v41_work_items(value)
                        record(items)
                        return items, "layout"

                    inner = DeepseekV41Runtime()
                    adapter = EncoderParallelInputAdapter(
                        runtime=SimpleNamespace(preflight_batch=preflight, finalize_plan=lambda *args: args),
                        inner=inner,
                    )
                    runtime = OmniParallelBatch(mesh_context=SimpleNamespace(sequence_parallel=False),
                                                device="cpu", runtime_input_adapter=adapter,
                                                dataloader_context=context)
                    model, loss = runtime(iter([batch]))
                    local_length = batch_size * 16 // cp_size
                    interval = slice(cp_rank * local_length, (cp_rank + 1) * local_length)
                    self.assertEqual(model["input_ids"].shape, (1, local_length))
                    torch.testing.assert_close(model["shift_labels"], expected_targets.reshape(1, -1)[:, interval])
                    self.assertIs(loss["shift_labels"], model["shift_labels"])
                    torch.testing.assert_close(model["position_ids"],
                                               (torch.arange(batch_size * 16) % 16)[None, interval])
                    expected_mask = expected_targets.ne(-100).reshape(1, -1)[:, interval]
                    torch.testing.assert_close(loss["loss_mask"], expected_mask.float())
                    torch.testing.assert_close(loss["stream_loss_mask"], expected_mask.long())
                    self.assertEqual(loss["logical_batch_size"], batch_size)
                    self.assertNotIn("logical_batch_size", model)
                    self.assertEqual([item.decoder_token_start for item in recorded[0]],
                                     [0, (batch_size - 1) * 16 + 8])
                    self.assertTrue(all(item.batch_index == 0 for item in recorded[0]))
                    torch.testing.assert_close(model["pixel_values"], batch["pixel_values"])
                    torch.testing.assert_close(model["packed_seq_params"].cu_seq_lens, batch["cu_seq_lens"])
            self.assertEqual(batch["image_batch_indices"].tolist(), [0, batch_size - 1])
            self.assertEqual(batch["image_token_starts"].tolist(), [0, 8])
            self.assertNotIn("shift_labels", batch)

    def test_explicit_positions_and_aligned_targets_are_preserved(self):
        """Processor-supplied positions and prealigned targets are never shifted twice."""
        batch = self._batch(3)
        batch["position_ids"] = batch["input_ids"] * 3
        batch["shift_labels"] = batch["labels"] + 5
        batch["loss_mask"][:, -1] = 0.25
        runtime = OmniParallelBatch(mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
                                    runtime_input_adapter=DeepseekV41Runtime(include_position_ids=False),
                                    dataloader_context=DataLoaderParallelContext())
        model, loss = runtime(iter([batch]))
        for field in ("position_ids", "shift_labels"):
            torch.testing.assert_close(model[field], batch[field].reshape(1, -1))
        torch.testing.assert_close(loss["loss_mask"], batch["loss_mask"].reshape(1, -1))

    def test_invalid_image_row_fails_before_transport(self):
        """Do not silently place a malformed image in the next packed row."""
        for index, start in ((3, 0), (-1, 0), (1, 9)):
            with self.subTest(index=index, start=start):
                batch = self._batch(3)
                batch["image_batch_indices"][0] = index
                batch["image_token_starts"][0] = start
                with self.assertRaisesRegex(ValueError, "original packed row"):
                    DeepseekV41Runtime().prepare_packed_batch(batch)
