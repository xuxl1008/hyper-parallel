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
"""CPU contracts for KDA state-CP staging and transition tiling."""
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.components.functional import kimi_delta_attention_triton as triton_kda
from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_kimi_delta_attention as cp_kda


class TestKDAStateCP(unittest.TestCase):
    """Exercise both optional Triton calls without an accelerator or a process group."""

    def test_forward_omits_gated_query(self):
        """Keep the gated key and the original normalized query for the two local consumers."""
        query, key, value, gate, gated_key = torch.randn(5, 1, 2, 1, 4).unbind()
        beta = torch.ones(1, 2, 1)
        ops = MagicMock()
        ops.l2norm_fwd.side_effect = [(query, beta), (key, beta)]
        ops.fused_beta_sigmoid.return_value = beta
        ops.kda_gate_chunk_cumsum.return_value = gate
        ops.chunk_kda_fwd_intra.return_value = (key, value, None, gated_key, query, key)
        ops.chunk_gated_delta_rule_fwd_h.return_value = (key, value, None)
        ops.chunk_gla_fwd_o_gk.return_value = value
        with patch.object(cp_kda, "get_fla_kda_staged_ops", return_value=ops):
            output = cp_kda._KDAStateCPFunction.apply(
                query, key, value, gate, beta, torch.zeros(1), torch.zeros(4),
                0.5, -5.0, 64, True, None, -1, -1, 0, 1, None, None, False, None,
            )
        self.assertIs(ops.chunk_kda_fwd_intra.call_args.kwargs["disable_recompute"], False)
        self.assertIs(ops.chunk_gated_delta_rule_fwd_h.call_args.kwargs["k"], gated_key)
        self.assertIs(ops.chunk_gla_fwd_o_gk.call_args.kwargs["q"], query)
        torch.testing.assert_close(output, value)

    def test_transition_grid_matches_device_tile(self):
        """Cover all columns once and leave the state-only launch unchanged."""
        prepared = torch.zeros(1, 64, 2, 128)
        kernels = MagicMock()
        triton = MagicMock()
        triton.cdiv.side_effect = lambda size, width: (size + width - 1) // width
        modules = {
            "triton": triton,
            "hyper_parallel.components.functional._triton.kimi_delta_attention.state_summary": kernels,
        }
        select_tile = triton_kda._transition_tile_width
        self.addCleanup(select_tile.cache_clear)
        with patch.dict(sys.modules, modules), patch.object(torch, "npu", create=True) as npu, \
                patch.object(triton_kda, "_validate_prepared_summary_inputs", return_value=(1, 64, 2, 128, 128)):
            for name, width in (("Ascend910B3", 128), ("other", 32)):
                with self.subTest(device=name):
                    select_tile.cache_clear()
                    npu.get_device_name.return_value = name
                    transition = kernels.kda_state_transition_kernel
                    transition.reset_mock()
                    _, matrix = triton_kda._launch_kda_paired_state_summary(*([prepared] * 4))
                    self.assertEqual(matrix.shape, (1, 2, 128, 128))
                    transition.__getitem__.assert_called_once_with((128 // width, 2))
                    options = transition.__getitem__.return_value.call_args.kwargs
                    self.assertEqual(options["BV"], width)
                    self.assertEqual(options["num_stages"], 1)
            transition.reset_mock()
            _, matrix = triton_kda._launch_kda_paired_state_summary(*([prepared] * 4), output_transition=False)
            self.assertIsNone(matrix)
            transition.__getitem__.assert_not_called()
