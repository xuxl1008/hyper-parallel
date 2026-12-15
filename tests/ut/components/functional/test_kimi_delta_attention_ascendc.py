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
"""CPU regressions for Ascend C KDA backward tensor lifetimes."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

from hyper_parallel.components.functional import kimi_delta_attention_ascendc as native
from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_kimi_delta_attention as cp


class TestKdaBackwardLifetime(unittest.TestCase):
    """Exercise both backward entry points without loading the optional native library."""

    def test_local(self):
        """The local scan should release its private inputs before finalization."""
        self._check_backward(packed_cp=False)

    def test_packed_state_cp(self):
        """Packed CP should retain outgoing data through wait while releasing scan temporaries."""
        self._check_backward(packed_cp=True)

    def _check_backward(self, packed_cp):
        token = torch.zeros(1, 4, 2, 3)
        head = token.transpose(1, 2).contiguous()
        beta = torch.full(head.shape[:-1], 0.5)
        decay, bias = torch.zeros(2), torch.zeros(2, 3)
        prepared = native.KDANativePrepared(None, head, head, None, None, None, None, None,
                                            head, head, beta, beta, beta)
        events = []
        temporaries = []
        terminal = torch.ones(1) if packed_cp else None

        class Context:
            """A second unpack would be invalid under non-reentrant checkpointing."""

            @property
            def saved_tensors(self) -> tuple:
                """Track each unpack of the saved forward tensors."""
                events.append("unpack")
                return (token, token, decay, bias, *prepared, None)

        def _exchange(*_args):
            message = torch.ones(1)
            pending = weakref.ref(message)

            def _wait():
                self.assertIsNotNone(pending())
                events.append("wait")

            return terminal, SimpleNamespace(wait=_wait), message

        def _scan(*args, dht, **_kwargs):
            self.assertIs(dht, terminal)
            temporaries.extend(weakref.ref(tensor) for tensor in args[:5])
            events.append("scan")
            return head, None, head

        def _finalize(*_args, output_layout, **_kwargs):
            events.append("finalize")
            self.assertEqual(output_layout, "TND" if packed_cp else "BSND")
            self.assertEqual([ref() is None for ref in temporaries], [True] * 5)
            grad = token[0] if packed_cp else token
            return grad, grad, grad, grad[..., 0], grad, decay, bias

        # Plain functions never keep call arguments alive in mock histories.
        ops = SimpleNamespace(
            chunk_kda_bwd_recompute=lambda *a, **kw: tuple(head.clone() for _ in range(5)),
            chunk_fwd_h=lambda *a, **kw: (head, head, None),
            chunk_kda_bwd_prepare=lambda *a, **kw: (head, a[2].clone(), head),
            chunk_gated_delta_rule_bwd_dhu=_scan,
            chunk_kda_bwd_finalize=_finalize,
        )
        ctx = Context()
        ctx.initial_count, ctx.scale, ctx.lower_bound = 0, 1.0, -5.0
        ctx.dtypes = (token.dtype,) * 7
        ctx.native_metadata = {"cu_seqlens": (0, 4)} if packed_cp else {}
        ctx.suffix = None
        ctx.exchange = SimpleNamespace(receive=lambda *_: None, needs_summary=lambda _: False,
                                       exchange=_exchange, info=None)
        function = cp._AscendCKDAState if packed_cp else native._AscendCKDAStages
        with patch.object(native, "load_kda_native_ops", return_value=ops), \
                patch.object(cp, "_load_state_ops", return_value=ops):
            gradients = function.backward(ctx, token)

        self.assertEqual(events, ["unpack", "scan", "finalize"] + (["wait"] if packed_cp else []))
        self.assertEqual([g.shape for g in gradients[:7]],
                         [token.shape] * 4 + [token.shape[:-1], decay.shape, bias.shape])
