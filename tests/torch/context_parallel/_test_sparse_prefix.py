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
"""Check exact sparse CP prefixes, shared token routes and gradient reachability over Gloo."""

from copy import copy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from hyper_parallel.components.modules import KPoolSparseAttention, QwenSparseAttention
from hyper_parallel.components.ops import ops
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from tests.common.mla_cp_utils import TestCPMesh, position_embeddings


def _case(factory, ratio, coefficient, overlap, ends=(3, 18, 23, 32), reverse=False):
    torch.manual_seed(311)
    config = SimpleNamespace(
        hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        index_n_heads=4, index_head_dim=8, index_topk=8, index_kpool=ratio, index_kpool_always_select_tail=True,
        q_lora_rank=8, qk_rope_head_dim=0, qk_nope_head_dim=8, kv_lora_rank=16, v_head_dim=8,
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=8,
        indexer_compress_ratio=ratio, rms_norm_eps=1e-6, indexer_types=["full", "shared", "shared"],
        sparse_cp_exchange="prefix_a2av",
    )
    mesh = TestCPMesh(group=dist.group.WORLD)
    local_size = 32 // mesh.size()
    start = mesh.get_local_rank() * local_size
    section = slice(start, start + local_size)
    hidden = torch.randn(1, 32, 16, requires_grad=True)
    grad = torch.randn_like(hidden)
    part = hidden[:, section].detach().clone().requires_grad_()
    mesh.rank_list = tuple(sorted(range(mesh.size()), reverse=reverse))
    global_args = {"actual_seq_len": ends}
    local_args = dict(global_args)
    if factory is QwenSparseAttention:
        positions = position_embeddings(32, 4, global_args, dtype=hidden.dtype)
        global_args["position_embeddings"] = positions
        local_args["position_embeddings"] = tuple(t[:, section] for t in positions)

    layers = []
    expected, actual = hidden, part
    for i in range(1 if factory is QwenSparseAttention else 2):
        reference = factory(config=config, layer_idx=i, indexer_loss_coeff=coefficient)
        # KL is a local query mean. This harness SUMs gradients over equally sized
        # CP shards, while the reference injects one global mean.
        parallel = factory(config=config, context={"cp_size": mesh.size()}, layer_idx=i,
                           indexer_loss_coeff=coefficient / mesh.size(), overlap=overlap)
        parallel.cp_context = CPContext(mesh)
        parallel.load_state_dict(reference.state_dict())
        layers.append((reference, parallel))
        expected, _, *routes = reference(expected, **global_args)
        layer_input = actual
        actual, _, *local_routes = parallel(layer_input, **local_args)
        torch.testing.assert_close(actual, expected[:, section], rtol=1e-4, atol=1e-6)
        if factory is KPoolSparseAttention:
            # Native topk can permute equal scores when a full document contains extra
            # masked candidates. Check exact exported order against the same CP layout.
            baseline_config = copy(config)
            baseline_config.sparse_cp_exchange = "allgather"
            baseline = factory(config=baseline_config, context={"cp_size": mesh.size()}, layer_idx=i)
            baseline.load_state_dict(reference.state_dict())
            baseline.cp_context = CPContext(mesh)
            with torch.no_grad():
                _, _, golden = baseline(layer_input, **local_args)
            torch.testing.assert_close(local_routes[0], golden)
            torch.testing.assert_close(local_routes[0].sort().values, routes[0][:, section].sort().values)
            global_args["prev_topk_indices"], local_args["prev_topk_indices"] = routes[0], local_routes[0]
    expected.backward(grad)
    actual.backward(grad[:, section])
    torch.testing.assert_close(part.grad, hidden.grad[:, section], rtol=2e-4, atol=2e-6)
    for reference, parallel in layers:
        for name, parameter in parallel.named_parameters():
            target = reference.get_parameter(name).grad
            if target is None:
                assert parameter.grad is None, name
            else:
                dist.all_reduce(parameter.grad)
                torch.testing.assert_close(parameter.grad, target, rtol=2e-4, atol=2e-6, msg=name)


def test_sparse_prefix_gloo() -> None:
    """Compare full and sparse prefix paths with KL disabled and enabled."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    try:
        ops.set_backends(dict.fromkeys(("rope", "rms_norm", "pooled_indexer", "block_sparse_attention",
                                       "block_sparse_mla", "pooled_indexer_kl"), "native"))
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            for args in ((1, 0.0, False), (4, 0.0, True), (4, 0.1, False)):
                _case(factory, *args)
            for ends in ((8, 16, 24, 32), (32,)):
                _case(factory, 4, 0.0, True, ends)
            with pytest.raises(ValueError, match="rank order"):
                _case(factory, 4, 0.0, True, reverse=True)
    finally:
        dist.destroy_process_group()
