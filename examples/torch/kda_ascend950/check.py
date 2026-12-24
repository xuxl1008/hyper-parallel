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
"""Compare the optional local summary operator with the native FwdH pair on one 950."""
import argparse

import torch
import torch_npu  # noqa: F401
from local_maps import LocalMaps

from hyper_parallel.components.functional.kimi_delta_attention_ascendc import load_kda_native_ops
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kimi_delta_attention import ascendc_state_kda


def _check_maps(scan: LocalMaps, heads: int, tokens: int) -> None:
    ops = load_kda_native_ops()
    shape = (1, heads, tokens, 128)
    kg, weight, value = [torch.randn(shape, device="npu", dtype=torch.bfloat16) * 0.04 for _ in range(3)]
    gate = -torch.rand(shape, device="npu", dtype=torch.float32) * 0.04
    eye = torch.eye(128, device="npu").expand(1, heads, 128, 128).contiguous()
    actual = scan(kg, weight, value, gate)
    for result, u, initial in zip(actual, (value, torch.zeros_like(value)), (None, eye)):
        ref = ops.chunk_fwd_h(kg, weight, u, gk=gate, initial_state=initial, output_final_state=True, use_exp2=True)[2]
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, ref.reshape_as(result), rtol=0, atol=0)
    print(f"Both maps match for {heads} folded heads and {tokens} tokens")


def _check_gradients(scan: LocalMaps, heads: int, tokens: int, segments: int) -> None:
    shape = (1, tokens, heads, 128)
    inputs = [torch.randn(shape, device="npu", dtype=torch.bfloat16) * 0.1 for _ in range(4)]
    inputs += [torch.randn(shape[:-1], device="npu", dtype=torch.bfloat16) * 0.1,
               torch.zeros(heads, device="npu"), torch.full((heads * 128,), -10., device="npu")]
    for tensor in inputs:
        tensor.requires_grad_()
    grad = torch.randn_like(inputs[2]) * 0.01

    def _run(provider):
        output = ascendc_state_kda(*inputs[:5], a_log=inputs[5], dt_bias=inputs[6], state_cp=None, cp_mesh=None,
                                   local_state_mode="dual_cp_scan", local_segments=segments, segment_scan=provider)
        return (output.detach(), *torch.autograd.grad(output, inputs, grad))

    for result, ref in zip(_run(scan), _run(None)):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, ref, rtol=0, atol=0)
    print(f"Output and seven gradients match for H{heads} T{tokens} and {segments} segments")


def main() -> None:
    """Use one visible 950 device with the FLA-NPU KDA operators installed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(313)
    scan = LocalMaps(args.library)
    for heads, tokens in ((1, 64), (8, 192), (48, 512), (96, 2048), (192, 4096), (256, 128)):
        _check_maps(scan, heads, tokens)
    for segments in (2, 4, 8, 16):
        _check_gradients(scan, 12, 8192, segments)


if __name__ == "__main__":
    main()
