# KDA Dual CP segment summaries on Ascend 950

This experimental example plugs into the Python `dual_cp_scan` schedule from
[#25](https://github.com/xuxl1008/hyper-parallel/pull/25).
It changes how each local segment produces its affine map
`H_out = S + M @ H_in`. Segment order, inter-rank exchange, the reverse scan
and replay stay in Python. The default path still calls FwdH twice.

## Build and check

Use a trusted local checkout of
[FLA-NPU](https://github.com/flashserve/flash-linear-attention-npu/tree/b93d175d026eb74c69b1a2ff22f55f1bcd2aa588)
at `b93d175d026eb74c69b1a2ff22f55f1bcd2aa588` and the include directory of
[CATLASS](https://gitcode.com/cann/catlass) at `41bf90da655bba3c66d0acd7e00abe33960ecfd6`.
Install the normal FLA-NPU KDA operators for the reference, backward and replay.
Run from a HyperParallel editable installation with one idle 950 selected.

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
example=examples/torch/kda_ascend950
out="$PWD/build/local-maps"
mkdir -p "$PWD/build"
bash "$example/build.sh" /path/to/flash-linear-attention-npu /path/to/catlass/include "$out"
python "$example/check.py" "$out/libkda_local_maps.so"
```

Pass a new output directory each time. The build checks the five leaf headers,
patches a private copy, and compiles for dav-3510. It leaves both upstream
trees untouched. Keep [FLA-NPU-LICENSE.txt](FLA-NPU-LICENSE.txt) with the
binary. Only load libraries you built and trust.

## Select per layer

Configure the CP layer with `backend="ascendc"`, `state_cp_method="direct_rd"`,
`local_state_mode="dual_cp_scan"` and `local_segments` set to 2, 4, 8 or 16.
Set up the mesh and Direct RD as usual, then bind once on each worker.

```python
from examples.torch.kda_ascend950.local_maps import LocalMaps

layer.bind_segment_scan(LocalMaps("build/local-maps/libkda_local_maps.so"))
```

Call `layer.bind_segment_scan(None)` to restore the Python schedule between
steps. Keep the binding and library alive until training work has completed.
A direct caller can pass the same object as `segment_scan` to `ascendc_state_kda`.

## Scope and costs

- Eager mode, one dense document, batch one, 128-wide heads, chunk size 64.
  The folded key, W and U tensors are contiguous BF16 in
  `[1, local_heads * segments, tokens_per_segment, 128]` order.
  The cumulative log2 gate has the same shape in FP32. All inputs must be
  32-byte aligned and on the current NPU. The caller owns stream dependencies.
- Use at most 256 folded heads and 64 to 65536 tokens per segment in multiples
  of 64. The operator checks the contract before launching. Packed sequences,
  graph capture and training on other devices are outside this example.
- One mixed Cube/Vector launch still executes two recurrences. The first
  starts from zero with U, the second from the identity with zero U supplied
  in vector registers. The kernel suppresses token-wise V writes and uses two
  alternating BF16 state slots per head per pass. It returns two FP32 maps in
  head-major segment order and uses 44 MiB of additional workspace.
- The checker compares both maps, KDA output and seven gradients against the
  existing segmented implementation. Changing the segment count can change
  floating-point rounding. Benchmark the entire forward and backward for
  each deployment, including the unchanged Ulysses transfers.
