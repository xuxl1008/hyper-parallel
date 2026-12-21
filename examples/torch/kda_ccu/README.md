# KDA with a caller-owned Ascend 950 CCU transport

The optional bridge in this directory targets two to eight ranks on one UB fabric with CTP links.
It uses remote writes, receive credit and completion notifications. Application calls use one bound stream.
It does not use SHMEM or select an inter-server transport. Standard Direct RD uses HCCL batch P2P
until a provider is explicitly bound.

## Build and launch

Build with CANN and its compiler. At runtime use a matching torch and torch_npu installation. The example was exercised
on Ascend 950DT with Python 3.11, CANN 9.2.0 and torch/torch_npu 2.13.
From the repository root run

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
bash examples/torch/kda_ccu/build.sh /tmp/kda-ccu
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
```

Export the variable before starting the distributed workers. The build targets `dav-3510`.
Only load a trusted local build. An unsupported link topology or missing graph layer can prevent
channel acquisition. The environment variable alone does not switch the KDA protocol.

### Optional torch_npu stream lookup

For a comparison with the original main-stream lookup, build a separate library using the Python
environment that supplies the runtime torch and torch_npu packages.

```bash
KDA_CCU_TORCH_STREAM=1 PYTHON="$(command -v python3)" bash examples/torch/kda_ccu/build.sh /tmp/kda-ccu-torch
```

Pass `/tmp/kda-ccu-torch/libkda_ccu.so` to the same constructor on all ranks. The loader detects
`drained_stream` and calls `getCurrentNPUStream().stream(true)` for each main-stream launch.
The auxiliary stream still supplies its own explicit handle. Both builds support the same packet
and channel policies. The default build uses the Python stream handle and does not link libtorch.
Use the matching C++ ABI and rebuild the optional variant when changing the PyTorch environment.

## Bind one provider

Select the NPU for the local worker and initialize the distributed job first. All processes
create the Gloo control group in the same order. This example uses one eight-rank job and
chronological state ranks. Use the [KDA guide](../../../docs/guide/kda_context_parallel.md)
to construct `source` and the CP `binding` in your training integration.

```python
import torch.distributed as dist
from hyper_parallel.components.modules import KimiDeltaAttention
from hyper_parallel.components.modules.attention.kimi_delta_attention.ccu_transport import KDACcuTransport

control = dist.new_group(backend="gloo")
transport = KDACcuTransport(control, "/tmp/kda-ccu/libkda_ccu.so")
try:
    layer = KimiDeltaAttention(
        module=source, context={"cp_size": 8}, backend="ascendc",
        state_cp_method="p2p", p2p_head_chunks=4,
    )
    layer.bind_parallel(binding)
    layer.bind_onesided_p2p(transport)
    # Run the training loop, including checkpoint replays and the last backward, here.
finally:
    transport.close()
```

For Direct RD, construct the layer with `state_cp_method="direct_rd"` and omit
`p2p_head_chunks`. After `bind_parallel`, use the following binding in place of
`bind_onesided_p2p`.

```python
layer.bind_direct_rd(transport, early=True, direct_endpoints="all_starts")
```

The packet chain requires batch one and one to eight equal packets dividing the local head count.
The RD example posts receives early and lets eligible document origins send the computed state.
Leave `direct_endpoints` disabled for ordinary RD. Use the same control group, compatible layout,
rank order, packet count and stream on every participant. Bind once before the first forward.
Share one provider per process across layers. All ranks must finish training and close it
collectively before destroying the group. Concurrent callers and inter-server CCU are outside
this example's scope.

## Experimental scheduling options

The new CANN bridge takes explicit streams and builds without PyTorch C++ libraries.
Older binaries still work for the default single-channel schedule. Rebuild before using either option.
Construct one provider per process and use identical settings across the control group.

```python
transport = KDACcuTransport(
    control, "/tmp/kda-ccu/libkda_ccu.so",
    async_send=True,
    dual_threshold_bytes=8 * 1024 * 1024,
    first_quarters=3,
)
```

- `async_send=True` lets a middle rank launch an updated packet on the helper stream. The main stream can
  wait for and compute the next packet. The provider retains every submitted tensor and joins the helper
  before leaving the chain scan. Sources, resets and single-packet transfers stay inline.
- A positive `dual_threshold_bytes` requests one CTP link on each of two IO dies per peer. Both endpoints
  select the channel count from the size of one packet. A 6 MiB receive buffer with four packets counts
  as 1.5 MiB per packet. Each early Direct RD receive tracks its own channel count. Smaller packets and
  packets with a byte count indivisible by 128 use channel zero.
- A split write uses both streams, joins immediately and requires both ready bits before data consumption.
  Channel zero gets `first_quarters / 4` of the bytes, with 1, 2 and 3 supported. The example selects 3:1
  for a 12 MiB map and one channel for a 6 MiB state. This is a size policy with a configured weight.
  Measure your topology before selecting a ratio. The provider does not query live QP congestion.
- Defaults are `async_send=False` and `dual_threshold_bytes=None`. Measure full forward and backward on
  the target document distribution. Additional stream dependencies can increase latency per hop.
  Use single-channel mode when two CTP paths per peer are unavailable.

## Source and license

`transport.asc` adapts the asc-comm CCU transfer example at revision `415391f4`,
`examples/ccu/ccu_direct/10_ccu_transfer`. Its original notice and [license](LICENSE)
are retained alongside the adapted source.
