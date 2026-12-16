# KDA with a caller-owned Ascend 950 CCU transport

The optional bridge in this directory targets two to eight ranks on one UB fabric with CTP links.
It uses a remote write, receive credit and completion notification on one ordered NPU stream.
It does not use SHMEM or select an inter-server transport. Standard Direct RD uses HCCL batch P2P
until a provider is explicitly bound.

## Build and launch

Use a matching CANN installation, torch, torch_npu and compiler. The example was exercised
on Ascend 950DT with Python 3.11, CANN 9.2.0 and torch/torch_npu 2.13.
From the repository root run

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
PYTHON=python3 bash examples/torch/kda_ccu/build.sh /tmp/kda-ccu
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
```

Export the variable before starting the distributed workers. The build targets `dav-3510`.
Only load a trusted local build. An unsupported link topology or missing graph layer can prevent
channel acquisition. The environment variable alone does not switch the KDA protocol.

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
collectively before destroying the group. Concurrent streams and inter-server CCU are outside
this example's scope.

## Source and license

`transport.asc` adapts the asc-comm CCU transfer example at revision `415391f4`,
`examples/ccu/ccu_direct/10_ccu_transfer`. Its original notice and [license](LICENSE)
are retained alongside the adapted source.
