# KDA document boundaries and local prefixes

These options apply to Ascend C KDA with `local_state_mode="single"`. Select the NPU,
initialize the process group, and call `layer.bind_parallel(...)` before binding the schedule.
Use the same settings on all participants. Bind once before the first forward.

## Sharded Direct RD across hosts

For a first comparison, use one state mesh spanning the entire HCCL world, eight consecutive
ranks per host, no Ulysses split, physical batch one, 96 heads and K=V=128. Construct the
layer with `state_cp_method="direct_rd"`. The following example assumes that global rank order
matches sequence order. It uses one local group per host and HCCL batch P2P across groups.

```python
import torch
import torch.distributed as dist

width = 8
assert dist.get_world_size() % width == 0
local_group = None
for first in range(0, dist.get_world_size(), width):
    ranks = list(range(first, first + width))
    group = dist.new_group(ranks=ranks, backend="hccl")
    if dist.get_rank() in ranks:
        local_group = group

# Create once per worker and share across layers. Keep it alive through backward.
compute_stream = torch.npu.Stream()
layer.bind_direct_rd(
    shard_group=local_group,
    document_routing=True,
    direct_endpoints="all_starts",
    summary_mode="scan",
    parallel_prefix=True,
    prefix_stream=compute_stream,
)
```

When the state mesh is a subset of the world, construct the ordered subgroups from the actual
state mesh ranks. Create all groups in the same global order. Use a width that is a power of two
and divides both the local head count and the state group size.

Each rank receives maps for its head shard. A map represents `x -> S + M @ x`. The local tree
combines consecutive maps in order, doubling the covered distance at each step. A document
starting inside a rank uses only the outgoing fragment's constant term. A document ending at
a rank boundary clears the next entry. Backward uses the same rules in reverse order. When the
block entry arrives, one batched operation resolves the entries for all positions. The second
local exchange returns each entry to its sequence owner.

### Compare the schedules

Keep weights, input tokens, gradients, document offsets and the summary mode fixed. In separate
runs compare these settings.

| Local schedule | `parallel_prefix` | `prefix_stream` |
| --- | --- | --- |
| Serial reference | `False` | `None` |
| Tree on the calling stream | `True` | `None` |
| Tree concurrent with outer RD | `True` | Shared compute stream |

Communication stays on the calling stream. At CP8 with width 8 there are no outer RD rounds.
Try CP16 and CP32 with width 8 for one and two dense outer rounds. Include a single long
document, packed documents crossing groups, and cuts inside ranks. `document_routing=True`
can select a flat route for short dependencies. Flat routes bypass the tree. Set it to
`False` to force the sharded comparison.

Compare outputs and gradients before timing. Check both ordinary and weak decay because
floating-point reassociation can change the result. Time forward and backward together,
report the slowest rank per iteration, and measure peak memory. The tree trades extra local
matrix products and temporary storage for a shorter dependency chain. It may cost more time
than the serial path. The default keeps native summaries and serial local composition.

## One-sided packet chain

For the [CCU example](../kda_ccu/README.md), use `state_cp_method="p2p"` and set
`p2p_head_chunks=4` on a compatible layer. Bind the caller-owned transport with
`layer.bind_onesided_p2p(transport, summary_mode="scan")`. Omit the keyword to keep native
summaries. Scan summaries reuse an FP32 transpose from forward, which costs 6 MiB for 96 heads
on an interior rank. The changed arithmetic can affect rounding.

When the incoming and outgoing documents differ, the chain posts its receive credit, sends
all independent packets, and then waits for the incoming fragment. A continuous document
still follows neighbor order. The example CCU bridge supports two to eight ranks on one UB
fabric. Use the HCCL Direct RD path above for the multi-host experiment.

## Experimental packed Ascend C scheduling

Use a complete CPU row of independent documents and equal chronological CP shards. Prepare
shifted labels and mask all cross-document targets first. Apply one deterministic order to
all token-aligned data before slicing the row. Retain the order to undo the permutation
for per-document evaluation. Avoid this transformation for continuations across windows,
padding documents or tasks that depend on the original sample order.

```python
from examples.torch.kda_cp.document_packing import plan_document_order
from examples.torch.kda_cp.packing import reorder_packed_window

lengths = batch["cu_seq_lens"].flatten().diff().tolist()
order = plan_document_order(lengths, tokens_per_rank=8192, ranks_per_host=8)
batch = reorder_packed_window(batch, order)
```

After binding an Ascend C layer with `state_cp_method="direct_rd"`, Ulysses degree one,
one packet and `local_state_mode="single"`, opt in once before training.

```python
layer.bind_direct_rd(document_routing=True, packed_host_size=8, shard_group=local_group)
```

Use the actual count of contiguous **state ranks** per host in both calls. Supply an
existing ordered intra-host subgroup or omit `shard_group` for flat RD. Use the same
global offsets on every rank. All ranks choose the same protocol per window. Local
documents bypass state communication. Short chains can use neighbor exchange or a
single-host state gather with sparse transitions. Longer chains retain Direct RD.
Dense calls retain the configured RD path. Reordering and automatic routing can be
enabled independently. Measure planning cost in the loader, maximum rank time, peak
memory and reordered output and gradient accuracy on the target data.

### Explicit protocols and endpoint scheduling

For a fixed packed run, bind a one-packet `"p2p"` or `"allgather"` layer and call
`layer.bind_document_exchange(policy="auto")`. The former uses matched neighbor
receives and sends. The latter gathers one state per rank and sends a transition
matrix only to consumers past an interior rank. The fixed mode requires batch
one with global packed offsets on every call. For an existing one-sided transport,
use `layer.bind_onesided_p2p(transport, summary_mode="scan", document_endpoints="auto")`
instead. Use the same mode and packet count on every rank.

For example, a shard that ends document A and starts B can post the receive for A,
evaluate the B suffix from zero, publish its last state, then consume A's entry.
Backward publishes the gradient of A's entry first. A shard entirely inside one
document must propagate the incoming state. The automatic cut policy can keep the
whole scan when extra launches are costly. Set the endpoint policy to `False` to
disable cuts, or `"three"` to isolate both boundary documents when possible.
This changes operation order and can change floating-point rounding.
