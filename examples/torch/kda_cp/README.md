# KDA document boundaries and local prefixes

These options apply to Ascend C KDA with `local_state_mode="single"`. Select the NPU,
initialize the process group, and call `layer.bind_parallel(...)` before binding the schedule.
Use the same settings on all participants. Bind once before the first forward.

## Sharded Direct RD across hosts

For a first comparison, use one state mesh spanning the entire HCCL world, eight consecutive
ranks per host, no Ulysses split, physical batch one, 96 heads and K=V=128. Construct the
layer with `state_cp_method="direct_rd"`. The following example assumes that global rank order
matches sequence order. It uses one local group per host and HCCL P2P across groups.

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

Direct RD posts the receive and send independently before waiting for their handles.
To opt into grouped submissions, pass `batch_p2p=True` on every rank when binding
Direct RD. Validate both directions with the production rank map, message shapes and
concurrent workloads before enabling it. A failed data check invalidates the run.
Switch transport only at synchronized setup, never on a single rank during a scan.

To check a flat group on the deployment stack, run the probe with the same rank
ordering and post-Ulysses head count. Add `--batch-p2p` to check batched requests.

```bash
torchrun --standalone --nproc-per-node=8 examples/torch/kda_cp/check_direct_rd.py --heads 96
```

For a pre-bound state group, call `check_direct_rd(layer.state_cp, heads)` from
the example once on every member after binding and before training. It checks both
directions on dense and pruned routes, including different send and receive widths.
The test requires at least two outer participants. It checks HCCL payloads,
leaving subgroup transposes and KDA arithmetic to the model's numerical tests.
Every member sees the group error count. A clean run covers only the tested
configuration and workload. Repeat after changing placement, stack or concurrency.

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

### Native P2P and AllGather

Pass the updated global offsets through the packed sequence runtime when sharding
the row. For example, take four ranks with 64 tokens each, two ranks per host and
document lengths `[32, 128, 32, 64]`. The second document spans ranks 0, 1 and 2.
Moving that document to the start aligns its end with the host boundary. It now
spans ranks 0 and 1. The two remaining 32-token documents fit together on rank 2.

The ordinary native `state_cp_method="p2p"` and `"allgather"` paths use these
boundaries directly. Neither requires a new group or a call to
`bind_document_exchange`. Keep the same method and packet count across the group.
The largest document span below counts consecutive state ranks after any
Ulysses exchange.

| Largest span | P2P | AllGather |
| --- | --- | --- |
| One rank | Skip state traffic | Skip the entire collective |
| Two ranks | Transfer only on connected edges | Gather one state per rank and read the adjacent entry |
| Three or more ranks | Relay each dependent packet in order | Gather full maps and merge the required prefix or suffix |

At a shard containing the end of A and the beginning of B, B starts from zero.
For multiple P2P head packets, submit every B packet before explicitly waiting
for A. Reverse the roles in backward. The receiver still waits before it reads
the A entry. Backend stream ordering can limit overlap. A one-packet run is a
useful control for a group with no interior relay.

When a collective is required, all ranks supply the same width, including a zero
row for a rank with no consumer. The narrower gather reduces transmitted columns.
Active producers still call the original summary operators. A slow collective
participant can still delay the entire group.

### Optional Direct RD routing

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

For a fixed packed run, call `layer.bind_document_exchange(policy="auto")` after
`bind_parallel`. This mode requires physical batch one and global packed offsets.

- For `state_cp_method="p2p"`, set `p2p_head_chunks` at layer construction. Start
  with one packet and compare four on long chains. The count cannot exceed the
  local heads after Ulysses. Prepare and the local scans use all those heads.
  The relay receives head slices directly into one FP32 entry, applies a
  through rank's transition to each ready slice, and posts its send before the
  next receive. Reset ranks can send their own exit independently.
- For `state_cp_method="allgather"`, keep one packet. With the default sparse
  transitions the group gathers one state per rank and sends a transition
  matrix only to consumers past an interior rank.

For optional packet selection, leave `p2p_head_chunks=1`. Calibrate offline on the
target mesh and pass the same table to each rank. The inputs below are paired
forward and backward timings in milliseconds. Each sample is the slowest rank in
one iteration. The numbers illustrate the API.

```python
from hyper_parallel.components.modules.attention.kimi_delta_attention.document_exchange import HeadPacketSchedule

samples = {
    2: {1: [42.1, 42.2, 42.1, 42.2], 2: [42.2, 42.3, 42.2, 42.2]},
    3: {1: [43.3, 43.2, 43.2, 43.3], 2: [42.8, 42.7, 42.8, 42.7]},
}
schedule = HeadPacketSchedule.calibrate(heads=96, tokens=8192, ranks=4, samples=samples)
layer.bind_document_exchange(packet_schedule=schedule)
```

Depth counts the maximum number of rank boundaries crossed by any one document.
All ranks compute it from the same global offsets. Calibration uses the lower
quartile of paired fractional savings, interpolating only between measurements
of the same packet counts. It prefers fewer packets within the configured margin.
Unbracketed depths and other local lengths use one packet. Recalibrate after
changing topology, local head count, backend, or summary schedule.

For an existing one-sided transport,
use `layer.bind_onesided_p2p(transport, summary_mode="scan", document_endpoints="auto")`
instead. Use the same mode and packet count on every rank.

For example, a shard that ends document A and starts B can post the receive for A,
evaluate the B suffix from zero, publish its last state, then consume A's entry.
Backward publishes the gradient of A's entry first. A shard entirely inside one
document must propagate the incoming state. The automatic cut policy can keep the
whole scan when extra launches are costly. Set the endpoint policy to `False` to
disable cuts, or `"three"` to isolate both boundary documents when possible.
This changes operation order and can change floating-point rounding.

### Optional SHMEM read transport for Ascend C KDA

Use a single-segment Ascend C P2P layer after `bind_parallel`. The layer keeps
`p2p_head_chunks=1`. A caller-owned arena splits the ready state into contiguous
head packets. This path uses remote reads. The CCU example above uses remote writes.
Neither changes the default HCCL path.

The optional CMake target builds the device code for Ascend 910B. Use the CANN
environment, the active Torch and torch-npu Python environment and a compatible
external SHMEM SDK. The local check used SHMEM
`d30702bb55d0c9ce028a241ea608ae38dbaebc8e` with the
[runtime symbol adaptation](https://github.com/mindspore-ai/hyper-parallel/blob/c110646fbfc1fcfaec2497e5b344ac81c5bb7b1e/hyper_parallel/core/multicore/shmem/_build/patches/cann_runtime_symbols.patch).
Build from the checkout root. Ordinary imports do not load the extension.

```bash
cmake -S hyper_parallel/core/context_parallel/onesided_native -B build/kda_onesided \
  -DPython3_EXECUTABLE="$(command -v python)" -DSHMEM_SDK="${SHMEM_SDK}"
cmake --build build/kda_onesided -j2
export PYTHONPATH="$PWD/build/kda_onesided:${PYTHONPATH:-}"
```

Set `SHMEM_UID_SESSION_ID` and `STATE_PULL_BOOTSTRAP` to two distinct, unused
SDK endpoints reachable by the state group. The endpoints must also differ from
the HCCL ports. Configure all members identically.

```python
import os

from hyper_parallel.core.context_parallel.onesided import StatePullArena

arena = StatePullArena(
    layer.state_mesh.get_group(),
    (1, layer.num_v_heads, 128, 128),  # Ulysses degree one
    packets=4,
    bootstrap_uri=os.environ["STATE_PULL_BOOTSTRAP"],
    batch_submission=True,
)
layer.bind_state_pull(arena, summary_mode="scan")
# Run packed forward, checkpoint replay and backward on the binding stream.
# Close collectively after all participating layers have finished.
arena.close()
```

- Use physical batch one and K=V=128. The tested configuration is one host,
  Ulysses degree one, with a chronological state mesh. Initialization checks
  adjacent peer accessibility. One process can own one SHMEM domain at a time.
- `summary_mode="scan"` requires global packed offsets. On independent document
  exits the compute stream waits for publication before launching its remaining
  large kernels. The incoming document waits on the relay stream at consumption.
  A continuous document still relays each incoming packet as soon as possible.
  A through rank saves an FP32 transition for backward. Scan arithmetic can
  change rounding relative to the dedicated summary operators.
- `summary_mode="native"` keeps dedicated summaries. In this mode only,
  `batch_reset=True` can submit the independent publication and the immediately
  needed read together. The option defaults to false. Benchmark the full core
  because reducing host work may have little effect on the slowest rank.
- Use the same directional call order across ranks, including isolated shards.
  Share the arena across sequential layers. Keep it alive through backward and
  call `close()` on every participant before destroying its process group.

### Guarded whole-document placement

For a single host with Ulysses degree one, run this in the CPU collator before
padding and splitting the row. Only independently supervised whole documents
may move. Preserve the inverse order if the caller needs the original sample order.

```python
from examples.torch.kda_cp.document_packing import plan_guarded_order
from examples.torch.kda_cp.packing import reorder_packed_window

lengths = batch["cu_seq_lens"].flatten().diff().tolist()
order = plan_guarded_order(lengths, tokens_per_rank=8192, ranks=8, eliminate_only=True)
if order != tuple(range(len(lengths))):
    batch = reorder_packed_window(batch, order)
```

Pad the unused suffix independently at physical rank cuts, then rebuild global
offsets. All layers use the same order. The planner protects the busiest rank's
fragment and 64-token chunk counts. With `eliminate_only=True`, accept a change
only when every edge disappears or when the last through rank disappears.
The latter removes the need for a transition scan. Without that filter the
planner can also shorten a longer chain or reduce the number of crossing edges.
Measure the effect on the complete workload, including other attention layers.

### Bounded placement before packing a CPU row

Use `BlockTextPacker` to reorder the document references of a **single preselected bin**
before concatenation. This opt-in example assumes a physical batch of one, Ulysses degree
one, equal state shards and the same number of consecutive state ranks on each host.
All CP ranks must consume the same global row and boundaries. Neither the DP assignment
nor the membership of a packing bin changes.

For a native batch sampler, use online metadata and set `config.metadata_mode=False`
and `config.repack_sequences=False`. The latter leaves splitting and packing to the
callbacks. The sampler and the loader keep their existing checkpoint contract.

```python
from examples.torch.kda_cp.block_packing import BlockTextPacker
from hyper_parallel.data.distributed import CausalAttentionCostModel, SampleMetadata, build_distributed_dataloader
from hyper_parallel.data.distributed.indexed_text import collate_indexed_text_sequences

def document_metadata(sample):
    return SampleMetadata(pack_tokens=sample["input_ids"].numel())


packer = BlockTextPacker(ranks=16, ranks_per_host=8, pad_token_id=0, block_size=128)
loader = build_distributed_dataloader(
    dataset, mesh, config, batch_sampler=batch_sampler, metadata_fn=document_metadata,
    split_fn=packer.split, pack_fn=packer.pack, collate_fn=collate_indexed_text_sequences,
    cost_model=CausalAttentionCostModel(),
)
```

Supply only one-dimensional CPU integer tensors `input_ids`, `labels` and `cu_seq_lens`.
Use a dedicated PAD ID and pre-shift labels within each document, with the last target
set to -100. The split callback strips an ignored suffix of that PAD ID. Ignored prompt
labels remain part of the document. After the one-time pack, the callback splits the
new padding suffix at every physical rank cut so that padding cannot extend a state chain.
For example, an end at token 7 in a 16-token row on four ranks adds boundaries 8, 12 and 16.

The planner considers the original and reversed search order inside disjoint blocks
of at most `block_size` documents (1–256). It tries exact fills at rank and host cuts.
Candidates must improve the block's placement score. The row's active edges, host
crossings, maximum span, transit ranks, sparse pairs and estimated flat Direct RD
traffic must stay within their original bounds. The two directions can have different
cross-host traffic because a message carrying a complete prefix omits its matrix.
The planner guards each direction separately, counting a square matrix as one state.
It also bounds peak boundary fragments, per-rank fragment counts and 64-token tiles,
including adjacent blocks and padding sharing a rank. These counts are estimates.
Measure end-to-end performance for the actual routing policy and model.

For a custom collator, `plan_block_order(lengths, tokens_per_rank=8192, ranks=16,
ranks_per_host=8)` returns indices for the real documents only. Preserve the inverse
permutation if the original order matters downstream. Keep the existing data path
for streaming continuations, strict ordering, additional aligned fields or any sample
whose supervision crosses a document boundary. Use the same packing settings on resume.
