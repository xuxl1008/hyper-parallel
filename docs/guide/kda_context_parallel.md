# KDA Context Parallelism Guide

**English** | [简体中文](kda_context_parallel.zh.md)

Kimi Delta Attention (KDA) connects adjacent sequence segments through recurrent states. This guide covers KDA P2P, AllGather (AG),
Ulysses, and their combinations for Kimi K3 KDA layers and the library's `KimiDeltaAttention` module.

KDA AG gathers state summaries and transition matrices, not entire K/V sequences. Before model invocation, partition the input into contiguous sequence slices across
CP ranks, keeping CP mesh rank order consistent with global token order.
Hybrid partitioning and AG also require this logical order to match the communication group's actual rank order; noncontiguous ascending rank groups are supported.

## Parallel Methods

Let total CP size be `P`, Ulysses size `U`, state CP size `R = P / U`, and within-group AG size `g`.

| Method | Execution | Considerations |
|------|----------|----------|
| P2P | Each rank computes local summaries and passes boundary states in sequence order; backward passes boundary gradients in reverse order. | Small communication workspace; dependency chains grow with state CP size. |
| AG | Each rank gathers state summaries and transition matrices, then fused operators merge the required prefixes or backward suffixes. | Removes rank-by-rank communication dependencies; temporary gather buffers grow with state CP size. |
| RD | Compose summaries in order at distances 1, 2, 4, and so on; Triton backward reuses forward transitions, while Ascend C backward scans native G/N. | Long contiguous documents have logarithmic dependency stages; TND uses actual resets to remove communication, production, and caching without consumers. |
| Ulysses | AllToAll converts sequence shards to head shards, then restores sequence shards after computation. | Reduces heads per rank; head counts must be divisible by U. |
| Ulysses + P2P / AG | Exchange sequence and head dimensions within Ulysses groups, then run P2P or AG within state CP groups. | Head partitioning reduces state communication and state CP group size. |
| AG + P2P | Run AG within consecutive groups of g state ranks. The last rank of each group forms a P2P chain, then broadcasts the input boundary within its group. | Bounds temporary AG buffers by group width g while retaining serial inter-group dependencies. |
| Ulysses + AG + P2P | Apply Ulysses first, then within-group AG and inter-group P2P over R state ranks. | Tune head partitioning, gather buffers, and inter-group chain length together. |

For within-group AG + inter-group P2P, forward first gathers S/M. After receiving the previous group's boundary, the group owner applies local summaries in order and sends the result to the next group.
Each rank reconstructs its input state from the broadcast group-entry state. Triton backward gathers G/M; Ascend C backward gathers native G/N, traversing groups and ranks in reverse order.
The inter-group chain has `R/g` owners, but each owner still applies its group's summaries sequentially; fewer communication hops do not directly imply less computation.

## Configuration Entry Point

Select the complete KDA module family in training `plan_overrides`:

```yaml
plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.KimiDeltaAttention
        backend: triton
        conv_backend: eager
        state_cp_method: grouped_allgather_p2p
        ulysses_degree: 2
        allgather_group_size: 2
```

`replace.kind: module` replaces the whole module. Match actual KDA module FQNs without a `.forward` suffix.
CP1 selects the local member; CP>1 selects the CP member. Remove legacy CP method wrappers from this target.
See [module families](linear_attention_module_families.md) for ownership, TND layout and migration details.

With CP8, this example creates U2, state CP4, within-group AG2, and a two-owner P2P chain.
Total CP size comes from the training parallel configuration. `state_cp_method` selects only the state CP method; the full strategy also depends on
`ulysses_degree` and `allgather_group_size`. For example, `state_cp_method: p2p` with `ulysses_degree: 2`
means Ulysses + P2P. The family defaults `chunk_size` to 64; fused backends require 64, while eager accepts other positive sizes.

| Parameter | Default | Meaning and constraints |
|------|--------|------------|
| `backend` | `eager` | Local KDA backend. Local and pure-U execution support `eager`; P2P, AG, sparse AllToAllV, grouped AG, RD, and their Ulysses combinations support `triton` and `ascendc`. |
| `state_cp_method` | `p2p` | Choose `p2p`, `allgather`, `alltoallv`, `grouped_allgather_p2p`, `recursive_doubling`, or `direct_rd`. |
| `overlap_ulysses` | `false` | Overlap the five input exchanges and their inverses with independent branches for explicit U greater than one. |
| `p2p_head_chunks` | `1` | Ascend C state P2P only: relay H/dH in this many head packets. Prepare and S/M/G/N production retain the full local head count. Packet count must not exceed heads after TP/Ulysses; uneven head partitions are allowed. |
| `ulysses_degree` | `1` | U, a positive integer dividing CP size; both query/key and value head counts must be divisible by U. |
| `allgather_group_size` | `1` | g, the number of state ranks per within-group AllGather, which must divide R. Used only for `grouped_allgather_p2p`; pure `allgather` gathers the full R group automatically and leaves this at 1. |

Common CP8 combinations:

| Method | `state_cp_method` | `ulysses_degree` | `allgather_group_size` |
|------|---------------------|------------------|--------------|
| P2P | `p2p` | 1 | 1 |
| AG | `allgather` | 1 | 1 |
| Sparse TND summary collection | `alltoallv` | 1 | 1 |
| Ulysses + P2P | `p2p` | 2 | 1 |
| Ulysses + AG | `allgather` | 2 | 1 |
| RD | `recursive_doubling` | 1 | 1 |
| Ulysses + RD | `recursive_doubling` | 2 | 1 |
| AG + P2P | `grouped_allgather_p2p` | 1 | 2 |
| Ulysses + AG + P2P | `grouped_allgather_p2p` | 2 | 2 |
| Pure Ulysses | `p2p` | 8 | 1 |

With `U=1`, Ulysses is skipped. With `U=P`, state CP size is 1 and only local KDA runs.
The grouped protocol reduces to P2P at `g=1` and to AG at `g=R`.
Legacy wrappers have been removed. Migrate their configuration to the complete module family.
Choose convolution independently with `conv_backend`, and use `input_layout: TH` for flat packed tokens.
`ulysses_degree: null` selects pure-U scheduling with convolution after head exchange; integer `U=P` preserves pre-exchange halo/convolution.

## Experimental scheduling

With Ascend C, `state_cp_method="direct_rd"` computes the exclusive prefix directly and avoids the final neighbor
shift. Forward and backward use mirrored document order. The leading and trailing documents determine incoming
and outgoing edges independently. A packet covering the document start only needs its state. The default transport
uses the existing HCCL group and supports `reuse_cp_state_on_recompute=True`. Reordering products may change rounding.

Optionally call `layer.bind_direct_rd(transport, early=True, shard_group=group)` after parallel binding and before
the first forward. Keep these caller-owned resources alive through the last backward. The provider implements
`validate/post/send/wait` with global ranks and guarantees stream ordering and visibility. Early publication offers
receive buffers before local computation and can help with skewed documents. Use matching schedules on every rank.
Without a provider, batch P2P is used and early publication is unavailable. An optional shard group must form a
contiguous block in state rank order. Its width must be a power of two dividing both group size and local value
heads. Sharding supports batch-one dense inputs and packed documents on contiguous equal-length ranks.
Each group plans the incoming head and outgoing tail documents independently. Within a group, reset at document
boundaries and use only the tail state after a reset inside a rank. Groups without any cross-rank dependencies
skip both local exchanges. Every member of an active group participates, including ranks without a consumer.
For short documents, omit the shard group to use pruned Direct RD. Local two-segment modes still require dense input.

With `local_state_mode="single"`, an opt-in configuration is
`layer.bind_direct_rd(shard_group=group, document_routing=True, direct_endpoints=True)`.
Both switches default to false and can be set independently. With `document_routing`, a single document keeps
the configured width. A packed call uses sharding only if a document spans at least three ranks and crosses
a group boundary. Otherwise it runs pruned RD on the original state group. All ranks must supply the same
global offsets. This rule uses precreated groups, preserves token order and does no timing-based selection.

Let D count the state ranks spanned by one document. Flat Direct RD computes each rank's exclusive
entry over distances 1, 2, 4 and so on, in at most ⌈log₂ D⌉ rounds. D=1 needs no transfer. D=2 needs
one A-to-B transfer in forward and one B-to-A transfer in backward. Ulysses and local sharding have
separate communication costs.

With `direct_endpoints`, a flat batch-one sender with exactly one state-only edge and no incoming dependency
uses the local scan's final state or initial gradient, skipping the separate S/M or G/N computation.
Each direction is checked independently. A rank receiving one document and sending another still computes
its summary. Rounding may change. The backward zero initial state scales with the local fragment count.
A checkpoint cache hit still skips the forward exchange and preserves the regular backward communication.

For an isolated pair, A starts with zero state. Its `H_out = S + M H_in` equals the final state of
the local scan. Send the last FwdH state and reuse the same local scan outputs. B starts backward with a
zero terminal gradient, so the first entry gradient from Dhu can be sent directly to A. With 96 heads
and 128 × 128 FP32 states this still sends 6 MiB per direction. A rank also receiving another document
in the same direction keeps the normal summary path even when D=2.

With `direct_endpoints="all_starts"`, an origin may reuse one H at several doubling distances if it has
no incoming dependency and every send needs only the state. Backward mirrors this rule for dH.
Interior ranks typically still need M or N. For a document crossing eight ranks, Direct RD computes
the entry at distances 1, 2 and 4. The last round carries only states. Direct RD eliminates the final
neighbor shift. Reusing the native exit does not change that round count.

The first forward in a HyperParallel checkpoint saves a copy of the external entry after the exchange.
A zero entry can be recorded as absent. A matching replay bypasses S/M and the forward state exchange
while still computing preparation, the local scan and output. G/N still depends on the upstream gradient.
The cache belongs to that checkpoint invocation and is never shared across microbatches or updates.

When independent documents may be reordered, use the [packing example](../../examples/torch/kda_cp/packing.py)
on complete CPU rows before `TextParallelBatch`. Keep token IDs, shifted targets, positions and masks aligned.
Rebuild global `cu_seq_lens` and use the same permutation at each source. RD pruning alone preserves input order.
The [Ascend 950 CCU example](../../examples/torch/kda_ccu/README.md) shows both a packet chain and Direct RD.

For explicit `ulysses_degree` greater than one, set `overlap_ulysses=True` to launch Q, K, V, gate and beta
exchanges as each branch becomes ready. Dense training waits after the output gate and launches the inverse
transfers in reverse order. This requires full first-order backward. Partial gradient requests that prune a branch
are unsupported. Packed calls retain their existing schedule. The implicit post-exchange convolution path with
`ulysses_degree=None` is incompatible with this option.

### Optional local state and convolution schedules

For an eight-rank chronological state group, reuse its existing process group for summary head sharding.
For a larger state mesh, bind the corresponding contiguous eight-rank subgroup in the same order on each rank.
RD connects the subgroups.

```python
from hyper_parallel.components.modules import KimiDeltaAttention

layer = KimiDeltaAttention(
    module=source, context={"cp_size": 8}, backend="ascendc",
    state_cp_method="direct_rd", local_state_mode="split_backward",
    reuse_cp_state_on_recompute=True,
    fused_output_gate=True, optimize_conv_halo=True,
)
layer.bind_parallel(binding)
layer.bind_direct_rd(shard_group=layer.state_mesh.get_group())
```

| `local_state_mode` | Schedule | Maximum extra states per rank with checkpoint entry reuse |
|---|---|---|
| `single` (default) | One continuous local window | One |
| `split_backward` | Split only G/N production, compose in reverse order and keep a single forward and Dhu | One |
| `two_segments` | Split both directions and preserve the state across the midpoint | One, recompute the first summary on replay |
| `two_segments` with `cache_segment_boundary=True` | Reuse both initial states on replay | Two |
| `dual_cp` | Split locally after Ulysses with K equal windows and true boundary dependencies | One, or K with boundary caching |
| `dual_cp_scan` | Reuse the K forward transitions in reverse | Same entries as `dual_cp`, plus K FP32 transitions |

One FP32 entry occupies `4 × H_local × 128 × 128` bytes. Entry reuse applies within a HyperParallel checkpoint
scope and saves no projected activations. Splitting requires Ascend C direct RD and a dense B=1 sequence.
Use `single` for packed documents. The default split has K=2. With `dual_cp` or `dual_cp_scan`, set
`local_segments` to 2, 4, 8 or 16. After Ulysses, T must be divisible by 64 × K and H_local × K must not exceed 256.
Pairwise composition produces one rank summary. The returned entry seeds a local scan that supplies all window
boundaries. Backward composes in reverse order. Splitting can change rounding. Compact replay rebuilds the
first K−1 local summaries for `dual_cp`. Pure Ulysses can use local splitting without creating another state group.
For example, CP8 with `ulysses_degree=2, overlap_ulysses=True, local_state_mode="dual_cp", local_segments=4`
uses a state group of four ranks.

For the optional `local_state_mode="dual_cp_scan"`, leave the rank-level binding at its defaults
(`summary_mode="native"`, `direct_endpoints=False`). Each window uses FwdH with zero entry to obtain S,
then FwdH with zero prepared U and identity entry to obtain M. A zero-terminal Dhu obtains G. The reverse
scan uses the saved M transpose in reverse window order. A compact replay repeats the S pass only.
Caching all window entries skips both passes on replay. The retained transitions occupy
`4 × K × H_local × 128 × 128` bytes per rank, independent of token count at fixed K.
For example, CP8 with `ulysses_degree=8`, H96 and 8192 tokens per original rank uses H12 locally.
At K=16 the scan operates on 192 logical heads and 4096 tokens and retains 12 MiB of transitions.
Measure speed and gradient tolerances on your shape. Already saturated heads may see no speedup.

`fused_output_gate=True` selects FLA Triton-Ascend per-head RMSNorm with a sigmoid gate and the source weight
and epsilon. KimiRMSNormGated and existing sigmoid FLA FusedRMSNormGated modules are supported.
`optimize_conv_halo=True` applies gradients only at the affected boundaries for pre-exchange Ascend C
convolutions. It supports dense and packed first-order training and requires `overlap_ulysses=False`.
Both flags default to false.

Set `conv_backend="ascendc_triton_bwd"` to keep the Ascend C ShortConv forward and use FLA Triton Ascend
for the joint SiLU and convolution backward. It reuses the preactivation saved by the native forward.
This experimental setting keeps the KDA core and halo schedule unchanged and supports `optimize_conv_halo=True`.
Training requires the private FLA `triton_ascend._launch_bwd_coregrid` interface with `y_linear` (tested with
an FLA 0.6.0 build on Ascend 950). An incompatible interface raises an error on backward. Use
`conv_backend="ascendc"` to keep the native backward. Check gradient tolerances for your workload because
the two kernels may round differently.

## Input and Mesh Constraints

- The current fused AG path targets BF16 training on Ascend, with key/value head dimensions of 128 and a lower-bounded gate.
- Each CP rank has the same local sequence length. Fused operators use 64-token chunks; the final chunk of a fixed-length sequence or TND document fragment may be partial.
- Use a 1-D CP mesh with ascending ranks matching sequence order. A CP submesh of a root mesh, such as DP×CP, is supported;
  CP need not equal WORLD, and subgroup global ranks need not be contiguous.
- Hybrid methods must retain the association between the CP submesh and root mesh to create subgroups consistently. Arbitrary rank permutations are unsupported.
  The final root mesh used for splitting must cover WORLD; retaining only a local root is insufficient for safely creating all sibling groups.
- ShortConv exchanges halos between neighbors in the original CP sequence before Ulysses, keeping convolution boundaries independent of head rearrangement.
- For packed/TND inputs with contiguous equal-length shards, see [TND Context Parallelism](linear_attention_tnd_cp.md). Inference caches are unsupported. TP/SP composition uses the [module-family layouts](linear_attention_module_families.md). CP does not reduce parameter gradients;
  training still requires the framework's corresponding data parallelism and gradient management configuration.

## Memory and Selection Guidance

S is the local output state from a zero initial state, M is the local segment's state transition matrix, and G is the backward gradient summary from a zero boundary.
Triton AG and grouped AG retain only one local M per in-flight call, gathering G and that M again during backward.
Forward-gathered S/M is not cached across forward and backward. Fused state merging changes execution only, not local KDA S/M/G arithmetic.

For `B=1, H=96, K=V=128`, one FP32 state occupies 6 MiB. Without Ulysses, packed S/M occupies
12 MiB. Pure AG receive buffers scale with R; grouped AG receive buffers scale with g. Ulysses reduces each state's head count
to `1/U` of the original. These figures describe state buffers, not total layer activation memory or peak training memory.

Consider head divisibility, state communication chain length, and temporary gather buffers together. AG is an option when memory is sufficient and state CP is small.
Use grouped AG + P2P to bound gather size; when head counts allow, add Ulysses first to reduce state CP size.
Different combinations change floating-point operation order and do not guarantee bitwise equality with single-device recurrence. Choose the training scale according to model-specific numerical requirements.

## Local Operators and Numerical Scope

The Triton path reuses FLA prepare, h, dAv, dhu, and local gradient operators; custom summaries output only states needed for communication.
The currently validated FLA release is `v0.6.0` (`413ad2c655ece57b94bc9ddc51fdbd43cf09d984`). Passing the minimum-version check does not imply all later versions have been validated.
S follows Ascend FLA h's FP32 state and residual feedback, corresponding to the final h state from zero initialization. G preserves Ascend FLA dhu's
order of scaling before conversion to matrix-input dtype and its two K64 groups' addition/subtraction structure, matching dhu's output-state gradient with zero terminal gradient.

M follows the FLA CP formulation, first constructing each chunk's explicit transition matrix, then multiplying the chain in FP32 without BF16 conversion during feedback.
Each program carries its FP32 transition through the chunk loop and writes its final output once, avoiding explicit global-memory feedback after every chunk. The compiler may still allocate temporary workspace,
so local M cache size is not the operator's peak runtime memory. Backward reuses the transpose of forward's local M;
generic FLA CP instead regenerates transition matrices during backward. The real-number formulas are equivalent, but floating-point multiplication order and recomputed inputs may differ.

S/G parity is measured against Ascend's local h/dhu; rounding in generic FLA CP summaries is not identical. Zero-state parity also does not imply
bitwise equality between full CP and native nonzero-state recurrence: native dhu includes BF16 rounding dependent on the input-state gradient, while affine communication propagates gradients through G
and the transpose of M. Different CP merge orders also change rounding. Recheck parity whenever the FLA implementation changes.

For pure P2P with a zero initial state, the first state rank does not generate or save M when no downstream consumer needs it. AG and grouped AG retain
local M on every rank. Each invocation owns its state cache independently to support multiple in-flight forwards, reverse-order backwards, and checkpoint recomputation.

## Recursive Doubling and TND

`state_cp_method: recursive_doubling` propagates state summaries through ordered recursive doubling and computes backward state gradients using transitions cached during forward.
It composes with `ulysses_degree`, with `allgather_group_size` fixed at 1; it does not use intragroup AllGather.
This option reuses the same Triton local operators and supports dense inputs and the linked
[TND contiguous sharding](linear_attention_tnd_cp.md). Actual resets use zero effective transitions and do not propagate state across documents.
The TND entry therefore prunes sends/receives, summary production, and caches that have no consumers, without extra configuration or changes to existing process groups.

Planning reads only actual document boundaries on CPU. Each rank locates the rank interval covered by its final document and retains doubling rounds
and adjacent entry handoffs with consumers in that interval. Backward reverses the same plan. Without consumers, no summaries or full zero-state placeholders are allocated.
Receiving for the first document and sending for the final document are evaluated separately, so an internal reset does not remove a still-required first-document entry.

Calls across multiple layers should reuse one `PackedSequenceInfo`: its interval/Ulysses views share an immutable document snapshot validated once,
and RD reuses plans for that snapshot in a bounded CPU cache. The existing Kimi runtime adapter constructs this object once per batch.
For manual calls, reuse it as follows. Each new batch needs its own metadata; do not mutate indices already passed to backward.

```python
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo

info = PackedSequenceInfo(global_offsets, cp_rank * local_tokens, (cp_rank + 1) * local_tokens)
for layer in local_layers:
    local_hidden = layer(local_hidden, packed_sequence_info=info)
```

Passing raw `cu_seq_lens` to every layer remains correct but rebuilds the snapshot and loses the benefit of reusing metadata within a batch.
Sharing CPU plans does not share communication buffers or backward-state caches, which remain isolated per call.

Communication and caches are isolated per call, supporting validated paths for reverse-order backward and non-reentrant checkpointing. Triton RD transition caches grow with the number of rounds;
AG's single-local-M retention rule cannot be used to estimate RD. Graph capture, empty ranks, and unequal-length ranks are currently unsupported. TP/SP uses the module-family layouts above.
All low-level communication uses the public `torch.distributed.batch_isend_irecv`, leaving internal implementation selection to the backend.
The framework does not switch private coalescing APIs by version or device model. Protocol qualification and full-layer training qualification must be assessed separately;
logarithmic round counts do not guarantee performance at arbitrary CP sizes.

## Ascend C Ulysses Backend

Pure Ulysses can select `backend: ascendc` for fla-npu local attention.
Choose ShortConv independently with `conv_backend`; the example below uses Ascend C for both.
For dependencies and public operator interfaces, see the [functional documentation](../../hyper_parallel/components/functional/README.md#linear-attention-backends).

```yaml
plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.KimiDeltaAttention
        ulysses_degree: 8
        state_cp_method: p2p
        backend: ascendc
        conv_backend: ascendc
```

When `ulysses_degree` equals the CP mesh size, the state communication group has size 1 and only Ulysses AllToAll runs.
The Ascend C backend also supports state P2P, AG, grouped AG, and RD described below.

Inputs retain raw Q/K, gate, and beta logits. Prepare handles Q/K normalization and the gate/beta forward operations.
Backward uses saved normalization intermediates. Beta sigmoid backward uses Torch's `aten.sigmoid_backward` with the FP32 effective beta saved by Prepare;
native beta backward stays disabled, so the sigmoid chain rule is applied once without a device-name branch or an FLA beta helper.
Prepare uses BSND inputs directly. Its stage outputs retain their native head-major layout; backward converts the saved BSND V only when needed.
Forward retains normalized Q/K and their auxiliaries, V/gate, effective beta, Aqk/Akk, and the actual FP32 entry state.
It releases gk/W/U/qg/kg and h/v_new after forward. Backward rebuilds WY with `chunk_kda_bwd_recompute`,
then h/v_new with `chunk_fwd_h` from the saved entry; neither step communicates states.
This default save/rebuild structure matches Triton, without requiring bitwise equality across backends.
An outer checkpoint covering the whole CP module normally replays forward communication.
For Triton and native state protocols, `reuse_cp_state_on_recompute: true` can retain the actual entry state and skip state-protocol replay;
Triton also retains the forward transfers required by its backward (including active per-round RD transfers).
see the [checkpoint entry-cache contract](linear_attention_module_families.md).

TND calls pass global document offsets; after Ulysses exchange, local operators execute using complete document boundaries.
Document ends need not align to chunks; the same public native interface handles final document chunks.
Each call saves independent intermediates, supporting multiple in-flight forwards and checkpoint replay.
Initial/final states and their gradients, and double backward, are not yet exposed; missing capabilities raise explicit errors.

## Ascend C State P2P, AllGather, RD, and Hybrids

With an unmodified fla-npu package providing native CP summaries and separate backward-phase interfaces, `backend: ascendc` supports
`state_cp_method: p2p`, `allgather`, `alltoallv`, `grouped_allgather_p2p`, and `recursive_doubling`.
All compose with `ulysses_degree`; the grouped method also uses `allgather_group_size`.
Every combination in the preceding CP8 configuration table can use this backend.

Local execution, pure Ulysses, and all state protocols share prepare, h, finalize, and separate bwd_recompute, bwd_prepare, dhu, and bwd_finalize phases.
Only state protocols add S/M and G/N summaries and communication; there is no separate local implementation with composite backward.
After receiving entry state, P2P first computes and sends `S + M @ H`, then completes local h. Backward first computes and sends `G + N @ D`,
then completes local dhu. Receives are posted early, and send buffers remain alive per call until completion; the full local recurrence is excluded from the state relay chain.

Ordinary AG gathers native packed summaries and uses native fused merge. Grouped AG gathers intragroup summaries, with owners relaying state between groups.
Scans with nonzero group-entry state currently use FP32 Torch NPU matrix multiplication and addition, without Triton summary or scan operators.
State application explicitly disables autocast so outer BF16 AMP cannot reduce state-computation precision. Backward uses native N directly, without transposing it.

RD reuses existing ordered communication groups, doubling sends/receives, and reset planning. Forward scans S/M; backward scans G/N in mirrored document order,
then maps logical peers back to the original communication group without creating a backward group. N is already a backward transition and is not replaced by a transpose of M.
Actual resets remove irrelevant rounds. Fragments without exit consumers skip summary production, while receive-only fragments still recover their entry state.
Composition currently uses FP32 matrix multiplication and addition with autocast disabled, without device pipelining.

Unlike Triton's local/per-round M caching, this path regenerates G/N during backward and does not cache M across forward and backward.
Intragroup gather buffers, sent states, and receive buffers belong only to the current call. The local entry H is saved until backward; h/v_new are rebuilt when needed.
Temporary gather size is group width g for grouped AG and state-domain size R for ordinary AG; these figures do not represent peak memory for the whole layer.

The state path requires BF16, equal Q/K/V head counts, K=V=128, safe gate, and BT64.
Dense inputs support `[B,T,H,128]` with B greater than one. Before Prepare, the state core packs tokens as
`[1,B*T,H,128]` with one `cu_seqlens` interval per sample. Heads retain their original meaning;
P2P states keep `[B,H,128,128]`, and AG gathers once before merging each sample's rank maps.
The public backward-summary API is invoked once per sample window. P2P head packets use contiguous staging
buffers when needed. Outputs and token gradients recover the original batch shape.
Packed TND still requires physical B=1 and contiguous equal-length shards; document-fragment tails may contain
fewer than 64 tokens. Independent dense samples never share a recurrent state.
For a contiguous TND shard, forward injects only the first document's entry state and backward injects only
the final document's exit gradient. Locally packed dense samples each retain their own entry and exit gradient. Ordinary P2P skips adjacent communication without cross-rank document continuation.
Grouped paths zero effective transitions at actual resets, preventing connections across documents. Group owners still communicate along a group-level chain.

For native dependencies and interface requirements, see the [functional backend documentation](../../hyper_parallel/components/functional/README.md).
Missing required interfaces raise explicit errors without switching to another backend.

## Sparse TND Summary Collection

Set `state_cp_method: alltoallv` for an explicit alternative to full AllGather on equal-length, contiguous TND shards.
It composes with `ulysses_degree` and uses `allgather_group_size: 1`. Both Triton and Ascend C preserve their existing summary arithmetic.
Dense inputs without document metadata retain the AllGather implementation.

A forward rank sends its tail-document summary only to later ranks that consume that document, and receives only earlier fragments of its head document.
Backward uses the transposed dependency edges. Head and tail can belong to different documents. The existing chronological merge kernels read the compact receive buffer directly.
The plan uses host offsets and the existing state process group; it does not create document-specific groups or read offsets back from the device.
Every rank participates in the collective when any edge is active, including ranks with zero local counts. Only a globally empty plan skips the collective.

This change prunes summary transport and merge inputs, not all unused summary production.
A long document spanning the whole group still requires O(R) storage at the busiest rank; source-side payload replication and AllToAllV startup may make it slower than AllGather.
For short dependency chains, the temporary buffers scale with relevant send/receive counts instead of the full group. It remains opt-in rather than replacing AG automatically.

Neither sparse collection nor local state recomputation removes a true backward dependency: a rank still needs gradients contributed by later fragments of the same document.
Real document resets can remove those edges exactly; omitting an active gradient edge changes the training algorithm.
