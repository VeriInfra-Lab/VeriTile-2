# Local stream scheduling · unsigned proposal for #1790

This is a proposal for [PrimitiveSources §7](PrimitiveSources.md#7-named-assumptions). It has no effect on proof obligations. Owner list 39 item 10(e) selected the consolidation. The coordinator must pre-review the exact text before owner signature.

## Proposed changes

Replace the A12 Statement with the four clauses below. Keep the existing source links, environment evidence and per-use tables for both B3(b) entries under A12. Replace the two former headings with pointers to clauses 1 and 2. Count the three entries once. The T05 and D6 applications use clause 1. Retain the existing A12 marker layout, lane counts, PIDs and negative controls. The join continues to require its own checked trace.

Replace the A15 and A20 Statements as shown. In the A15 event interface keep the serial agent and footprint. Refer to A12 clause 3 for local scheduling and retain the independent system CAS argument for other ranks. In A20 remove the rationale folding stream order into the value premise. Refer to A12 clause 4 for the fixed dispatcher and retain the rank-order and load-value limitations. Keep the source references to the pinned dispatcher and the PyTorch 2.8 collective contract. No conclusion about backend transfers follows.

Place the retirement notices in the A17 and A18 Status fields. Keep their archived Statements verbatim. The existing six-entry citation allowlist in [the checker](../../scripts/check_assumption_citers.py) admits only guards, wrappers and registrations. Two rounds inside a launch do not prove reuse between calls. See the [T08 report](../../bench/dist/tutorials/T08/REPORT.md) and [ledger](../TargetLedger.md).

## Exact texts

Hashes cover UTF-8 text inside each block without its final line break. The old text comes from the registry checker's Statement extractor, including the paragraph breaks in each B3(b) quote. Retirement hashes cover the proposed notices only. The archived Statement hashes do not change.

### A12 · proposed Statement

SHA-256 `5f928da0908a506e20a3746b36cdcfed8d4cfa7916468c8e20bf03fcc7609b9c`

```text
For a source invocation, a rank r can rely on the following local stream-scheduling handoffs only. Each use identifies its source site, the issuing rank, the actual streams, the actions and the completion and start boundaries. All endpoints belong to r, including operations on peer addresses.

1. Current stream. If distinct actions A and B are submitted in that order to the same actual CUDA stream of r, B starts only after A's stream-ordered local work completes. A local host consumer B may instead follow a successful explicit host synchronization independently established to cover the prefix containing A. Mere submission, host return, rank equality or two current-stream queries without an identity proof do not suffice.
2. Stream join. For two distinct actual CUDA streams s and t of r, a call to `t.wait_stream(s)` by r covers every operation r submitted to s before that call. Each must complete before the first subsequent submission on t starts. Later operations on t follow by clause 1. The join gives no order for later submissions on s or earlier submissions on t. Each use identifies the call and covered prefix. No other incoming cross-stream edge is supplied.
3. T05 use of clause 1. On the ordinary path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, each rank submits its peer copies, K11 and K10 to one local stream. Every local copy completes before that rank's K11 lanes start. All those lanes return from the final CTA barrier before its K10 tiles start. The system-scope CAS release/acquire between ranks requires its own justification.
4. Fixed D6 use of clause 1. Each rank calls `torch.distributed.all_gather_into_tensor` with `async_op=False` in `gather_input` and submits `kernel_consumer_m_parallel_scatter_group_gemm` on that same current stream using the gathered buffer. Output use on that stream follows the collective's local output-use contract. The function returning to the host does not establish CUDA completion. A20 separately states the values at the consumer loads.

For an event-model handoff use initially zero, fresh private words of r, disjoint from source inputs, outputs, payload, synchronization and all other live bookkeeping. Each required participant releases a GPU-scope increment after its local completion. Before the first covered local start, a GPU-scope acquire waits for the checked count. For a join count every covered dynamic completion. The T05 copy engine releases one increment for its finished loop and each K11 lane releases one after the CTA wait, on separate words for the two handoffs. Neither source operations nor observations use the words. A value-only consumer theorem has no synthesized scheduling edge.

Each operation's own contract defines completion. No cross-rank order, collective completion, remote completion or visibility, signal atomicity, independent memory synchronization, progress, race freedom or termination follows from this premise alone. D4 concurrent launches and Q7 within-launch entry order remain outside its scope.
```

### A15 · proposed Statement

SHA-256 `735ace91b8bbb11bf23d7cb321d670f997e57343fac13c431d2844b3ae2c325c`

```text
In the ordinary T05 path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, each rank calls the host loop `intra_node_scatter` (T05:171–200) once, at T05:213, on its current stream. For each sending rank `src`, the loop has the effect of one serial copy agent. With `n = local_world_size` and `rows = M_per_rank`, that agent reads exactly `src`'s input cells `(peer·rows + i)·cols + j` for every peer `peer`, every `i < rows` and every `j < cols`. It writes exactly the cells `(src·rows + i)·cols + j` of each peer's symmetric scatter buffer, its own buffer included. Each written cell receives the stored BF16 value of the matching input cell unchanged. The agent writes no other cell, never faults and terminates. Its writes are ordinary (non-atomic) writes by that agent.
```

### A20 · proposed Statement

SHA-256 `f6da071c7c01c9d6152fe18c3844ef3a84254e018e78af8bc61886273900ccd0`

```text
This covers the fixed D6 path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a` (`allgather_group_gemm_fixed.py`). Each rank `r` calls `gather_input` (F:427–433) from the dispatcher. It checks that the default process group's rank and size equal the context's. It allocates `gathered` with `a.shape[0]·num_ranks` rows and calls `torch.distributed.all_gather_into_tensor(gathered, a.contiguous(), async_op=False)`. The `kernel_consumer_m_parallel_scatter_group_gemm` launch passes `gathered` as `a_ptr` and its strides as `stride_am`, `stride_ak`. The row asserts that when the launch's loads execute, the following holds for every rank `q`, row `i < rows` and column `k < K`: the cell of `gathered` at row `q·rows + i`, column `k` holds row `i`, column `k` of rank `q`'s input shard. That is the signed S7.2 `allGather` at rank `r` (`Gathered` in `Contract.lean`).
```

### A17 · proposed Status

SHA-256 `1d2137335a42245051c64cf121df621de74afed823325aff12e617cd2675f236`

```text
Retired by owner list 39 item 10(e), decided 2026-12-15 and recorded 2026-12-16. The single-call T08 result does not use reset and write order across successive ring calls. No new proof may cite this entry. Preserve the historical Statement, guard and hash for replay. Repeated-call reuse requires separate evidence.
```

### A18 · proposed Status

SHA-256 `ee3655f6b45f8cb579171bd65d815aac19d7e08bbf53758ef9ccfb3592131cc5`

```text
Retired by owner list 39 item 10(e), decided 2026-12-15 and recorded 2026-12-16. The single-call T08 result does not use read-before-reuse order across successive ring or mesh calls. No new proof may cite this entry. Preserve the historical Statement, guard and hash for replay. Repeated-call reuse requires separate evidence.
```

## Previous texts

### A12 · t05_current_stream_order

[Signed text](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b0373cdf874769d22201729d6c6af1155991adfd/documents/dist/PrimitiveSources.md#L1688) · SHA-256 `8fe949b832eb4f143e195145012183955ab39e957d0604a1303d2928613b9622`

```text
In the ordinary T05 path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, each rank submits its peer copies, K11, and K10 to the same local CUDA stream. Every one of its copies completes before its own K11 lanes start. All of those lanes return from the final CTA barrier before its own K10 tiles start.
```

### B3-current · same_rank_current_stream_order

[Signed text](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b0373cdf874769d22201729d6c6af1155991adfd/documents/dist/PrimitiveSources.md#L1730) · SHA-256 `ca597c79320af8a1774e81a41996ac3d368aa425c44bdb94d959f360e8946df6`

```text
For any rank r, any actual CUDA stream s of that rank, and any two distinct actions A and B issued by that rank in a source invocation, same-rank current-stream order means that if B starts, A's stream-ordered local work has already completed; the event model may enforce this order in the following cases only: A and B are submitted in that order to the same actual stream s; or A is submitted to s and B is a local host consumer executing after a successful explicit host synchronization independently established to cover the submitted prefix of s containing A. The use must identify the source site, both actions, the issuing rank and the stream, and establish the corresponding ordering condition. Mere host submission or return, equal rank alone, or two calls to a current-stream accessor without establishing the same actual stream do not suffice.

Represent the admitted local completion-to-start handoff using fresh model-private words belonging to rank r, disjoint from source input, output, payload, synchronization and other live bookkeeping cells, with matching GPU-scope release increments and acquire waits at the specified completion and start boundaries. When completion requires several local participants, the release increments follow the required participants' completion and the wait uses their checked count. These are bookkeeping occurrences only; no source operation or output observation uses the private words. The source operation's own contract determines what its completion means; the premise does not assert eventual completion, progress, a stronger memory-operation contract, or remote transfer completion by itself.

It orders nothing between ranks. The two endpoints and their private bookkeeping belong to the same issuing rank r, including when an action accesses a peer's address. Any inter-rank edge, collective completion, remote visibility, signal atomicity, release/acquire synchronization or other memory guarantee must be justified independently by the corresponding source operation and model rule. This assumption does not establish race freedom or termination. D4 (concurrent launches on different streams) and Q7 (entry order within a launch) are excluded. No cross-stream edge, including the incoming edge of an explicit wait on another stream, is supplied by this assumption; any such edge requires its own independently justified semantics.
```

### B3-join · same_rank_stream_join_order

[Signed text](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b0373cdf874769d22201729d6c6af1155991adfd/documents/dist/PrimitiveSources.md#L1902) · SHA-256 `8dacefd287195d7a5c21e6790fad5ca3bbb40bcb0663b5755825fe505a1b408c`

```text
For any rank r, any two distinct actual CUDA streams s and t of that rank, and a call `t.wait_stream(s)` issued by rank r in a source invocation, same-rank stream-join order means that every operation submitted to s by rank r before the call completes before any operation submitted to t by rank r after the call starts. Operations submitted to s after the call, and operations on t submitted before the call, are not ordered by it. This is the documented behaviour of PyTorch's `torch.cuda.Stream.wait_stream` ("All future work submitted to this stream will wait until all kernels submitted to a given stream at the time of call complete"). A use must identify the source line of the call, the two streams, the issuing rank and the submitted prefix of s that the call covers.

Represent the admitted handoff using fresh model-private words belonging to rank r, disjoint from source input, output, payload, synchronization and other live bookkeeping cells: GPU-scope release increments after the completion of each covered operation of s, and an acquire wait for their checked count before the start of the first later operation of t. Operations submitted to t after that first operation are ordered after it by `same_rank_current_stream_order`; this assumption does not separately provide that order. These are bookkeeping occurrences only; no source operation or output observation uses the private words. The premise does not assert that any covered operation completes, and it does not order operations that the call does not cover.

It orders nothing between ranks. Both streams, every ordered operation and the private bookkeeping belong to the same issuing rank r, including when an ordered operation accesses a peer's address. Any inter-rank edge, collective completion, remote visibility, signal atomicity, release/acquire synchronization or other memory guarantee must be justified independently by the corresponding source operation and model rule. This assumption does not establish race freedom or termination. D4 (concurrent launches on different streams) and Q7 (entry order within a launch) remain excluded, and the premise gives no ordering through any operation of another rank.
```

### A15 · t05_host_scatter_copy

[Signed text](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b0373cdf874769d22201729d6c6af1155991adfd/documents/dist/PrimitiveSources.md#L2197) · SHA-256 `0fa28a0d94ea7bef31414801abe024e6c55e35e16bdb93f84b13d6bfc66aa11b`

```text
In the ordinary T05 path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, each rank calls the host loop `intra_node_scatter` (T05:171–200) once, at T05:213, on its current stream. For each sending rank `src`, the loop has the effect of one serial copy agent. With `n = local_world_size` and `rows = M_per_rank`, that agent reads exactly `src`'s input cells `(peer·rows + i)·cols + j` for every peer `peer`, every `i < rows` and every `j < cols`. It writes exactly the cells `(src·rows + i)·cols + j` of each peer's symmetric scatter buffer, its own buffer included. Each written cell receives the stored BF16 value of the matching input cell unchanged. The agent writes no other cell, never faults and terminates. Its writes are ordinary (non-atomic) writes by that agent. Only two things order them before later work: A12's stream handoff to the issuing rank's K11 lanes, and, for peers, the K11 system-scope CAS release/acquire pair.
```

### A17 · t08_reset_before_peer_write

[Signed text](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b0373cdf874769d22201729d6c6af1155991adfd/documents/dist/PrimitiveSources.md#L2238) · SHA-256 `403eae4a22616fdb703cb9874c8fcad29b30fcf385b75ee8ad64f66b2c65a0b0`

```text
In tutorial 08 at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, on the ring arm of `reduce_scatter_multi_node` (`has_fullmesh_nvlink()` false, [RS:807–808](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L807-L808)) with one node (`nnodes = 1`), let r be a rank, p = (r+1) mod N its ring successor, and i ≥ 1. Let W_r be r's writes of call i to these cells of r: (1) the reset `signal_bufs[r].fill_(0)` at [RS:830](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828-L831) → [RS:105–106](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L105-L106), restricted to the second half `rs_per_node_signal_bufs[r]` (the ring `symm_reduce_flags` words); (2) the K21 stores of [RS:273](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L268-L273) into r's own `scatter_bufs` rows at the non-final stages, where `cur_out = buffer` ([RS:272](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L272)). Let W_p be p's writes of call i+1 to the same cells: the flag SET `_set_signal_cuda(symm_reduce_flags[r][segment], 1)` at [RS:280](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L280) and the copies `dst.copy_` at [RS:277 and RS:279](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L276-L279) into r's `scatter_bufs` rows. Suppose (a) every write of W_r is stream-ordered on r's `rs_stream` before r's on-stream world barrier at [RS:828](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828) of call i+1, and (b) every write of W_p is stream-ordered on p's `rs_stream` after p's RS:828 of call i+1, each by a registered use of `same_rank_current_stream_order`. Then every write of W_r happens before every write of W_p to the same cell. This holds for every NVSHMEM connectivity class of the run, including `NVSHMEMI_JOB_GPU_LDST` and `NVSHMEMI_JOB_GPU_LDST_ATOMICS`. Nothing is assumed for any other cell, call pair, rank pair, path or operation; reads are A18.
```

### A18 · t08_read_before_peer_write

[Signed text](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b0373cdf874769d22201729d6c6af1155991adfd/documents/dist/PrimitiveSources.md#L2276) · SHA-256 `36062209601678021a70ec9a0b31988acd39d173f73c44de21075e55ec4de3c4`

```text
In tutorial 08 at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, let r be a rank and i ≥ 1. Let R_r be r's reads of call i of r's own `scatter_bufs` rows: on the ring arm with one node, the K21 loads of `buffer` at [RS:273](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L268-L273) and the copy read `dst.copy_(buffer)` at [RS:279](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L279); on the full-mesh arm (RS:809–810) with one node, the reads of `scatter_bufs_intra_node[local_rank]` by `ring_reduce` at [RS:612](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L607-L613) (RS:780–790) on `ctx.reduction_stream`. Let W_q be the writes of call i+1 by a rank q ≠ r into the same rows: on the ring, by r's successor p at [RS:277 and RS:279](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L276-L279); on the full mesh, by each other local rank q at [RS:573–579](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L573-L579). Suppose (a) every read of R_r is stream-ordered before r's on-stream world barrier at [RS:828](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L828) of call i+1 (ring: on `rs_stream`; full mesh: through the join at [RS:632](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py#L632) by a registered use of `same_rank_stream_join_order`, then on `rs_stream`), and (b) every write of W_q is stream-ordered on q's `rs_stream` after q's RS:828 of call i+1, each by registered uses of `same_rank_current_stream_order`. Then every read of R_r happens before every write of W_q to the same cell, so no read of R_r returns a value written by W_q. This holds for every NVSHMEM connectivity class of the run, including `NVSHMEMI_JOB_GPU_LDST` and `NVSHMEMI_JOB_GPU_LDST_ATOMICS`. Nothing is assumed for any other cell, call pair, rank pair, path or operation.
```

### A20 · d6_fixed_allgather_gathered

[Signed text](https://github.com/VeriInfra-Lab/VeriTile-2/blob/b0373cdf874769d22201729d6c6af1155991adfd/documents/dist/PrimitiveSources.md#L2320) · SHA-256 `7fa90e868b0d607f63c6b100f2f27210afc75f1aa29fa63b76d86f9ab091d8a8`

```text
This covers the fixed D6 path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a` (`allgather_group_gemm_fixed.py`). Each rank `r` calls `gather_input` (F:427–433) from the dispatcher. It checks that the default process group's rank and size equal the context's. It allocates `gathered` with `a.shape[0]·num_ranks` rows and calls `torch.distributed.all_gather_into_tensor(gathered, a.contiguous(), async_op=False)`. The dispatcher then launches `kernel_consumer_m_parallel_scatter_group_gemm` on the same current stream. The launch passes `gathered` as `a_ptr` and its strides as `stride_am`, `stride_ak`. The row asserts that when the launch's loads execute, the following holds for every rank `q`, row `i < rows` and column `k < K`: the cell of `gathered` at row `q·rows + i`, column `k` holds row `i`, column `k` of rank `q`'s input shard. That is the signed S7.2 `allGather` at rank `r` (`Gathered` in `Contract.lean`).
```

## Proposed handling of the guards

The common scheduling text gets one owner signature. Retain the existing
Lean names to distinguish T05 uses, current-stream uses and join uses.
A change to the public type of one selector cannot be justified by a text
signature alone. These are proposals for the eventual registry patch.

| Existing key | Proposed use | Action |
|---|---|---|
| A12 | T05 local handoffs, including the checked marker counts | Re-sign the common text. Keep the T05 guard and its report name. |
| B3-current | A12 clause 1, current stream or covered local host boundary | Move the text and per-use references. Keep the typed guard. |
| B3-join | A12 clause 2, explicit covered prefix of a different stream | Move the text and per-use references. Keep the typed guard. |
| A15 | T05 scatter values and footprint | Re-sign the shorter text. The T05 theorem already takes A12. |
| A20 | Values at the fixed D6 consumer loads | Re-sign the shorter text. Row 239 requires the separate choice below. |
| A17, A18 | Historical T08 reuse assumptions | Retire the status only. Keep the historical pins for replay. |

## Signed rows

The snapshot is the [284-row statement table](FrozenStatements.tsv) at
`b6ce465af`. An import-closure check excludes 181 rows without an import
of the relevant premises. The remaining 103 were inspected for premise
constants through declaration types, definitions and available proof
bodies. For the five T04 host-return rows the inspection used the signed
source and hash check. A cached declaration is evidence of the inspected
statement, not a new central gate. The scan excludes direct source review
inside D3 and the distributed front end.

Ten signed rows have twelve recorded paths. No row is scheduled for a
Lean rename in the preferred option. The text signature still changes
the scope description of these uses.

| Line | Current declaration | Dependencies | Action |
|---|---|---|---|
| [166](FrozenStatements.tsv#L166) | `VeriTile.Bench.T05.BF16.source_ordered_launch` | A12=type-direct, A15=type-direct | Unchanged. Keep both the scatter and order premises. |
| [168](FrozenStatements.tsv#L168) | `VeriTile.Dist.HostBarrier.Call.RunAdmitted` | B3-join=definition-body | Unchanged. Keep the existing typed use. |
| [170](FrozenStatements.tsv#L170) | `VeriTile.Dist.HostBarrier.Call.Admitted.pairs_only_own_rank` | B3-join=type-transitive | Unchanged. Keep the existing typed use. |
| [186](FrozenStatements.tsv#L186) | `VeriTile.Bench.T04.hostReturn_dispatch_correct` | B3-current=type-direct | Unchanged. Keep the existing typed use. |
| [187](FrozenStatements.tsv#L187) | `VeriTile.Bench.T04.hostReturn_combine_correct` | B3-current=type-direct | Unchanged. Keep the existing typed use. |
| [217](FrozenStatements.tsv#L217) | `VeriTile.Bench.T07.t07_implementsAll` | B3-current=type-transitive | Unchanged. Keep the existing typed use. |
| [218](FrozenStatements.tsv#L218) | `VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_completes` | B3-current=type-transitive | Unchanged. Keep the existing typed use. |
| [221](FrozenStatements.tsv#L221) | `VeriTile.Bench.MoeAllToAllSingle2D.single_call_correct` | B3-current=type-direct, B3-join=type-transitive | Unchanged. Keep the existing typed use. |
| [239](FrozenStatements.tsv#L239) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_launch` | A20=type-direct | Owner choice. See below. |
| [241](FrozenStatements.tsv#L241) | `VeriTile.Bench.T06.ShardBarrierAdmitted.delivery_hb_reader_runAdmitted` | B3-join=type-direct | Unchanged. Keep the existing typed use. |

Row 239 mentions A20 but has no scheduling argument. Option (b) retains
the consumer theorem conditional on the gathered values at the loads
and requires an independent source bridge for the scheduling clause.
Option (a) adds a scheduling premise to the theorem and requires a new
statement, review and signature. Neither option is implemented here.
Do not infer scheduling from the shorter A20.

### Paths

- Row 166, A12. `VeriTile.Bench.T05.BF16.source_ordered_launch -> VeriTile.Dist.Assumption.t05_current_stream_order`
- Row 166, A15. `VeriTile.Bench.T05.BF16.source_ordered_launch -> VeriTile.Dist.Assumption.t05_host_scatter_copy`
- Row 168, B3-join. `VeriTile.Dist.HostBarrier.Call.RunAdmitted -> VeriTile.Dist.HostBarrier.Call.TeamAdmitted -> VeriTile.Dist.HostBarrier.Call.TeamAdmitted.mk -> VeriTile.Dist.HostBarrier.Call.Admitted -> VeriTile.Dist.HostBarrier.Call.Admitted.mk -> VeriTile.Dist.Assumption.same_rank_stream_join_order`
- Row 170, B3-join. `VeriTile.Dist.HostBarrier.Call.Admitted.pairs_only_own_rank -> VeriTile.Dist.HostBarrier.Call.Admitted -> VeriTile.Dist.HostBarrier.Call.Admitted.mk -> VeriTile.Dist.Assumption.same_rank_stream_join_order`
- Row 186, B3-current. `VeriTile.Bench.T04.hostReturn_dispatch_correct -> VeriTile.Dist.Assumption.same_rank_current_stream_order`
- Row 187, B3-current. `VeriTile.Bench.T04.hostReturn_combine_correct -> VeriTile.Dist.Assumption.same_rank_current_stream_order`
- Row 217, B3-current. `VeriTile.Bench.T07.t07_implementsAll -> VeriTile.Bench.T07.AllSchedules.GlobalShape.RelayStreamOrder -> VeriTile.Dist.Assumption.same_rank_current_stream_order`
- Row 218, B3-current. `VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_completes -> VeriTile.Bench.T07.AllSchedules.GlobalShape.RelayStreamOrder -> VeriTile.Dist.Assumption.same_rank_current_stream_order`
- Row 221, B3-current. `VeriTile.Bench.MoeAllToAllSingle2D.single_call_correct -> VeriTile.Dist.Assumption.same_rank_current_stream_order`
- Row 221, B3-join. `VeriTile.Bench.MoeAllToAllSingle2D.single_call_correct -> VeriTile.Dist.HostBarrier.Call.RunAdmitted -> VeriTile.Dist.HostBarrier.Call.TeamAdmitted -> VeriTile.Dist.HostBarrier.Call.TeamAdmitted.mk -> VeriTile.Dist.HostBarrier.Call.Admitted -> VeriTile.Dist.HostBarrier.Call.Admitted.mk -> VeriTile.Dist.Assumption.same_rank_stream_join_order`
- Row 239, A20. `VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_launch -> VeriTile.Dist.Assumption.d6_fixed_allgather_gathered`
- Row 241, B3-join. `VeriTile.Bench.T06.ShardBarrierAdmitted.delivery_hb_reader_runAdmitted -> VeriTile.Dist.Assumption.same_rank_stream_join_order`

### Ledger trust prints

All 90 records of [the signed-client print snapshot](SourceTrustPrints.tsv)
were checked by declaration name. These eight intersect the seven selectors.
Row 168 is a definition. Row 170 is a helper outside this snapshot.
The latter reports the join in a separate Lean probe.

| Frozen row | Trust snapshot | Selectors | Action |
|---|---|---|---|
| 166 | [line 10](SourceTrustPrints.tsv#L10) | A12, A15 | Keep the existing pins |
| 186 | [line 24](SourceTrustPrints.tsv#L24) | B3-current | Keep the existing pins |
| 187 | [line 25](SourceTrustPrints.tsv#L25) | B3-current | Keep the existing pins |
| 217 | [line 55](SourceTrustPrints.tsv#L55) | B3-current | Keep the existing pins |
| 218 | [line 56](SourceTrustPrints.tsv#L56) | B3-current | Keep the existing pins |
| 221 | [line 59](SourceTrustPrints.tsv#L59) | B3-current, B3-join | Keep the existing pins |
| 239 | [line 77](SourceTrustPrints.tsv#L77) | A20 | Owner choice on the source bridge |
| 241 | [line 79](SourceTrustPrints.tsv#L79) | B3-join | Keep the existing pins |

## Lean uses and trust prints

The declaration list includes direct references in uncommented Lean source,
the stream guard projections, anonymous examples and surface audits.
The trust list combines explicit expected messages with unguarded prints
from available matching build traces. The line number for a pinned print
identifies the expected message. Counts here describe the inspected tree.
No name in these tables changes. The seven original keys stay available
for exact replay, including the two archived T08 selectors. Re-run these
checks when the coordinator applies the registry patch.

Found 145 direct commands and 120 distinct affected file/name pairs in the print list. Checked 759 emitted messages in the available traces. 181 of 497 files with print commands had no usable matching trace. Their explicit pins were included. In 20 of these files the scan found no unpinned standalone command.
For 45 more the import scan found no path to the selectors.
The remaining 116 files are listed below so that the coordinator can recheck
the unguarded prints from a full build before signing. The counts include
files that import a restricted module whose contents were outside the scan.

### Direct uses

| Site | Lean name or command | Selector | Action |
|---|---|---|---|
| [Assumptions:87](../../VeriTile/Dist/Assumptions.lean#L87) | `VeriTile.Dist.Assumption.t05_current_stream_order` | `t05_current_stream_order` | Unchanged |
| [Assumptions:91](../../VeriTile/Dist/Assumptions.lean#L91) | `VeriTile.Dist.Assumption.same_rank_current_stream_order` | `CurrentStreamOrder.ordered, same_rank_current_stream_order` | Unchanged |
| [Assumptions:95](../../VeriTile/Dist/Assumptions.lean#L95) | `VeriTile.Dist.Assumption.same_rank_stream_join_order` | `StreamJoinOrder.ordered, same_rank_stream_join_order` | Unchanged |
| [Assumptions:111](../../VeriTile/Dist/Assumptions.lean#L111) | `VeriTile.Dist.Assumption.t05_host_scatter_copy` | `t05_host_scatter_copy` | Unchanged |
| [Assumptions:117](../../VeriTile/Dist/Assumptions.lean#L117) | `VeriTile.Dist.Assumption.t08_reset_before_peer_write` | `t08_reset_before_peer_write` | Unchanged |
| [Assumptions:120](../../VeriTile/Dist/Assumptions.lean#L120) | `VeriTile.Dist.Assumption.t08_read_before_peer_write` | `t08_read_before_peer_write` | Unchanged |
| [Assumptions:128](../../VeriTile/Dist/Assumptions.lean#L128) | `VeriTile.Dist.Assumption.d6_fixed_allgather_gathered` | `d6_fixed_allgather_gathered` | Unchanged |
| [Assumptions:226](../../VeriTile/Dist/Assumptions.lean#L226) | `VeriTile.Dist.TrustAssumptions.t05_current_stream_order` | `t05_current_stream_order` | Keep selector, revise metadata |
| [Assumptions:231](../../VeriTile/Dist/Assumptions.lean#L231) | `VeriTile.Dist.TrustAssumptions.same_rank_current_stream_order` | `same_rank_current_stream_order` | Keep selector, revise metadata |
| [Assumptions:242](../../VeriTile/Dist/Assumptions.lean#L242) | `VeriTile.Dist.TrustAssumptions.same_rank_stream_join_order` | `same_rank_stream_join_order` | Keep selector, revise metadata |
| [Assumptions:302](../../VeriTile/Dist/Assumptions.lean#L302) | `VeriTile.Dist.TrustAssumptions.t05_host_scatter_copy` | `t05_host_scatter_copy` | Keep selector, revise metadata |
| [Assumptions:313](../../VeriTile/Dist/Assumptions.lean#L313) | `VeriTile.Dist.TrustAssumptions.t08_reset_before_peer_write` | `t08_reset_before_peer_write` | Keep selector, revise metadata |
| [Assumptions:318](../../VeriTile/Dist/Assumptions.lean#L318) | `VeriTile.Dist.TrustAssumptions.t08_read_before_peer_write` | `t08_read_before_peer_write` | Keep selector, revise metadata |
| [Assumptions:328](../../VeriTile/Dist/Assumptions.lean#L328) | `VeriTile.Dist.TrustAssumptions.d6_fixed_allgather_gathered` | `d6_fixed_allgather_gathered` | Keep selector, revise metadata |
| [Assumptions:361](../../VeriTile/Dist/Assumptions.lean#L361) | `VeriTile.Dist.TrustAssumptions.builtinTrustAssumptionDeclarations` | `d6_fixed_allgather_gathered, same_rank_current_stream_order, same_rank_stream_join_order, t05_current_stream_order, t05_host_scatter_copy, t08_read_before_peer_write, t08_reset_before_peer_write` | Keep selector, revise metadata |
| [Assumptions:395](../../VeriTile/Dist/Assumptions.lean#L395) | `VeriTile.Dist.TrustAssumptions.builtinTrustAssumptionComponents` | `CurrentStreamOrder.ordered, StreamJoinOrder.ordered, same_rank_current_stream_order, same_rank_stream_join_order, t08_read_before_peer_write, t08_reset_before_peer_write` | Keep selector, revise metadata |
| [Source:23](../../VeriTile/Dist/CurrentStreamOrder/Source.lean#L23) | `VeriTile.Dist.CurrentStreamOrder.SourceHandoff` | `same_rank_current_stream_order` | Unchanged |
| [Source:27](../../VeriTile/Dist/CurrentStreamOrder/Source.lean#L27) | `VeriTile.Dist.CurrentStreamOrder.SourceHandoff.requiresOrder` | `same_rank_current_stream_order` | Unchanged |
| [Source:66](../../VeriTile/Dist/CurrentStreamOrder/Source.lean#L66) | `VeriTile.Dist.CurrentStreamOrder.GuardedHistory.requiresOrder` | `same_rank_current_stream_order` | Unchanged |
| [HostBarrier:124](../../VeriTile/Dist/HostBarrier.lean#L124) | `VeriTile.Dist.HostBarrier.Call.Admitted` | `same_rank_stream_join_order` | Unchanged |
| [Source:7](../../VeriTile/Dist/StreamJoinOrder/Source.lean#L7) | `VeriTile.Dist.StreamJoinOrder.SourceHandoff` | `same_rank_stream_join_order` | Unchanged |
| [Source:11](../../VeriTile/Dist/StreamJoinOrder/Source.lean#L11) | `VeriTile.Dist.StreamJoinOrder.SourceHandoff.requiresOrder` | `same_rank_stream_join_order` | Unchanged |
| [Contract:152](../../bench/dist/moe/all_to_all_single_2d/Contract.lean#L152) | `VeriTile.Bench.MoeAllToAllSingle2D.single_call_correct` | `same_rank_current_stream_order` | Unchanged |
| [Contract:334](../../bench/dist/moe/all_to_all_single_2d/Contract.lean#L334) | `#stmtSurfaceSubset VeriTile.Bench.MoeAllToAllSingle2D.single_call_correct` | `same_rank_current_stream_order` | Unchanged |
| [Grid:198](../../bench/dist/moe/all_to_all_single_2d/Proofs/Grid.lean#L198) | `VeriTile.Bench.MoeAllToAllSingle2D.Grid.wide_correct` | `same_rank_current_stream_order` | Unchanged |
| [HostBarrier:168](../../bench/dist/moe/all_to_all_single_2d/Proofs/HostBarrier.lean#L168) | `VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.midMarker_plan` | `same_rank_current_stream_order` | Unchanged |
| [SingleCall:4023](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4023) | `VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.delivery_hb_copyAll` | `same_rank_current_stream_order` | Unchanged |
| [SingleCall:4175](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4175) | `VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.drf` | `same_rank_current_stream_order` | Unchanged |
| [SingleCall:4812](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4812) | `VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.completes` | `same_rank_current_stream_order` | Unchanged |
| [SingleCall:4844](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4844) | `VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.implements_all` | `same_rank_current_stream_order` | Unchanged |
| [Staging:23](../../bench/dist/moe/all_to_all_single_2d/Proofs/Staging.lean#L23) | `VeriTile.Bench.MoeAllToAllSingle2D.Staging.marker_plan` | `same_rank_current_stream_order` | Unchanged |
| [Staging:97](../../bench/dist/moe/all_to_all_single_2d/Proofs/Staging.lean#L97) | `VeriTile.Bench.MoeAllToAllSingle2D.Staging.staged_correct` | `same_rank_current_stream_order` | Unchanged |
| [BarrierSite:2055](../../bench/dist/moe/allgather_group_gemm/Proofs/BarrierSite.lean#L2055) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_barrier_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [BarrierSite:3041](../../bench/dist/moe/allgather_group_gemm/Proofs/BarrierSite.lean#L3041) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_barrier_corresponds_to_consumer_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [BarrierSite:3463](../../bench/dist/moe/allgather_group_gemm/Proofs/BarrierSite.lean#L3463) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch_transfers` | `d6_fixed_allgather_gathered` | Unchanged |
| [BarrierSite:3645](../../bench/dist/moe/allgather_group_gemm/Proofs/BarrierSite.lean#L3645) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.barrier_launch_values` | `d6_fixed_allgather_gathered` | Unchanged |
| [Launch:348](../../bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean#L348) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [Launch:519](../../bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean#L519) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.launch_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [Launch:587](../../bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean#L587) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.launch_values` | `d6_fixed_allgather_gathered` | Unchanged |
| [Launch:652](../../bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean#L652) | `#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [RoutingKernels:1266](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingKernels.lean#L1266) | `VeriTile.Bench.MoeAGGroupGemm.Routing.routing_to_consumer_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [RoutingKernels:1315](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingKernels.lean#L1315) | `VeriTile.Bench.MoeAGGroupGemm.Routing.routing_to_consumer_barrier_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [RoutingKernels:1366](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingKernels.lean#L1366) | `VeriTile.Bench.MoeAGGroupGemm.Routing.atomic_order_independent_consumer_output` | `d6_fixed_allgather_gathered` | Unchanged |
| [RoutingKernels:1610](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingKernels.lean#L1610) | `VeriTile.Bench.MoeAGGroupGemm.Routing.demo_two_atomic_orders_distinct_tables_same_output` | `d6_fixed_allgather_gathered` | Unchanged |
| [Correct:223](../../bench/dist/tutorials/T04/Correct.lean#L223) | `VeriTile.Bench.T04.hostReturn_dispatch_correct` | `same_rank_current_stream_order` | Unchanged |
| [Correct:257](../../bench/dist/tutorials/T04/Correct.lean#L257) | `VeriTile.Bench.T04.hostReturn_combine_correct` | `same_rank_current_stream_order` | Unchanged |
| [Correct:427](../../bench/dist/tutorials/T04/Correct.lean#L427) | `VeriTile.Bench.T04.wholeLaunch_dispatch_correct` | `same_rank_current_stream_order` | Unchanged |
| [Correct:458](../../bench/dist/tutorials/T04/Correct.lean#L458) | `VeriTile.Bench.T04.wholeLaunch_combine_correct` | `same_rank_current_stream_order` | Unchanged |
| [Correct:523](../../bench/dist/tutorials/T04/Correct.lean#L523) | `VeriTile.Bench.T04.guardedLaunch_dispatch_correct` | `same_rank_current_stream_order` | Unchanged |
| [Correct:548](../../bench/dist/tutorials/T04/Correct.lean#L548) | `VeriTile.Bench.T04.guardedLaunch_combine_correct` | `same_rank_current_stream_order` | Unchanged |
| [Correct:587](../../bench/dist/tutorials/T04/Correct.lean#L587) | `#stmtSurfaceSubset VeriTile.Bench.T04.hostReturn_dispatch_correct` | `same_rank_current_stream_order` | Unchanged |
| [Correct:603](../../bench/dist/tutorials/T04/Correct.lean#L603) | `#stmtSurfaceSubset VeriTile.Bench.T04.hostReturn_combine_correct` | `same_rank_current_stream_order` | Unchanged |
| [GuardedCorrect:20](../../bench/dist/tutorials/T04/Proofs/GuardedCorrect.lean#L20) | `VeriTile.Bench.T04.WholeLaunch.guarded_safe` | `same_rank_current_stream_order` | Unchanged |
| [HostReturnGrid:2673](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L2673) | `VeriTile.Bench.T04.HostReturnGrid.delivery_hb_host_read` | `same_rank_current_stream_order` | Unchanged |
| [HostReturnGrid:2902](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L2902) | `VeriTile.Bench.T04.HostReturnGrid.drf` | `same_rank_current_stream_order` | Unchanged |
| [HostReturnGrid:3387](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L3387) | `VeriTile.Bench.T04.HostReturnGrid.safe` | `same_rank_current_stream_order` | Unchanged |
| [HostReturnGrid:3589](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L3589) | `VeriTile.Bench.T04.HostReturnGrid.implements_all_dispatch` | `same_rank_current_stream_order` | Unchanged |
| [HostReturnGrid:3609](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L3609) | `VeriTile.Bench.T04.HostReturnGrid.implements_all_combine` | `same_rank_current_stream_order` | Unchanged |
| [HostReturnGrid:4658](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L4658) | `VeriTile.Bench.T04.HostReturnGrid.completes` | `same_rank_current_stream_order` | Unchanged |
| [WholeCorrect:701](../../bench/dist/tutorials/T04/Proofs/WholeCorrect.lean#L701) | `VeriTile.Bench.T04.WholeCorrect.whole_drf` | `same_rank_current_stream_order` | Unchanged |
| [WholeCorrect:739](../../bench/dist/tutorials/T04/Proofs/WholeCorrect.lean#L739) | `VeriTile.Bench.T04.WholeCorrect.whole_completes` | `same_rank_current_stream_order` | Unchanged |
| [Correct:364](../../bench/dist/tutorials/T05/Correct.lean#L364) | `VeriTile.Bench.T05.BF16.source_ordered_launch` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Correct:398](../../bench/dist/tutorials/T05/Correct.lean#L398) | `#stmtSurfaceSubset VeriTile.Bench.T05.BF16.source_ordered_launch` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [CappedGridLaunch:123](../../bench/dist/tutorials/T05/Proofs/CappedGridLaunch.lean#L123) | `VeriTile.Bench.T05.Capped.source_ordered_launch` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Contract:72](../../bench/dist/tutorials/T06/Contract.lean#L72) | `VeriTile.Bench.T06.WorldBarrier.admitted` | `same_rank_stream_join_order` | Unchanged |
| [ReachableAdmission:119](../../bench/dist/tutorials/T06/Proofs/ReachableAdmission.lean#L119) | `VeriTile.Bench.T06.WorldBarrier.admission_of` | `same_rank_stream_join_order` | Unchanged |
| [ReachableAdmission:136](../../bench/dist/tutorials/T06/Proofs/ReachableAdmission.lean#L136) | `VeriTile.Bench.T06.WorldBarrier.reachable_admission` | `same_rank_stream_join_order` | Unchanged |
| [ReachableAdmission:156](../../bench/dist/tutorials/T06/Proofs/ReachableAdmission.lean#L156) | `VeriTile.Bench.T06.ReturnToReader.reachable_admission` | `same_rank_stream_join_order` | Unchanged |
| [ReachableAdmission:180](../../bench/dist/tutorials/T06/Proofs/ReachableAdmission.lean#L180) | `VeriTile.Bench.T06.FourStream.reachable_admission` | `same_rank_stream_join_order` | Unchanged |
| [ReturnToReader:290](../../bench/dist/tutorials/T06/Proofs/ReturnToReader.lean#L290) | `VeriTile.Bench.T06.ReturnToReader.marker_plan` | `same_rank_current_stream_order` | Unchanged |
| [ShardBarrier:145](../../bench/dist/tutorials/T06/Proofs/ShardBarrier.lean#L145) | `VeriTile.Bench.T06.ShardBarrier.team_admitted` | `same_rank_stream_join_order` | Unchanged |
| [ShardBarrier:825](../../bench/dist/tutorials/T06/Proofs/ShardBarrier.lean#L825) | `VeriTile.Bench.T06.ShardBarrier.reachable_admission` | `same_rank_stream_join_order` | Unchanged |
| [ShardBarrier:2954](../../bench/dist/tutorials/T06/Proofs/ShardBarrier.lean#L2954) | `VeriTile.Bench.T06.ShardBarrier.delivery_hb_reader` | `same_rank_current_stream_order, same_rank_stream_join_order` | Unchanged |
| [ShardBarrierAdmitted:211](../../bench/dist/tutorials/T06/Proofs/ShardBarrierAdmitted.lean#L211) | `VeriTile.Bench.T06.ShardBarrierAdmitted.delivery_hb_reader_runAdmitted` | `same_rank_stream_join_order` | Unchanged |
| [ShardBarrierAdmitted:263](../../bench/dist/tutorials/T06/Proofs/ShardBarrierAdmitted.lean#L263) | `#stmtSurfaceSubset VeriTile.Bench.T06.ShardBarrierAdmitted.delivery_hb_reader_runAdmitted` | `same_rank_stream_join_order` | Unchanged |
| [WholeGrid:196](../../bench/dist/tutorials/T06/Proofs/WholeGrid.lean#L196) | `VeriTile.Bench.T06.WholeGrid.team_admitted` | `same_rank_stream_join_order` | Unchanged |
| [WholeGrid:1245](../../bench/dist/tutorials/T06/Proofs/WholeGrid.lean#L1245) | `VeriTile.Bench.T06.WholeGrid.whole_grid_reachable_admission` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoins:55](../../bench/dist/tutorials/T06/StreamJoins.lean#L55) | `VeriTile.Bench.T06.StreamJoins.sourceHandoff` | `same_rank_stream_join_order` | Unchanged |
| [AllSchedules:258](../../bench/dist/tutorials/T07/Proofs/AllSchedules.lean#L258) | `VeriTile.Bench.T07.AllSchedules.GlobalShape.RelayStreamOrder` | `same_rank_current_stream_order` | Unchanged |
| [CombinedHandoff:2036](../../bench/dist/tutorials/T08/Proofs/CombinedHandoff.lean#L2036) | `VeriTile.Bench.T08.K19Repair.CombinedHandoff.combined_hb` | `same_rank_current_stream_order` | Unchanged |
| [CombinedHandoff:2140](../../bench/dist/tutorials/T08/Proofs/CombinedHandoff.lean#L2140) | `VeriTile.Bench.T08.K19Repair.CombinedHandoff.combined_drf` | `same_rank_current_stream_order` | Unchanged |
| [CombinedHandoff:2417](../../bench/dist/tutorials/T08/Proofs/CombinedHandoff.lean#L2417) | `VeriTile.Bench.T08.K19Repair.CombinedHandoff.combined_implements_all` | `same_rank_current_stream_order` | Unchanged |
| [CombinedHandoff:2770](../../bench/dist/tutorials/T08/Proofs/CombinedHandoff.lean#L2770) | `VeriTile.Bench.T08.K19Repair.CombinedHandoff.combined_completes` | `same_rank_current_stream_order` | Unchanged |
| [MeshHandoff:153](../../bench/dist/tutorials/T08/Proofs/MeshHandoff.lean#L153) | `VeriTile.Bench.T08.MeshHandoff.committed` | `same_rank_current_stream_order` | Unchanged |
| [MeshPublication:46](../../bench/dist/tutorials/T08/Proofs/MeshPublication.lean#L46) | `VeriTile.Bench.T08.K19Repair.MeshPublication.scheduled_handoff` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:66](../../tests/lean/dist/CurrentStreamOrder.lean#L66) | `VeriTile.Tests.CurrentStreamOrder.Checked` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:87](../../tests/lean/dist/CurrentStreamOrder.lean#L87) | `VeriTile.Tests.CurrentStreamOrder.noGuardedHistoryWithoutOrder` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:99](../../tests/lean/dist/CurrentStreamOrder.lean#L99) | `VeriTile.Tests.CurrentStreamOrder.opaqueOrderRegression` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:112](../../tests/lean/dist/CurrentStreamOrder.lean#L112) | `VeriTile.Tests.CurrentStreamOrder.noHandoffWithoutOrder` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:125](../../tests/lean/dist/CurrentStreamOrder.lean#L125) | `VeriTile.Tests.CurrentStreamOrder.bareOrdered` | `CurrentStreamOrder.ordered` | Unchanged |
| [CurrentStreamOrder:135](../../tests/lean/dist/CurrentStreamOrder.lean#L135) | `VeriTile.Tests.CurrentStreamOrder.wrappedOrdered` | `CurrentStreamOrder.ordered` | Unchanged |
| [CurrentStreamOrder:146](../../tests/lean/dist/CurrentStreamOrder.lean#L146) | `VeriTile.Tests.CurrentStreamOrder.bothOrdered` | `CurrentStreamOrder.ordered, same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:291](../../tests/lean/dist/CurrentStreamOrder.lean#L291) | `VeriTile.Tests.CurrentStreamOrder.t07AwaitToPutSourcePlan` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:475](../../tests/lean/dist/CurrentStreamOrder.lean#L475) | `VeriTile.Tests.CurrentStreamOrder.t04DispatchSourcePlan` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:482](../../tests/lean/dist/CurrentStreamOrder.lean#L482) | `VeriTile.Tests.CurrentStreamOrder.t04CombineSourcePlan` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:537](../../tests/lean/dist/CurrentStreamOrder.lean#L537) | `VeriTile.Tests.CurrentStreamOrder.d1BarrierToCopySourcePlan` | `same_rank_current_stream_order` | Unchanged |
| [CurrentStreamOrder:844](../../tests/lean/dist/CurrentStreamOrder.lean#L844) | `VeriTile.Tests.CurrentStreamOrder.t05GuardedEdge` | `same_rank_current_stream_order` | Unchanged |
| [D1AllToAllSingle2D:84](../../tests/lean/dist/D1AllToAllSingle2D.lean#L84) | `VeriTile.Tests.D1AllToAllSingle2D.single_call_3rank_ownRank_client` | `same_rank_current_stream_order` | Unchanged |
| [D1Grid:68](../../tests/lean/dist/D1Grid.lean#L68) | `VeriTile.Tests.D1Grid.staged_and_complete` | `same_rank_current_stream_order` | Unchanged |
| [D6BarrierSite:66](../../tests/lean/dist/D6BarrierSite.lean#L66) | `VeriTile.Tests.Dist.D6BarrierSite.barrier_launch_values_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6BarrierSite:119](../../tests/lean/dist/D6BarrierSite.lean#L119) | `VeriTile.Tests.Dist.D6BarrierSite.barrier_correspondence_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6BarrierSite:142](../../tests/lean/dist/D6BarrierSite.lean#L142) | `VeriTile.Tests.Dist.D6BarrierSite.raw_frontend_correspondence_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6RoutingKernels:88](../../tests/lean/dist/D6RoutingKernels.lean#L88) | `VeriTile.Tests.Dist.D6RoutingKernels.two_atomic_orders_consumer_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6RoutingKernels:117](../../tests/lean/dist/D6RoutingKernels.lean#L117) | `VeriTile.Tests.Dist.D6RoutingKernels.routing_barrier_launch_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [HostBarrier:74](../../tests/lean/dist/HostBarrier.lean#L74) | `example` | `same_rank_stream_join_order` | Unchanged |
| [HostBarrier:363](../../tests/lean/dist/HostBarrier.lean#L363) | `VeriTile.Tests.HostBarrier.fixture_team_admitted` | `same_rank_stream_join_order` | Unchanged |
| [HostBarrier:376](../../tests/lean/dist/HostBarrier.lean#L376) | `example` | `same_rank_stream_join_order` | Unchanged |
| [HostBarrier:381](../../tests/lean/dist/HostBarrier.lean#L381) | `example` | `same_rank_stream_join_order` | Unchanged |
| [HostBarrierPrefixT06:41](../../tests/lean/dist/HostBarrierPrefixT06.lean#L41) | `VeriTile.Tests.HostBarrierPrefixT06.t06_run_admitted` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoinOrder:31](../../tests/lean/dist/StreamJoinOrder.lean#L31) | `VeriTile.Tests.StreamJoinOrder.Checked` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoinOrder:69](../../tests/lean/dist/StreamJoinOrder.lean#L69) | `example` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoinOrder:79](../../tests/lean/dist/StreamJoinOrder.lean#L79) | `example` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoinOrder:90](../../tests/lean/dist/StreamJoinOrder.lean#L90) | `VeriTile.Tests.StreamJoinOrder.bareOrdered` | `StreamJoinOrder.ordered` | Unchanged |
| [TrustAssumptions:98](../../tests/lean/dist/TrustAssumptions.lean#L98) | `example` | `t05_current_stream_order` | Unchanged |
| [TrustAssumptions:100](../../tests/lean/dist/TrustAssumptions.lean#L100) | `VeriTile.Tests.TrustAssumptions.usingT05CurrentStream` | `t05_current_stream_order` | Unchanged |
| [TrustAssumptions:165](../../tests/lean/dist/TrustAssumptions.lean#L165) | `example` | `t05_host_scatter_copy` | Unchanged |
| [TrustAssumptions:167](../../tests/lean/dist/TrustAssumptions.lean#L167) | `VeriTile.Tests.TrustAssumptions.usingA15` | `t05_host_scatter_copy` | Unchanged |
| [TrustAssumptions:176](../../tests/lean/dist/TrustAssumptions.lean#L176) | `example` | `d6_fixed_allgather_gathered` | Unchanged |
| [TrustAssumptions:179](../../tests/lean/dist/TrustAssumptions.lean#L179) | `VeriTile.Tests.TrustAssumptions.usingA20` | `d6_fixed_allgather_gathered` | Unchanged |
| [TrustAssumptions:490](../../tests/lean/dist/TrustAssumptions.lean#L490) | `VeriTile.Tests.TrustAssumptions.guardedFixture` | `CurrentStreamOrder.ordered` | Unchanged |
| [TrustAssumptions:495](../../tests/lean/dist/TrustAssumptions.lean#L495) | `VeriTile.Tests.TrustAssumptions.withoutJoinGuard` | `StreamJoinOrder.ordered` | Unchanged |
| [TrustAssumptions:505](../../tests/lean/dist/TrustAssumptions.lean#L505) | `run_meta` | `CurrentStreamOrder.ordered` | Unchanged |
| [Tutorial04HostReturnGrid:113](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L113) | `VeriTile.Tests.Tutorial04HostReturnGrid.dispatch_3rank_hostReturn` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial04HostReturnGrid:151](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L151) | `VeriTile.Tests.Tutorial04HostReturnGrid.dispatch_3rank_hostReturn_ownRank` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial04HostReturnGrid:169](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L169) | `VeriTile.Tests.Tutorial04HostReturnGrid.dispatch_3rank_hostReturn_global` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial04HostReturnGrid:204](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L204) | `VeriTile.Tests.Tutorial04HostReturnGrid.combine_and_roundtrip_3rank_hostReturn` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial04HostReturnGrid:264](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L264) | `VeriTile.Tests.Tutorial04HostReturnGrid.combine_and_roundtrip_3rank_hostReturn_ownRank` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial04WholeLaunch:94](../../tests/lean/dist/Tutorial04WholeLaunch.lean#L94) | `VeriTile.Tests.Tutorial04WholeLaunch.whole_dispatch_run` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial04WholeLaunch:176](../../tests/lean/dist/Tutorial04WholeLaunch.lean#L176) | `VeriTile.Tests.Tutorial04WholeLaunch.guarded_fixture` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial04WholeLaunch:293](../../tests/lean/dist/Tutorial04WholeLaunch.lean#L293) | `VeriTile.Tests.Tutorial04WholeLaunch.guarded_public` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial05:58](../../tests/lean/dist/Tutorial05.lean#L58) | `VeriTile.Tests.T05Pilot.Whole.OrdinaryInvocation` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Tutorial05CappedGrid:97](../../tests/lean/dist/Tutorial05CappedGrid.lean#L97) | `VeriTile.Tests.T05CappedClient.ordered` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Tutorial05PhysicalCompletion:139](../../tests/lean/dist/Tutorial05PhysicalCompletion.lean#L139) | `VeriTile.Tests.T05PhysicalCompletion.registered_last_word` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Tutorial05PhysicalJudgment:144](../../tests/lean/dist/Tutorial05PhysicalJudgment.lean#L144) | `VeriTile.Bench.T05.BF16.PhysicalClient.tail_readback` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Tutorial05PhysicalJudgment:174](../../tests/lean/dist/Tutorial05PhysicalJudgment.lean#L174) | `VeriTile.Bench.T05.BF16.PhysicalClient.pilot_tail_readback` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Tutorial05PhysicalJudgment:195](../../tests/lean/dist/Tutorial05PhysicalJudgment.lean#L195) | `VeriTile.Bench.T05.BF16.PhysicalClient.tail_source_ordered` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Tutorial05SourceOrderedRanks:12](../../tests/lean/dist/Tutorial05SourceOrderedRanks.lean#L12) | `VeriTile.Bench.T05.BF16.SourceOrderedRanks.destination_outputs` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Tutorial06ReachableAdmission:22](../../tests/lean/dist/Tutorial06ReachableAdmission.lean#L22) | `VeriTile.Tests.T06ReachableAdmission.four_fired_and_admitted` | `same_rank_stream_join_order` | Unchanged |
| [Tutorial06ShardBarrier:144](../../tests/lean/dist/Tutorial06ShardBarrier.lean#L144) | `VeriTile.Tests.T06ShardBarrier.two_by_three_host_barrier_hb` | `same_rank_current_stream_order, same_rank_stream_join_order` | Unchanged |
| [Tutorial06ShardBarrier:272](../../tests/lean/dist/Tutorial06ShardBarrier.lean#L272) | `VeriTile.Tests.T06ShardBarrier.two_by_three_completed_host_barrier_hb` | `same_rank_current_stream_order, same_rank_stream_join_order` | Unchanged |
| [Tutorial06ShardBarrierAdmitted:305](../../tests/lean/dist/Tutorial06ShardBarrierAdmitted.lean#L305) | `VeriTile.Tests.T06ShardBarrierAdmitted.two_by_three_completed_hb_admitted_full` | `same_rank_current_stream_order, same_rank_stream_join_order` | Unchanged |
| [Tutorial06ShardBarrierAdmitted:363](../../tests/lean/dist/Tutorial06ShardBarrierAdmitted.lean#L363) | `VeriTile.Tests.T06ShardBarrierAdmitted.two_by_three_completed_hb_runAdmitted` | `same_rank_stream_join_order` | Unchanged |
| [Tutorial06WholeGrid:900](../../tests/lean/dist/Tutorial06WholeGrid.lean#L900) | `VeriTile.Tests.T06WholeGrid.end_to_end_composed_with_signed_t05` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
| [Tutorial08CombinedHandoff:42](../../tests/lean/dist/Tutorial08CombinedHandoff.lean#L42) | `VeriTile.Tests.T08CombinedHandoff.combined_single_call` | `same_rank_current_stream_order` | Unchanged |
| [Tutorial08MeshHandoff:22](../../tests/lean/dist/Tutorial08MeshHandoff.lean#L22) | `VeriTile.Tests.T08MeshHandoff.either_order` | `same_rank_current_stream_order` | Unchanged |

### Trust output

| Site | Name | Selector | Evidence | Action |
|---|---|---|---|---|
| [Contract:328](../../bench/dist/moe/all_to_all_single_2d/Contract.lean#L328) | `host_barrier_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [Contract:323](../../bench/dist/moe/all_to_all_single_2d/Contract.lean#L323) | `single_call_correct` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [Grid:221](../../bench/dist/moe/all_to_all_single_2d/Proofs/Grid.lean#L221) | `wide_correct` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [GridAdmission:345](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridAdmission.lean#L345) | `barriers_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [HostBarrier:483](../../bench/dist/moe/all_to_all_single_2d/Proofs/HostBarrier.lean#L483) | `midMarker_plan` | `same_rank_current_stream_order` | trace | Unchanged |
| [HostBarrier:484](../../bench/dist/moe/all_to_all_single_2d/Proofs/HostBarrier.lean#L484) | `midTeam_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [HostBarrier:486](../../bench/dist/moe/all_to_all_single_2d/Proofs/HostBarrier.lean#L486) | `trailTeam_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [SingleCall:4910](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4910) | `completes` | `same_rank_current_stream_order` | trace | Unchanged |
| [SingleCall:4907](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4907) | `drf` | `same_rank_current_stream_order` | trace | Unchanged |
| [SingleCall:4911](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4911) | `implements_all` | `same_rank_current_stream_order` | trace | Unchanged |
| [SingleCall:4905](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4905) | `mid_run_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [SingleCall:4906](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4906) | `trail_run_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [Staging:162](../../bench/dist/moe/all_to_all_single_2d/Proofs/Staging.lean#L162) | `marker_plan` | `same_rank_current_stream_order` | trace | Unchanged |
| [Staging:163](../../bench/dist/moe/all_to_all_single_2d/Proofs/Staging.lean#L163) | `staged_correct` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [BarrierSite:3724](../../bench/dist/moe/allgather_group_gemm/Proofs/BarrierSite.lean#L3724) | `barrier_launch_values` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [BarrierSite:3082](../../bench/dist/moe/allgather_group_gemm/Proofs/BarrierSite.lean#L3082) | `consumer_barrier_corresponds_to_consumer_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [BarrierSite:3025](../../bench/dist/moe/allgather_group_gemm/Proofs/BarrierSite.lean#L3025) | `consumer_barrier_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [BarrierSite:3632](../../bench/dist/moe/allgather_group_gemm/Proofs/BarrierSite.lean#L3632) | `rawFrontendLaunch_transfers` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [Launch:497](../../bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean#L497) | `consumer_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [Launch:557](../../bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean#L557) | `launch_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [Launch:643](../../bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean#L643) | `launch_values` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [RoutingKernels:1439](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingKernels.lean#L1439) | `atomic_order_independent_consumer_output` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [RoutingKernels:1713](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingKernels.lean#L1713) | `demo_two_atomic_orders_distinct_tables_same_output` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [RoutingKernels:1432](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingKernels.lean#L1432) | `routing_to_consumer_barrier_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [RoutingKernels:1425](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingKernels.lean#L1425) | `routing_to_consumer_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [Correct:584](../../bench/dist/tutorials/T04/Correct.lean#L584) | `guardedLaunch_combine_correct` | `same_rank_current_stream_order` | trace | Unchanged |
| [Correct:583](../../bench/dist/tutorials/T04/Correct.lean#L583) | `guardedLaunch_dispatch_correct` | `same_rank_current_stream_order` | trace | Unchanged |
| [Correct:510](../../bench/dist/tutorials/T04/Correct.lean#L510) | `hostReturn_combine_correct` | `same_rank_current_stream_order` | trace | Unchanged |
| [Correct:509](../../bench/dist/tutorials/T04/Correct.lean#L509) | `hostReturn_dispatch_correct` | `same_rank_current_stream_order` | trace | Unchanged |
| [Correct:519](../../bench/dist/tutorials/T04/Correct.lean#L519) | `wholeLaunch_combine_correct` | `same_rank_current_stream_order` | trace | Unchanged |
| [Correct:518](../../bench/dist/tutorials/T04/Correct.lean#L518) | `wholeLaunch_dispatch_correct` | `same_rank_current_stream_order` | trace | Unchanged |
| [GuardedCorrect:79](../../bench/dist/tutorials/T04/Proofs/GuardedCorrect.lean#L79) | `guarded_safe` | `same_rank_current_stream_order` | trace | Unchanged |
| [HostReturnGrid:5836](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L5836) | `completes` | `same_rank_current_stream_order` | trace | Unchanged |
| [HostReturnGrid:5824](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L5824) | `delivery_hb_host_read` | `same_rank_current_stream_order` | trace | Unchanged |
| [HostReturnGrid:5825](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L5825) | `drf` | `same_rank_current_stream_order` | trace | Unchanged |
| [HostReturnGrid:5834](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L5834) | `implements_all_combine` | `same_rank_current_stream_order` | trace | Unchanged |
| [HostReturnGrid:5833](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L5833) | `implements_all_dispatch` | `same_rank_current_stream_order` | trace | Unchanged |
| [HostReturnGrid:5828](../../bench/dist/tutorials/T04/Proofs/HostReturnGrid.lean#L5828) | `safe` | `same_rank_current_stream_order` | trace | Unchanged |
| [WholeCorrect:850](../../bench/dist/tutorials/T04/Proofs/WholeCorrect.lean#L850) | `whole_completes` | `same_rank_current_stream_order` | trace | Unchanged |
| [WholeCorrect:847](../../bench/dist/tutorials/T04/Proofs/WholeCorrect.lean#L847) | `whole_drf` | `same_rank_current_stream_order` | trace | Unchanged |
| [Correct:292](../../bench/dist/tutorials/T05/Correct.lean#L292) | `physical_ordered_launch` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Correct:241](../../bench/dist/tutorials/T05/Correct.lean#L241) | `ready_scatter_decode` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Correct:380](../../bench/dist/tutorials/T05/Correct.lean#L380) | `source_ordered_launch` | `t05_current_stream_order, t05_host_scatter_copy` | pin | Unchanged |
| [Correct:245](../../bench/dist/tutorials/T05/Correct.lean#L245) | `source_output_on_completion` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Correct:243](../../bench/dist/tutorials/T05/Correct.lean#L243) | `valid_output_on_completion` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Correct:344](../../bench/dist/tutorials/T05/Correct.lean#L344) | `valid_output_on_physical_completion` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [CappedGridLaunch:142](../../bench/dist/tutorials/T05/Proofs/CappedGridLaunch.lean#L142) | `source_ordered_launch` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [ReachableAdmission:145](../../bench/dist/tutorials/T06/Proofs/ReachableAdmission.lean#L145) | `reachable_admission` | `same_rank_stream_join_order` | trace | Unchanged |
| [ReturnToReader:362](../../bench/dist/tutorials/T06/Proofs/ReturnToReader.lean#L362) | `marker_plan` | `same_rank_current_stream_order` | trace | Unchanged |
| [ShardBarrier:3021](../../bench/dist/tutorials/T06/Proofs/ShardBarrier.lean#L3021) | `delivery_hb_reader` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [ShardBarrier:887](../../bench/dist/tutorials/T06/Proofs/ShardBarrier.lean#L887) | `reachable_admission` | `same_rank_stream_join_order` | trace | Unchanged |
| [ShardBarrierAdmitted:258](../../bench/dist/tutorials/T06/Proofs/ShardBarrierAdmitted.lean#L258) | `delivery_hb_reader_runAdmitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [WholeGrid:1312](../../bench/dist/tutorials/T06/Proofs/WholeGrid.lean#L1312) | `whole_grid_reachable_admission` | `same_rank_stream_join_order` | trace | Unchanged |
| [Correct:90](../../bench/dist/tutorials/T07/Correct.lean#L90) | `t07_implementsAll` | `same_rank_current_stream_order` | trace | Unchanged |
| [FP16Exact:946](../../bench/dist/tutorials/T07/FP16Exact.lean#L946) | `t07_implementsAll_fp16_exact` | `same_rank_current_stream_order` | pin | Unchanged |
| [AllSchedules:6171](../../bench/dist/tutorials/T07/Proofs/AllSchedules.lean#L6171) | `t07_implementsAll` | `same_rank_current_stream_order` | trace | Unchanged |
| [AllSchedules:6172](../../bench/dist/tutorials/T07/Proofs/AllSchedules.lean#L6172) | `t07_relay_hb` | `same_rank_current_stream_order` | trace | Unchanged |
| [RelayOrder:824](../../bench/dist/tutorials/T07/Proofs/RelayOrder.lean#L824) | `relay_hb_chain` | `same_rank_current_stream_order` | trace | Unchanged |
| [CombinedHandoff:2893](../../bench/dist/tutorials/T08/Proofs/CombinedHandoff.lean#L2893) | `combined_completes` | `same_rank_current_stream_order` | trace | Unchanged |
| [CombinedHandoff:2892](../../bench/dist/tutorials/T08/Proofs/CombinedHandoff.lean#L2892) | `combined_implements_all` | `same_rank_current_stream_order` | trace | Unchanged |
| [MeshHandoff:204](../../bench/dist/tutorials/T08/Proofs/MeshHandoff.lean#L204) | `committed` | `same_rank_current_stream_order` | trace | Unchanged |
| [MeshHandoff:203](../../bench/dist/tutorials/T08/Proofs/MeshHandoff.lean#L203) | `ready_to_copy` | `same_rank_current_stream_order` | trace | Unchanged |
| [MeshPublication:113](../../bench/dist/tutorials/T08/Proofs/MeshPublication.lean#L113) | `scheduled_handoff` | `same_rank_current_stream_order` | trace | Unchanged |
| [CurrentStreamOrder:129](../../tests/lean/dist/CurrentStreamOrder.lean#L129) | `bareOrdered` | `same_rank_current_stream_order` | pin | Unchanged |
| [CurrentStreamOrder:151](../../tests/lean/dist/CurrentStreamOrder.lean#L151) | `bothOrdered` | `same_rank_current_stream_order` | pin | Unchanged |
| [CurrentStreamOrder:545](../../tests/lean/dist/CurrentStreamOrder.lean#L545) | `d1BarrierToCopySourcePlan` | `same_rank_current_stream_order` | pin | Unchanged |
| [CurrentStreamOrder:117](../../tests/lean/dist/CurrentStreamOrder.lean#L117) | `sourceCompletion` | `same_rank_current_stream_order` | pin | Unchanged |
| [CurrentStreamOrder:497](../../tests/lean/dist/CurrentStreamOrder.lean#L497) | `t04CombineSourcePlan` | `same_rank_current_stream_order` | pin | Unchanged |
| [CurrentStreamOrder:490](../../tests/lean/dist/CurrentStreamOrder.lean#L490) | `t04DispatchSourcePlan` | `same_rank_current_stream_order` | pin | Unchanged |
| [CurrentStreamOrder:923](../../tests/lean/dist/CurrentStreamOrder.lean#L923) | `t05GuardedEdge` | `same_rank_current_stream_order` | pin | Unchanged |
| [CurrentStreamOrder:299](../../tests/lean/dist/CurrentStreamOrder.lean#L299) | `t07AwaitToPutSourcePlan` | `same_rank_current_stream_order` | pin | Unchanged |
| [CurrentStreamOrder:140](../../tests/lean/dist/CurrentStreamOrder.lean#L140) | `usingWrappedOrdered` | `same_rank_current_stream_order` | pin | Unchanged |
| [D1AllToAllSingle2D:301](../../tests/lean/dist/D1AllToAllSingle2D.lean#L301) | `midStreamUse_checked` | `same_rank_current_stream_order` | trace | Unchanged |
| [D1AllToAllSingle2D:296](../../tests/lean/dist/D1AllToAllSingle2D.lean#L296) | `single_call_3rank_ownRank_client` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [D1AllToAllSingle2D:298](../../tests/lean/dist/D1AllToAllSingle2D.lean#L298) | `source_and_host_barrier_client` | `same_rank_stream_join_order` | trace | Unchanged |
| [D1Grid:98](../../tests/lean/dist/D1Grid.lean#L98) | `staged_and_complete` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [D1Narrow:372](../../tests/lean/dist/D1Narrow.lean#L372) | `admitted_run` | `same_rank_stream_join_order` | trace | Unchanged |
| [D6BarrierSite:193](../../tests/lean/dist/D6BarrierSite.lean#L193) | `barrier_correspondence_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6BarrierSite:186](../../tests/lean/dist/D6BarrierSite.lean#L186) | `barrier_launch_values_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6BarrierSite:200](../../tests/lean/dist/D6BarrierSite.lean#L200) | `raw_frontend_correspondence_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6RoutingKernels:213](../../tests/lean/dist/D6RoutingKernels.lean#L213) | `routing_barrier_launch_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6RoutingKernels:206](../../tests/lean/dist/D6RoutingKernels.lean#L206) | `two_atomic_orders_consumer_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SignalWaitD9Trust:49](../../tests/lean/dist/SignalWaitD9Trust.lean#L49) | `VeriTile.Bench.T04.hostReturn_combine_correct` | `same_rank_current_stream_order` | pin | Unchanged |
| [SignalWaitD9Trust:42](../../tests/lean/dist/SignalWaitD9Trust.lean#L42) | `VeriTile.Bench.T04.hostReturn_dispatch_correct` | `same_rank_current_stream_order` | pin | Unchanged |
| [SignalWaitD9Trust:70](../../tests/lean/dist/SignalWaitD9Trust.lean#L70) | `VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_completes` | `same_rank_current_stream_order` | pin | Unchanged |
| [SignalWaitD9Trust:63](../../tests/lean/dist/SignalWaitD9Trust.lean#L63) | `VeriTile.Bench.T07.t07_implementsAll` | `same_rank_current_stream_order` | pin | Unchanged |
| [StreamJoinOrder:218](../../tests/lean/dist/StreamJoinOrder.lean#L218) | `VeriTile.Bench.T06.StreamJoins.sourceHandoff` | `same_rank_stream_join_order` | trace | Unchanged |
| [StreamJoinOrder:83](../../tests/lean/dist/StreamJoinOrder.lean#L83) | `VeriTile.Dist.StreamJoinOrder.SourceHandoff.requiresOrder` | `same_rank_stream_join_order` | pin | Unchanged |
| [StreamJoinOrder:93](../../tests/lean/dist/StreamJoinOrder.lean#L93) | `VeriTile.Tests.StreamJoinOrder.bareOrdered` | `same_rank_stream_join_order` | pin | Unchanged |
| [T07AllSchedules:424](../../tests/lean/dist/T07AllSchedules.lean#L424) | `multiNode_implementsAll` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07AllSchedules:425](../../tests/lean/dist/T07AllSchedules.lean#L425) | `multiNode_relay_hb_0_to_3` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07AllSchedules:430](../../tests/lean/dist/T07AllSchedules.lean#L430) | `relayStreamUse_checked` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07AllSchedules:426](../../tests/lean/dist/T07AllSchedules.lean#L426) | `straddle_implementsAll` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07FP16Exact:735](../../tests/lean/dist/T07FP16Exact.lean#L735) | `closed_run_two_orders` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07FP16Exact:700](../../tests/lean/dist/T07FP16Exact.lean#L700) | `multiNode_concrete_cell_two_orders` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07FP16Exact:693](../../tests/lean/dist/T07FP16Exact.lean#L693) | `multiNode_implementsAll_fp16_exact` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07FP16Exact:707](../../tests/lean/dist/T07FP16Exact.lean#L707) | `neg_t07_conclusion_fails_without_exactDot` | `same_rank_current_stream_order` | pin | Unchanged |
| [TrustAssumptions:170](../../tests/lean/dist/TrustAssumptions.lean#L170) | `usingA15` | `t05_host_scatter_copy` | pin | Unchanged |
| [TrustAssumptions:182](../../tests/lean/dist/TrustAssumptions.lean#L182) | `usingA20` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [TrustAssumptions:104](../../tests/lean/dist/TrustAssumptions.lean#L104) | `usingT05CurrentStream` | `t05_current_stream_order` | pin | Unchanged |
| [Tutorial05:73](../../tests/lean/dist/Tutorial05.lean#L73) | `t05` | `t05_current_stream_order, t05_host_scatter_copy` | pin | Unchanged |
| [Tutorial05CappedGrid:109](../../tests/lean/dist/Tutorial05CappedGrid.lean#L109) | `ordered` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Tutorial05PhysicalCompletion:274](../../tests/lean/dist/Tutorial05PhysicalCompletion.lean#L274) | `completed_last_word` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Tutorial05PhysicalCompletion:161](../../tests/lean/dist/Tutorial05PhysicalCompletion.lean#L161) | `registered_last_word` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Tutorial05PhysicalJudgment:189](../../tests/lean/dist/Tutorial05PhysicalJudgment.lean#L189) | `pilot_tail_readback` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Tutorial05PhysicalJudgment:170](../../tests/lean/dist/Tutorial05PhysicalJudgment.lean#L170) | `tail_readback` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Tutorial05PhysicalJudgment:206](../../tests/lean/dist/Tutorial05PhysicalJudgment.lean#L206) | `tail_source_ordered` | `t05_current_stream_order, t05_host_scatter_copy` | pin | Unchanged |
| [Tutorial05SourceOrderedRanks:38](../../tests/lean/dist/Tutorial05SourceOrderedRanks.lean#L38) | `destination_outputs` | `t05_current_stream_order, t05_host_scatter_copy` | pin | Unchanged |
| [Tutorial06ReachableAdmission:53](../../tests/lean/dist/Tutorial06ReachableAdmission.lean#L53) | `four_fired_and_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [Tutorial06ShardBarrier:303](../../tests/lean/dist/Tutorial06ShardBarrier.lean#L303) | `two_by_three_completed_host_barrier_hb` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [Tutorial06ShardBarrier:170](../../tests/lean/dist/Tutorial06ShardBarrier.lean#L170) | `two_by_three_host_barrier_hb` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [Tutorial06ShardBarrierAdmitted:45](../../tests/lean/dist/Tutorial06ShardBarrierAdmitted.lean#L45) | `t06_shard_barrier_to_reduce_checked` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial06ShardBarrierAdmitted:139](../../tests/lean/dist/Tutorial06ShardBarrierAdmitted.lean#L139) | `t06_shard_world_joins_checked` | `same_rank_stream_join_order` | trace | Unchanged |
| [Tutorial06ShardBarrierAdmitted:353](../../tests/lean/dist/Tutorial06ShardBarrierAdmitted.lean#L353) | `two_by_three_completed_hb_admitted_full` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [Tutorial06ShardBarrierAdmitted:410](../../tests/lean/dist/Tutorial06ShardBarrierAdmitted.lean#L410) | `two_by_three_completed_hb_runAdmitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [Tutorial06Stream:36](../../tests/lean/dist/Tutorial06Stream.lean#L36) | `marker_plan` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial06WholeGrid:965](../../tests/lean/dist/Tutorial06WholeGrid.lean#L965) | `end_to_end_composed_with_signed_t05` | `t05_current_stream_order, t05_host_scatter_copy` | pin | Unchanged |
| [Tutorial08CombinedHandoff:118](../../tests/lean/dist/Tutorial08CombinedHandoff.lean#L118) | `combined_single_call` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial08MeshHandoff:58](../../tests/lean/dist/Tutorial08MeshHandoff.lean#L58) | `either_order` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial08ProducerSchedule:48](../../tests/lean/dist/Tutorial08ProducerSchedule.lean#L48) | `both_orders` | `same_rank_current_stream_order` | trace | Unchanged |

## Unguarded prints to reconcile before signature

This list deliberately overestimates which prints could cite a selector.
Keep the names. A changed report requires separate review.
The numbers point to commands, not to declaration headers.

| File | Command lines |
|---|---|
| [bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/AlignedExtract.lean](../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/AlignedExtract.lean#L340) | 340, 502, 503 |
| [bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/AlignedLaunch.lean](../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/AlignedLaunch.lean#L149) | 149 |
| [bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/AlignedRows.lean](../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/AlignedRows.lean#L203) | 203, 205, 211 |
| [bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/CollapsedK11Refutation.lean](../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/CollapsedK11Refutation.lean#L763) | 763, 765, 767, 769, 771, 773 |
| [bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/FlagReuse.lean](../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/FlagReuse.lean#L740) | 740, 741, 742, 743, 744 |
| [bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/MetadataHandoff.lean](../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/MetadataHandoff.lean#L891) | 891, 892, 893, 894, 895 |
| [bench/dist/moe/moe_reduce_ar/Proofs/Producer.lean](../../bench/dist/moe/moe_reduce_ar/Proofs/Producer.lean#L158) | 158, 159, 160, 161 |
| [bench/dist/moe/moe_reduce_ar/Proofs/RawSoundBarrier.lean](../../bench/dist/moe/moe_reduce_ar/Proofs/RawSoundBarrier.lean#L224) | 224, 225, 226, 227, 228, 229, 230, 231 |
| [bench/dist/moe/moe_reduce_ar/Proofs/Rounding.lean](../../bench/dist/moe/moe_reduce_ar/Proofs/Rounding.lean#L830) | 830, 831, 832, 833, 834, 835, 836, 837, 838, 839, 840, 841, 842 |
| [bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean](../../bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean#L3694) | 3694, 3695 |
| [bench/dist/moe/moe_reduce_ar/Proofs/UnifiedScaledLaunch.lean](../../bench/dist/moe/moe_reduce_ar/Proofs/UnifiedScaledLaunch.lean#L2233) | 2233 |
| [bench/dist/moe/moe_reduce_ar/Proofs/UnifiedScaledProofs.lean](../../bench/dist/moe/moe_reduce_ar/Proofs/UnifiedScaledProofs.lean#L1691) | 1691, 1692, 1693, 1694, 1695, 1696 |
| [bench/dist/moe/moe_reduce_ar/Proofs/UnifiedScaledRawTransfer.lean](../../bench/dist/moe/moe_reduce_ar/Proofs/UnifiedScaledRawTransfer.lean#L1813) | 1813, 1814, 1815, 1816, 1817, 1818, 1819 |
| [bench/dist/moe/moe_reduce_rs/Proofs/ConsumerComposition.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/ConsumerComposition.lean#L1661) | 1661, 1662, 1663, 1664, 1665, 1666, 1667, 1668, 1669, 1670, 1671, 1672, 1673 |
| [bench/dist/moe/moe_reduce_rs/Proofs/CounterRepair.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/CounterRepair.lean#L179) | 179, 180 |
| [bench/dist/moe/moe_reduce_rs/Proofs/FP16Rounding.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/FP16Rounding.lean#L816) | 816, 817, 818, 819, 820, 821, 822 |
| [bench/dist/moe/moe_reduce_rs/Proofs/RingConsumerImplements.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/RingConsumerImplements.lean#L1110) | 1110, 1111, 1112, 1113 |
| [bench/dist/moe/moe_reduce_rs/Proofs/RingConsumerNegative.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/RingConsumerNegative.lean#L3482) | 3482, 3483, 3484, 3485, 3486 |
| [bench/dist/p2p/Kernels.lean](../../bench/dist/p2p/Kernels.lean#L143) | 143 |
| [bench/dist/tutorials/T01/Negative.lean](../../bench/dist/tutorials/T01/Negative.lean#L98) | 98 |
| [bench/dist/tutorials/T01/Proofs/OriginalRace.lean](../../bench/dist/tutorials/T01/Proofs/OriginalRace.lean#L223) | 223, 224 |
| [bench/dist/tutorials/T01/Proofs/Retirement.lean](../../bench/dist/tutorials/T01/Proofs/Retirement.lean#L306) | 306, 362 |
| [bench/dist/tutorials/T01/Proofs/SecondPublish.lean](../../bench/dist/tutorials/T01/Proofs/SecondPublish.lean#L519) | 519 |
| [bench/dist/tutorials/T01/Proofs/SecondRetire.lean](../../bench/dist/tutorials/T01/Proofs/SecondRetire.lean#L174) | 174 |
| [bench/dist/tutorials/T01/Proofs/WholeAppendixCorrespondence.lean](../../bench/dist/tutorials/T01/Proofs/WholeAppendixCorrespondence.lean#L1740) | 1740, 1741, 1742, 1743, 1744 |
| [bench/dist/tutorials/T03/Proofs/AllSchedules.lean](../../bench/dist/tutorials/T03/Proofs/AllSchedules.lean#L237) | 237, 260, 331, 723 |
| [bench/dist/tutorials/T03/Proofs/HostInit.lean](../../bench/dist/tutorials/T03/Proofs/HostInit.lean#L259) | 259 |
| [bench/dist/tutorials/T03/Proofs/Publication.lean](../../bench/dist/tutorials/T03/Proofs/Publication.lean#L271) | 271, 272 |
| [bench/dist/tutorials/T04/Proofs/HostRow.lean](../../bench/dist/tutorials/T04/Proofs/HostRow.lean#L168) | 168 |
| [bench/dist/tutorials/T04/Proofs/HostRowQuiet.lean](../../bench/dist/tutorials/T04/Proofs/HostRowQuiet.lean#L169) | 169 |
| [bench/dist/tutorials/T04/Proofs/WholeDrop.lean](../../bench/dist/tutorials/T04/Proofs/WholeDrop.lean#L242) | 242 |
| [bench/dist/tutorials/T05/Proofs/PersistentLaunch.lean](../../bench/dist/tutorials/T05/Proofs/PersistentLaunch.lean#L320) | 320, 321 |
| [bench/dist/tutorials/T05/Proofs/PersistentSegment.lean](../../bench/dist/tutorials/T05/Proofs/PersistentSegment.lean#L212) | 212, 213 |
| [bench/dist/tutorials/T06/Proofs/ErasedWorld.lean](../../bench/dist/tutorials/T06/Proofs/ErasedWorld.lean#L171) | 171, 173 |
| [bench/dist/tutorials/T06/Proofs/FullHostGrid.lean](../../bench/dist/tutorials/T06/Proofs/FullHostGrid.lean#L192) | 192, 198, 199, 200, 201 |
| [bench/dist/tutorials/T06/Proofs/FullHostMasked.lean](../../bench/dist/tutorials/T06/Proofs/FullHostMasked.lean#L63) | 63, 321, 331 |
| [bench/dist/tutorials/T06/Proofs/FullHostReach.lean](../../bench/dist/tutorials/T06/Proofs/FullHostReach.lean#L181) | 181, 182, 183 |
| [bench/dist/tutorials/T06/Proofs/HostShardBalance.lean](../../bench/dist/tutorials/T06/Proofs/HostShardBalance.lean#L247) | 247 |
| [bench/dist/tutorials/T06/Proofs/HostShardDRF.lean](../../bench/dist/tutorials/T06/Proofs/HostShardDRF.lean#L646) | 646 |
| [bench/dist/tutorials/T06/Proofs/HostShardDelivery.lean](../../bench/dist/tutorials/T06/Proofs/HostShardDelivery.lean#L516) | 516, 518, 520, 522, 524, 526, 528, 530, 532, 534, 536, 538 |
| [bench/dist/tutorials/T06/Proofs/HostShardEnd.lean](../../bench/dist/tutorials/T06/Proofs/HostShardEnd.lean#L436) | 436, 438, 440, 442, 444, 446, 448, 450, 452 |
| [bench/dist/tutorials/T06/Proofs/HostShardFired.lean](../../bench/dist/tutorials/T06/Proofs/HostShardFired.lean#L132) | 132, 134, 136, 138 |
| [bench/dist/tutorials/T06/Proofs/HostShardFiring.lean](../../bench/dist/tutorials/T06/Proofs/HostShardFiring.lean#L105) | 105 |
| [bench/dist/tutorials/T06/Proofs/HostShardFlags.lean](../../bench/dist/tutorials/T06/Proofs/HostShardFlags.lean#L425) | 425, 427, 429, 431, 433 |
| [bench/dist/tutorials/T06/Proofs/HostShardHandoff.lean](../../bench/dist/tutorials/T06/Proofs/HostShardHandoff.lean#L442) | 442, 444, 446, 448, 450, 452 |
| [bench/dist/tutorials/T06/Proofs/HostShardLocal.lean](../../bench/dist/tutorials/T06/Proofs/HostShardLocal.lean#L321) | 321, 323, 325, 327, 329, 331, 333, 335, 337 |
| [bench/dist/tutorials/T06/Proofs/HostShardMarkers.lean](../../bench/dist/tutorials/T06/Proofs/HostShardMarkers.lean#L273) | 273, 275, 277, 279, 281, 283, 285 |
| [bench/dist/tutorials/T06/Proofs/HostShardMatch.lean](../../bench/dist/tutorials/T06/Proofs/HostShardMatch.lean#L325) | 325, 326 |
| [bench/dist/tutorials/T06/Proofs/HostShardOrdered.lean](../../bench/dist/tutorials/T06/Proofs/HostShardOrdered.lean#L28) | 28, 30 |
| [bench/dist/tutorials/T06/Proofs/HostShardOrders.lean](../../bench/dist/tutorials/T06/Proofs/HostShardOrders.lean#L120) | 120, 122, 124, 126 |
| [bench/dist/tutorials/T06/Proofs/HostShardPrefix.lean](../../bench/dist/tutorials/T06/Proofs/HostShardPrefix.lean#L135) | 135, 137 |
| [bench/dist/tutorials/T06/Proofs/HostShardProgress.lean](../../bench/dist/tutorials/T06/Proofs/HostShardProgress.lean#L626) | 626, 628, 630 |
| [bench/dist/tutorials/T06/Proofs/HostShardReady.lean](../../bench/dist/tutorials/T06/Proofs/HostShardReady.lean#L313) | 313, 315, 317, 319, 321, 323, 325, 327 |
| [bench/dist/tutorials/T06/Proofs/HostShardResult.lean](../../bench/dist/tutorials/T06/Proofs/HostShardResult.lean#L88) | 88 |
| [bench/dist/tutorials/T06/Proofs/HostShardSafety.lean](../../bench/dist/tutorials/T06/Proofs/HostShardSafety.lean#L374) | 374, 376, 378, 380 |
| [bench/dist/tutorials/T06/Proofs/HostShardScatter.lean](../../bench/dist/tutorials/T06/Proofs/HostShardScatter.lean#L439) | 439, 441, 443, 445, 447, 449, 451 |
| [bench/dist/tutorials/T06/Proofs/HostShardStale.lean](../../bench/dist/tutorials/T06/Proofs/HostShardStale.lean#L155) | 155, 157, 159, 161, 163, 165, 167 |
| [bench/dist/tutorials/T06/Proofs/HostShardStaleDone.lean](../../bench/dist/tutorials/T06/Proofs/HostShardStaleDone.lean#L97) | 97 |
| [bench/dist/tutorials/T06/Proofs/HostShardStream.lean](../../bench/dist/tutorials/T06/Proofs/HostShardStream.lean#L243) | 243, 245, 247, 249, 251, 253, 255, 257, 259, 378, 380, 383, 385, 412, 414, 441 |
| [bench/dist/tutorials/T06/Proofs/HostShardStreamSound.lean](../../bench/dist/tutorials/T06/Proofs/HostShardStreamSound.lean#L552) | 552, 554, 556, 558, 560, 562, 564, 566, 568, 570, 572, 574, 576, 578, 580, 582, 584, 586 |
| [bench/dist/tutorials/T07/Proofs/Publication.lean](../../bench/dist/tutorials/T07/Proofs/Publication.lean#L269) | 269 |
| [bench/equiv/ag_gemm_overlap/Equiv.lean](../../bench/equiv/ag_gemm_overlap/Equiv.lean#L166) | 166, 910, 981, 1338, 1339, 1340, 1341 |
| [bench/equiv/ag_gemm_overlap/SeqLaunch.lean](../../bench/equiv/ag_gemm_overlap/SeqLaunch.lean#L1202) | 1202, 1203 |
| [bench/equiv/ag_gemm_overlap/SeqProof.lean](../../bench/equiv/ag_gemm_overlap/SeqProof.lean#L4875) | 4875, 4876, 4877, 4878, 4879, 4880 |
| [bench/equiv/ag_gemm_overlap/T07ChunkedLink.lean](../../bench/equiv/ag_gemm_overlap/T07ChunkedLink.lean#L2337) | 2337, 2338, 2339, 2340, 2341, 2342, 2343, 2344, 2345, 2346, 2347, 2348 |
| [bench/equiv/gemm_rs_overlap/Concrete.lean](../../bench/equiv/gemm_rs_overlap/Concrete.lean#L319) | 319, 320, 321 |
| [bench/equiv/gemm_rs_overlap/Equiv.lean](../../bench/equiv/gemm_rs_overlap/Equiv.lean#L1963) | 1963, 1964, 1965, 1966, 1967, 1968, 1969, 1970 |
| [bench/equiv/gemm_rs_overlap/Negative.lean](../../bench/equiv/gemm_rs_overlap/Negative.lean#L1451) | 1451, 1452, 1453, 1454, 1455 |
| [bench/equiv/gemm_rs_overlap/Sequential.lean](../../bench/equiv/gemm_rs_overlap/Sequential.lean#L2587) | 2587, 2588, 2589 |
| [tests/lean/Dist/Protocol/OneShotFlagAgGemm.lean](../../tests/lean/Dist/Protocol/OneShotFlagAgGemm.lean#L131) | 131, 132 |
| [tests/lean/DistEvalMutants.lean](../../tests/lean/DistEvalMutants.lean#L646) | 646, 679, 680, 681, 682, 683, 684, 685, 686, 687, 688, 689, 690, 691, 692, 693, 694, 695, 696, 697, 698, 699, 700, 701, 702, 703, 704 |
| [tests/lean/dist/D1CopyGrid.lean](../../tests/lean/dist/D1CopyGrid.lean#L78) | 78, 79, 80 |
| [tests/lean/dist/D1ReuseCut.lean](../../tests/lean/dist/D1ReuseCut.lean#L162) | 162, 164, 385, 422 |
| [tests/lean/dist/D2AlignedRows.lean](../../tests/lean/dist/D2AlignedRows.lean#L132) | 132 |
| [tests/lean/dist/D2K11Refutation.lean](../../tests/lean/dist/D2K11Refutation.lean#L65) | 65, 67, 69, 71, 73 |
| [tests/lean/dist/D2ScanLanes.lean](../../tests/lean/dist/D2ScanLanes.lean#L474) | 474, 475, 476, 477, 478, 479, 480, 481, 482 |
| [tests/lean/dist/D3ForwardingModel.lean](../../tests/lean/dist/D3ForwardingModel.lean#L542) | 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557 |
| [tests/lean/dist/D3ForwardingNoIntraBar.lean](../../tests/lean/dist/D3ForwardingNoIntraBar.lean#L377) | 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387 |
| [tests/lean/dist/D3K11FlagReuse.lean](../../tests/lean/dist/D3K11FlagReuse.lean#L273) | 273, 274, 275, 276, 277, 278, 279 |
| [tests/lean/dist/D3K11FlagReuseOwnRank.lean](../../tests/lean/dist/D3K11FlagReuseOwnRank.lean#L389) | 389, 390, 391, 392, 393, 394, 395 |
| [tests/lean/dist/D3RepairedModel.lean](../../tests/lean/dist/D3RepairedModel.lean#L503) | 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520 |
| [tests/lean/dist/D3WholeLaunch.lean](../../tests/lean/dist/D3WholeLaunch.lean#L705) | 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 718, 719 |
| [tests/lean/dist/D4ReadyStore.lean](../../tests/lean/dist/D4ReadyStore.lean#L126) | 126, 127, 128, 132, 133, 134 |
| [tests/lean/dist/D4RingConsumer.lean](../../tests/lean/dist/D4RingConsumer.lean#L167) | 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 257, 258 |
| [tests/lean/dist/D5RepairedSource.lean](../../tests/lean/dist/D5RepairedSource.lean#L225) | 225, 226, 227, 228, 229, 230, 231, 232, 233, 234 |
| [tests/lean/dist/D5RestCompiled.lean](../../tests/lean/dist/D5RestCompiled.lean#L416) | 416, 417, 418, 419, 420, 421, 422, 423 |
| [tests/lean/dist/D5ScaledRawTransfer.lean](../../tests/lean/dist/D5ScaledRawTransfer.lean#L259) | 259, 260, 261, 262, 263, 264 |
| [tests/lean/dist/D5UnifiedScaledLaunch.lean](../../tests/lean/dist/D5UnifiedScaledLaunch.lean#L336) | 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346 |
| [tests/lean/dist/T01OriginalRace.lean](../../tests/lean/dist/T01OriginalRace.lean#L16) | 16 |
| [tests/lean/dist/T01WholeAppendixCorrespondence.lean](../../tests/lean/dist/T01WholeAppendixCorrespondence.lean#L204) | 204, 205, 206, 207, 208 |
| [tests/lean/dist/T01WholeBridge.lean](../../tests/lean/dist/T01WholeBridge.lean#L116) | 116, 118, 120 |
| [tests/lean/dist/T01WholeJudgment.lean](../../tests/lean/dist/T01WholeJudgment.lean#L152) | 152, 154, 156, 158 |
| [tests/lean/dist/T03ChunkedPolling.lean](../../tests/lean/dist/T03ChunkedPolling.lean#L30) | 30 |
| [tests/lean/dist/T03DistributedCta.lean](../../tests/lean/dist/T03DistributedCta.lean#L252) | 252, 254 |
| [tests/lean/dist/T03HostDomain.lean](../../tests/lean/dist/T03HostDomain.lean#L271) | 271, 273, 275, 277, 279, 281, 283, 285, 287, 290, 292, 294, 296, 298, 300, 303, 305, 307 |
| [tests/lean/dist/T03HostReuse.lean](../../tests/lean/dist/T03HostReuse.lean#L62) | 62, 64, 66, 68 |
| [tests/lean/dist/T03Overlap.lean](../../tests/lean/dist/T03Overlap.lean#L210) | 210, 211 |
| [tests/lean/dist/T03OverlapSigned.lean](../../tests/lean/dist/T03OverlapSigned.lean#L357) | 357, 358 |
| [tests/lean/dist/T04QuantFinalMemory.lean](../../tests/lean/dist/T04QuantFinalMemory.lean#L587) | 587, 588, 589, 590, 591, 592, 593 |
| [tests/lean/dist/T07SupportedShape.lean](../../tests/lean/dist/T07SupportedShape.lean#L210) | 210 |
| [tests/lean/dist/Tutorial03AllCalls.lean](../../tests/lean/dist/Tutorial03AllCalls.lean#L67) | 67, 68, 138, 139, 168 |
| [tests/lean/dist/Tutorial04FullGrid.lean](../../tests/lean/dist/Tutorial04FullGrid.lean#L226) | 226, 227, 228 |
| [tests/lean/dist/Tutorial04HostReturnGrid.lean](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L485) | 485, 486, 487, 488, 489, 490, 491, 492, 493 |
| [tests/lean/dist/Tutorial04WholeLaunch.lean](../../tests/lean/dist/Tutorial04WholeLaunch.lean#L167) | 167, 168, 169, 170, 327, 332, 333, 334 |
| [tests/lean/dist/Tutorial05PersistentRoles.lean](../../tests/lean/dist/Tutorial05PersistentRoles.lean#L97) | 97 |
| [tests/lean/dist/Tutorial06FullHost.lean](../../tests/lean/dist/Tutorial06FullHost.lean#L261) | 261, 262, 263, 264, 265 |
| [tests/lean/dist/Tutorial06FullHostGrid.lean](../../tests/lean/dist/Tutorial06FullHostGrid.lean#L76) | 76, 77, 78 |
| [tests/lean/dist/Tutorial06Handoff.lean](../../tests/lean/dist/Tutorial06Handoff.lean#L53) | 53, 55, 56, 77, 211, 212, 213 |
| [tests/lean/dist/Tutorial06HostShard.lean](../../tests/lean/dist/Tutorial06HostShard.lean#L105) | 105, 107, 109, 111 |
| [tests/lean/dist/Tutorial06HostStream.lean](../../tests/lean/dist/Tutorial06HostStream.lean#L194) | 194, 196, 198, 200, 202, 204, 206, 208, 210, 212, 214, 216, 218, 220, 222, 256, 258 |
| [tests/lean/dist/Tutorial08RingHandoff.lean](../../tests/lean/dist/Tutorial08RingHandoff.lean#L346) | 346, 347, 348, 349, 350, 351 |
| [tests/lean/equiv/AgGemmOverlap.lean](../../tests/lean/equiv/AgGemmOverlap.lean#L791) | 791, 792, 793, 794, 795, 796, 797 |
| [tests/lean/equiv/GemmRsOverlap.lean](../../tests/lean/equiv/GemmRsOverlap.lean#L403) | 403, 404, 405, 406, 407, 408, 409, 410, 411 |
| [tests/lean/equiv/T07ChunkedOverlap.lean](../../tests/lean/equiv/T07ChunkedOverlap.lean#L840) | 840, 841, 842, 843, 844, 845, 846, 847, 848, 849, 850, 851, 852, 853, 854, 855 |
| [tests/lean/tilelang/ScaleFrontend.lean](../../tests/lean/tilelang/ScaleFrontend.lean#L90) | 90, 91, 92 |
| [tests/lean/tilelang/ScaleMultimem.lean](../../tests/lean/tilelang/ScaleMultimem.lean#L371) | 371, 372, 373 |
