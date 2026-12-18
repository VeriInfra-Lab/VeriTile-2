# Local stream scheduling · unsigned proposal for #1790

**Signed by the owner on 2026-12-18 (owner list 46 item 2).** The texts below landed in [PrimitiveSources §7](PrimitiveSources.md#7-named-assumptions) A12, A15, A17, A18 and A20 unchanged. This page stays as the package record.

This is a proposal for [PrimitiveSources §7](PrimitiveSources.md#7-named-assumptions). It has no effect on proof obligations. Owner list 39 item 10(e) selected the consolidation. The coordinator must pre-review the exact text before owner signature.

## 要你看的地方

1. 以主线 `5b4111531` 为清点基准。请审阅下方三份新声明、两条退役标记和对应哈希。七份旧声明供逐字对照，现行登记表、冻结表及 Lean 名称保持不变。
2. A12 合并同一流的排程和跨流显式等待，保留两条 B3(b) 的类型入口、证据和使用表。排程只覆盖同一秩提交的工作，不提供跨秩同步。
3. 第 3 款覆盖该秩提交的每次复制，包括写入其他秩缓冲区的复制。第 166 行保留排程和数据两项前提。跨秩的 CAS 仍需独立论证。
4. 第 4 款把固定 D6 分派器在同一流提交的事实从 A20 移入 A12。按清单 41 第 15 项 (b)，独立源码衔接引用该事实，并核对集合通信的输出使用条件。第 239 行只依赖加载值，不证明排程。
5. A17 和 A18 只改状态，保留历史文本与哈希。同一启动内的两轮不证明跨调用复用。
6. 基准版本的 334 条声明中有 12 条涉及这些前提，共 14 条路径。新增的第 328、329 行通过 RelayStreamOrder 依赖 B3-current。140 条签署客户端记录里有 10 条引用相关前提。签署前复查后续新增行，包括 #1860 的准入声明。D3 信任打印已由协调者复核。

## Proposed changes

Replace the A12 Statement with the four clauses below. Keep the existing source links, environment evidence and per-use tables for both B3(b) entries under A12. Replace the two former headings with pointers to clauses 1 and 2. Count the three entries once. The T05 and D6 applications use clause 1. Retain the existing A12 marker layout, lane counts, PIDs and negative controls. The join continues to require its own checked trace.

Replace the A15 and A20 Statements as shown. In the A15 event interface keep the serial agent and footprint. Refer to A12 clause 3 for local scheduling and retain the independent system CAS argument for other ranks. In A20 remove the rationale folding stream order into the value premise. Refer to A12 clause 4 for the fixed dispatcher and retain the rank-order and load-value limitations. Keep the source references to the pinned dispatcher and the PyTorch 2.8 collective contract. No conclusion about backend transfers follows.

Place the retirement notices in the A17 and A18 Status fields. Keep their archived Statements verbatim. The existing six-entry citation allowlist in [the checker](../../scripts/check_assumption_citers.py) admits only guards, wrappers and registrations. Two rounds inside a launch do not prove reuse between calls. See the [T08 report](../../bench/dist/tutorials/T08/REPORT.md) and [ledger](../TargetLedger.md).

All existing `#guard_msgs` trust pins stay in place. The
[Triton-distributed revision](https://github.com/ByteDance-Seed/Triton-distributed/tree/7908e4ea9010bb2238f9f05b28c904fd4b71c60a)
is external to this repository. Retain the PyTorch stream documentation and
environment evidence under A12 when moving the per-use tables.

## Exact texts

Hashes cover UTF-8 text inside each block without its final line break. The old text comes from the registry checker's Statement extractor, including the paragraph breaks in each B3(b) quote. Retirement hashes cover the proposed notices only. The archived Statement hashes do not change.

### A12 · proposed Statement

SHA-256 `4a2ab7eba19869cae59411f68ad99751fd3b9de58433fd4f7bbd2d81a4968b53`

```text
For a source invocation, a rank r can rely on the following local stream-scheduling handoffs only. Each use identifies its source site, the issuing rank, the actual streams, the actions and the completion and start boundaries. All endpoints belong to r, including operations on peer addresses.

1. Current stream. If distinct actions A and B are submitted in that order to the same actual CUDA stream of r, B starts only after A's stream-ordered local work completes. A local host consumer B may instead follow a successful explicit host synchronization independently established to cover the prefix containing A. Mere submission, host return, rank equality or two current-stream queries without an identity proof do not suffice.
2. Stream join. For two distinct actual CUDA streams s and t of r, a call to `t.wait_stream(s)` by r covers every operation r submitted to s before that call. Each must complete before the first subsequent submission on t starts. Later operations on t follow by clause 1. The join gives no order for later submissions on s or earlier submissions on t. Each use identifies the call and covered prefix. No other incoming cross-stream edge is supplied.
3. T05 use of clause 1. On the ordinary path at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, each rank submits its peer copies, K11 and K10 to one local stream. Every copy that rank submitted completes before that rank's K11 lanes start. All those lanes return from the final CTA barrier before its K10 tiles start. The system-scope CAS release/acquire between ranks requires its own justification.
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
| A20 | Values at the fixed D6 consumer loads | Re-sign the shorter text. Keep row 239 unchanged. See the separate D6 source bridge below. |
| A17, A18 | Historical T08 reuse assumptions | Retire the status only. Keep the historical pins for replay. |

## Signed rows

At `5b4111531`, [FrozenStatements.tsv](FrozenStatements.tsv) has 342 lines,
including eight header lines and 334 declarations. Lines 9–296 are
unchanged from the earlier 288-declaration inspection. Its import
check excluded 181 entries. The other 107 were checked through types,
definitions and available proof bodies, with source and hash checks
for the five T04 host-return entries.

The [coordinator's extended Lean probe](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1837#issuecomment-7793338637)
on `ca343aac2` checked lines 289–324, overlapping the earlier scan by
eight lines. None of those 36 declarations reached a selector by type
or proof. Positive controls detected A20 at 239 and the join selector
and ordered predicate at 241. The earlier statement and trust records are unchanged through line 324.

The 18 additional statements on lines 325–342 all have signed-client
records. Two cite a selector. On lines 328 and 329 the explicit
`g.RelayStreamOrder` premise unfolds to B3-current. Both
[the statement checks and the pinned trust reports](../../bench/dist/tutorials/T07/Proofs/AllSchedulesOwnRank.lean#L1116)
record this dependency. The other 16 records cite none of the seven
selectors. The extension uses the signed snapshot and source checks,
without a fresh traversal of the Lean proof terms.

Twelve signed rows have fourteen recorded paths. No row is scheduled for a
Lean rename under the selected option. The text signature still changes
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
| [239](FrozenStatements.tsv#L239) | `VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_launch` | A20=type-direct | Unchanged. The source bridge carries the scheduling use. |
| [241](FrozenStatements.tsv#L241) | `VeriTile.Bench.T06.ShardBarrierAdmitted.delivery_hb_reader_runAdmitted` | B3-join=type-direct | Unchanged. Keep the existing typed use. |
| [328](FrozenStatements.tsv#L328) | `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank` | B3-current=type-transitive | Unchanged. Keep the existing typed use. |
| [329](FrozenStatements.tsv#L329) | `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank` | B3-current=type-transitive | Unchanged. Keep the existing typed use. |

**Signing-base check.** Re-run the census on the landing base for
any new lines after 342. If the proposed
numbering lands, [#1860 / PR #1900](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1900)
adds a type-direct B3-join use on line 344,
`VeriTile.Bench.T06.Nodes.Grid.whole_grid_reachable_admission`,
with the print `same_rank_stream_join_order (semantic source)`.
Unchanged. Keep the existing typed use. These prospective lines are
outside the current totals.

The [owner selected (b)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1790#issuecomment-7775122631)
on 2026-12-16 (list 41, item 15). The [D6 ledger](../TargetLedger.md#3-moe)
keeps the scheduling use in a separate source bridge. On each rank the
[fixed dispatcher](../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py#L427-L457)
calls `gather_input` and passes its result to the consumer. Proposed A12
clause 4 carries the pinned same-stream submission fact from the old A20.
The separate source bridge cites this fact and must show that the
consumer uses that collective's output under the local output-use contract.
Host return alone does not establish CUDA completion.

Row 239 retains the consumer theorem conditional on the gathered values
at the loads. Its statement and trust print stay unchanged. The proposed
shorter A20 supplies only those values. No scheduling proof or new Lean
premise is added here. Clause 4 has no Lean consumer yet. The future
source bridge must use clause 4 and the collective output-use contract
without citing A20 as a premise.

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
- Row 328, B3-current. `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank -> VeriTile.Bench.T07.AllSchedules.GlobalShape.RelayStreamOrder -> VeriTile.Dist.Assumption.same_rank_current_stream_order`
- Row 329, B3-current. `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank -> VeriTile.Bench.T07.AllSchedules.GlobalShape.RelayStreamOrder -> VeriTile.Dist.Assumption.same_rank_current_stream_order`

### Ledger trust prints

All 140 records of [the signed-client print snapshot](SourceTrustPrints.tsv)
were checked by declaration name. These ten intersect the seven selectors.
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
| 239 | [line 77](SourceTrustPrints.tsv#L77) | A20 | Keep the A20 pin. The scheduling use is separate. |
| 241 | [line 79](SourceTrustPrints.tsv#L79) | B3-join | Keep the existing pins |
| 328 | [line 128](SourceTrustPrints.tsv#L128) | B3-current | Keep the existing pins |
| 329 | [line 129](SourceTrustPrints.tsv#L129) | B3-current | Keep the existing pins |

## Lean uses and trust prints

The declaration list includes direct references in uncommented Lean source,
the stream guard projections, anonymous examples and surface audits.
The trust list combines explicit expected messages with unguarded prints
from available matching build traces. The line number for a pinned print
identifies the expected message. Counts here describe the inspected tree.
No name in these tables changes. The seven original keys stay available
for exact replay, including the two archived T08 selectors. Re-run these
checks when the coordinator applies the registry patch.

The scan found 202 direct commands and 221 affected file/name pairs.
The latest pass adds 29 direct uses and 42 affected pinned reports.
The three unguarded reports in the newly added
[HostShardProgress](../../bench/dist/tutorials/T06/Proofs/HostShardProgress.lean#L717)
print no assumptions in the build of the same file at `63bd1eb7b`.
The previous pass added 20 files with 28 direct uses and 30 affected
expected messages. In particular
the [T06 grid example](../../tests/lean/dist/T06SymbolicGrid.lean#L50)
takes the join directly. It is anonymous and has no trust print of its own.
[GridDelivery](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridDelivery.lean)
and [D1CountedDelivery](../../tests/lean/dist/D1CountedDelivery.lean)
appear through their expected reports.

The earlier inspection read 1351 emitted messages. For that earlier refresh,
the scan rechecked the source locations of the earlier trace hits,
rescanned pinned messages and inspected 210 trace messages matching
command lines and names in changed files with unguarded prints.
30 more such files have no import path to a use of a selector
outside the assumption and stream-order definitions. The coordinator
reviewed D3 separately below. The tables use a pin in preference to a
trace when both identify the same declaration. The three T06 reports named
`reachable_admission` refer to distinct namespaces and appear separately.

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
| [GridJudgment:19](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridJudgment.lean#L19) | `VeriTile.Bench.MoeAllToAllSingle2D.Grid.drf` | `same_rank_current_stream_order` | Unchanged |
| [GridJudgment:139](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridJudgment.lean#L139) | `VeriTile.Bench.MoeAllToAllSingle2D.Grid.grid_correct` | `same_rank_current_stream_order` | Unchanged |
| [GridStreamOrder:20](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridStreamOrder.lean#L20) | `VeriTile.Bench.MoeAllToAllSingle2D.Grid.delivery_copy_order` | `same_rank_current_stream_order` | Unchanged |
| [HostBarrier:168](../../bench/dist/moe/all_to_all_single_2d/Proofs/HostBarrier.lean#L168) | `VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier.midMarker_plan` | `same_rank_current_stream_order` | Unchanged |
| [ReceiveReplay:16](../../bench/dist/moe/all_to_all_single_2d/Proofs/ReceiveReplay.lean#L16) | `VeriTile.Bench.MoeAllToAllSingle2D.Receive.replay` | `same_rank_current_stream_order` | Unchanged |
| [SenderJudgment:12](../../bench/dist/moe/all_to_all_single_2d/Proofs/SenderJudgment.lean#L12) | `VeriTile.Bench.MoeAllToAllSingle2D.Sender.compiled_correct` | `same_rank_current_stream_order` | Unchanged |
| [SenderJudgment:29](../../bench/dist/moe/all_to_all_single_2d/Proofs/SenderJudgment.lean#L29) | `VeriTile.Bench.MoeAllToAllSingle2D.Sender.compiled_staged` | `same_rank_current_stream_order` | Unchanged |
| [SingleCall:4023](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4023) | `VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.delivery_hb_copyAll` | `same_rank_current_stream_order` | Unchanged |
| [SingleCall:4175](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4175) | `VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.drf` | `same_rank_current_stream_order` | Unchanged |
| [SingleCall:4812](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4812) | `VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.completes` | `same_rank_current_stream_order` | Unchanged |
| [SingleCall:4844](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4844) | `VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.implements_all` | `same_rank_current_stream_order` | Unchanged |
| [StageOrdered:25](../../bench/dist/moe/all_to_all_single_2d/Proofs/StageOrdered.lean#L25) | `VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix.ordered_entry` | `same_rank_current_stream_order` | Unchanged |
| [StageOrdered:66](../../bench/dist/moe/all_to_all_single_2d/Proofs/StageOrdered.lean#L66) | `VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix.compiled_entry` | `same_rank_current_stream_order` | Unchanged |
| [StagedPrefix:51](../../bench/dist/moe/all_to_all_single_2d/Proofs/StagedPrefix.lean#L51) | `VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix.ordered_put` | `same_rank_current_stream_order` | Unchanged |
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
| [SwizzleKernel:1188](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1188) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.routing_swizzle_to_consumer_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleKernel:1252](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1252) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.routing_swizzle_to_consumer_barrier_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleKernel:1318](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1318) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.swizzle_atomic_order_independent_consumer_output` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleKernel:1538](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1538) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.demo_swizzle_consumer_launch_values` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleKernel:1606](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1606) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.demo_swizzle_barrier_launch_values` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleKernel:1748](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1748) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.swizzle_two_atomic_orders_distinct_tiledM_same_output` | `d6_fixed_allgather_gathered` | Unchanged |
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
| [OwnRank:135](../../bench/dist/tutorials/T05/Proofs/OwnRank.lean#L135) | `VeriTile.Bench.T05.BF16.OwnRank.source_ordered_launch` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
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
| [Roster:141](../../bench/dist/tutorials/T06/Proofs/Symbolic/Roster.lean#L141) | `VeriTile.Bench.T06.Symbolic.Grid.whole_grid_reachable_admission` | `same_rank_stream_join_order` | Unchanged |
| [World:53](../../bench/dist/tutorials/T06/Proofs/Symbolic/World.lean#L53) | `VeriTile.Bench.T06.Symbolic.Grid.team_admitted` | `same_rank_stream_join_order` | Unchanged |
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
| [D1GridJudgment:19](../../tests/lean/dist/D1GridJudgment.lean#L19) | `VeriTile.Tests.D1GridJudgment.shared_judgment` | `same_rank_current_stream_order` | Unchanged |
| [D1GridJudgment:30](../../tests/lean/dist/D1GridJudgment.lean#L30) | `VeriTile.Tests.D1GridJudgment.observed_outputs` | `same_rank_current_stream_order` | Unchanged |
| [D1ReceiveGrid:56](../../tests/lean/dist/D1ReceiveGrid.lean#L56) | `VeriTile.Tests.D1ReceiveGrid.staged` | `same_rank_current_stream_order` | Unchanged |
| [D1SenderRoutes:61](../../tests/lean/dist/D1SenderRoutes.lean#L61) | `VeriTile.Tests.D1SenderRoutes.staged_run` | `same_rank_current_stream_order` | Unchanged |
| [D1StageGrid:36](../../tests/lean/dist/D1StageGrid.lean#L36) | `VeriTile.Tests.D1StageGrid.staged` | `same_rank_current_stream_order` | Unchanged |
| [D1StagedPrefix:146](../../tests/lean/dist/D1StagedPrefix.lean#L146) | `VeriTile.Tests.D1StagedPrefix.tagged_run` | `same_rank_current_stream_order` | Unchanged |
| [D6BarrierSite:66](../../tests/lean/dist/D6BarrierSite.lean#L66) | `VeriTile.Tests.Dist.D6BarrierSite.barrier_launch_values_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6BarrierSite:119](../../tests/lean/dist/D6BarrierSite.lean#L119) | `VeriTile.Tests.Dist.D6BarrierSite.barrier_correspondence_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6BarrierSite:142](../../tests/lean/dist/D6BarrierSite.lean#L142) | `VeriTile.Tests.Dist.D6BarrierSite.raw_frontend_correspondence_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6RoutingKernels:88](../../tests/lean/dist/D6RoutingKernels.lean#L88) | `VeriTile.Tests.Dist.D6RoutingKernels.two_atomic_orders_consumer_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6RoutingKernels:117](../../tests/lean/dist/D6RoutingKernels.lean#L117) | `VeriTile.Tests.Dist.D6RoutingKernels.routing_barrier_launch_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6SwizzleKernel:106](../../tests/lean/dist/D6SwizzleKernel.lean#L106) | `VeriTile.Tests.D6SwizzleKernel.swizzle_demo_consumer_and_barrier_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6SwizzleKernel:133](../../tests/lean/dist/D6SwizzleKernel.lean#L133) | `VeriTile.Tests.D6SwizzleKernel.swizzle_two_atomic_orders_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [HostBarrier:74](../../tests/lean/dist/HostBarrier.lean#L74) | `example` | `same_rank_stream_join_order` | Unchanged |
| [HostBarrier:363](../../tests/lean/dist/HostBarrier.lean#L363) | `VeriTile.Tests.HostBarrier.fixture_team_admitted` | `same_rank_stream_join_order` | Unchanged |
| [HostBarrier:376](../../tests/lean/dist/HostBarrier.lean#L376) | `example` | `same_rank_stream_join_order` | Unchanged |
| [HostBarrier:381](../../tests/lean/dist/HostBarrier.lean#L381) | `example` | `same_rank_stream_join_order` | Unchanged |
| [HostBarrierPrefixT06:41](../../tests/lean/dist/HostBarrierPrefixT06.lean#L41) | `VeriTile.Tests.HostBarrierPrefixT06.t06_run_admitted` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoinOrder:31](../../tests/lean/dist/StreamJoinOrder.lean#L31) | `VeriTile.Tests.StreamJoinOrder.Checked` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoinOrder:69](../../tests/lean/dist/StreamJoinOrder.lean#L69) | `example` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoinOrder:79](../../tests/lean/dist/StreamJoinOrder.lean#L79) | `example` | `same_rank_stream_join_order` | Unchanged |
| [StreamJoinOrder:90](../../tests/lean/dist/StreamJoinOrder.lean#L90) | `VeriTile.Tests.StreamJoinOrder.bareOrdered` | `StreamJoinOrder.ordered` | Unchanged |
| [T06SymbolicGrid:50](../../tests/lean/dist/T06SymbolicGrid.lean#L50) | `example` | `same_rank_stream_join_order` | Unchanged |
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
| [Tutorial05OwnRank:56](../../tests/lean/dist/Tutorial05OwnRank.lean#L56) | `VeriTile.Tests.Tutorial05OwnRank.ordered_run` | `t05_current_stream_order, t05_host_scatter_copy` | Unchanged |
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
| [RoutingInt32Bridge:1991](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingInt32Bridge.lean#L1991) | `VeriTile.Bench.MoeAGGroupGemm.Int32Bridge.routing_swizzle_i32_to_consumer_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [RoutingInt32Bridge:2057](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingInt32Bridge.lean#L2057) | `VeriTile.Bench.MoeAGGroupGemm.Int32Bridge.routing_swizzle_i32_to_consumer_barrier_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [RoutingInt32Bridge:2210](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingInt32Bridge.lean#L2210) | `VeriTile.Bench.MoeAGGroupGemm.Int32Bridge.demo_int32_consumer_launch_values` | `d6_fixed_allgather_gathered` | Unchanged |
| [RoutingStreamHandoff:5160](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L5160) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.hb_k1_to_k2` | `same_rank_current_stream_order` | Unchanged |
| [RoutingStreamHandoff:5234](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L5234) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.hb_k2_to_cons` | `same_rank_current_stream_order` | Unchanged |
| [RoutingStreamHandoff:5307](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L5307) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.hb_k1_seg_to_k2_seg` | `same_rank_current_stream_order` | Unchanged |
| [RoutingStreamHandoff:5358](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L5358) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.hb_k2_seg_to_cons_seg` | `same_rank_current_stream_order` | Unchanged |
| [RoutingStreamHandoff:5396](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L5396) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_drf` | `same_rank_current_stream_order` | Unchanged |
| [RoutingStreamHandoff:6782](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L6782) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_handoff_launch` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [RoutingStreamHandoff:6887](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L6887) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_handoff_discharges_consumer_launch` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [RoutingStreamHandoff:7039](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L7039) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_handoff_host_launch` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [RoutingStreamHandoff:7107](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L7107) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_handoff_host_discharges_consumer_launch` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [RoutingStreamWitness:200](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamWitness.lean#L200) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.demo_routing_stream_handoff` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [RoutingStreamWitness:326](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamWitness.lean#L326) | `VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.demo_routing_stream_handoff_host` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [SwizzleHostBound:239](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L239) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.routing_swizzle_host_to_consumer_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleHostBound:298](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L298) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.routing_swizzle_host_to_consumer_barrier_launch` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleHostBound:356](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L356) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.swizzle_host_atomic_order_independent_consumer_output` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleHostBound:541](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L541) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.demo_host_swizzle_consumer_launch_values` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleHostBound:611](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L611) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.demo_host_swizzle_barrier_launch_values` | `d6_fixed_allgather_gathered` | Unchanged |
| [SwizzleHostBound:735](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L735) | `VeriTile.Bench.MoeAGGroupGemm.Swizzle.swizzle_host_two_atomic_orders_distinct_tiledM_same_output` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6RoutingInt32Bridge:61](../../tests/lean/dist/D6RoutingInt32Bridge.lean#L61) | `VeriTile.Tests.D6RoutingInt32Bridge.int32_consumer_launch_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6RoutingStreamHandoff:61](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L61) | `VeriTile.Tests.D6RoutingStreamHandoff.routing_stream_handoff_launch_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [D6RoutingStreamHandoff:122](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L122) | `VeriTile.Tests.D6RoutingStreamHandoff.routing_stream_discharges_consumer_launch_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [D6RoutingStreamHandoff:202](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L202) | `VeriTile.Tests.D6RoutingStreamHandoff.routing_stream_handoff_host_launch_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [D6RoutingStreamHandoff:260](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L260) | `VeriTile.Tests.D6RoutingStreamHandoff.routing_stream_host_discharges_consumer_launch_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [D6RoutingStreamHandoff:338](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L338) | `VeriTile.Tests.D6RoutingStreamHandoff.demo_routing_stream_handoff_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [D6RoutingStreamHandoff:365](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L365) | `VeriTile.Tests.D6RoutingStreamHandoff.demo_routing_stream_handoff_host_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | Unchanged |
| [D6SwizzleHostBound:75](../../tests/lean/dist/D6SwizzleHostBound.lean#L75) | `VeriTile.Tests.D6SwizzleHostBound.swizzle_host_demo_consumer_and_barrier_instance` | `d6_fixed_allgather_gathered` | Unchanged |
| [D6SwizzleHostBound:103](../../tests/lean/dist/D6SwizzleHostBound.lean#L103) | `VeriTile.Tests.D6SwizzleHostBound.swizzle_host_two_atomic_orders_instance` | `d6_fixed_allgather_gathered` | Unchanged |

### Trust output

| Site | Name | Selector | Evidence | Action |
|---|---|---|---|---|
| [Contract:328](../../bench/dist/moe/all_to_all_single_2d/Contract.lean#L328) | `host_barrier_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [Contract:323](../../bench/dist/moe/all_to_all_single_2d/Contract.lean#L323) | `single_call_correct` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [Grid:221](../../bench/dist/moe/all_to_all_single_2d/Proofs/Grid.lean#L221) | `wide_correct` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [GridAdmission:345](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridAdmission.lean#L345) | `barriers_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [GridDelivery:307](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridDelivery.lean#L307) | `delivery_counted` | `same_rank_stream_join_order` | pin | Unchanged |
| [GridJudgment:161](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridJudgment.lean#L161) | `drf` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [GridJudgment:170](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridJudgment.lean#L170) | `grid_correct` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [GridStreamOrder:77](../../bench/dist/moe/all_to_all_single_2d/Proofs/GridStreamOrder.lean#L77) | `delivery_copy_order` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [HostBarrier:483](../../bench/dist/moe/all_to_all_single_2d/Proofs/HostBarrier.lean#L483) | `midMarker_plan` | `same_rank_current_stream_order` | trace | Unchanged |
| [HostBarrier:484](../../bench/dist/moe/all_to_all_single_2d/Proofs/HostBarrier.lean#L484) | `midTeam_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [HostBarrier:486](../../bench/dist/moe/all_to_all_single_2d/Proofs/HostBarrier.lean#L486) | `trailTeam_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [ReceiveReplay:34](../../bench/dist/moe/all_to_all_single_2d/Proofs/ReceiveReplay.lean#L34) | `replay` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [SenderJudgment:53](../../bench/dist/moe/all_to_all_single_2d/Proofs/SenderJudgment.lean#L53) | `compiled_correct` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [SenderJudgment:62](../../bench/dist/moe/all_to_all_single_2d/Proofs/SenderJudgment.lean#L62) | `compiled_staged` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [SingleCall:4910](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4910) | `completes` | `same_rank_current_stream_order` | trace | Unchanged |
| [SingleCall:4907](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4907) | `drf` | `same_rank_current_stream_order` | trace | Unchanged |
| [SingleCall:4911](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4911) | `implements_all` | `same_rank_current_stream_order` | trace | Unchanged |
| [SingleCall:4905](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4905) | `mid_run_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [SingleCall:4906](../../bench/dist/moe/all_to_all_single_2d/Proofs/SingleCall.lean#L4906) | `trail_run_admitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [StageOrdered:97](../../bench/dist/moe/all_to_all_single_2d/Proofs/StageOrdered.lean#L97) | `compiled_entry` | `same_rank_current_stream_order` | pin | Unchanged |
| [StageOrdered:89](../../bench/dist/moe/all_to_all_single_2d/Proofs/StageOrdered.lean#L89) | `ordered_entry` | `same_rank_current_stream_order` | pin | Unchanged |
| [StagedPrefix:91](../../bench/dist/moe/all_to_all_single_2d/Proofs/StagedPrefix.lean#L91) | `ordered_put` | `same_rank_current_stream_order` | pin | Unchanged |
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
| [SwizzleKernel:1929](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1929) | `demo_swizzle_barrier_launch_values` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleKernel:1922](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1922) | `demo_swizzle_consumer_launch_values` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleKernel:1424](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1424) | `routing_swizzle_to_consumer_barrier_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleKernel:1417](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1417) | `routing_swizzle_to_consumer_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleKernel:1431](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1431) | `swizzle_atomic_order_independent_consumer_output` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleKernel:1936](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleKernel.lean#L1936) | `swizzle_two_atomic_orders_distinct_tiledM_same_output` | `d6_fixed_allgather_gathered` | pin | Unchanged |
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
| [OwnRank:185](../../bench/dist/tutorials/T05/Proofs/OwnRank.lean#L185) | `source_ordered_launch` | `t05_current_stream_order, t05_host_scatter_copy` | pin | Unchanged |
| [ReachableAdmission:188](../../bench/dist/tutorials/T06/Proofs/ReachableAdmission.lean#L188) | `VeriTile.Bench.T06.FourStream.reachable_admission` | `same_rank_stream_join_order` | trace | Unchanged |
| [ReachableAdmission:168](../../bench/dist/tutorials/T06/Proofs/ReachableAdmission.lean#L168) | `VeriTile.Bench.T06.ReturnToReader.reachable_admission` | `same_rank_stream_join_order` | trace | Unchanged |
| [ReachableAdmission:145](../../bench/dist/tutorials/T06/Proofs/ReachableAdmission.lean#L145) | `VeriTile.Bench.T06.WorldBarrier.reachable_admission` | `same_rank_stream_join_order` | trace | Unchanged |
| [ReturnToReader:362](../../bench/dist/tutorials/T06/Proofs/ReturnToReader.lean#L362) | `marker_plan` | `same_rank_current_stream_order` | trace | Unchanged |
| [ShardBarrier:3021](../../bench/dist/tutorials/T06/Proofs/ShardBarrier.lean#L3021) | `delivery_hb_reader` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [ShardBarrier:887](../../bench/dist/tutorials/T06/Proofs/ShardBarrier.lean#L887) | `reachable_admission` | `same_rank_stream_join_order` | trace | Unchanged |
| [ShardBarrierAdmitted:258](../../bench/dist/tutorials/T06/Proofs/ShardBarrierAdmitted.lean#L258) | `delivery_hb_reader_runAdmitted` | `same_rank_stream_join_order` | trace | Unchanged |
| [Roster:233](../../bench/dist/tutorials/T06/Proofs/Symbolic/Roster.lean#L233) | `whole_grid_reachable_admission` | `same_rank_stream_join_order` | pin | Unchanged |
| [World:96](../../bench/dist/tutorials/T06/Proofs/Symbolic/World.lean#L96) | `team_admitted` | `same_rank_stream_join_order` | pin | Unchanged |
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
| [Equiv:166](../../bench/equiv/ag_gemm_overlap/Equiv.lean#L166) | `ag_gemm_overlap_equiv_seq` | `same_rank_current_stream_order` | trace | Unchanged |
| [Equiv:1339](../../bench/equiv/ag_gemm_overlap/Equiv.lean#L1339) | `example1x2_straddle_equiv_seq` | `same_rank_current_stream_order` | trace | Unchanged |
| [Equiv:1341](../../bench/equiv/ag_gemm_overlap/Equiv.lean#L1341) | `example1x2_straddle_noWait_not_equiv` | `same_rank_current_stream_order` | trace | Unchanged |
| [Equiv:1338](../../bench/equiv/ag_gemm_overlap/Equiv.lean#L1338) | `example4x2_equiv_seq` | `same_rank_current_stream_order` | trace | Unchanged |
| [Equiv:1340](../../bench/equiv/ag_gemm_overlap/Equiv.lean#L1340) | `example4x2_noWait_not_equiv` | `same_rank_current_stream_order` | trace | Unchanged |
| [Equiv:981](../../bench/equiv/ag_gemm_overlap/Equiv.lean#L981) | `t07_skipWait_not_equiv` | `same_rank_current_stream_order` | trace | Unchanged |
| [SeqProof:4880](../../bench/equiv/ag_gemm_overlap/SeqProof.lean#L4880) | `seq_completes` | `same_rank_current_stream_order` | trace | Unchanged |
| [SeqProof:4875](../../bench/equiv/ag_gemm_overlap/SeqProof.lean#L4875) | `seq_drf` | `same_rank_current_stream_order` | trace | Unchanged |
| [SeqProof:4877](../../bench/equiv/ag_gemm_overlap/SeqProof.lean#L4877) | `seq_implementsAll` | `same_rank_current_stream_order` | trace | Unchanged |
| [SeqProof:4879](../../bench/equiv/ag_gemm_overlap/SeqProof.lean#L4879) | `seq_implementsAll_spec` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07ChunkedLink:2342](../../bench/equiv/ag_gemm_overlap/T07ChunkedLink.lean#L2342) | `t07K17PidLayout_agrees_with_t07Launch` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07ChunkedLink:2344](../../bench/equiv/ag_gemm_overlap/T07ChunkedLink.lean#L2344) | `t07_chunked_agrees_with_t07Launch` | `same_rank_current_stream_order` | trace | Unchanged |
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
| [D1CountedDelivery:108](../../tests/lean/dist/D1CountedDelivery.lean#L108) | `counted_pair` | `same_rank_stream_join_order` | pin | Unchanged |
| [D1CountedDelivery:217](../../tests/lean/dist/D1CountedDelivery.lean#L217) | `counted_triple` | `same_rank_stream_join_order` | pin | Unchanged |
| [D1Grid:98](../../tests/lean/dist/D1Grid.lean#L98) | `staged_and_complete` | `same_rank_current_stream_order, same_rank_stream_join_order` | trace | Unchanged |
| [D1GridJudgment:59](../../tests/lean/dist/D1GridJudgment.lean#L59) | `observed_outputs` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [D1GridJudgment:50](../../tests/lean/dist/D1GridJudgment.lean#L50) | `shared_judgment` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [D1Narrow:372](../../tests/lean/dist/D1Narrow.lean#L372) | `admitted_run` | `same_rank_stream_join_order` | trace | Unchanged |
| [D1ReceiveGrid:101](../../tests/lean/dist/D1ReceiveGrid.lean#L101) | `staged` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [D1ReuseCut:385](../../tests/lean/dist/D1ReuseCut.lean#L385) | `reuse_gap` | `same_rank_stream_join_order` | trace | Unchanged |
| [D1SenderRoutes:115](../../tests/lean/dist/D1SenderRoutes.lean#L115) | `staged_run` | `same_rank_current_stream_order, same_rank_stream_join_order` | pin | Unchanged |
| [D1StageGrid:83](../../tests/lean/dist/D1StageGrid.lean#L83) | `staged` | `same_rank_current_stream_order` | pin | Unchanged |
| [D1StagedPrefix:203](../../tests/lean/dist/D1StagedPrefix.lean#L203) | `tagged_run` | `same_rank_current_stream_order` | pin | Unchanged |
| [D6BarrierSite:193](../../tests/lean/dist/D6BarrierSite.lean#L193) | `barrier_correspondence_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6BarrierSite:186](../../tests/lean/dist/D6BarrierSite.lean#L186) | `barrier_launch_values_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6BarrierSite:200](../../tests/lean/dist/D6BarrierSite.lean#L200) | `raw_frontend_correspondence_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6RoutingKernels:213](../../tests/lean/dist/D6RoutingKernels.lean#L213) | `routing_barrier_launch_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6RoutingKernels:206](../../tests/lean/dist/D6RoutingKernels.lean#L206) | `two_atomic_orders_consumer_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6SwizzleKernel:203](../../tests/lean/dist/D6SwizzleKernel.lean#L203) | `swizzle_demo_consumer_and_barrier_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6SwizzleKernel:210](../../tests/lean/dist/D6SwizzleKernel.lean#L210) | `swizzle_two_atomic_orders_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SignalWaitD9Trust:51](../../tests/lean/dist/SignalWaitD9Trust.lean#L51) | `VeriTile.Bench.T04.hostReturn_combine_correct` | `same_rank_current_stream_order` | pin | Unchanged |
| [SignalWaitD9Trust:44](../../tests/lean/dist/SignalWaitD9Trust.lean#L44) | `VeriTile.Bench.T04.hostReturn_dispatch_correct` | `same_rank_current_stream_order` | pin | Unchanged |
| [SignalWaitD9Trust:72](../../tests/lean/dist/SignalWaitD9Trust.lean#L72) | `VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_completes` | `same_rank_current_stream_order` | pin | Unchanged |
| [SignalWaitD9Trust:65](../../tests/lean/dist/SignalWaitD9Trust.lean#L65) | `VeriTile.Bench.T07.t07_implementsAll` | `same_rank_current_stream_order` | pin | Unchanged |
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
| [Tutorial04HostReturnGrid:487](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L487) | `combine_and_roundtrip_3rank_hostReturn` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial04HostReturnGrid:488](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L488) | `combine_and_roundtrip_3rank_hostReturn_ownRank` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial04HostReturnGrid:485](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L485) | `dispatch_3rank_hostReturn` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial04HostReturnGrid:486](../../tests/lean/dist/Tutorial04HostReturnGrid.lean#L486) | `dispatch_3rank_hostReturn_ownRank` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial04WholeLaunch:332](../../tests/lean/dist/Tutorial04WholeLaunch.lean#L332) | `guarded_fixture` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial04WholeLaunch:327](../../tests/lean/dist/Tutorial04WholeLaunch.lean#L327) | `guarded_public` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial04WholeLaunch:167](../../tests/lean/dist/Tutorial04WholeLaunch.lean#L167) | `whole_dispatch_run` | `same_rank_current_stream_order` | trace | Unchanged |
| [Tutorial05:73](../../tests/lean/dist/Tutorial05.lean#L73) | `t05` | `t05_current_stream_order, t05_host_scatter_copy` | pin | Unchanged |
| [Tutorial05CappedGrid:109](../../tests/lean/dist/Tutorial05CappedGrid.lean#L109) | `ordered` | `t05_current_stream_order, t05_host_scatter_copy` | trace | Unchanged |
| [Tutorial05OwnRank:85](../../tests/lean/dist/Tutorial05OwnRank.lean#L85) | `ordered_run` | `t05_current_stream_order, t05_host_scatter_copy` | pin | Unchanged |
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
| [AgGemmOverlap:792](../../tests/lean/equiv/AgGemmOverlap.lean#L792) | `client_1x2_straddle_equiv_seq` | `same_rank_current_stream_order` | trace | Unchanged |
| [AgGemmOverlap:794](../../tests/lean/equiv/AgGemmOverlap.lean#L794) | `client_1x2_straddle_noWait_not_equiv` | `same_rank_current_stream_order` | trace | Unchanged |
| [AgGemmOverlap:791](../../tests/lean/equiv/AgGemmOverlap.lean#L791) | `client_4x2_equiv_seq` | `same_rank_current_stream_order` | trace | Unchanged |
| [AgGemmOverlap:793](../../tests/lean/equiv/AgGemmOverlap.lean#L793) | `client_4x2_noWait_not_equiv` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07ChunkedOverlap:846](../../tests/lean/equiv/T07ChunkedOverlap.lean#L846) | `client_1x2_straddle_k17_pid_split` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07ChunkedOverlap:847](../../tests/lean/equiv/T07ChunkedOverlap.lean#L847) | `client_4x2_k17_pid_agrees_t07Launch` | `same_rank_current_stream_order` | trace | Unchanged |
| [T07ChunkedOverlap:853](../../tests/lean/equiv/T07ChunkedOverlap.lean#L853) | `client_4x2_t07_chunked_agrees_t07Launch` | `same_rank_current_stream_order` | trace | Unchanged |
| [RoutingInt32Bridge:2141](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingInt32Bridge.lean#L2141) | `routing_swizzle_i32_to_consumer_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [RoutingInt32Bridge:2148](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingInt32Bridge.lean#L2148) | `routing_swizzle_i32_to_consumer_barrier_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [RoutingInt32Bridge:2683](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingInt32Bridge.lean#L2683) | `demo_int32_consumer_launch_values` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [RoutingStreamHandoff:7014](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L7014) | `routing_stream_handoff_launch` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [RoutingStreamHandoff:7022](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L7022) | `routing_stream_handoff_discharges_consumer_launch` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [RoutingStreamHandoff:7189](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L7189) | `routing_stream_handoff_host_launch` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [RoutingStreamHandoff:7197](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamHandoff.lean#L7197) | `routing_stream_handoff_host_discharges_consumer_launch` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [RoutingStreamWitness:311](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamWitness.lean#L311) | `demo_routing_stream_handoff` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [RoutingStreamWitness:438](../../bench/dist/moe/allgather_group_gemm/Proofs/RoutingStreamWitness.lean#L438) | `demo_routing_stream_handoff_host` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [SwizzleHostBound:454](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L454) | `routing_swizzle_host_to_consumer_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleHostBound:461](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L461) | `routing_swizzle_host_to_consumer_barrier_launch` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleHostBound:468](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L468) | `swizzle_host_atomic_order_independent_consumer_output` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleHostBound:871](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L871) | `demo_host_swizzle_consumer_launch_values` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleHostBound:878](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L878) | `demo_host_swizzle_barrier_launch_values` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [SwizzleHostBound:892](../../bench/dist/moe/allgather_group_gemm/Proofs/SwizzleHostBound.lean#L892) | `swizzle_host_two_atomic_orders_distinct_tiledM_same_output` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [AllSchedulesOwnRank:1116](../../bench/dist/tutorials/T07/Proofs/AllSchedulesOwnRank.lean#L1116) | `t07_implementsAll_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [AllSchedulesOwnRank:1123](../../bench/dist/tutorials/T07/Proofs/AllSchedulesOwnRank.lean#L1123) | `t07_completes_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [AllSchedulesOwnRank:1151](../../bench/dist/tutorials/T07/Proofs/AllSchedulesOwnRank.lean#L1151) | `t07_relay_hb_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [D6RoutingInt32Bridge:142](../../tests/lean/dist/D6RoutingInt32Bridge.lean#L142) | `int32_consumer_launch_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6RoutingStreamHandoff:446](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L446) | `routing_stream_handoff_launch_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [D6RoutingStreamHandoff:454](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L454) | `routing_stream_discharges_consumer_launch_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [D6RoutingStreamHandoff:462](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L462) | `routing_stream_handoff_host_launch_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [D6RoutingStreamHandoff:470](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L470) | `routing_stream_host_discharges_consumer_launch_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [D6RoutingStreamHandoff:478](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L478) | `demo_routing_stream_handoff_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [D6RoutingStreamHandoff:486](../../tests/lean/dist/D6RoutingStreamHandoff.lean#L486) | `demo_routing_stream_handoff_host_instance` | `d6_fixed_allgather_gathered, same_rank_current_stream_order` | pin | Unchanged |
| [D6SwizzleHostBound:149](../../tests/lean/dist/D6SwizzleHostBound.lean#L149) | `swizzle_host_demo_consumer_and_barrier_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [D6SwizzleHostBound:156](../../tests/lean/dist/D6SwizzleHostBound.lean#L156) | `swizzle_host_two_atomic_orders_instance` | `d6_fixed_allgather_gathered` | pin | Unchanged |
| [T07AllSchedulesOwnRank:508](../../tests/lean/dist/T07AllSchedulesOwnRank.lean#L508) | `multiNode_implementsAll_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07AllSchedulesOwnRank:515](../../tests/lean/dist/T07AllSchedulesOwnRank.lean#L515) | `multiNode_completes_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07AllSchedulesOwnRank:536](../../tests/lean/dist/T07AllSchedulesOwnRank.lean#L536) | `multiNode_relay_hb_0_to_3_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07AllSchedulesOwnRank:543](../../tests/lean/dist/T07AllSchedulesOwnRank.lean#L543) | `straddle_implementsAll_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07AllSchedulesOwnRank:550](../../tests/lean/dist/T07AllSchedulesOwnRank.lean#L550) | `straddle_completes_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07AllSchedulesOwnRank:571](../../tests/lean/dist/T07AllSchedulesOwnRank.lean#L571) | `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [T07AllSchedulesOwnRank:578](../../tests/lean/dist/T07AllSchedulesOwnRank.lean#L578) | `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank` | `same_rank_current_stream_order` | pin | Unchanged |
| [Tutorial08PlanSequence:444](../../tests/lean/dist/Tutorial08PlanSequence.lean#L444) | `Call.singleton_iff` | `same_rank_stream_join_order` | pin | Unchanged |
| [Tutorial08PlanSequence:476](../../tests/lean/dist/Tutorial08PlanSequence.lean#L476) | `two_calls` | `same_rank_stream_join_order` | pin | Unchanged |
| [Tutorial08PlanSequence:484](../../tests/lean/dist/Tutorial08PlanSequence.lean#L484) | `empty_prefix` | `same_rank_stream_join_order` | pin | Unchanged |
| [Tutorial08PlanSequence:492](../../tests/lean/dist/Tutorial08PlanSequence.lean#L492) | `between_calls_rejected` | `same_rank_stream_join_order` | pin | Unchanged |
| [Tutorial08PlanSequence:500](../../tests/lean/dist/Tutorial08PlanSequence.lean#L500) | `late_arrival_rejected` | `same_rank_stream_join_order` | pin | Unchanged |
| [Tutorial08PlanSequence:508](../../tests/lean/dist/Tutorial08PlanSequence.lean#L508) | `foreign_counter_rejected` | `same_rank_stream_join_order` | pin | Unchanged |
| [Tutorial08PlanSequence:516](../../tests/lean/dist/Tutorial08PlanSequence.lean#L516) | `doubled_rejected` | `same_rank_stream_join_order` | pin | Unchanged |
| [Tutorial08PlanSequence:524](../../tests/lean/dist/Tutorial08PlanSequence.lean#L524) | `repeated_cut_rejected` | `same_rank_stream_join_order` | pin | Unchanged |

## D3 trust prints reconciled

The [coordinator's build on ca343aac2](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1837#issuecomment-7793338637)
checked all 74 unguarded prints below. None cites a selector.
D3LoweredSim adds 17 guarded prints and no unguarded print.
None of these clients requires a change. The numbers below point to
commands. No D3 source was changed.

| File | Command lines |
|---|---|
| [tests/lean/dist/D3ForwardingModel.lean](../../tests/lean/dist/D3ForwardingModel.lean#L542) | 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557 |
| [tests/lean/dist/D3ForwardingNoIntraBar.lean](../../tests/lean/dist/D3ForwardingNoIntraBar.lean#L377) | 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387 |
| [tests/lean/dist/D3K11FlagReuse.lean](../../tests/lean/dist/D3K11FlagReuse.lean#L273) | 273, 274, 275, 276, 277, 278, 279 |
| [tests/lean/dist/D3K11FlagReuseOwnRank.lean](../../tests/lean/dist/D3K11FlagReuseOwnRank.lean#L389) | 389, 390, 391, 392, 393, 394, 395 |
| [tests/lean/dist/D3RepairedModel.lean](../../tests/lean/dist/D3RepairedModel.lean#L503) | 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520 |
| [tests/lean/dist/D3WholeLaunch.lean](../../tests/lean/dist/D3WholeLaunch.lean#L705) | 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 718, 719 |
