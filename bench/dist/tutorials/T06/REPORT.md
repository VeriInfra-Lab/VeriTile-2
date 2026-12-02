# T06 inter-node reduce-scatter

The pinned BF16 tutorial contains one distributed JIT function, K12. Its blocking put sends one node's reduced chunk to the peer with the same local rank. Both Python variants use the same complete kernel and the same launch signature. The host repair selects the current rank's local signal tensor before initialization. [Pinned tutorial](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L170-L261)

## Synchronization and scope

T06 denotes the pinned tutorial above. CO denotes the [pinned barrier helper](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L263). [PrimitiveSources §7](../../../../documents/dist/PrimitiveSources.md) registers two user-approved B3(b) source assumptions. `same_rank_stream_join_order` covers the source prefix and the **first** later action on the waiting stream at 346, 376, 390 and 424. It is a registered source assumption outside the frozen rows. `same_rank_current_stream_order` covers the subsequent same-stream steps, including 333–338 → 344, 349 → 359–363 or 366–374, and 398 → 405–406. Each dynamic join requires its own initially zero private word. Line 346 executes once per node iteration.

D2 (E-NV2, E-NV13, E-NV15) distinguishes an NVLink-only system, where visibility after the collective is global, from a mixed fabric, where the guarantee covers the destination PE's own objects. The verdicts assume the relevant PEs reach the same collective and their preceding work has been submitted on the indicated streams. These are source-level edge checks.

| Pinned site | Operation and scope | Verdict or unresolved condition |
| --- | --- | --- |
| T06:188–205, 451–456 | Four symmetric allocations precede selection at 202. The selected local signal is zeroed and an all-PE stream barrier follows at 205. Process CUDA synchronization at setup applies to the current device. | **Problem:** the original selector can raise before barrier 205 on nonlocal indices. **Inference:** other ranks can reach 205 and wait. After repair, D2 covers local initialization at its owner; visibility of an arbitrary peer's initialization to a remote reader still needs the NVLink-only premise or a separate handoff. Device synchronization alone supplies no inter-PE edge. |
| T06:223; CO:238–243 | `BarrierAllContext(True)` allocates and zero-fills this node team's int32 barrier flags, then enqueues an all-PE barrier on the current stream. These are the K11 CAS/K15 non-atomic workspace flags. | **Conditional:** the constructor establishes zero at each destination owner under D2. A claim that an arbitrary remote PE already observes zero needs the stronger topology guarantee or a separate synchronization argument. |
| T06:275–294, 466 | In the optional GEMM-overlap mode, the scatter stream waits for the value 1 at the destination-specific flag before submitting the copy. | **Problem for overlap:** the CUDA host helper has the weak W1 reading; producer publication and its order still need evidence. No issue on this path in main's configuration because line 466 disables it. |
| T06:333–346; CO:154–196, 250–262 | The scatter stream submits the barrier after the scatter. The context set at 223 chooses a native system-scope CAS rendezvous when available or the fallback system release/acquire flag protocol. The non-atomic block executes its once-block twice (CO:194,196). The reduction stream joins the scatter prefix at 346. | **Conditional:** native peer atomics need A8, and participation and CTA barriers must match the selected helper. For a global context (CO:254–255), D2 covers scattered data observed by its destination PE; arbitrary third-PE observation on mixed fabric remains open. This global variant belongs to the harness. |
| T06:349–376, 234–261 | The local reduction precedes the same-stream local copy (359–363) or K12 (366–374). K12's blocking collective put snapshots the source chunk for the remote node and targets the sender-node slice of the peer with the same local rank. Line 376 joins the reduction prefix back into the caller stream. | **No issue found for source reuse** after the blocking put returns (E-NV4). Return alone does not establish remote observation. The destination read is covered below. The join uses the registered first-successor rule; subsequent caller work needs ordinary same-stream order. |
| T06:390 | The P2P stream joins the caller prefix. No later payload action is submitted there in this invocation; K12 executes on the reduction stream. | **No issue found:** the first-successor set is empty, so this call contributes no incoming payload edge. |
| T06:397–406 | After the join at 376, all PEs enter the caller-stream NVSHMEM barrier at 398. The local reduction at 405–406 reads its own `p2p_buf`, including the slice put there by a peer. | **No D2 visibility gap for this reader:** on mixed fabric it is the destination PE reading its own symmetric object. On NVLink-only fabric the visibility guarantee is stronger. This reasoning needs the covering K12 puts and matching collective on all PEs; it gives no mixed-fabric guarantee for a third PE reading another destination. |
| T06:424–432, 131 | At 424 the reduction stream joins the caller's preceding work. The caller submits the previous-iteration all-PE barrier at 426 afterwards. The later 346 join covers the new scatter/barrier prefix. The local reset at 131 is called after the operation. | **Conditional:** D2 at 426 covers earlier writes at the destination; it does not provide arbitrary third-PE visibility. **Inference:** the local reset alone cannot publish a payload to another rank. No separate ordering edge from 426 to an earlier cut at 424 is used. |
| T06:444, 472, 474–491; 124–128 | The torch reference uses its own process-group reduce-scatter. The driver then enqueues all-PE stream barriers at 474 and 479 around the test. Local device synchronizations precede comparison and teardown, followed by freeing the symmetric allocations. | **No issue found for the local comparison:** 474 and 479 use D2 at each destination; 480 and 488 wait for local device work. **Inference:** neither the process-local synchronization nor the separate reference collective supplies the algorithm's inter-PE payload ordering. |

## Constructor failure and repair

`nvshmem_create_tensors` returns a list indexed by local rank. For two nodes with two local ranks, `signal_bufs[rank]` at 202 attempts indices 2 and 3 into two elements. Inference from lines 202–205: ranks with valid indices can reach the barrier while the other ranks fail. The repaired constructor selects `rank % local_world_size`; for ranks 0–3 the indices are 0, 1, 0, 1. The original and fixed kernel bodies are identical. The repair leaves the original intra-node barrier selection intact. The [four-rank GPU result](../../../../documents/GpuInterNodeRuns.md#the-requests-with-two-logical-nodes-of-two-ranks) used a harness-built context and a global NVSHMEM barrier; it does not validate that barrier choice on the original physical topology.

## Reproduction and proof scope

Run `python3 bench/dist/tutorials/T06/check_sources.py` and `lake build bench.dist.tutorials.T06.Kernels`. The checker pins the original file by digest, checks the exact one-expression repair, finds every distributed JIT and compares both complete bodies and their pointer/scalar ABI through the shared correspondence entry. The input and output pointers use the BF16 dtype selected by the tutorial main.

K11 comes from the imported barrier helper. K13 and K14 are imported ring-reduction kernels. Their implementations are outside the tutorial-local JIT set. The [existing delivery client](../../../../tests/lean/dist/Tutorial06Put.lean) assumes a constructed context. The [order client](../../../../tests/lean/dist/Tutorial06Order.lean) checks the cyclic real fold. General source-to-launch correspondence for those helpers, BF16 arithmetic, and the multi-stream complete-schedule theorem remain with [#721](https://github.com/VeriInfra-Lab/VeriTile-2/issues/721).

[StreamJoins.lean](StreamJoins.lean) keys each private word by rank, invocation
and host submission position. Distinct dynamic calls have distinct words even
at the same source line. Initializing the selected words preserves every source
cell under the stated separation premise. The registered source assumption
yields the release/acquire plan for that call. The two-node client checks two
different executions of line 346, the empty successor at line 390 and the
actual first successor at line 376. This is a component of #721; the composed
K11/K12/K13 schedule and final reduce-scatter result remain open.

## Physical completion and the reduction result

At rank 3, row 0 in a four-rank, two-node world, the complete
[K12 quotation](Kernels.lean) with one BF16 element per chunk issues a
blocking put from rank 1’s `rs_per_node[1]` to rank 3’s `p2p[0]`.
[TransferHandoff.lean](TransferHandoff.lean) checks this emission through
the public cursor, including the two-byte range. Its signed-device client
takes seven actual scheduling steps. Delivery of the snapshot, a counted
acquire and the final reader yield an HB edge at that physical address.
The reader takes rank 3’s other partial from `p2p[1]` and writes
`output[0]`. The state is complete. Given the two already-computed
per-node sums, the output equals the signed S7 four-rank reduction in its
specified two-level order. Removing the acquire admits a four-step run
with a data race between the delivered store and that same read. The
typed two-cell calculation covers one output coordinate in the real-valued
model. S7 over all schedules, the complete K13/K14 source loops and BF16
rounding remain open.

[K11Offset.lean](K11Offset.lean) applies the native K11 lowering at PEs 2
and 3. A source-derived release from PE 2 lane 1 and acquire/reset by PE
3 lane 0 access PE 3’s physical `flag[0]`. The 128-lane CTA phase
includes lane 127. On the same zero-initialized word, both residual runs
reach completion. The final word is zero with the matching acquire/reset
and one after deleting that group. The T05 word-round HB lemma applies at
these physical coordinates. This client tests the native path; the
non-atomic K15/K16 path is outside this result.

[CompletionIdentity.lean](CompletionIdentity.lean) gives the outstanding
source-to-launch obligation at the world barrier on line 398. In a
three-node case one K12 CTA submits two distinct transfers. Five real
scheduler steps can deliver the second to PE 5 while the first remains
pending and the original PE 3 payload is unchanged. A wait for one
completion by this issuer is already enabled. There is a second
distinction: the existing SHMEM return predicate can hold for a completed
host-issued operation even with a pending operation issued by a CTA on
the same PE. The two ordinary team-rendezvous events represent arrival
and return. The existing B3(b) stream join orders the submitted prefix
but supplies no remote delivery coverage by itself.

The remaining whole-launch proof must associate **each covered K12
submission** in the earlier joined stream with its actual destination
delivery before the reader on line 405. That proof also needs the K11 and
K13/K14 source-to-launch links, matching collective participation, and
all-schedule soundness, race freedom, fault freedom and completion.
The source D2 destination-owner guarantee and its topology conditions are
unchanged. This component introduces no new trust assumption. The checks
can be rerun with `lake build bench.dist.tutorials.T06.TransferHandoff
bench.dist.tutorials.T06.CompletionIdentity bench.dist.tutorials.T06.K11Offset`.
