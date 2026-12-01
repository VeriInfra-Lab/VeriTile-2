# T06 inter-node reduce-scatter

The pinned BF16 tutorial contains one distributed JIT function, K12. Its blocking put sends one node's reduced chunk to the peer with the same local rank. Both Python variants use the same complete kernel and the same launch signature. The host repair selects the current rank's local signal tensor before initialization. [Pinned tutorial](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/06-inter-node-reduce-scatter.py#L170-L261)

## Synchronization and scope

Line numbers refer to that upstream file. The public mapping and its documentation sources are recorded in [PrimitiveSources](../../../../documents/dist/PrimitiveSources.md). The four stream joins use the signed same-rank assumption there. Each dynamic use requires a fresh initially zero join word, including each iteration of line 346.

| Site | What the source orders and what remains |
| --- | --- |
| 188–205, 451–456 | The constructor allocates per-node lists of symmetric tensors, zeroes the selected signal buffer and enqueues an all-PE NVSHMEM barrier on the current stream. Device synchronization after distributed initialization is local to that process. The selection at 202 can fail before the collective. |
| 275–294 | For a GEMM-overlap launch the scatter stream waits for value 1 in the per-destination signal slot, then submits the slice copy. The CUDA host helper has the registered weak reading W1; an overlap proof needs the producing write and its ordering. The tutorial main passes `overlap_with_gemm=False`, so this path contributes no wait in that run. |
| 343–346 | The stream running the scatter submits the context barrier. With the original intra-node context the backend chooses native system-scope release/acquire CAS or the non-atomic flag path, whose CUDA spelling uses system release stores, acquire polls and CTA synchronization. Eligibility depends on the actual peer capability and team. With a global-barrier context it submits an NVSHMEM barrier instead. Then the local reduction stream waits on the scatter-stream prefix before its reduction. [Pinned context and barrier dispatch](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L263) |
| 349–376 | Each local reduction precedes that iteration's copy or K12 on the same reduction stream. K12 is a CTA-collective blocking `putmem_block`; it takes its source slice at the remote-node index and selects the destination slice at the sender-node index. The peer is `local_rank + remote_node_id * local_world_size`. Its return permits source reuse. Remote observation still requires completion/order through the following synchronization. The final iteration copies locally. Line 376 makes the caller stream wait for the previously submitted reduction-stream work. |
| 390, 398–406 | The P2P stream waits on the caller stream, but this invocation submits no subsequent payload work on the P2P stream. The K12 launch above uses the reduction stream. The all-PE NVSHMEM barrier at 398 is on the caller stream, after the line-376 join and before the inter-node reduction. The registered D2 topology/visibility premises apply. A stream join on one rank cannot itself order a peer read. |
| 424–432 | The reduction stream waits on the caller's prefix **before** the caller's previous-iteration barrier at 426. The later line-346 joins include the relevant scatter and barrier prefix. After the outer reduction the current stream zeroes its local signal buffer for the next invocation; this reset alone cannot release another PE's payload. |
| 474–491, 124–128 | The main submits all-PE current-stream barriers before the call and after it. It synchronizes the local device before comparing against the torch reference, then synchronizes again before freeing the local symmetric allocations and finalizing. [Allocation, free and stream barrier](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L257-L312) |

## Constructor failure and repair

`nvshmem_create_tensors` returns a list indexed by local rank. For two nodes with two local ranks, `signal_bufs[rank]` at 202 attempts indices 2 and 3 into two elements. The other ranks can already be proceeding to the collective. The repaired constructor selects `rank % local_world_size`; for ranks 0–3 the indices are 0, 1, 0, 1. The original and fixed kernel bodies are identical. The repair leaves the original intra-node barrier selection intact. The [four-rank GPU result](../../../../documents/GpuInterNodeRuns.md#the-tutorial-requests) used a harness-built context and a global NVSHMEM barrier; it does not validate that barrier choice on the original physical topology.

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
