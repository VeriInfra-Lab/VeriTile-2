# Target-conclusion ledger

Ticket [#836](https://github.com/VeriInfra-Lab/VeriTile-2/issues/836). One row per target kernel. Each row states which result holds, whether the Lean object is connected to the real source, and the evidence. A kernel-proof pull request updates its row ([ContributorGuide.md](ContributorGuide.md), rule 15).

**State.** Filled on 2026-12-01 against fork `main` at `1b27e5c27`. Only merged work counts. An open pull request appears in the notes as "open, unmerged" and changes no result.

## Rules

**Result values.**

| Value | Meaning |
| --- | --- |
| `provable as written` | A merged theorem states correctness of the unrepaired kernel: final memory or output for every complete run, not only one schedule or one event order. The notes give its level (per program, grid, or distributed judgment) and its assumptions. "Expected to be provable" does not qualify. |
| `repaired variant proved` | A merged theorem of the same strength for a variant of the kernel, and the defect of the original is recorded. |
| `findings only` | Recorded findings (a race, undefined behaviour, a counterexample), and no correctness theorem for the kernel or a variant. |
| `event level only` | A merged theorem about the events the kernel emits, for example "initial value plus the sum of all atomic-add payloads, over every order", and no theorem about final memory after concurrent execution. |
| `not started` | None of the above on `main`. Reports, inventories, GPU runs and open pull requests may exist; the notes name them. |

**Connected to the source.**
- **yes**: a machine check runs from the pinned source file to the Lean object the theorem is about.
- **partial**: such a check covers part of the kernel; the notes say which part.
- **no, hand transcription**: the Lean object was written by reading the source.
- **project kernel**: the kernel was written in this repository; there is no third-party source.

**Marks** as elsewhere: a statement with a citation is read in that source; **(I)** marks an inference; **unverified** marks a statement that was not checked.

**Sources.** Kernel rows K1 to K28 and the abbreviations `T01`…`T08`, `CO`, `RS`, `DL`, `DD`, `DC` are those of [EventControlFlow.md](dist/EventControlFlow.md), sections 2 and 4. Pins:
- Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`;
- TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` (DeepEP version 1 port);
- TileLang `35850c06875bcc84751417982bf7b4d662bafdbc`;
- nanoGPT `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`.

**Litmus decisions.** LIT rows and the decisions D1 to D8 are those of [LitmusTable.md](dist/LitmusTable.md) and [PrimitiveSources.md](dist/PrimitiveSources.md).

## Summary

| Group | Rows | `provable as written` | `repaired variant proved` | `findings only` | `event level only` | `not started` |
| --- | --- | --- | --- | --- | --- | --- |
| Tutorials 01–08 | 21 | 2 (K10, K11; model level) | 0 | 3 (K1, K6, K17) | 0 | 16 |
| DeepEP v1 intranode | 7 | 0 | 0 | 3 (K25, K26, K28) | 0 | 4 |
| MoE | 8 | 0 | 0 | 1 (D3) | 0 | 7 |
| nanoGPT | 20 | 1 (embedding forward) | 0 | 0 | 1 (embedding backward) | 18 |

## 1. Triton-distributed tutorials 01–08

Pin: Triton-distributed `7908e4e`. Epics [#328](https://github.com/VeriInfra-Lab/VeriTile-2/issues/328)–[#335](https://github.com/VeriInfra-Lab/VeriTile-2/issues/335). No `.1` transcription-and-report ticket of #148–#165 is closed.

| Kernel | Source | Result | Connected | Evidence | Notes |
| --- | --- | --- | --- | --- | --- |
| K1 `producer_consumer_kernel` | `T01:64` | `findings only` | no, hand transcription | `sound`, `not_detRaceFree`, `queue_unordered` in [Tutorial01.lean](../tests/lean/dist/Tutorial01.lean) (#47); `tutorial01ProducerFull`, `tutorial01Producer`, `tutorial01Consumer` in [TritonDistFrontend.lean](../tests/lean/dist/TritonDistFrontend.lean) ([#695](https://github.com/VeriInfra-Lab/VeriTile-2/issues/695)); LIT-b02, LIT-b03 | As written, the waits are `gpu`-scoped while the notify runs on the other rank. No happens-before edge goes from producer to consumer, and the queue store and load race. **Connection:** the front-end check transcribes excerpts of one channel by hand (`T01:83-116`, `T01:123-146`, two inputs, one slot), and only their projection to events is machine-checked against the transcription. **`sys`-scope variant:** `Tutorial01Sys.t01_detRaceFree` in [E2ReadsFromDetermined.lean](../tests/lean/dist/E2ReadsFromDetermined.lean) proves race freedom of one channel instance only, with no final memory and no `Completes`. Proof ticket [#149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/149) open; [#801](https://github.com/VeriInfra-Lab/VeriTile-2/pull/801) open, unmerged. |
| K2 `nvshmem_device_producer_all_gather_2d_put_block_kernel` | `T02:108` | `not started` | no | [#151](https://github.com/VeriInfra-Lab/VeriTile-2/issues/151), [#152](https://github.com/VeriInfra-Lab/VeriTile-2/issues/152) open | (I) the K-line re-plan on [#664](https://github.com/VeriInfra-Lab/VeriTile-2/issues/664) lists T02 as failing race freedom as written through the self-put; unverified. |
| K3 `all_gather_push_1d_kernel` | `T03:62` | `not started` | no | [#153](https://github.com/VeriInfra-Lab/VeriTile-2/issues/153), [#154](https://github.com/VeriInfra-Lab/VeriTile-2/issues/154) open | Per-thread waits need the S5b stage ([#699](https://github.com/VeriInfra-Lab/VeriTile-2/issues/699)). |
| K4 `all_gather_push_2d_kernel` | `T03:112` | `not started` | no | as K3 | As K3. |
| K5 `ceil_div` | `T04:78` | `not started` | no | [#155](https://github.com/VeriInfra-Lab/VeriTile-2/issues/155) open | Helper; no event. |
| K6 `all_to_all_kernel` | `T04:94` | `findings only` | no | LIT-c04 and LIT-c05 and section 6 of [LitmusTable.md](dist/LitmusTable.md); K6 in [EventControlFlow.md](dist/EventControlFlow.md); `T04:233-276`, re-read at the pin for this ledger | **Not provable as written.** The kernel issues non-blocking puts (`T04:233`, `T04:242`, `T04:250`), then `fence` (`T04:261`) and a signal (`T04:265`); the reader waits (`T04:272`) and reads the data. Under decision D1 this is undefined behaviour: LIT-c05, mark R(D1). Under the other reading of the disagreeing NVSHMEM sources, the fence orders the delivery and the reader gets the payload. No variant is proved. Proof ticket [#156](https://github.com/VeriInfra-Lab/VeriTile-2/issues/156) open. |
| K7 `calc_gather_index._kernel` | `T04:296` | `not started` | no | #155 open | No event. |
| K8 `_quant_kernel` | `T04:336` | `not started` | no | #155 open | No event. |
| K9 `_dequant_kernel` | `T04:375` | `not started` | no | #155 open | No event. |
| K10 `kernel_ring_reduce` | `T05:64` | `provable as written` (model level) | no, hand transcription | `model_t05`, `t05`, `acquire_matters`, `copy_wait_matters` in [Tutorial05.lean](../tests/lean/dist/Tutorial05.lean); PR [#675](https://github.com/VeriInfra-Lab/VeriTile-2/pull/675); pilot [#664](https://github.com/VeriInfra-Lab/VeriTile-2/issues/664) (closed) | **What is proved:** `ImplementsAll … ∧ Completes` for one launch of K11, K10 and the host copies, with S7's reduce-scatter output in an explicit order. **Limits:** <ul><li>hand transcription; the source bridge belongs to [#157](https://github.com/VeriInfra-Lab/VeriTile-2/issues/157) and [#698](https://github.com/VeriInfra-Lab/VeriTile-2/issues/698);</li><li>trust assumptions `spin_wait_one_blocking_event`, `p2p_native_atomic_supported` (A8) and `t05_current_stream_order` (A12);</li><li>real arithmetic: the BF16 correspondence is open (#664 B1), and [#158](https://github.com/VeriInfra-Lab/VeriTile-2/issues/158) is open;</li><li>nothing is signed.</li></ul> |
| K11 `barrier_all_intra_node_atomic_cas_block` | `CO:154` | `provable as written` (model level) | no, hand transcription | as K10; the CAS-barrier lemmas are in [Tutorial05CAS.lean](../tests/lean/dist/Tutorial05CAS.lean) | Covered by the T05 launch above, as one CTA (grid 1), one round from word 0. Other uses (T06, MoE D1, D2, D4) are not covered. |
| K12 `kernel_inter_node_p2p_for_same_local_rank` | `T06:234` | `not started` | no | [#159](https://github.com/VeriInfra-Lab/VeriTile-2/issues/159), [#160](https://github.com/VeriInfra-Lab/VeriTile-2/issues/160) open; pilot [#721](https://github.com/VeriInfra-Lab/VeriTile-2/issues/721) open | The T06 pilot waits on the cross-stream registration [#768](https://github.com/VeriInfra-Lab/VeriTile-2/issues/768). The tutorial 06 GPU runs in [GpuInterNodeRuns.md](GpuInterNodeRuns.md) are evidence of execution only. |
| K13 `kernel_ring_reduce_tma` | `RS:666` | `not started` | no | #721 open | No event. Reached by T06 and T08. |
| K14 `kernel_ring_reduce_non_tma` | `RS:639` | `not started` | no | #721 open | No event. Reached by T06 and T08. |
| K15 `barrier_all_intra_node_non_atomic_block` | `CO:184` | `not started` | no | #160 open | Fallback of K11 in T06. |
| K16 `_barrier_all_intra_node_non_atomic_once_block` | `CO:172` | `not started` | no | #160 open | Helper of K15. |
| K17 `kernel_consumer_gemm_persistent` | `T07:78` | `findings only` | no | LIT-b07 and LIT-b08 of [LitmusTable.md](dist/LitmusTable.md); K17 in [EventControlFlow.md](dist/EventControlFlow.md) | As written, `dl.wait`, read as a CUDA atomic (D5), waits on a word that an NVSHMEM signal writes (LIT-b07): undefined behaviour. The host `set_signal` hazard is LIT-b08. **Proof target:** the repaired single-family variant (decision of 2026-11-23). It is not proved: [#162](https://github.com/VeriInfra-Lab/VeriTile-2/issues/162) and [#163](https://github.com/VeriInfra-Lab/VeriTile-2/issues/163) are open. |
| K18 `nvshmem_device_producer_p2p_put_block_kernel` | `T07:270` | `not started` | no | [#161](https://github.com/VeriInfra-Lab/VeriTile-2/issues/161) open | Its NVSHMEM completion writes the signal of the K17 finding. |
| K19 `kernel_gemm_rs_producer_persistent` | `T08:134` | `not started` | no | [#164](https://github.com/VeriInfra-Lab/VeriTile-2/issues/164), [#165](https://github.com/VeriInfra-Lab/VeriTile-2/issues/165) open; LIT-a05 | (I) #664 lists its last-arriver counter as an unordered atomic race as written; unverified. |
| K20 `kernel_inter_node_p2p_for_same_local_rank` | `RS:472` | `not started` | no | #165 open | Reached by T08. |
| K21 `add_continuous_kernel` | `RS:182` | `not started` | no | #165 open | No event. Reached by T08. |

## 2. DeepEP version 1, intranode normal mode

Pin: TileScale `9ba8a605`, `examples/distributed/deepseek_deepep/intranode/`. Ticket [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) is open. Inventory: [DeepEPInventory.md](dist/DeepEPInventory.md).

The unmodified port ran on two GPUs, and its outputs equal the frozen specification's prediction ([#457](https://github.com/VeriInfra-Lab/VeriTile-2/issues/457)). The variant of [#636](https://github.com/VeriInfra-Lab/VeriTile-2/issues/636) runs and is reference-equal: [#711](https://github.com/VeriInfra-Lab/VeriTile-2/issues/711), [#716](https://github.com/VeriInfra-Lab/VeriTile-2/issues/716), [#717](https://github.com/VeriInfra-Lab/VeriTile-2/issues/717). Runs are evidence of execution, not of correctness.

| Kernel | Source | Result | Connected | Evidence | Notes |
| --- | --- | --- | --- | --- | --- |
| K22 `get_dispatch_layout_main` | `DL:78` | `not started` | no | [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) open; K22 in [EventControlFlow.md](dist/EventControlFlow.md), section 4.2; DeepEPInventory section 4.2 | Threads share CTA memory with no barrier call; the order among them is unestablished (U). |
| K23 `notify_dispatch_main` | `DD:37` | `not started` | no | [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) open; K23 in [EventControlFlow.md](dist/EventControlFlow.md), section 4.2 | Its readings are open (#664). |
| K24 `cached_notify_dispatch_main` | `DD:192` | `not started` | no | [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) open; K24 in [EventControlFlow.md](dist/EventControlFlow.md), section 4.2 | |
| K25 `dispatch_main` | `DD:270` | `findings only` | no, hand skeletons | #179 body and comments; [DeepEPChannel.lean](../tests/lean/dist/DeepEPChannel.lean); index-queue proofs, for example [IndexQueueSingleSlotRefines.lean](../tests/lean/dist/IndexQueueSingleSlotRefines.lean) and [IndexQueueCapacityTwoClient.lean](../tests/lean/dist/IndexQueueCapacityTwoClient.lean) ([#651](https://github.com/VeriInfra-Lab/VeriTile-2/issues/651), [#682](https://github.com/VeriInfra-Lab/VeriTile-2/pull/682), [#713](https://github.com/VeriInfra-Lab/VeriTile-2/issues/713), [#733](https://github.com/VeriInfra-Lab/VeriTile-2/pull/733)) | **As written:** the four `volatile` loads of the offset handshake default to `gpu` scope while the word is stored from another GPU, so the ranks race. The head-pointer stores are relaxed (G2), as upstream. **Repaired variant:** the proof target adds `sys`-scope loads and release head stores. Only the index-queue refinement is proved, on single-slot and capacity-two skeletons; no kernel-level theorem exists. |
| K26 `cached_dispatch_main` | `DD:547` | `findings only` | no, hand skeletons | as K25 | As K25. |
| K27 `cached_notify_combine_main` | `DC:25` | `not started` | no | [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) open; K27 in [EventControlFlow.md](dist/EventControlFlow.md), section 4.2 | |
| K28 `combine_main` | `DC:120` | `findings only` | no | #179 comments; PR [#693](https://github.com/VeriInfra-Lab/VeriTile-2/pull/693) (A11 and the K28 receiver publication race); [IndexQueueSenderElection.lean](../tests/lean/dist/IndexQueueSenderElection.lean) | **As written:** a race on the three CTA-shared arrays of the receiver. The head-pointer fix alone does not remove it, per the advisor's Lean model quoted on #179; that model is not in the repository (unverified here). **Variant V:** `gpu`-scope release and acquire on those arrays. It is GPU-run (#636) and not proved. |

## 3. MoE

Pin: Triton-distributed `7908e4e`, TileLang `35850c0`. Epic [#325](https://github.com/VeriInfra-Lab/VeriTile-2/issues/325); inventory [MoEInventory.md](dist/MoEInventory.md), whose IDs D1–D7 and L1 are used here. These IDs are files, not the litmus decisions. One row per target file; the inventory lists the functions of each. D7 is tutorial 04: K5–K9 above.

The S7.5 work ([#70](https://github.com/VeriInfra-Lab/VeriTile-2/issues/70), PR [#690](https://github.com/VeriInfra-Lab/VeriTile-2/pull/690)) is specification work and proves no MoE kernel.

| Kernel | Source | Result | Connected | Evidence | Notes |
| --- | --- | --- | --- | --- | --- |
| D1 `all_to_all_single_2d_kernel`, `cp_from_recv_buf` | `python/triton_dist/kernels/nvidia/all_to_all_single_2d.py` | `not started` | no | [#181](https://github.com/VeriInfra-Lab/VeriTile-2/issues/181), [#182](https://github.com/VeriInfra-Lab/VeriTile-2/issues/182) open | (I) #664 risk R4: the non-blocking puts of the first launch have no completion, so a premise or a variant may be needed; unverified. |
| D2 `all_to_all_v_2d_kernel`, `_v2` and helpers | `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py` | `not started` | no | [#183](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183), [#184](https://github.com/VeriInfra-Lab/VeriTile-2/issues/184) open | (I) #664: the second CAS round on the same words is relaxed, so a variant may be needed; unverified. |
| D3 `all_to_all_v_2d_inter_node_kernel` (MoE cross-node all-to-all) | `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py` | `findings only` | no | Lines 215–231 and 286–303, read at the pin for this ledger; LIT-c05 | **Not provable as written.** Each CTA issues `putmem_nbi_block` to the relay rank (215–221), then `membar`, `__syncthreads` and `fence` (222–224). Thread 0 then adds to the relay's signal with `signal_op` (225–231). The reader spins with `ld_acquire` on that signal (291–292) and then reads the relay's transfer buffer with `getmem_block` (299–304), at the offset the putting rank wrote. This is the non-blocking put, fence, signal, read pattern of LIT-c05: undefined behaviour under decision D1. (I) No litmus row or Lean model is specific to D3, and the wait is a CUDA `ld_acquire` on a word an NVSHMEM signal writes, the shape of LIT-b07; not analysed. [#185](https://github.com/VeriInfra-Lab/VeriTile-2/issues/185) open. |
| D4 `moe_reduce_rs` kernels | `python/triton_dist/kernels/nvidia/moe_reduce_rs.py` | `not started` | no | [#186](https://github.com/VeriInfra-Lab/VeriTile-2/issues/186), [#187](https://github.com/VeriInfra-Lab/VeriTile-2/issues/187) open | Two concurrent launches linked by flags, which is not same-stream order (#664). |
| D5 `moe_reduce_ar` kernels | `python/triton_dist/kernels/nvidia/moe_reduce_ar.py` | `not started` | no | [#188](https://github.com/VeriInfra-Lab/VeriTile-2/issues/188) open | (I) #664 lists it as outside race freedom as written; unverified. |
| D6 `allgather_group_gemm` kernels | `python/triton_dist/kernels/nvidia/allgather_group_gemm.py` | `not started` | no | [#189](https://github.com/VeriInfra-Lab/VeriTile-2/issues/189), [#190](https://github.com/VeriInfra-Lab/VeriTile-2/issues/190) open | |
| L1 `moe_forward_tilelang_shared`, `_routed` | TileLang `examples/fusedmoe/example_fusedmoe_tilelang.py` | `not started` | no | [#191](https://github.com/VeriInfra-Lab/VeriTile-2/issues/191), [#192](https://github.com/VeriInfra-Lab/VeriTile-2/issues/192) open | |
| TileScale ports of D1, D2, D3, D4, D5, D6 | none yet (to be written) | `not started` | no | [#193](https://github.com/VeriInfra-Lab/VeriTile-2/issues/193)–[#196](https://github.com/VeriInfra-Lab/VeriTile-2/issues/196), [#284](https://github.com/VeriInfra-Lab/VeriTile-2/issues/284)–[#289](https://github.com/VeriInfra-Lab/VeriTile-2/issues/289) open | The pinned manifest has no source path for them. |

## 4. nanoGPT

nanoGPT has no kernel of its own: its pin fixes the meaning of each operator, and the kernels are written for this project or taken from TileLang and Triton-distributed. Parts and tickets: [KernelMap.md](nanogpt/KernelMap.md).

At this base, KernelMap still lists the FA-1 grid backward as proven; [#790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/790) supersedes that (section 5). A reusable proved item named in KernelMap, such as VectorAdd, FusedLayerNorm or FA-1, does not make the nanoGPT kernel proved.

| Kernel | Source | Result | Connected | Evidence | Notes |
| --- | --- | --- | --- | --- | --- |
| Embedding forward, Triton | `embedding_forward` in [embedding.py](../bench/nanogpt/embedding/triton/embedding.py) | `provable as written` (grid level) | project kernel | `forward_correct` in [Forward.lean](../bench/nanogpt/embedding/triton/Forward.lean); PR [#794](https://github.com/VeriInfra-Lab/VeriTile-2/pull/794) | An ordinary launch exists, and every ordinary grid launch (`GridLaunchedOrdinary`) ends with the specified output. **Limits:** <ul><li>real arithmetic, no floating-point claim;</li><li>stated with the upstream grid model, not the distributed judgment;</li><li>UNSIGNED; [#199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/199) open.</li></ul> `Kernels.lean` and `embedding.py` hold the same bodies by hand; no machine check of that correspondence was found (unverified). |
| Embedding backward, Triton | `embedding_backward` in [embedding.py](../bench/nanogpt/embedding/triton/embedding.py) | `event level only` | project kernel | `backward_correct` in [Backward.lean](../bench/nanogpt/embedding/triton/Backward.lean); [RepeatedId.lean](../bench/nanogpt/embedding/triton/RepeatedId.lean) (PR [#810](https://github.com/VeriInfra-Lab/VeriTile-2/pull/810), [#796](https://github.com/VeriInfra-Lab/VeriTile-2/issues/796)); [Negative.lean](../bench/nanogpt/embedding/triton/Negative.lean); #794 | **What is proved:** every program completes, and its atomic-add events are computed from the kernel. For every permutation of all programs' events, the initial value plus the real sum of the `atomic_add` payloads at each cell equals the specified gradient. **What is not proved:** the final memory after concurrent execution, so no race freedom, no completion of a concurrent run and no final-memory theorem under the distributed judgment. The repeated-id instance shows the claim is not vacuous. UNSIGNED; #199 open. |
| Embedding, TileLang | — | `not started` | — | [#200](https://github.com/VeriInfra-Lab/VeriTile-2/issues/200) open | |
| LayerNorm, Triton (forward with optional bias, backward) | — | `not started` | — | [#201](https://github.com/VeriInfra-Lab/VeriTile-2/issues/201) open; PR [#786](https://github.com/VeriInfra-Lab/VeriTile-2/pull/786) open, unmerged | Reuse: the FusedLayerNorm forward is proved per program and for one row; `tl.arange(0, 768)` is outside the documented domain (KernelMap part 2). |
| LayerNorm, TileLang | — | `not started` | — | [#202](https://github.com/VeriInfra-Lab/VeriTile-2/issues/202) open | |
| Linear, Triton | — | `not started` | — | [#203](https://github.com/VeriInfra-Lab/VeriTile-2/issues/203) open; PR [#788](https://github.com/VeriInfra-Lab/VeriTile-2/pull/788) open, unmerged | |
| Linear, TileLang (GEMM) | TileLang `examples/gemm/example_gemm.py` | `not started` | — | [#204](https://github.com/VeriInfra-Lab/VeriTile-2/issues/204), [#205](https://github.com/VeriInfra-Lab/VeriTile-2/issues/205) open | |
| Causal attention forward, Triton | — | `not started` | — | [#206](https://github.com/VeriInfra-Lab/VeriTile-2/issues/206) open | Reuse: the FA-1 forward is proved per program instance; it is a Lean-only kernel with no Python source. |
| Causal attention backward, Triton | — | `not started` | — | [#207](https://github.com/VeriInfra-Lab/VeriTile-2/issues/207) open | The FA-1 grid backward rows it would reuse are vacuous for nonzero atomic contributions (section 5). The event-level restatement F1 of #790 comes first. |
| Causal attention, TileLang | TileLang `example_mha_fwd_bhsd.py`, `example_mha_bwd_bhsd.py` | `not started` | no | [#208](https://github.com/VeriInfra-Lab/VeriTile-2/issues/208), [#209](https://github.com/VeriInfra-Lab/VeriTile-2/issues/209) open | |
| GELU (exact erf), Triton | — | `not started` | — | [#210](https://github.com/VeriInfra-Lab/VeriTile-2/issues/210) open; PR [#785](https://github.com/VeriInfra-Lab/VeriTile-2/pull/785) open, unmerged | `GeluTaylor20Cert` bounds tanh against erf and is not a GELU kernel proof. |
| GELU, TileLang | — | `not started` | — | [#211](https://github.com/VeriInfra-Lab/VeriTile-2/issues/211) open | |
| Residual add and dropout at p = 0 | — | `not started` | — | [#212](https://github.com/VeriInfra-Lab/VeriTile-2/issues/212) open | Reuse: VectorAdd is proved (KernelMap part 6). |
| Dropout at p > 0 | — | `not started` | — | [#213](https://github.com/VeriInfra-Lab/VeriTile-2/issues/213), [#225](https://github.com/VeriInfra-Lab/VeriTile-2/issues/225) open | Optional. |
| Cross-entropy | — | `not started` | — | [#214](https://github.com/VeriInfra-Lab/VeriTile-2/issues/214), [#215](https://github.com/VeriInfra-Lab/VeriTile-2/issues/215) open | |
| AdamW with parameter groups | — | `not started` | — | [#216](https://github.com/VeriInfra-Lab/VeriTile-2/issues/216), [#217](https://github.com/VeriInfra-Lab/VeriTile-2/issues/217) open; PR [#784](https://github.com/VeriInfra-Lab/VeriTile-2/pull/784) open, unmerged | |
| Gradient clipping | — | `not started` | — | [#218](https://github.com/VeriInfra-Lab/VeriTile-2/issues/218), [#219](https://github.com/VeriInfra-Lab/VeriTile-2/issues/219) open | |
| DDP gradient allreduce | Triton-distributed `python/triton_dist/kernels/nvidia/allreduce.py`; TileScale `examples/distributed/allreduce/example_multimem_allreduce.py` at `71e7145` | `not started` | no | [#220](https://github.com/VeriInfra-Lab/VeriTile-2/issues/220), [#221](https://github.com/VeriInfra-Lab/VeriTile-2/issues/221) open | The allreduce specification is in [AllReduce.lean](../VeriTile/Dist/Spec/AllReduce.lean); no kernel is transcribed. |
| Generation: temperature and top-k | — | `not started` | — | [#224](https://github.com/VeriInfra-Lab/VeriTile-2/issues/224) open | Optional. |
| Generation: multinomial sampling | — | `not started` | — | [#226](https://github.com/VeriInfra-Lab/VeriTile-2/issues/226), [#227](https://github.com/VeriInfra-Lab/VeriTile-2/issues/227) open | Optional. |

## 5. Atomic grid rows of #790

These are rows of [the kernel manifest](../scripts/kernel-manifest.tsv), not target kernels. **Finding of #790:** `GridLaunchedAtomic` and `GridLaunchedRMW` have no instance once a program's own atomic changes its cell. The theorems over them therefore hold vacuously for such kernels.

**User decision of 2026-12-01 (Q2 (a)):** annotate the 32 rows 30, 31, 91–93, 95, 97–101, 122–126 and 144–159.
- The 13 kernel-generic rows 31, 122–126, 145, 147, 148, 150, 152, 154 and 156 get "no instance for kernels whose atomics change the cell".
- The other rows get "vacuous for nonzero atomic contributions, see #790".

**State.** At this base the manifest has no such annotation, and KernelMap still calls these theorems proven. The annotation is PR [#816](https://github.com/VeriInfra-Lab/VeriTile-2/pull/816), open and unmerged; PR [#825](https://github.com/VeriInfra-Lab/VeriTile-2/pull/825) (citation wording) is also open. Until they merge, cite none of these rows as evidence of correctness.

**Restatement (Q1 (b)):** at the event level, as for the embedding backward, on demand, starting with the FA-1 causal family that #207 needs.

## 6. Not checked

- No Lean file was built and no proof was re-run for this ledger. Each result rests on the theorem statements read at the base above and on the tickets and pull requests cited.
- "Connected" was judged by reading the modules and the gate step that builds them; no source-to-Lean check was run.
- Inferences marked (I) and quoted from #664 come from an applicability table that is not in the repository.
