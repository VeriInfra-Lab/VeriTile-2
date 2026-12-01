# Target-conclusion ledger

Ticket [#836](https://github.com/VeriInfra-Lab/VeriTile-2/issues/836). One row per target kernel. Each row states which result holds, whether the Lean object is connected to the real source, and the evidence. A kernel-proof pull request updates its row ([ContributorGuide.md](ContributorGuide.md), rule 15).

**State.** Filled on 2026-12-01 against fork `main` at `b2348ed33`. Only merged work counts. An open pull request appears in the notes as "open, unmerged" and changes no result. A pull request that changes a row also updates this line's date and base commit.

## Rules

**Result values.**

| Value | Meaning |
| --- | --- |
| `provable as written` | A merged theorem states correctness of the unrepaired kernel: final memory or output for every complete run, not only one schedule or one event order. The notes give its level (per program, grid, or distributed judgment) and its assumptions. "Expected to be provable" does not qualify. |
| `proved on an abstract model` | A merged theorem of that strength about a model that fixes the kernel's synchronization and data flow but abstracts part of its body, for example a compute step replaced by its ideal real result. The notes state exactly what is abstracted. |
| `repaired variant proved` | A merged theorem of the same strength for a variant of the kernel, and the defect of the original is recorded. |
| `findings only` | Recorded findings (a race, undefined behaviour, a counterexample), and no correctness theorem for the kernel or a variant. |
| `event level only` | A merged theorem about the events the kernel emits, for example "initial value plus the sum of all atomic-add payloads, over every order", and no theorem about final memory after concurrent execution. |
| `not started` | None of the above on `main`. Reports, inventories, GPU runs and open pull requests may exist; the notes name them. |

**Connected to the source.**
- **yes**: a machine check runs from the pinned source file to the Lean object the theorem is about.
- **partial**: such a check covers part of the kernel; the notes say which part.
- **no, hand transcription**: the Lean object was written by reading the source, and keeps the part of it that the notes name.
- **no, abstract model**: the Lean object replaces part of the source by an abstraction, named in the notes.
- **project kernel**: the kernel was written in this repository; there is no third-party source. The notes say whether a machine check ties its Python file to the Lean object.
- **none**: no Lean object of the kernel exists.

**Marks** as elsewhere: a statement with a citation is read in that source; **(I)** marks an inference; **unverified** marks a statement that was not checked.

**Sources.** Kernel rows K1 to K28 and the abbreviations `T01`…`T08`, `CO`, `RS`, `DL`, `DD`, `DC` are those of [EventControlFlow.md](dist/EventControlFlow.md), sections 2 and 4. Pins:
- Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`;
- TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` (DeepEP version 1 port);
- TileLang `35850c06875bcc84751417982bf7b4d662bafdbc`;
- nanoGPT `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`.

**Litmus decisions.** LIT rows and the decisions D1 to D8 are those of [LitmusTable.md](dist/LitmusTable.md) and [PrimitiveSources.md](dist/PrimitiveSources.md).

## Summary

| Group | Rows | `provable as written` | `proved on an abstract model` | `repaired variant proved` | `findings only` | `event level only` | `not started` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tutorials 01–08 | 21 | 0 | 2 (K10, K11; one T05 launch) | 0 | 3 (K1, K6, K17) | 0 | 16 |
| DeepEP v1 intranode | 7 | 0 | 0 | 0 | 3 (K25, K26, K28) | 0 | 4 |
| MoE | 8 | 0 | 0 | 0 | 1 (D3) | 0 | 7 |
| nanoGPT | 20 | 2 (embedding forward, grid level; LayerNorm Triton, per program) | 0 | 0 | 0 | 1 (embedding backward) | 17 |

## 1. Triton-distributed tutorials 01–08

Pin: Triton-distributed `7908e4e`. Epics [#328](https://github.com/VeriInfra-Lab/VeriTile-2/issues/328)–[#335](https://github.com/VeriInfra-Lab/VeriTile-2/issues/335). No `.1` transcription-and-report ticket of #148–#165 is closed.

| Kernel | Source | Result | Connected | Evidence | Notes |
| --- | --- | --- | --- | --- | --- |
| K1 `producer_consumer_kernel` | `T01:64` | `findings only` | no, hand transcription | `sound`, `not_detRaceFree`, `queue_unordered` in [Tutorial01.lean](../tests/lean/dist/Tutorial01.lean) (#47); `tutorial01ProducerFull`, `tutorial01Producer`, `tutorial01Consumer` in [TritonDistFrontend.lean](../tests/lean/dist/TritonDistFrontend.lean) ([#695](https://github.com/VeriInfra-Lab/VeriTile-2/issues/695)); LIT-b02, LIT-b03 | As written, the waits are `gpu`-scoped while the notify runs on the other rank. No happens-before edge goes from producer to consumer, and the queue store and load race. **Connection:** the front-end check transcribes excerpts of one channel by hand (`T01:83-116`, `T01:123-146`, two inputs, one slot), and only their projection to events is machine-checked against the transcription. **`sys`-scope variant:** `Tutorial01Sys.t01_detRaceFree` in [E2ReadsFromDetermined.lean](../tests/lean/dist/E2ReadsFromDetermined.lean) proves race freedom of one channel instance only, with no final memory and no `Completes`. **Scope finding** (PR [#801](https://github.com/VeriInfra-Lab/VeriTile-2/pull/801)): [ScopeReport.md](dist/ScopeReport.md) and [ScopeCheckTutorial01.lean](../tests/lean/dist/ScopeCheckTutorial01.lean) derive from the transcribed events that both `gpu` waits fail the scope check for the queue cell, and that the Appendix A `sys` waits pass it for the three observed handoffs. Proof ticket [#149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/149) open. |
| K2 `nvshmem_device_producer_all_gather_2d_put_block_kernel` | `T02:108` | `not started` | none | [#151](https://github.com/VeriInfra-Lab/VeriTile-2/issues/151), [#152](https://github.com/VeriInfra-Lab/VeriTile-2/issues/152) open | (I) the K-line re-plan on [#664](https://github.com/VeriInfra-Lab/VeriTile-2/issues/664) lists T02 as failing race freedom as written through the self-put; unverified. |
| K3 `all_gather_push_1d_kernel` | `T03:62` | `not started` | none | [#153](https://github.com/VeriInfra-Lab/VeriTile-2/issues/153), [#154](https://github.com/VeriInfra-Lab/VeriTile-2/issues/154) open | Per-thread waits need the S5b stage ([#699](https://github.com/VeriInfra-Lab/VeriTile-2/issues/699)). |
| K4 `all_gather_push_2d_kernel` | `T03:112` | `not started` | none | as K3 | As K3. |
| K5 `ceil_div` | `T04:78` | `not started` | none | [#155](https://github.com/VeriInfra-Lab/VeriTile-2/issues/155) open | Helper; no event. |
| K6 `all_to_all_kernel` | `T04:94` | `findings only` | none | LIT-c02, LIT-c04, LIT-c05 and section 6 of [LitmusTable.md](dist/LitmusTable.md); K6 in [EventControlFlow.md](dist/EventControlFlow.md); `T04:233-276`, re-read at the pin for this ledger | **Not provable as written; the two branches differ.** <ul><li>**Default path** (`ONLINE_QUANT_FP8` off): non-blocking puts (`T04:233`, `T04:242`), `fence` (`T04:261`), `signal_op` (`T04:265`, under `T04:264`); thread 0 then waits (`T04:272`), and the data is read after the kernel. This is LIT-c05: undefined behaviour under decision D1.</li><li>**`ONLINE_QUANT_FP8` path:** the signal travels with the put-with-signal at `T04:250`, issued before the `fence` at `T04:261`. The puts at 233 and 242 are then unordered with the signal under both readings of the sources: the shape of LIT-c02 and LIT-c04, undefined behaviour.</li></ul> No variant is proved. Proof ticket [#156](https://github.com/VeriInfra-Lab/VeriTile-2/issues/156) open. |
| K7 `calc_gather_index._kernel` | `T04:296` | `not started` | none | #155 open | No event. |
| K8 `_quant_kernel` | `T04:336` | `not started` | none | #155 open | No event. |
| K9 `_dequant_kernel` | `T04:375` | `not started` | none | #155 open | No event. |
| K10 `kernel_ring_reduce` | `T05:64` | `proved on an abstract model` | no, abstract model | `model_t05`, `t05`, `acquire_matters`, `copy_wait_matters` in [Tutorial05.lean](../tests/lean/dist/Tutorial05.lean); PR [#675](https://github.com/VeriInfra-Lab/VeriTile-2/pull/675); pilot [#664](https://github.com/VeriInfra-Lab/VeriTile-2/issues/664) (closed) | **What is proved** (distributed judgment): `ImplementsAll … ∧ Completes` for one launch of K11, K10 and the host copies, with S7's reduce-scatter output in an explicit order. **What K10 abstracts:** [Tutorial05K10.lean](../tests/lean/dist/Tutorial05K10.lean) models each tile as one action that reads the scatter slots and writes their ideal real sum in source order. It drops the tensor-descriptor loads (`c_desc.load`), the BF16 accumulator `accum` and the persistent `for tile_id in range(pid, total_tiles, num_pid)` loop, and covers only the default launch with `num_sms == -1` (`T05:136-150`). **Other limits:** <ul><li>the source bridge belongs to [#157](https://github.com/VeriInfra-Lab/VeriTile-2/issues/157) and [#698](https://github.com/VeriInfra-Lab/VeriTile-2/issues/698);</li><li>trust assumptions `spin_wait_one_blocking_event`, `p2p_native_atomic_supported` (A8) and `t05_current_stream_order` (A12);</li><li>the BF16 correspondence is open (#664 B1), and [#158](https://github.com/VeriInfra-Lab/VeriTile-2/issues/158) is open;</li><li>nothing is signed.</li></ul> |
| K11 `barrier_all_intra_node_atomic_cas_block` | `CO:154` | `proved on an abstract model` | no, hand transcription | as K10; the CAS-barrier lemmas are in [Tutorial05CAS.lean](../tests/lean/dist/Tutorial05CAS.lean) | No theorem of its own: K11 is covered only inside the T05 launch above, as one CTA (grid 1), one round from word 0. Its synchronization (`CO:154-169`, `sys` release and acquire CAS) is transcribed, not abstracted. Other uses are not covered: T06, MoE D1, D2, D3 (D3 line 272) and D4. |
| K12 `kernel_inter_node_p2p_for_same_local_rank` | `T06:234` | `not started` | none | [#159](https://github.com/VeriInfra-Lab/VeriTile-2/issues/159), [#160](https://github.com/VeriInfra-Lab/VeriTile-2/issues/160) open; pilot [#721](https://github.com/VeriInfra-Lab/VeriTile-2/issues/721) open | The T06 pilot waits on the cross-stream registration [#768](https://github.com/VeriInfra-Lab/VeriTile-2/issues/768). The tutorial 06 GPU runs in [GpuInterNodeRuns.md](GpuInterNodeRuns.md) are evidence of execution only. |
| K13 `kernel_ring_reduce_tma` | `RS:666` | `not started` | none | #721 open | No event. Reached by T06 and T08. |
| K14 `kernel_ring_reduce_non_tma` | `RS:639` | `not started` | none | #721 open | No event. Reached by T06 and T08. |
| K15 `barrier_all_intra_node_non_atomic_block` | `CO:184` | `not started` | none | #160 open | Fallback of K11 in T06. |
| K16 `_barrier_all_intra_node_non_atomic_once_block` | `CO:172` | `not started` | none | #160 open | Helper of K15. |
| K17 `kernel_consumer_gemm_persistent` | `T07:78` | `findings only` | none | LIT-b07 and LIT-b08 of [LitmusTable.md](dist/LitmusTable.md); K17 in [EventControlFlow.md](dist/EventControlFlow.md) | As written, `dl.wait`, read as a CUDA atomic (D5), waits on a word that an NVSHMEM signal writes (LIT-b07): undefined behaviour. The host `set_signal` hazard is LIT-b08. **Proof target:** the repaired single-family variant (decision of 2026-11-23). It is not proved: [#162](https://github.com/VeriInfra-Lab/VeriTile-2/issues/162) and [#163](https://github.com/VeriInfra-Lab/VeriTile-2/issues/163) are open. |
| K18 `nvshmem_device_producer_p2p_put_block_kernel` | `T07:270` | `not started` | none | [#161](https://github.com/VeriInfra-Lab/VeriTile-2/issues/161) open | Its NVSHMEM completion writes the signal of the K17 finding. |
| K19 `kernel_gemm_rs_producer_persistent` | `T08:134` | `not started` | none | [#164](https://github.com/VeriInfra-Lab/VeriTile-2/issues/164), [#165](https://github.com/VeriInfra-Lab/VeriTile-2/issues/165) open; LIT-a05 | (I) #664 lists its last-arriver counter as an unordered atomic race as written; unverified. |
| K20 `kernel_inter_node_p2p_for_same_local_rank` | `RS:472` | `not started` | none | #165 open | Reached by T08. |
| K21 `add_continuous_kernel` | `RS:182` | `not started` | none | #165 open | No event. Reached by T08. |

## 2. DeepEP version 1, intranode normal mode

Pin: TileScale `9ba8a605`, `examples/distributed/deepseek_deepep/intranode/`. Ticket [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) is open. Inventory: [DeepEPInventory.md](dist/DeepEPInventory.md).

The unmodified port ran on two GPUs, and its outputs equal the frozen specification's prediction ([#457](https://github.com/VeriInfra-Lab/VeriTile-2/issues/457)). The variant of [#636](https://github.com/VeriInfra-Lab/VeriTile-2/issues/636) runs and is reference-equal: [#711](https://github.com/VeriInfra-Lab/VeriTile-2/issues/711), [#716](https://github.com/VeriInfra-Lab/VeriTile-2/issues/716), [#717](https://github.com/VeriInfra-Lab/VeriTile-2/issues/717). Runs are evidence of execution, not of correctness.

| Kernel | Source | Result | Connected | Evidence | Notes |
| --- | --- | --- | --- | --- | --- |
| K22 `get_dispatch_layout_main` | `DL:78` | `not started` | none | [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) open; K22 in [EventControlFlow.md](dist/EventControlFlow.md), section 4.2; DeepEPInventory section 4.2 | Threads share CTA memory with no barrier call; the order among them is unestablished (U). |
| K23 `notify_dispatch_main` | `DD:37` | `not started` | none | [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) open; K23 in [EventControlFlow.md](dist/EventControlFlow.md), section 4.2 | Its readings are open (#664). |
| K24 `cached_notify_dispatch_main` | `DD:192` | `not started` | none | [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) open; K24 in [EventControlFlow.md](dist/EventControlFlow.md), section 4.2 | |
| K25 `dispatch_main` | `DD:270` | `findings only` | no, hand transcription | #179 body and comments; [DeepEPChannel.lean](../tests/lean/dist/DeepEPChannel.lean); index-queue proofs, for example [IndexQueueSingleSlotRefines.lean](../tests/lean/dist/IndexQueueSingleSlotRefines.lean) and [IndexQueueCapacityTwoClient.lean](../tests/lean/dist/IndexQueueCapacityTwoClient.lean) ([#651](https://github.com/VeriInfra-Lab/VeriTile-2/issues/651), [#682](https://github.com/VeriInfra-Lab/VeriTile-2/pull/682), [#713](https://github.com/VeriInfra-Lab/VeriTile-2/issues/713), [#733](https://github.com/VeriInfra-Lab/VeriTile-2/pull/733)) | **As written:** the two `volatile` loads of the offset handshake (`DD:432`, `DD:434`) default to `gpu` scope while the words are stored from another GPU, so the ranks race. The head-pointer stores are relaxed (G2), as upstream. **Repaired variant:** the proof target adds `sys`-scope loads and release head stores. Only the index-queue refinement is proved, on single-slot and capacity-two hand skeletons of one channel of `dispatch_main`, which omit the offset handshake; no kernel-level theorem exists. |
| K26 `cached_dispatch_main` | `DD:547` | `findings only` | none | #179 body and comments; the comment at line 55 of [IndexQueueSingleSlotModel.lean](../tests/lean/dist/IndexQueueSingleSlotModel.lean) names `DD:740` | **As written:** the same finding at its own two `volatile` loads (`DD:674`, `DD:676`) and its relaxed head-pointer store (`DD:740`). (I) The index-queue skeletons are of `dispatch_main`; that they carry over to this kernel is an analogy, not a proof. |
| K27 `cached_notify_combine_main` | `DC:25` | `not started` | none | [#179](https://github.com/VeriInfra-Lab/VeriTile-2/issues/179) open; K27 in [EventControlFlow.md](dist/EventControlFlow.md), section 4.2 | |
| K28 `combine_main` | `DC:120` | `findings only` | no, hand transcription | #179 comments; PR [#693](https://github.com/VeriInfra-Lab/VeriTile-2/pull/693) (A11 and the K28 receiver publication race); [IndexQueueSenderElection.lean](../tests/lean/dist/IndexQueueSenderElection.lean) | **As written:** a race on the three CTA-shared arrays of the receiver. The head-pointer fix alone does not remove it, per the advisor's Lean model quoted on #179; that model is not in the repository (unverified here). **Variant V:** `gpu`-scope release and acquire on those arrays. It is GPU-run (#636) and not proved. The only Lean object is one sender polling and publishing round of channel 0 (`DC:109-112`, `DC:141-149`, `DC:180-224`) in [IndexQueueSenderElection.lean](../tests/lean/dist/IndexQueueSenderElection.lean). |

## 3. MoE

Pin: Triton-distributed `7908e4e`, TileLang `35850c0`. Epic [#325](https://github.com/VeriInfra-Lab/VeriTile-2/issues/325); inventory [MoEInventory.md](dist/MoEInventory.md), whose IDs D1–D7 and L1 are used here. These IDs are files, not the litmus decisions. One row per target file; the inventory lists the functions of each. D7 is tutorial 04: K5–K9 above.

The S7.5 work ([#70](https://github.com/VeriInfra-Lab/VeriTile-2/issues/70), PR [#690](https://github.com/VeriInfra-Lab/VeriTile-2/pull/690)) is specification work and proves no MoE kernel.

| Kernel | Source | Result | Connected | Evidence | Notes |
| --- | --- | --- | --- | --- | --- |
| D1 `all_to_all_single_2d_kernel`, `cp_from_recv_buf` | `python/triton_dist/kernels/nvidia/all_to_all_single_2d.py` | `not started` | none | [#181](https://github.com/VeriInfra-Lab/VeriTile-2/issues/181), [#182](https://github.com/VeriInfra-Lab/VeriTile-2/issues/182) open | (I) #664 risk R4: the non-blocking puts of the first launch have no completion, so a premise or a variant may be needed; unverified. |
| D2 `all_to_all_v_2d_kernel`, `_v2` and helpers | `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py` | `not started` | none | [#183](https://github.com/VeriInfra-Lab/VeriTile-2/issues/183), [#184](https://github.com/VeriInfra-Lab/VeriTile-2/issues/184) open | (I) #664: the second CAS round on the same words is relaxed, so a variant may be needed; unverified. |
| D3 `all_to_all_v_2d_inter_node_kernel` (MoE cross-node all-to-all) | `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py` | `findings only` | none | Lines 215–231 and 272–304, read at the pin for this ledger; LIT-c05 | **Not provable as written.** Each CTA issues `putmem_nbi_block` to the relay rank (215–221), then `membar`, `__syncthreads` and `fence` (222–224). Thread 0 then adds to the relay's signal with `signal_op` (225–231). The reader, usually a third rank on the relay's node, polls the relay's signal through `dl.symm_at` with `ld_acquire` (289–292) and then pulls the relay's transfer buffer with `getmem_block` from `tgt_transfer_rank` (299–304), at the offset the putting rank wrote. This is the non-blocking put, fence, signal, read pattern of LIT-c05: undefined behaviour under decision D1. (I) LIT-c05's reader is the destination itself, so the reader side here differs as well, as in LIT-c08 under decision D2; the result under D1 does not change, because the writer side is already undefined. (I) No litmus row or Lean model is specific to D3, and the wait is a CUDA `ld_acquire` on a word an NVSHMEM signal writes, the shape of LIT-b07; not analysed. [#185](https://github.com/VeriInfra-Lab/VeriTile-2/issues/185) open. |
| D4 `moe_reduce_rs` kernels | `python/triton_dist/kernels/nvidia/moe_reduce_rs.py` | `not started` | none | [#186](https://github.com/VeriInfra-Lab/VeriTile-2/issues/186), [#187](https://github.com/VeriInfra-Lab/VeriTile-2/issues/187) open | Two concurrent launches linked by flags, which is not same-stream order (#664). |
| D5 `moe_reduce_ar` kernels | `python/triton_dist/kernels/nvidia/moe_reduce_ar.py` | `not started` | none | [#188](https://github.com/VeriInfra-Lab/VeriTile-2/issues/188) open | (I) #664 lists it as outside race freedom as written; unverified. |
| D6 `allgather_group_gemm` kernels | `python/triton_dist/kernels/nvidia/allgather_group_gemm.py` | `not started` | none | [#189](https://github.com/VeriInfra-Lab/VeriTile-2/issues/189), [#190](https://github.com/VeriInfra-Lab/VeriTile-2/issues/190) open | |
| L1 `moe_forward_tilelang_shared`, `_routed` | TileLang `examples/fusedmoe/example_fusedmoe_tilelang.py` | `not started` | none | [#191](https://github.com/VeriInfra-Lab/VeriTile-2/issues/191), [#192](https://github.com/VeriInfra-Lab/VeriTile-2/issues/192) open | |
| TileScale ports of D1, D2, D3, D4, D5, D6 | none yet (to be written) | `not started` | none | [#193](https://github.com/VeriInfra-Lab/VeriTile-2/issues/193)–[#196](https://github.com/VeriInfra-Lab/VeriTile-2/issues/196), [#284](https://github.com/VeriInfra-Lab/VeriTile-2/issues/284)–[#289](https://github.com/VeriInfra-Lab/VeriTile-2/issues/289) open | The pinned manifest has no source path for them. |

## 4. nanoGPT

nanoGPT has no kernel of its own: its pin fixes the meaning of each operator, and the kernels are written for this project or taken from TileLang and Triton-distributed. Parts and tickets: [KernelMap.md](nanogpt/KernelMap.md).

KernelMap still marks the FA-1 stack "proven (E)", and since #816 it adds that the concrete grid backward theorems are vacuous for nonzero atomic contributions ([#790](https://github.com/VeriInfra-Lab/VeriTile-2/issues/790), section 5). A reusable proved item named in KernelMap, such as VectorAdd, FusedLayerNorm or FA-1, does not make the nanoGPT kernel proved.

| Kernel | Source | Result | Connected | Evidence | Notes |
| --- | --- | --- | --- | --- | --- |
| Embedding forward, Triton | `embedding_forward` in [embedding.py](../bench/nanogpt/embedding/triton/embedding.py) | `provable as written` (grid level) | project kernel | `forward_correct` in [Forward.lean](../bench/nanogpt/embedding/triton/Forward.lean); PR [#794](https://github.com/VeriInfra-Lab/VeriTile-2/pull/794) | An ordinary launch exists, and every ordinary grid launch (`GridLaunchedOrdinary`) ends with the specified output. **Hypotheses:** `Spec.IdsInRange`, `C ≤ BLOCK`, and `out ∉ [idx, wte, wpe]` (no aliasing; ordinary launches do not track read footprints). **Limits:** <ul><li>real arithmetic, no floating-point claim;</li><li>stated with the upstream grid model, not the distributed judgment;</li><li>UNSIGNED; [#199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/199) open.</li></ul> `Kernels.lean` and `embedding.py` hold the same bodies by hand; no script or check references `embedding.py`, so the correspondence is not machine-checked. |
| Embedding backward, Triton | `embedding_backward` in [embedding.py](../bench/nanogpt/embedding/triton/embedding.py) | `event level only` | project kernel | `backward_correct` in [Backward.lean](../bench/nanogpt/embedding/triton/Backward.lean); [RepeatedId.lean](../bench/nanogpt/embedding/triton/RepeatedId.lean) (PR [#810](https://github.com/VeriInfra-Lab/VeriTile-2/pull/810), [#796](https://github.com/VeriInfra-Lab/VeriTile-2/issues/796)); [Negative.lean](../bench/nanogpt/embedding/triton/Negative.lean); #794 | **What is proved:** every program completes, and its atomic-add events are computed from the kernel. For every permutation of all programs' events, at each `dwte` cell the initial value (the `lm_head` gradient) plus the real sum of the `atomic_add` payloads equals the tied gradient, and at each `dwpe` cell the real sum of the payloads equals the position gradient (`dwpe` gains it). **Hypotheses:** `hRegs` (the four regions are distinct, `Nodup`), `Spec.IdsInRange`, `C ≤ BLOCK`. **What is not proved:** the final memory after concurrent execution, so no race freedom, no completion of a concurrent run and no final-memory theorem under the distributed judgment. The repeated-id instance shows the claim is not vacuous. UNSIGNED; #199 open. |
| Embedding, TileLang | — | `not started` | none | [#200](https://github.com/VeriInfra-Lab/VeriTile-2/issues/200) open | |
| LayerNorm, Triton (forward with optional bias, backward) | `_forward`, `_backward_x`, `_backward_affine` in [layernorm.py](../bench/nanogpt/layernorm/triton/layernorm.py) | `provable as written` (per program) | project kernel | `forward_exec`, `forward768_exec`, `forwardStats_exec`, `backwardX_exec` in [RowKernels.lean](../bench/nanogpt/layernorm/triton/RowKernels.lean); `AffineExec.backward_affine_exec` in [AffineKernel.lean](../bench/nanogpt/layernorm/triton/AffineKernel.lean); PR [#786](https://github.com/VeriInfra-Lab/VeriTile-2/pull/786); [#201](https://github.com/VeriInfra-Lab/VeriTile-2/issues/201) open | **What is proved:** one program's execution writes the affine output and both saved statistics, the input gradient, and the weight and optional bias gradients over a chunk loop, in real semantics (dtype-erased projections). It covers every logical width up to the block, including 768 features in 1024 lanes, and both bias choices. **Connection:** `check.sh` (`generate_jit_correspondence.py --check`) compares the three Python JIT bodies with the Lean quotations in [Kernels.lean](../bench/nanogpt/layernorm/triton/Kernels.lean); it is registered in the gate. **Limits:** per program only; the whole-grid statement (`GridLaunchedOrdinary`) is a follow-up; no floating-point claim; UNSIGNED. |
| LayerNorm, TileLang | — | `not started` | none | [#202](https://github.com/VeriInfra-Lab/VeriTile-2/issues/202) open | |
| Linear, Triton | — | `not started` | none | [#203](https://github.com/VeriInfra-Lab/VeriTile-2/issues/203) open; PR [#788](https://github.com/VeriInfra-Lab/VeriTile-2/pull/788) open, unmerged | |
| Linear, TileLang (GEMM) | TileLang `examples/gemm/example_gemm.py` | `not started` | none | [#204](https://github.com/VeriInfra-Lab/VeriTile-2/issues/204), [#205](https://github.com/VeriInfra-Lab/VeriTile-2/issues/205) open | |
| Causal attention forward, Triton | — | `not started` | none | [#206](https://github.com/VeriInfra-Lab/VeriTile-2/issues/206) open | Reuse: the FA-1 forward is proved per program instance; it is a Lean-only kernel with no Python source. |
| Causal attention backward, Triton | — | `not started` | none | [#207](https://github.com/VeriInfra-Lab/VeriTile-2/issues/207) open | The FA-1 grid backward rows it would reuse are vacuous for nonzero atomic contributions (section 5). The event-level restatement F1 of #790 comes first. |
| Causal attention, TileLang | TileLang `example_mha_fwd_bhsd.py`, `example_mha_bwd_bhsd.py` | `not started` | none | [#208](https://github.com/VeriInfra-Lab/VeriTile-2/issues/208), [#209](https://github.com/VeriInfra-Lab/VeriTile-2/issues/209) open | |
| GELU (exact erf), Triton | — | `not started` | none | [#210](https://github.com/VeriInfra-Lab/VeriTile-2/issues/210) open; PR [#785](https://github.com/VeriInfra-Lab/VeriTile-2/pull/785) open, unmerged | `GeluTaylor20Cert` bounds tanh against erf and is not a GELU kernel proof. |
| GELU, TileLang | — | `not started` | none | [#211](https://github.com/VeriInfra-Lab/VeriTile-2/issues/211) open | |
| Residual add and dropout at p = 0 | — | `not started` | none | [#212](https://github.com/VeriInfra-Lab/VeriTile-2/issues/212) open | Reuse: VectorAdd is proved (KernelMap part 6). |
| Dropout at p > 0 | — | `not started` | none | [#213](https://github.com/VeriInfra-Lab/VeriTile-2/issues/213), [#225](https://github.com/VeriInfra-Lab/VeriTile-2/issues/225) open | Optional. |
| Cross-entropy | — | `not started` | none | [#214](https://github.com/VeriInfra-Lab/VeriTile-2/issues/214), [#215](https://github.com/VeriInfra-Lab/VeriTile-2/issues/215) open | |
| AdamW with parameter groups | — | `not started` | none | [#216](https://github.com/VeriInfra-Lab/VeriTile-2/issues/216), [#217](https://github.com/VeriInfra-Lab/VeriTile-2/issues/217) open; PR [#784](https://github.com/VeriInfra-Lab/VeriTile-2/pull/784) open, unmerged | |
| Gradient clipping | — | `not started` | none | [#218](https://github.com/VeriInfra-Lab/VeriTile-2/issues/218), [#219](https://github.com/VeriInfra-Lab/VeriTile-2/issues/219) open | |
| DDP gradient allreduce | Triton-distributed `python/triton_dist/kernels/nvidia/allreduce.py`; TileScale `examples/distributed/allreduce/example_multimem_allreduce.py` at `71e7145` | `not started` | none | [#220](https://github.com/VeriInfra-Lab/VeriTile-2/issues/220), [#221](https://github.com/VeriInfra-Lab/VeriTile-2/issues/221) open | The allreduce specification is in [AllReduce.lean](../VeriTile/Dist/Spec/AllReduce.lean); no kernel is transcribed. |
| Generation: temperature and top-k | — | `not started` | none | [#224](https://github.com/VeriInfra-Lab/VeriTile-2/issues/224) open | Optional. |
| Generation: multinomial sampling | — | `not started` | none | [#226](https://github.com/VeriInfra-Lab/VeriTile-2/issues/226), [#227](https://github.com/VeriInfra-Lab/VeriTile-2/issues/227) open | Optional. |

## 5. Atomic grid rows of #790

These are rows of [the kernel manifest](../scripts/kernel-manifest.tsv), not target kernels. **Finding of #790:** `GridLaunchedAtomic` and `GridLaunchedRMW` have no instance once a program's own atomic changes its cell. The theorems over them therefore hold vacuously for such kernels.

**User decision of 2026-12-01 (Q2 (a)):** annotate the 32 rows 30, 31, 91–93, 95, 97–101, 122–126 and 144–159.
- The 13 kernel-generic rows 31, 122–126, 145, 147, 148, 150, 152, 154 and 156 get "no instance for kernels whose atomics change the cell".
- The other rows get "vacuous for nonzero atomic contributions, see #790".

**State.** PR [#816](https://github.com/VeriInfra-Lab/VeriTile-2/pull/816) is merged. The manifest carries the annotation on exactly these 32 rows: 13 say "no instance for kernels whose atomics change the cell" and 19 say "vacuous for nonzero atomic contributions". KernelMap part 4 and its reuse table carry the #790 caveat. PR [#825](https://github.com/VeriInfra-Lab/VeriTile-2/pull/825) (citation wording) is open, unmerged. None of these rows is evidence of correctness.

**Restatement (Q1 (b)):** at the event level, as for the embedding backward, on demand, starting with the FA-1 causal family that #207 needs.

## 6. Not checked

- No Lean file was built and no proof was re-run for this ledger. Each result rests on the theorem statements read at the base above and on the tickets and pull requests cited.
- "Connected" was judged by reading the modules and the gate step that builds them; no source-to-Lean check was run.
- Inferences marked (I) and quoted from #664 come from an applicability table that is not in the repository.
