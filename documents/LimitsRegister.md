# Limits register

These entries record model limitations under [#1709](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1709). They make no claim of a source bug. IDs follow the [coordinator's table](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1).

| ID | Limitation | Class | Rows | State |
|---|---|---|---|---|
| DL-85 | The original K22 layout reduction relies on lowering to insert a CTA barrier before each cross-thread read of the partial counts. No landed theorem relies on this premise. It applies to future proofs of the original K22 kernel. | B (stated) | K22 | declared, #2649 |
| DL-86 | W1 represents `T.ld(..., nc=True)` as an ordinary load. It cannot distinguish non-coherent reads from the coherent repair. | B (stated) | K25–K28 | declared, #2649 |
| DL-88 | Triton-distributed parser-level refusal of a pointer cast to `input_ptr.dtype`. | B (stated) | nanoGPT allreduce, one-shot push | declared, #2661 |

## DL-85 · Ordering the shared counts

In the [pinned layout kernel](../bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py) at TileScale `9ba8a605`, each thread increments its own row. The expert reduction reads other threads' rows at line 107 after the increments at 101. The rank reduction does the same at 151 after 143.

The premise for using either sum is that all participating threads finish writing the corresponding shared array and their writes become visible to every reader before any thread starts reading across rows. This requires a CTA barrier on each applicable path, before the divergent reader selection at 103 or 147. The original source spells out neither barrier. Applying the argument to that source assumes the compiler supplies the ordering. A variant with explicit barriers would establish a different source target.

No landed K22 correctness theorem depends on this premise. K22 remains a stated boundary in the [ledger](TargetLedger.md). A future proof for the original source must account for the ordering above. The two K22 theorems in [Kernels.lean](../bench/tilelang/deepep_v1_combine/Kernels.lean) project hand-set fields of `k22Boundary`. The theorem `k22_emits_no_dist_events` projects the empty event list, and `k22_unestablished_intra_cta_order` projects two false flags. Neither establishes compiler insertion. In particular, `intraCtaOrderEstablished` records that the order is unestablished, without saying the compiler omits the barrier.

## DL-86 · Scope of the plain-load reading

The ten sites below are the `nc=True` calls in the quoted [dispatch](../bench/tilelang/deepep_v1/intranode/dispatch.py) (DD) and [combine](../bench/tilelang/deepep_v1/intranode/combine.py) (DC) kernels at the same pin. Lines span the call, including multiline keywords. A lowering lemma describes an event. A protocol proof may instead take the corresponding value as input or omit the field altogether.

| Site | Buffer | What uses the read |
|---|---|---|
| K25 DD:383 | `topk_idx` | `parametricDispatch_correct` uses the routing inputs to compute destination-local indices. It does not execute a non-coherent sender load. |
| K25 DD:395 | `topk_weights` | The same theorem uses the supplied gate weights for the filtered payload. |
| K25 DD:485–489 | `channel_src_idx_buffers` | `parametricDispatch_correct` uses the plain receiver load of ring field 1. |
| K26 DD:726–730 | `channel_src_idx_buffers` | `parametricCachedDispatch_correct` uses the corresponding plain receiver load. |
| K27 DC:56 | `send_head` | `dc56_send_head_ld_nc_lower` gives the plain event. The scan in [#2640](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2640) reads this word in `k27Next`. Its CTA 0 scan precedes DC:39 in the model, whereas the source scan runs in other CTAs. |
| K28 DC:201 | `src_idx` | `dc201_src_idx_ld_nc_lower` gives the event. The parametric protocol uses routing and row offsets. |
| K28 DC:207 | `topk_weights` | `dc207_topk_weights_ld_nc_lower` gives the event. Weights can be payload columns in the parametric protocol. The two-rank launch omits them. |
| K28 DC:281 | `send_head` | `dc281_send_head_ld_nc_lower` gives the event. The parametric proof uses the K27 head specification. The two-rank setup assumes the rewritten heads. |
| K28 DC:312–316 | `channel_x_buffers` | `dc312_channel_x_ld_nc_lower` gives the event. `twoRankCombine_implementsAll` on `twoRankCombineLaunch repairedVariant` uses the plain payload read, identified by `repaired_dc312_load_is_coherent_lower`. |
| K28 DC:333–337 | `channel_topk_weights_buffers` | `dc333_channel_weights_ld_nc_lower` gives the event. The parametric reduction can include these columns. The two-rank launch has no corresponding event. |

The [dispatch](../bench/tilelang/deepep_v1/ParametricDispatchContract.lean) and [cached dispatch](../bench/tilelang/deepep_v1/CachedDispatchContract.lean) proofs carry the source index. The separate two-rank `twoRankDispatch_correct` omits that field. The [combine lowering lemmas](../bench/tilelang/deepep_v1_combine/Kernels.lean), [two-rank launch proof](../bench/tilelang/deepep_v1_combine/Proofs.lean) and [parametric protocol](../bench/tilelang/deepep_v1_combine/Parametric.lean) have different scopes. In particular, `parametricCombine_correct` and `parametricCombine_correct_topk` reason about atomic protocol actions, without cache semantics.

For the four peer-written channel reads, dropping `nc=True` leaves the same `.access .load p .plain` event. See the [dispatch lowering pair](../bench/tilelang/deepep_v1/NcRepair.lean) and [combine equality](../bench/tilelang/deepep_v1_combine/NcRepair.lean). E-TS5 would refuse the original peer-written reads at admission. At the snapshot used here (`89d91ac6d`), the DeepEP kernels have yet to pass through the quotation entry point ([#2582](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2582)). Equality of the events supplies no evidence that a non-coherent hardware read sees a peer's latest write.

## DL-88

The original and repaired [plain and TMA pushes](../bench/nanogpt/allreduce/triton_dist/References.lean) use a pointer cast to `input_ptr.dtype`. With the Constexpr extension, the plain BF16 element-size expression reduces to two bytes. The `#guard_msgs` tests pin the parser-level refusal `expected tritonDType` at the destination (plain `6:43`, TMA `3:39`, isolated scalar `2:19`). The TMA form reaches that cast before it computes the width. The same refusal occurs for a scalar operand with the same nonliteral destination. The literal `tl.bfloat16` passes only the isolated scalar check. It names the element type. Preserving the source pointer cast would require a pointer-typed destination such as `tl.pointer_type(tl.bfloat16)` for BF16.

All four full quotations stop before the wait. These parser tests establish no kernel execution, and the signed ring contract does not cover the one-shot pushes.
