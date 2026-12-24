# Limits register

These entries record model limitations under [#1709](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1709). They make no claim of a source bug. IDs follow the [coordinator's table](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1).

| ID | Limitation | Class | Rows | State |
|---|---|---|---|---|
| DL-85 | The original K22 layout reduction relies on lowering to insert a CTA barrier before each cross-thread read of the partial counts. The landed theorems `k22_correct` and `k22_correct_for_dispatchParams` take it as the named premise `DL85CompilerBarrier`, together with `DL85ClearOrdering` for the block-wide `T.clear` fills (`DL:89`, `DL:120`). Neither premise is proved from the lowering. The generated CUDA in `gpu-results` `3c42cd52` (batch `deepep-v1-intranode-001`, one geometry) shows a CTA barrier before each cross-thread reduction and a CTA barrier after each clear. The rank-array clear there writes rows of other threads, so its ordering comes from that barrier. | B (stated) | K22 | declared, #2649 |
| DL-86 | W1 represents `T.ld(..., nc=True)` as an ordinary load. It cannot distinguish non-coherent reads from the coherent repair. | B (stated) | K25–K28 | declared, #2649 |
| DL-88 | Triton-distributed parser-level refusal of a pointer cast to `input_ptr.dtype`. | B (stated) | nanoGPT allreduce, one-shot push | declared, #2661 |
| DL-89 | The D1 send witness requires `NUM_SM = W` and `HIDDEN_DIM = THREADS` in a one-dimensional block. | B (stated) | TileScale D1 send | declared, #2664 |
| DL-90 | In `k20_repaired_full_s7`, the intra-node stage runs every outer step on the `num_sms = -1` reader grid (matching `RS:612` structurally only at `n == nnodes - 1`) and shares one agent `cta ⟨q, [0]⟩` between the sender and reader CTA 0; per-CTA BF16 output equality holds for every `SmsMode` (`rs612_output_eq_t06_readers`). | B (stated) | K20 | declared, #2666 |
| DL-91 | In `int4_matmul`, the 36 of 72 autotune configurations with `SPLIT_K = 2` take the `tl.atomic_add` branch. `int4_matmul_splitK_structural` (`StructuralMatmul1.lean`, Section 11) covers `SPLIT_K = S ≥ 2`: each program is an atomic update of its masked output tile by a finite contribution read from its own K-slice, and these updates commute. The grid result is stated for a program-granularity sequential launch (`seqLaunch`, any program order); lane-level interleaving of atomics across programs is not modelled, the output region must be distinct from the four input regions, and no floating-point value is claimed. The order independence holds in exact reals only, because device fp32 atomics round. | B (stated) | `int4_matmul` | declared, #2771, [#2777](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2777) |
| DL-92 | In K25/K26 (`ParametricDispatchSiteLink.lean`), every reachable S4 event is linked to its field-class S2 lowering (`T.put_warp` for `x`, default `T.st` for `src_idx`/`topk_idx`/`topk_weights`, `nc=True` `T.ld` for `src_idx`, and plain accesses), exact model-schema address, and a verified line in `References.{Dispatch,CachedDispatch}.text`. For the receiver `x` `T.put_warp`, both source (`channel_x_buffers[ch, s, rnd % ringCap, h]`) and destination (`recv_x[baseOff + rnd, h]`) are bound in the statement through the per-channel `baseOff` and round `rnd` with run-level pairing (`RecvPutWarpHistoryPaired` and `rPutWarpStX_binds_slot_uniquely`); however, (i) the pairing binds addresses rather than the specific load event (for example, a round-2 store can pair with an earlier round-0 load at the same ring slot when `ringCap = 2`), (ii) a receiver load event (`rPutWarpLdX`) fixes its destination row only modulo `ringCap`, and (iii) `baseOff` is existential in the run-level theorem statements and is not identified with `rankOffset + chStartOffset`. For the sender, `sPutWarpX` emits only the ring-slot store (no local `x` load event), so its source token index `k` is fixed by the event address only modulo `ringCap` when `chRouteLen > ringCap`; the two sender `nc=True` input loads `T.ld(topk_idx[...], nc=True)` (`DD:382`) and `T.ld(topk_weights[...], nc=True)` (`DD:393`) are also unmodeled as events. Automated AST-to-S4 lowering waits on `#2622`, and `rWaitTail` models the polling `T.ld` loop as one blocking acquire `.wait`. Separately, K28 (`ParametricS4.lean`) currently proves the fixed-parameter slice (`numChannels = 1`, `one sender warp per peer`, `hidden = 1`, `chunk = 1`, `numRedWarps = 1`) until the extended-parameter K28 proof lands. | B (stated) | K25, K26, K28 | declared |
| DL-93 | The pinned `matmul_dequantize_int4_gptq` wrapper accepts a caller-supplied column-major output (`rows * sr <= sc` via `_tensor_view`), while `matmulDequantizeInt4_structural` covers only row-major outputs (`N * scn <= scm`); caller-supplied column-major outputs have neither a structural theorem nor a named refusal. | B (stated) | `matmul_dequantize_int4` | declared |
| DL-94 | The pinned `flash_attn` wrapper's `_tensor` check accepts any injective positive-stride layout, and `o = torch.empty_like(q)` follows `q`'s layout, while `flash_attn_structural` covers only the row-major `(batch, head, seq, dim)` nesting of `O` (`0 < sod`, `DIM * sod <= sos`, `SEQLEN * sos <= soh`, `HEAD * soh <= sob`); other permuted layouts get no disjointness or bound from that theorem. | B (stated) | `flash_attn` | declared |
| DL-95 | In the TileScale Tutorial 05 K11 port (`bench/tilelang/tutorials/T05/K11Correct.lean`), `K11FreshFlags` and `K11FlagsZero` have the identical body (`∀ r p, flag = 0`), so `k11_post` and `ImplementsAll` would also hold for a no-op kernel; barrier content is carried solely by the per-`(src, dst)` thread-pair happens-before theorem `k11_hb_arrival_before_acquire`. Because `Common.lean`'s A5(a) lowering erases `T.sync_threads()` from the S4 event launch (checking only its AST call site via `k11_barriers_lower` against `TileLangSync.blockBarrier`), the CTA-wide barrier-all join (that a thread on rank `dst` leaves only after every peer has arrived) is not proved in S4. | B (stated) | TileScale T05 K11 | declared, #2587 |
| DL-96 | The pinned `chunk_gate_recurrence` wrapper launches `_bwd_recurrence` for every `N ≥ 1`, while `chunk_gate_recurrence_backward_structural` ([StructuralRecurrent1.lean](../bench/equiv/examples/StructuralRecurrent1.lean)) requires `2 ≤ NUM_BLOCK` because of the lowered `NUM_BLOCK - 2` offset; the `N = 1` backward launch therefore has neither a structural theorem nor a named refusal. | B (stated) | `chunk_gate_recurrence` | declared |
| DL-97 | DeepEP v1 end-to-end repaired composition ([EndToEndK22Extended.lean](../bench/tilelang/deepep_v1_combine/EndToEndK22Extended.lean), unsigned, `#2600`): (1) in the §4 multi-channel theorems (`deepep_k22_extended_end_to_end*`, `deepep_k22_extended_cached_end_to_end`), K22 is composed **by value only** (through the routing equality), with free dispatch and combine start states constrained only by multi-channel K23/K24/K27 stand-in premises (`AfterNotifyExtDispatchState`, `AfterNotifyExtCachedDispatchState`, `MultiChannelExtCombineBridge`/`ExtAfterNotifyS4`), not as a state chain (single-channel §§2–3 are state chains); (2) `K22AllRanksRun` runs per-rank K22 launches sequentially on one state rather than concurrently (writes are rank-disjoint); (3) K23 (`notify_dispatch`), K25/K26, `send_head`, and K28 take the routing as a launch parameter computed from K22's cells rather than emitting S4 loads of `is_token_in_rank`/`num_tokens_per_rank`; (4) K28 uses the narrower coordinator schedule (`DC:239–265`) with `retireWH` substituting for `warp_retired` and side conditions `hCap`/`hSentinel`, expert evaluation is a pure rank-local function over S4 memory, and K22/K25/K26 retain `DL-85` and `DL-92`. | B (stated) | K22–K28 | declared |
| DL-99 | The TileLang evaluator (`Expr.eval`) admits `**` with a TIR operand, a buffer value or an expression over one, which pinned TileLang `35850c06` rejects at eager IR generation: the eager `IRGenerator` ([`eager/ast.py`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/language/eager/ast.py)) has no `visit_BinOp`, so Python evaluates `left**right` directly, and TVM's `ExprOp` ([`expr.py:68-225`](https://github.com/TileLang/tvm/blob/0215a96cba91eabac903afa4ec1e42c99257e4c3/python/tvm/tirx/expr.py#L68-L225)) defines no `__pow__` or `__rpow__` (GPU batch `tilelang-l71-fused-layernorm-001`, #2710). A theorem about such a kernel proves a program that the pin does not compile. `**` on two Python numbers, such as `2.0 ** 0.5` or `(1.0 / dim) ** 0.5` after binding, compiles. The fused-layernorm example has `T.rsqrt` restatements (#2782); the `**` refusal is not wired: it would also reject the four nanoGPT TileLang kernels listed, and their restatement is an owner question. | B (stated) | fused-layernorm example (`** 0.5` statements, [kernels.py](../bench/tilelang/examples/fused_layernorm/kernels.py) lines 80, 110, 136); nanoGPT TileLang kernels, a candidate pin mismatch each: AdamW `adamw_step`, `adamw_coupled_l2_step` `(v1 / Cfg[5]) ** 0.5` ([kernels.py](../bench/nanogpt/adamw/tilelang/kernels.py) lines 44, 66); GELU `gelu_backward` `(2.0 * Consts[1]) ** 0.5` ([kernels.py](../bench/nanogpt/gelu/tilelang/kernels.py) line 43); grad_clip `coefficient` `Total[0] ** 0.5` ([kernels.py](../bench/nanogpt/grad_clip/tilelang/kernels.py) line 63); LayerNorm `(var + 1.0e-5) ** 0.5` ([kernels.py](../bench/nanogpt/layernorm/tilelang/kernels.py) lines 46, 73) | declared, #2782 |
| DL-110 | The TileScale cursor refuses the named barrier `T.sync_threads(id, n)` by name ("named sync_threads has no signed reading"). Only the unsigned draft reading of #1557 exists for it. It also refuses a plain `T.sync_threads()` in two cases. "sync_threads needs the block thread count": the count is caller-supplied (`SyncCut.declareThreads`), and today no launch binds it (`ThreadLaunch.threadLaunch` does not call `declareThreads`), so every generated per-thread launch is refused at its first plain barrier until the launch binding lands (follow-up). "sync_threads needs a thread agent": a CTA, warp-group or rank cursor is refused at a plain barrier. The plain `T.sync_threads()` is a cut whose events are those of the D8 row, with no named barrier ids in the launch; at TileScale `9ba8a605` the memory order of `DD:87`, `DD:114` and `DC:237` rests on the registered assumption A5 (a) (`tilescale_barrier_orders_memory`), not on documented D8, so a kernel theorem built on this cut must declare A5 (a). | B (stated) | K25/K26 (`DD:410`, `DD:461`, `DD:509`), K28 (`DC:216`) | declared, #2804 |
| DL-141 | The TileScale thread lowering (`Scale.scopedBody`, #2804 F14) admits a `T.alloc_var` scalar with no immediate store and refuses by name ("scalar read before its first store") every read of it on a path with no store since its declaration: a loop's stores do not count after the loop, a branch stores only if both arms store, and a `T.ld` result operand is a store. The pinned CUDA codegen ([`codegen_cuda.cc`](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/src/target/codegen_cuda.cc#L3024-L3034) at TileScale `9ba8a605`) writes 0, or the `init` constant, where the lowered `Allocate` sits, and the model gives the cell no initial value, so a kernel that reads that implicit zero is refused, not modelled. The check is syntactic: no theorem states that an admitted body's run is independent of the initial content of its scalar cells. `init=` is admitted in TileScale mode and outside serial loops only: the pin stores a constant at the lowered allocation and any other initializer at the call ([`allocate.py`](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/tilelang/language/allocate.py#L142-L148)), and the two agree where the name is fresh. A closed constant is folded as CPython folds it and must be a non-negative int32 (`2 ** 25` at K27 `DC:51`; `staticInit_eval`), so it never reaches `Expr.eval`'s integer `**` refusal. A second declaration of a scalar in the same scope as the first shares the first's cell and record and starts unstored (K23 patched lines 71 and 104, both inside the `bx == 0` arm); a declaration that would shadow a scalar of an enclosing scope is refused ("allocation shadows or escapes its scope"). An allocation inside a branch arm (#2804 F14b: K23 `DD:81` `sum = T.alloc_local([1], "int32")`; `value = T.alloc_var("int32")` at K25 `DD:312` in `DD:311–316` and K26 `DD:582` in `DD:581–586`) is scoped to that arm: its name may not occur in the condition, the other arm, the rest of the enclosing scope or after it ("allocation shadows or escapes its scope"), a scalar of an enclosing scope may not be declared again inside an arm, and a non-scalar allocation in an arm inside a serial loop stays refused. Its record is in the body's allocation list, and its cells are allocated only when the arm runs. A name bound in the then arm and used in the else arm is refused although the pin compiles it (both arms are under one `IfFrame` scope); that is conservative. A name declared independently at the top level of both arms of one `if` (#2804 F14c: `cached_channel_tail_idx = T.alloc_var("int32")` in both `bx % 2` arms of K25 `dispatch_main` and K26 `cached_dispatch_main`) is admitted: the scopes are disjoint, each arm has its own record and starts its own cell unstored, and the two records must have the same form ("allocation declared in both arms with different forms") because the executor finds a record by name. A use after the `if`, a use in the other arm before that arm's own declaration, and a declaration below the other arm's top level stay refused ("allocation shadows or escapes its scope"). After F14c both programs stop next at the sender arm's `while token_idx < token_end_idx:`, whose body declares further scalars (the F7c gap). | B (stated) | K23, K25, K26, K27 | declared, #2804 |
| DL-150 | The TileScale parser refuses a scalar `prim_func` parameter such as `rank: T.int32` (DeepEP K23 `DD:38`, K25 `DD:271`, K26 `DD:548`, K28 `DC:121`). The signed A3.1 type `Parameter` has no scalar constructor, so admitting one changes a signed row. The quoted references keep the exact text and check the refusal. Where an elaborated program is needed, the named parse rewrite P1 of #2622 replaces the annotation with `T.Tensor((1,), T.int32)`; it changes one parameter annotation and no statement. | B (stated) | K23, K25, K26, K28 | declared, #2815 |
| DL-120 | `Scale.Nested.threadLaunch` refuses a kernel body in which a CTA-wide collective site (plain `T.sync_threads()`, `T.sync_blocks`, `T.barrier_blocks`) sits under control flow that `Nested.uniformCheck` does not show CTA-uniform, with the named error `communication site under a thread-divergent branch`. The check is syntactic: a condition is uniform if it reads no memory, calls only `T.min`, `T.max`, `T.ceildiv`, `T.truncdiv` or `T.if_then_else`, and names only names the body never writes or assigns from uniform values in uniform control flow. Its link to semantic uniformity is stated, not proved. Named barriers `T.sync_threads(id, n)` and warp barriers are not checked: a future cut arm for them needs a uniformity premise within its group, not CTA uniformity. An early `return` or `T.thread_return` before a barrier is not checked. Per-thread sites under a thread branch stay admitted. K22 (with the F12 inserts) and K24–K28 pass. | B (stated) | K22–K28 | declared, #2804 |
| DL-121 | The nested-site cursor refuses a communication site nested in a local loop or a role (`T.serial`, `for`, non-signal `while`, `T.ws`) with the named error `nested communication site inside a local loop or role`. | B (stated) | K22–K28 | declared, #2804 |
| DL-122 | The loop cursor `Scale.Unroll.program` admits a site in a loop only for a `T.serial` (or `range`) loop with literal start, stop and positive step, at least one iteration, and a body that is one site binding no name. `Scale.Unroll.unrollL` unrolls such a loop before the cursor starts. Every other loop keeps the DL-121 refusal. In K22–K28 only K23 `DD:67` has this shape. The K25 loops `DD:332`, `DD:343`, `DD:451`, `DD:452`, `DD:467`, `DD:481`, the K26 loops `DD:601`, `DD:612`, `DD:693`, `DD:694`, `DD:709`, `DD:722`, K27 `DC:52` and the K28 loops `DC:171`, `DC:183`, `DC:242`, `DC:276`, `DC:285`, `DC:308`, `DC:310`, `DC:311`, `DC:331` need a rewrite in their kernel plans. F7d (#2804) admits a `while` loop in the thread lowering `Scale.scopedBody`: its body is a scope entered once per iteration, and a scalar it declares starts unstored in every iteration and may not be named in the condition or after the loop. The cursor still refuses sites in a `while` loop (DL-121): none of the K25/K26 `while` loops (`DD:332`, `DD:343`, `DD:451`, `DD:452`, `DD:601`, `DD:612`, `DD:693`, `DD:694`) has the executor's counter form (`Exec.counterShape`), so the footprinted executor refuses each one and a count-bounded unrolling of them has no source meaning to agree with. Unrolling them waits on an executor `while` semantics with a count bound. | B (stated) | K23, K25–K28 | declared, #2804 |
| DL-123 | `Scale.Unroll.cutIn` resolves a site in a unit iteration with the unchanged resolver in the iteration's scope and lets the continuation leave the scope only if its names, fixed names and floats are the scope's (`(i, v) :: f.names`, `i :: f.fixed`, `f.floats`); otherwise it refuses with "communication result changes the loop iteration's scope". A resolver arm that adds a name, such as a sync arm's phase name, is therefore refused inside an admitted loop. The resolver on main also refuses a signal subscript that names the binder. | B (stated) | K23 | declared, #2804 |
| DL-130 | The per-thread `T.fill`/`T.clear` partition on shared and global buffers (`threadFillContract`, F10, #2804) takes the thread range `[lo, lo + n)` and the vector width `v` as parameters. The model does not compute `v` from the pinned `GetVectorizeSize` and `ComputePlanCandidate`, nor the range from layout inference; each use states them. At K22 `DL:89` and `DL:120` the stated width is 4, derived from the quoted planner and consistent with the generated CUDA in `gpu-results` `3c42cd52`. The ordering between a thread's share of a clear and later accesses by other threads remains DL-85. | B (stated) | K22, K24, K28 | declared, #2804 |
| DL-131 | In thread semantics, `T.fill`/`T.clear` of a fragment buffer and `T.copy` into shared or global memory are refused by name (`fillPartitionFragmentRefusal`, `threadCopyRefusal`). The per-thread cells follow the inferred fragment layout, or a copy instruction that the pinned lowering chooses by target and operands (bulk TMA, `ldmatrix`/`stmatrix`, or SIMT). The model states neither. | B (stated) | K24 (`DD:91`), K28 | declared, #2804 |
| DL-132 | The per-thread launch `threadLaunchAt` (F10b, #2804) has no footprint-soundness theorem of its own. Of `threadLaunch_sound`, `Cursor.program_sound` and `stmtsFx_sound`, only `stmtsFx_sound` takes `ContractsSound` as a hypothesis; `Cursor.program_sound` and `threadLaunch_sound` are stated at the default library `libraryAt` and discharge it with `contractsSound`; `threadLibraryAt_sound` covers each per-thread builder but is not threaded through that chain. `threadLaunchAt_agrees` gives the same start, segment and next event as `threadLaunch` only at cursors whose remaining statements invoke none of `T.fill`, `T.clear` and `T.copy` at any depth: a syntactic condition that also excludes local-buffer fills, on which the two libraries agree. | B (stated) | K22 (`DL:89`, `DL:120`) | declared, #2804 |
| DL-133 | In thread semantics (`threadLibraryAt`, `threadLaunchAt`), `T.copy` into a fragment buffer is refused by name (`threadCopyFragmentRefusal`, F10b, #2804). TileLang distributes a fragment over the threads by an inferred layout, so the A5 copy, which writes the whole fragment, would overstate what each thread writes. The model does not state the per-thread part. A copy into a local buffer stays whole. `libraryAt` still admits the copy. | B (stated) | none of the #2597 plan sites (no fragment buffer there) | declared, #2804 |
| DL-140 | The TileScale cursor's `T.barrier_blocks(barrier)` arm (#2804 F4) adds, as a named lowering premise taken from tier-A item 1 of the #2597 preparation decision, a system-scope release `add 1` into word `barrier[r]` of each peer copy at every arrival of rank `r`: a CTA agent signals every rank below the tensor's extent, thread `t` only rank `t`. These word events are not read from the source. The template body is not quoted, the word value is an arrival count rather than DeepEP's `FINISHED_SUM_TAG` add and subtract, and the peer word is taken to be the same region and offset on that rank. `T.sync_blocks` adds no word event, and no exit acquire is added (the signed exit stays plain). Both calls on one tensor share the launch-bound key and one epoch count, as the two signed rows use one counter, so K23 waits for `N`, `2N` and `3N` arrivals and K24 and K27 for `N` and `2N`, where the hand models wait for `N` and `2N` (K23) and `N` (K24, K27). The key and the arrivals per epoch are launch facts. A call without them, on an unbound, non-local or not one-dimensional int32 tensor, or by a warp-group or rank agent is refused. | B (stated) | K23, K24, K27 | declared, #2804 |
| DL-151 | The TileScale parser refuses the Python comparison chain at K25 `DD:385`, `recv_expert_begin <= T.cast(idx_value, "int32") < recv_expert_end`, as it refuses every chain (`tests/lean/TileLangPrecedence`). The quoted references keep the exact text and check the refusal. Where an elaborated program is needed, the named parse rewrite P2 of #2622 reads the chain as `a <= b and b < c`, the Python reading. At the pinned TVM `23bce012` (the `3rdparty/tvm` of TileScale `9ba8a605`), `ExprEvaluator._eval_compare` evaluates each operand once and combines the pairwise comparisons with `And`, so the chain is `(a <= b) and (b < c)` and P2 matches the toolchain. | B (stated) | K25 | declared, #2820 |

## DL-85 · Ordering the shared counts

In the [pinned layout kernel](../bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py) at TileScale `9ba8a605`, each thread increments its own row. The expert reduction reads other threads' rows at line 107 after the increments at 101. The rank reduction does the same at 151 after 143.

The premise for using either sum is that all participating threads finish writing the corresponding shared array and their writes become visible to every reader before any thread starts reading across rows. This requires a CTA barrier on each applicable path, before the divergent reader selection at 103 or 147. The original source spells out neither barrier. Applying the argument to that source assumes the compiler supplies the ordering. A variant with explicit barriers would establish a different source target.

The landed theorems `k22_correct` and `k22_correct_for_dispatchParams` in [GetDispatchLayoutContract.lean](../bench/tilelang/deepep_v1/GetDispatchLayoutContract.lean) take `DL85CompilerBarrier` as a named premise. K22 remains a stated boundary in the [ledger](TargetLedger.md) until those rows are signed. The generated CUDA in `gpu-results` `3c42cd52` (batch `deepep-v1-intranode-001`, the identity case) shows the barrier on that build. A future proof for the original source must account for the ordering above. The two K22 theorems in [Kernels.lean](../bench/tilelang/deepep_v1_combine/Kernels.lean) project hand-set fields of `k22Boundary`. The theorem `k22_emits_no_dist_events` projects the empty event list, and `k22_unestablished_intra_cta_order` projects two false flags. Neither establishes compiler insertion. In particular, `intraCtaOrderEstablished` records that the order is unestablished, without saying the compiler omits the barrier. `k22_correct` and `k22_correct_for_dispatchParams` also take a named `DL85ClearOrdering` premise that the Lean model does not yet use (the proofs discard it), because the model does not represent the ordering of the `T.clear` calls.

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

For the four peer-written channel reads, dropping `nc=True` leaves the same `.access .load p .plain` event. See the [dispatch lowering pair](../bench/tilelang/deepep_v1/NcRepair.lean) and [combine equality](../bench/tilelang/deepep_v1_combine/NcRepair.lean). E-TS5 would refuse the original peer-written reads at admission. On main at `db791909e`, the K25, K26 and K28 quotations, which contain these four reads, still stop at the parser on the scalar `rank: T.int32` parameter (checked refusals in the [DeepEP references](../bench/tilelang/deepep_v1/intranode/References.lean)), so they do not yet pass through the quotation entry point ([#2582](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2582)). Equality of the events supplies no evidence that a non-coherent hardware read sees a peer's latest write.

## DL-88

The original and repaired [plain and TMA pushes](../bench/nanogpt/allreduce/triton_dist/References.lean) use a pointer cast to `input_ptr.dtype`. With the Constexpr extension, the plain BF16 element-size expression reduces to two bytes. The `#guard_msgs` tests pin the parser-level refusal `expected tritonDType` at the destination (plain `6:43`, TMA `3:39`, isolated scalar `2:19`). The TMA form reaches that cast before it computes the width. The same refusal occurs for a scalar operand with the same nonliteral destination. The literal `tl.bfloat16` passes only the isolated scalar check. It names the element type. Preserving the source pointer cast would require a pointer-typed destination such as `tl.pointer_type(tl.bfloat16)` for BF16.

All four full quotations stop before the wait. These parser tests establish no kernel execution, and the signed ring contract does not cover the one-shot pushes.

## DL-89

The [specialised D1 program](../VeriTile/TileLang/Scale/BlockSend.lean)
uses one target rank per CTA and assigns S2 copy lane `i` to thread `i`.
Each thread copies one cell per row. These are admission checks and a
chosen lane schedule. They give no compiler mapping result. The source entry
`BlockSend.prepareCursor` lowers these sites to terminal actions after the
local scan. For this shape, `cursor_segment` and `cursor_next` link the
specialised program to `Cursor.program` at every program point. The terminal
resolver is `BlockSend.actions`, and the D1 client supplies no witness for
the scoped-names premise of `cursor_sound`. Unlowered nested communication
is still refused. No receiver or whole distributed launch is proved.

## DL-90 · T08 intra-node `RS:612` reader grid and shared CTA-0 agent

In [Proofs/K20Repaired.lean](../bench/dist/tutorials/T08/Proofs/K20Repaired.lean), `k20_repaired_full_s7` models all `N` outer intra-node iterations `step : Fin N` (`RS:573–579 → RS:608 → RS:609 → RS:612`) on `T06.Nodes.Grid.launch L N` (using `T06.Nodes.Readers`). Two structural differences separate that intra-node reader stage from `RS:612–613` in [reduce_scatter_mesh_fixed.py](../bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py):

1. **Grid size on non-final outer steps (`D1`):** `RS:612–613` passes `num_sms = -1` only on the final step `n == nnodes - 1`; on non-final steps `0 ≤ n < nnodes - 1`, it passes `num_sms = num_reduction_sms` (default `15` at `RS:149`), launching `15` non-TMA CTAs instead of `16`, or TMA `256×128` (`num_warps = 8`, capped persistent grid) instead of `256×64` (`num_warps = 4`). `k20_repaired_full_s7` uses the `num_sms = -1` reader grid for all `N` steps.
2. **Shared CTA-0 agent across sender and reader (`D3`):** `T06.Nodes.Grid` uses one agent `cta ⟨q, [0]⟩` for both the sender and reader CTA 0, whereas in the source `RS:612` runs as a separate launch on `reduction_stream` after `RS:608` and the `RS:609` stream join.

[Proofs/RingReduceLink.lean](../bench/dist/tutorials/T08/Proofs/RingReduceLink.lean) audits both differences against pinned `RS:608–613` and `RS:638–790`:
- At `n == nnodes - 1` (`SmsMode.unbounded`), `rs612_unbounded_numReaders_eq_t06`, `rs612_unbounded_owner_eq_t06`, `rs612_unbounded_reads_relabel`, `rs612_unbounded_writes_relabel`, `rs612_unbounded_actor_relabel`, and `rs612_unbounded_readerValues_eq_t06` prove exact structural and BF16 equivalence to `T06.Nodes.Readers` under `transposeRank` and `"scatter" ↦ "p2p"`, `"rs_out" ↦ "output"`.
- For every `SmsMode` (`unbounded` and `capped sms` for all `0 < sms`, both TMA and non-TMA), `rs612_output_eq_t06_readers` proves exact cell-by-cell BF16 output equality with `T06.Nodes.Readers`, and `rs612_launch_implements_all` proves DRF and completion on the standalone concurrent reader launch `rs612ReaderLaunch` (`reach := .global`).

## DL-95 · TileScale T05 K11 S4 postcondition and erased `T.sync_threads()` join

In [K11Correct.lean](../bench/tilelang/tutorials/T05/K11Correct.lean):

1. `K11FreshFlags` and `K11FlagsZero` define the same predicate (`∀ r p, flag = 0`), so `k11_post` and `k11_implementsAll_completes` alone would also be satisfied by a no-op kernel. The synchronization guarantee is carried solely by the per-`(src, dst)` thread-pair happens-before theorem `k11_hb_arrival_before_acquire`.
2. Under [Common.lean](../bench/tilelang/tutorials/Common.lean)'s A5(a) convention, the trailing `T.sync_threads()` lowers to no S4 instruction (its call site is checked separately against `TileLangSync.blockBarrier` by `k11_barriers_lower`). Consequently, the CTA-wide barrier-all property—that a thread on rank `dst` exits only after every peer has arrived—is not proved in the S4 launch.

## DL-96 · `chunk_gate_recurrence` backward `N = 1` launch outside `StructuralRecurrent1.lean`

In [StructuralRecurrent1.lean](../bench/equiv/examples/StructuralRecurrent1.lean), `chunk_gate_recurrence_backward_structural` requires `2 ≤ NUM_BLOCK` because the lowered reverse-loop offset `NUM_BLOCK - 2` uses natural-number subtraction. The pinned `chunk_gate_recurrence` host wrapper launches `_bwd_recurrence` for every `N ≥ 1` (`backward` returns early only for `N == 0`), so the single-chunk `N = 1` backward launch has neither a structural theorem nor a named refusal.

## DL-97 · DeepEP v1 end-to-end composition boundaries (`#2600`)

In [EndToEndK22Extended.lean](../bench/tilelang/deepep_v1_combine/EndToEndK22Extended.lean) (unsigned; documented in [END_TO_END_REPORT.md](../bench/tilelang/deepep_v1_combine/END_TO_END_REPORT.md)):

1. **Multi-channel value-only composition (§4):** `deepep_k22_extended_end_to_end`, `deepep_k22_extended_end_to_end_completes`, and `deepep_k22_extended_cached_end_to_end` compose K22 **by value only** (through `routingOfK22State = routing`). Their extended K25/K26 start state (`σ_ext25`/`σ_ext26`) and K28 start state (`σ_k28`) are free variables constrained only by the multi-channel K23/K24/K27 stand-in premises (`AfterNotifyExtDispatchState`, `AfterNotifyExtCachedDispatchState`, `MultiChannelExtCombineBridge`/`ExtAfterNotifyS4`), not linked as a state chain from `σ_k22`. By contrast, the single-channel theorems in §§2–3 (`deepep_k22_end_to_end_repaired`, cached form, and `deepep_k22_singleChannel_extK28_repaired`) are genuine state chains (`σ_k22 → f23.mem → f25.mem → f25sh.mem → f27.mem → σ_k28`).
2. **Sequential per-rank K22 runs:** `K22AllRanksRun` executes per-rank K22 launches sequentially, rank after rank, on one evolving `DistState`; concurrent multi-rank K22 launch is not modeled (writes are rank-disjoint via `not_isK22WrittenAddr_of_global_ne`).
3. **Functional routing parameter instead of S4 loads:** K23 (`notify_dispatch`, which reads `is_token_in_rank`/`num_tokens_per_rank` in the source), K25/K26, `send_head`, and K28 take the routing as a launch parameter computed from K22's cells (`routingOfK22State`) rather than emitting S4 load events from those cells.
4. **Composed stage boundaries:** K28 runs under the narrower coordinator schedule (`DC:239–265`) with `retireWH` substituting for `warp_retired`, plus side conditions `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap` and `hSentinel : T ≤ k27Sentinel`; expert evaluation (`evalLocalExperts`/`evalLocalExpertsExt`) is a pure rank-local function over S4 memory rather than an S4 launch; cached single-channel composition starts K24 from `K25DispatchPost`; and K22/K25/K26 retain `DL-85` and `DL-92`.

## DL-120 · Branches around nested sites

[`Scale.Nested.program`](../VeriTile/TileLang/Scale/CursorNested.lean) admits
communication sites nested under a local branch. This replaces, for branches only,
the refusal of nested communication recorded in [DL-89](#dl-89); DL-89's text is
unchanged. The walk evaluates the branch condition in the current frame, adds the
condition's reads to the segment footprint, and continues with the selected arm.
`walk_stmts` states that this is the executor's sequential meaning of the source.

A CTA-collective site under a branch is admitted only when the branch is CTA-uniform.
`T.sync_threads()` is defined in CUDA only when every thread of the block reaches the
same call, while the model's barrier counts arrivals without a call-site identity, so a
divergent barrier would complete in the model and order writes that the hardware does not
order. `Nested.threadLaunch` therefore runs the syntactic `Nested.uniformCheck` on the
kernel body before thread lowering and, if it fails, gives every participant the refused
start `communication site under a thread-divergent branch` (`threadLaunch_refused`).
Names the body never writes (grid binders, parameters, launch constants) start uniform;
the thread binding, names derived from it, memory loads and anything assigned in
divergent control flow are not. A loop or role forgets every name its body writes, and a
role is a divergent context.

The check is conservative and its link to semantic uniformity is stated, not proved. It
covers CTA-wide collectives only: plain `T.sync_threads()`, `T.sync_blocks` and
`T.barrier_blocks`. A named barrier `T.sync_threads(id, n)` (K25/K26 `DD:410`, `DD:461`,
`DD:509`, `DD:652`, `DD:703`, `DD:738`; K28 `DC:216`) synchronises only its `n` threads, so a
branch that selects them is legal; it stays with the named-barrier resolver, which is still
refused, and a future arm for it needs a uniformity premise within its group. Warp
barriers are likewise left to a warp-level premise. An early `return` or
`T.thread_return` before a barrier is not checked. Per-thread sites
under a thread branch (F7b, for example `if tx < num_ranks: T.ld(...)`) stay admitted.

## DL-122 · Static loops around one site

[`Scale.Unroll`](../VeriTile/TileLang/Scale/CursorLoop.lean) implements option (b) of F7c
(#2804). A `T.serial` loop whose start, stop and step are integer literals after
specialization, with a positive step and at least one iteration, and whose body is a single
communication site that binds no name, is replaced before the cursor starts by one
iteration `for i in T.serial(v, v + 1)` per value. `unrollL_run` proves that the
footprinted executor gives the unrolled stream the meaning of the source stream. Because
the body binds nothing, no binding of the body is live after the loop. Every other loop,
every non-signal `while` loop and every role keep the DL-121 refusal (option (c)).

Of the K22–K28 sites, only K23 `DD:67` (`T.st` per local expert) is admitted. K22 and K24
have no site in a loop. These loops stay refused and need a rewrite in their kernel plans:

- K25: the sender `while` loops `DD:332` and `DD:343`, the receiver `while` loops `DD:451`
  and `DD:452` (F8 spin), and the receiver `for` loops `DD:467` and `DD:481`, which bind
  `token_idx_in_buffer` and `local_src_idx`;
- K26: the same six, the sender `while` loops `DD:601` and `DD:612`, the receiver `while`
  loops `DD:693` and `DD:694` (F8 spin), and the receiver `for` loops `DD:709` and `DD:722`;
- K27: `DC:52`, which binds `token_idx`, `current_head` and `expected_head`;
- K28: the `while` loops `DC:171`, `DC:242` and `DC:285`, the `for` loops `DC:183`, `DC:276`,
  `DC:308`, `DC:310` and `DC:331`, which bind names or hold several statements, and the
  `T.vectorized` loop `DC:311`.

The survey test scans with `Cursor.site []`, with no signal names, so a loop whose only site
is a signal guard would be missed; none was found in these references.

**`while` loops (F7d, #2804).** The thread lowering
[`Scale.scopedBody`](../VeriTile/TileLang/Scale/Scoped.lean) admits a `while` loop whose body
declares scalars, as it admits a serial loop: the body is a scope entered once per
iteration, a scalar it declares starts unstored in every iteration, and it may not be named
in the condition, the rest of the enclosing scope or after the loop. K25 and K26 therefore
get past the sender `while` (`DD:332`, `DD:601`). K26's launch body then stops at the
receiver's `total_offset` (row F6b), and K25's at the int64 `idx_value` in the inner loop
(DL-111's int64/float32 cells), and at `total_offset` too once those are read as int32.

The cursor does not unroll these loops, and they keep the DL-121 refusal. The footprinted
executor runs a `while` loop only in counter form (`Exec.counterShape`: `i < bound`, a stable
bound and a final `i += 1`). `DD:332` and `DD:601` end with the tail store instead of an
increment, and `DD:343`, `DD:451`, `DD:452`, `DD:612`, `DD:693` and `DD:694` have no
`i < bound` condition, so the executor refuses each of them. A count-bounded unrolling that
`Unroll.exitChecked` could check would then have no source meaning to agree with. Unrolling
them waits on a `while` semantics in the executor with a count bound, which is outside
`Scale/`. A loop with no counter bound is refused by the same rule.

## DL-123 · Leaving an unrolled iteration

[`Scale.Unroll.cutIn`](../VeriTile/TileLang/Scale/CursorLoop.lean) resolves the site of a
unit iteration with the unchanged `Cursor.resolveCut` in the frame `runLoop` gives the body.
Its continuation restores the enclosing lexical state and runs the rest of the iteration as
a unit iteration again. `exit_run` states the continuation's meaning under the premise that
the resolver's continuation keeps the scope's names, fixed names and floats.

Of the two options of review 8025772316, option (a) is implemented, the smaller one:
`exitChecked` checks that premise at run time and refuses a continuation whose names, fixed
names or floats are not `(i, v) :: f.names`, `i :: f.fixed` and `f.floats`, with
"communication result changes the loop iteration's scope". `cutIn_unit` shows that every
continuation of such a cut passes `exitChecked`, and `exitChecked_run` gives the meaning of
one that passes. A barrier in an admitted loop is therefore refused once a sync arm adds its
phase name (the #2807 arm adds `(SyncCut.phaseName, k + 1)`), instead of losing the name and
arriving again in the same phase. Keeping the added names across the iteration (option (b))
is left until an arm needs it. For main's `atom_add` arm the reviewer proved the three
premises by `rfl'`, so the check passes there.

The resolver on main admits only literal signal subscripts, so a site such as `DD:68`, which
names the binder `i`, also needs its cut arm (F1) to evaluate the subscript in the scope.

## DL-121 · Sites nested in loops

The same walk still refuses a site nested in a local loop or a `T.ws` role, with the
named error `nested communication site inside a local loop or role`. That case is F7c of
#2804.
