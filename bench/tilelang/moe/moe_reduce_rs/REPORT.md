# TileScale `moe_reduce_rs` Implementation, Hand-Written Transcription, and Two-Rank Interpreter Witness (K-M.16 / #195)

## Scope and transcription status

- **Ticket:** K-M.16 (`#195`), Epic K-M (All-to-all MoE).
- **TileScale API pin (Tier A decision B3(b)):** `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` (`71e71457`, inventoried in [SOURCES.md](../../overlap/SOURCES.md) and [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md); no upstream `moe_reduce_rs` file exists at this pin per [MinimalSyntax.md](../../../../documents/census/MinimalSyntax.md)). **This authored kernel does not run at the DeepEP v1 pin `9ba8a605`** (where `T.wait_eq(value, expected, peer=-1)` has no `scope`/`semantics` keyword arguments), and **the DeepEP v1 bridge assumption (`deepep_v1_calls_read_by_main_rows`) does not cover these calls**.
- **Triton-distributed counterpart:** D4 repaired MoE reduce + reduce-scatter ([moe_reduce_rs_fixed.py](../../../dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py) and [D4 REPORT.md](../../../dist/moe/moe_reduce_rs/REPORT.md)).
- **Hand-written transcription notice:** **TileScale front-end admission (`#1606`) landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented, so this deliverable uses a hand-written Lean transcription ([Kernels.lean](Kernels.lean) and [Contract.lean](Contract.lean)) checked against the authored TileScale Python source ([moe_reduce_rs.py](moe_reduce_rs.py)) by [check_sources.py](check_sources.py), rather than front-end elaboration through `tilescale { }`.**
- **GPU agreement:** Deferred to a separate batch at the end if needed (not run here).

## TileScale kernel architecture ([moe_reduce_rs.py](moe_reduce_rs.py))

The authored TileScale implementation mirrors the repaired full-mesh intra-node D4 protocol using pinned TileScale primitives (`tilelang.language as T`):

1. **Producer grouped-GEMM kernel (`moe_gather_rs_grouped_gemm_kernel.main`):**
   - Computes expert-routed grouped-GEMM tiles (`T.Pipelined`, `T.alloc_shared`, `T.alloc_fragment`, `T.gemm`, `T.copy`) into `C` (`grouped_gemm_out[M, N]`), grouped by `N_CHUNKS`.
   - Applies D4's repaired counter repair: after `T.sync_threads()`, thread 0 executes `T.atom_add(gemm_counter[group_id], 1, scope="gpu", sem="acq_rel")`; the last-arriving CTA publishes `T.st(gemm_done_flag[group_id], 1, scope="gpu", sem="release")` and resets `gemm_counter[group_id]` to `0` via `T.st(gemm_counter[group_id], 0, scope="gpu", sem="relaxed")`.
2. **Consumer top-k reduction + intra-node all-to-all reduce-scatter kernel (`reduce_topk_reduce_scatter_a2a_kernel.main`):**
   - Queries `T.get_rank()` and `T.get_num_ranks()`.
   - **Phase 1 (chunk wait + top-k reduce + peer scatter):** for each `n_chunk`, thread 0 executes `T.wait_eq(gemm_done_flag[n_chunk], 1, scope="gpu", semantics="acquire")`, followed by `T.sync_threads()`. Each rank sums `TOPK` expert slots per destination peer in FP32, casts to BF16 in `local_stage`, and scatters `BLOCK_M * BLOCK_N` elements to peer `peer`'s `symm_reduced_topk` via `T.put_block`.
   - **Phase 2 (cross-rank ready handshake):** avoids `T.barrier_blocks` (which has no exit acquire under E-TS19 in [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md)) and instead performs explicit remote system-scope `T.st(symm_ready[peer, rank], 1, scope="sys", sem="release", dst_pe=peer)` to each peer followed by `T.wait_eq(symm_ready[rank, src_rank], 1, scope="sys", semantics="acquire")` on own `symm_ready`.
   - **Phase 3 (final cross-rank reduction):** sums `symm_reduced_topk[src_rank]` across all ranks in FP32 and stores BF16 to local `output`.
3. **Host orchestration (`run_moe_reduce_rs_tilescale`):**
   - Preserves D4's repaired reset order: calls `ctx.gemm_done_flag.zero_()` strictly before `ctx.reduce_stream.wait_stream(current_stream)` so context reuse cannot observe a stale `1` from a preceding invocation.

## Source correspondence table

Checked automatically by `python3 -B bench/tilelang/moe/moe_reduce_rs/check_sources.py --self-test` (AST structure, `scripts/census/scan.py` kernel scan, scope/semantic literals, repaired host reset order, fixture constants, and 5 negative mutation controls).

| Anchor | TileScale source construct in [moe_reduce_rs.py](moe_reduce_rs.py) | Hand-written Lean lowering / transcription | Notes and idealizations |
| --- | --- | --- | --- |
| `ts.rank_query` | `T.get_rank()`, `T.get_num_ranks()` in `reduce_topk_reduce_scatter_a2a_kernel.main` | `rankQuery_eq_dl` ([Kernels.lean](Kernels.lean)) | Pure value rows (`Rows.TileScale.get_rank`, `get_num_ranks`); zero events, equal to `dl.rank`/`dl.num_ranks`. |
| `ts.prod_counter_add` | `T.atom_add(gemm_counter[group_id], 1, scope="gpu", sem="acq_rel")` | `prodCounterAdd_lower` ([Kernels.lean](Kernels.lean)); `twoRankLaunch` & `twoProdLaunch` ([Contract.lean](Contract.lean)) | Lowers via `Scale.Mem.lower .tileScale71e7145 .atomAdd "gpu" "acq_rel"` to `.access .update p (.atomic .gpu .acqRel)`. |
| `ts.prod_flag_publish` | `T.st(gemm_done_flag[group_id], 1, scope="gpu", sem="release")` | `prodFlagPublish_lower` ([Kernels.lean](Kernels.lean)); `twoRankLaunch` & `twoProdLaunch` ([Contract.lean](Contract.lean)) | Lowers via `Scale.Mem.lower .tileScale71e7145 .st "gpu" "release"` to `.access .store p (.atomic .gpu .release)`. |
| `ts.prod_counter_reset` | `T.st(gemm_counter[group_id], 0, scope="gpu", sem="relaxed")` | `prodCounterReset_lower` ([Kernels.lean](Kernels.lean)); `twoRankLaunch` & `twoProdLaunch` ([Contract.lean](Contract.lean)) | Lowers via `Scale.Mem.lower .tileScale71e7145 .st "gpu" "relaxed"` to `.access .store p (.atomic .gpu .relaxed)`. |
| `ts.cons_flag_wait` | `T.wait_eq(gemm_done_flag[n_chunk], 1, scope="gpu", semantics="acquire")` | `consFlagWait_lower` ([Kernels.lean](Kernels.lean)); `twoRankLaunch` & `twoProdLaunch` ([Contract.lean](Contract.lean)) | Lowers via `Scale.Comm.lowerWait .eq "gpu" "acquire"` and equals `dl.wait(..., scope="gpu", semantic="acquire")`. |
| `ts.cons_put_block` | `T.put_block(T.address_of(local_stage[0, 0]), T.address_of(symm_reduced_topk[...]), BLOCK_M * BLOCK_N, peer)` | `consPutBlock_lower` ([Kernels.lean](Kernels.lean)); `consScatterSeg` ([Contract.lean](Contract.lean)) | W1 plain load + plain store on remapped peer addresses (`Scale.Comm.copy_lane_eq_ld_st`). |
| `ts.cons_peer_ready_publish` | `T.st(symm_ready[peer, rank], 1, scope="sys", sem="release", dst_pe=peer)` | `consPeerReadyPublish_lower`, `sys_peerReady_syncEdge` ([Kernels.lean](Kernels.lean)); `twoRankLaunch` ([Contract.lean](Contract.lean)) | System-scope release store; forms signed cross-rank `SyncEdge` with `cons_peer_ready_wait` under both `.ownRank` and `.global`. |
| `ts.cons_peer_ready_wait` | `T.wait_eq(symm_ready[rank, src_rank], 1, scope="sys", semantics="acquire")` | `consPeerReadyWait_lower`, `sys_peerReady_syncEdge` ([Kernels.lean](Kernels.lean)); `twoRankLaunch` ([Contract.lean](Contract.lean)) | System-scope acquire wait; downgraded `"gpu"` scope is refuted by `gpu_peerReady_no_crossRank_syncEdge`. |
| Local tile arithmetic | Phase 1 top-k sum loop & Phase 3 cross-rank sum loop | `reduceTopkTileKernel`, `finalReduceTileKernel` + `reflect_kernel` ([Kernels.lean](Kernels.lean)) | Hand-written `ComputeKernel`s for `TOPK = 2`, `WORLD_SIZE = 2`, `BLOCK_M = 1`, `BLOCK_N = 2`; executed via `VeriTile.Interp.Run.runGrid`. |
| Host reset order | `ctx.gemm_done_flag.zero_()` before `ctx.reduce_stream.wait_stream(current_stream)` | Checked by [check_sources.py](check_sources.py); stale-flag defect witnessed by `stale_flag_corrupts_output` ([Contract.lean](Contract.lean)) | Host CUDA stream semantics are not modelled inside the device S4 launch; the cleared flag (`flag0Init = 0`) is a start-state precondition. |

Note on lowering lemmas: the `Kernels.lean` lowering lemmas (`*_lower`, `sys_peerReady_syncEdge`) are statements about the `.tileScale71e7145` library rows for an arbitrary address `p`; they do not tie `p` to the kernel's addresses. Address selection (including remote `dst_pe=peer` targeting `symmReadyAddr (otherRank r) r`) lives in `Contract.lean`; `check_sources.py` checks the Python side (`dst_pe=peer`, element-count size), and the match between the two was checked by review, not mechanically.

## Concrete two-rank interpreter witness

Geometry: `WORLD_SIZE = 2`, `ntokens = 2` (`ntokens_per_rank = 1`), `TOPK = 2`, `N = 2`, `N_CHUNKS = 1`. All inputs, intermediate top-k subtotals, and final reduce-scatter outputs are small positive integers exact in BF16, FP16, FP32, and `Nat`:

| Rank | Token 0 slots (`[slot0, slot1]`) | Token 0 subtotal | Token 1 slots (`[slot0, slot1]`) | Token 1 subtotal | Owned output (`moe_out`) |
| --- | --- | --- | --- | --- | --- |
| Rank 0 | `[[1, 2], [3, 5]]` | `[4, 7]` | `[[2, 4], [5, 6]]` | `[7, 10]` | **`[13, 19]`** (`[4+9, 7+12]`) |
| Rank 1 | `[[7, 11], [2, 1]]` | `[9, 12]` | `[[6, 8], [4, 3]]` | `[10, 11]` | **`[17, 21]`** (`[7+10, 10+11]`) |

### Verified execution surfaces

1. **Sequential tile interpreter (`VeriTile.Interp.Run.runGrid Binary64.algebra`, [Kernels.lean](Kernels.lean)):**
   - `runTwoRankTileInterp` executes reflected `reduceTopkTileKernel.mirror 2` on all 4 `(srcRank, dstPeer)` pairs and reflected `finalReduceTileKernel.mirror 2` on both ranks, yielding `some #[#[13.0, 19.0], #[17.0, 21.0]]` (`#guard`).
   - `fixture_matches_reference` proves that `fixtureExpected` equals signed `VeriTile.Dist.reduceScatter` / `VeriTile.Bench.MoeReduceRS.Reference.output` at every `(r, col)`.
   - `fixture_bf16_exact` proves via `decide +kernel` that every intermediate top-k sum and cross-rank output is exact and nonzero under software nearest-even BF16 arithmetic (`FP.add .ieeeValue`).
2. **Distributed two-rank S4 interpreter (`VeriTile.Dist.Explore`, [Contract.lean](Contract.lean) and [Client.lean](Client.lean)):**
   - `twoRankLaunch` models the 4-actor two-rank intra-node launch (`prod 0, prod 1, cons 0, cons 1`) at `reach := .global` with proved `Explorable` and `ReduceSound` (no NVSHMEM transfers; `sys_peerReady_syncEdge` holds for arbitrary `reach`).
   - Every complete S4 `Run` is in the report whenever the report is untruncated (`twoRank_all_complete_runs_in_report`, theorem via `explore_reduce_complete`); for the default configuration (`twoRankReport {} (twoRankInit 0 99)`), the report is untruncated (`truncated = false`, `deadlocks = []`, `schedules > 1`) with the single final observation `out_r0 = [13, 19]`, `out_r1 = [17, 21]`, `cnt_r0 = cnt_r1 = 0`, `flag_r0 = flag_r1 = 1` (`#guard`, compiled evaluation).
   - `twoRank_completes_witness` exhibits a kernel-checked concrete 20-step completing two-rank `Run` (`goodTwoRankSchedule`).
   - `twoProd_all_complete_runs_exact` exhaustively proves via `decide +kernel` that the 2-CTA producer counter sub-launch (`twoProdLaunch`, `slotProd 0` and `slotProd 1` racing on `T.atom_add(..., "gpu", "acq_rel")`) produces `[4, 7]` and resets `gemm_counter = 0` under both CTA arrival orders.
3. **Negative and mutation controls:**
   - `unrepaired_release_counter_no_acquire` ([Kernels.lean](Kernels.lean)): GPU `release` on `T.atom_add` has `acquires = false` and forms no incoming counter `SyncEdge`.
   - `gpu_peerReady_no_crossRank_syncEdge` ([Kernels.lean](Kernels.lean)): downgrading `symm_ready` to `"gpu"` scope destroys cross-rank `Mode.Pairs` and `SyncEdge`.
   - `stale_flag_corrupts_output` ([Contract.lean](Contract.lean)): stale `flag_r0 = 1` produces a complete two-rank run with corrupt rank-0 output `[207, 210] ≠ [13, 19]`.
   - `missing_peer_wait_corrupts_output` ([Contract.lean](Contract.lean)): dropping `T.wait_eq(symm_ready, 1, "sys", "acquire")` produces a complete run with `[4, 7] ≠ [13, 19]`.
   - Non-symmetric heap `#guard` ([Contract.lean](Contract.lean)): setting `symmetric := false` yields zero complete runs and non-empty deadlocks.
4. **Public client & trust audit ([Client.lean](Client.lean)):**
   - Zero `open private`, zero `sorry`, zero `axiom`; every theorem passes `#axiomsClean` and `#print_trust_assumptions` (`none`).

## Idealizations and open scope

- **Hand-written transcription:** Front-end admission of `tilescale { }` (`#1606`) landed via #2375, but there is no lowering to a `Dist.Launch`; correspondence rests on `check_sources.py`'s AST and anchor checks rather than compiler elaboration.
- **Post-GEMM boundary:** `prodStoreSeg` writes the post-GEMM `fixtureRows` directly without executing the grouped GEMM matmul (`T.gemm`), matching the D4 post-GEMM boundary.
- **CTA-granularity S4 launch:** Intra-CTA thread synchronization (`T.sync_threads`, `tx == 0` election) is abstracted into CTA-level agents (`DL-31`).
- **Fixed two-rank concrete geometry:** The S4 interpreter witness covers `WORLD_SIZE = 2`, `ntokens = 2`, `TOPK = 2`, `N = 2`, `N_CHUNKS = 1` with integer-valued cells in `DistState` (`VeriTile.Dist.Explore.observe` reads `.nat` cells); BF16 rounding exactness is verified separately by `fixture_bf16_exact` and `runTwoRankTileInterp`.
- **Single-call device launch; GPU run is evidence only:** Host CUDA streams (`current_stream`, `reduce_stream`) are outside this deliverable. The later batch `tilescale-moe-005` ([#2544](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2544), judged under [#197](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197)) passed on 2x H800 and agreed bit for bit with Triton-distributed D4; this is not a theorem.
