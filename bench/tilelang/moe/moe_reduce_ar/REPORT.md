# TileScale `moe_reduce_ar`: Implementation, Universal S4 + S7 Correctness, and Scope-Downgrade Refutation (K-M.22 / #287)

## Scope and status

- **Ticket:** K-M.22 (`#287`), Epic K-M (All-to-all MoE).
- **Target kernel:** Authored project TileScale port [moe_reduce_ar.py](moe_reduce_ar.py) mirroring repaired Triton-distributed D5 ([moe_reduce_ar_fixed.py](../../../dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py)), targeting TileScale API pin `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` (`71e71457`). There is **no upstream TileScale `moe_reduce_ar` source**; this kernel **does not run** at the DeepEP v1 pin `9ba8a605d347f600a95d0275e2639cb00122c084` (where `T.wait_eq` lacks `scope`/`semantics` keyword arguments), and `deepep_v1_calls_read_by_main_rows` does **not** cover these calls.
- **Hand-written transcription boundary:** TileScale front-end admission (`#1606`) landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented. The proof verifies the hand-written 6-actor real-valued S4 launch model `tsLaunch` ([Contract.lean](Contract.lean)), checked against [moe_reduce_ar.py](moe_reduce_ar.py) by [check_sources.py](check_sources.py) (`--self-test` with 9 negative mutation controls). Every communicating PC of `tsLaunch` and its emitted event are proved equal to `Kernels.lean`'s `.tileScale71e7145` lowering theorems (`tsLaunch_events_match_tilescale_lowerings`). Address selection, segment payloads, and host stream reset ordering are model-level rather than front-end elaborated.
- **Cross-frontend equivalence:** Companion multi-rank equivalence against Triton-distributed D5 (`#188`) lives in [bench/equiv/moe_reduce_ar/REPORT.md](../../../equiv/moe_reduce_ar/REPORT.md).
- **Status:** UNSIGNED, evidence only. Zero `sorry`, zero `axiom`, zero `native_decide`, zero `open private`, zero new `CountingEdge`s, `#print_trust_assumptions` = `none` across every theorem.

## Primitive lowering anchors (`moe_reduce_ar.py` ↔ `Kernels.lean`)

| Anchor | TileScale API call (`71e71457`) | Lowering theorem ([Kernels.lean](Kernels.lean)) |
| --- | --- | --- |
| `ts.ar.rank_query` | `T.get_rank()`, `T.get_num_ranks()` | `rankQuery_eq_dl` |
| `ts.ar.prod_counter_add` | `T.atom_add(gemm_counter[group_id], 1, scope="gpu", sem="acq_rel")` | `prodCounterAdd_lower` |
| `ts.ar.prod_flag_publish` | `T.st(gemm_done_flag[group_id], 1, scope="gpu", sem="release")` | `prodFlagPublish_lower` |
| `ts.ar.prod_counter_reset` | `T.st(gemm_counter[group_id], 0, scope="gpu", sem="relaxed")` | `prodCounterReset_lower` |
| `ts.ar.cons_flag_wait` | `T.wait_eq(gemm_done_flag[n_chunk], 1, scope="gpu", semantics="acquire")` | `consFlagWait_lower` |
| `ts.ar.cons_peer_ready_publish` | `T.st(topk_done_flag[peer, rank], 1, scope="sys", sem="release", dst_pe=peer)` | `consPeerReadyPublish_lower` |
| `ts.ar.cons_peer_ready_wait` | `T.wait_eq(topk_done_flag[rank, src_rank], 1, scope="sys", semantics="acquire")` | `consPeerReadyWait_lower` |
| `ts.ar.cons_get_block` | `T.get_block(T.address_of(symm_reduce_buffer[...]), T.address_of(peer_stage[0, 0]), BLOCK_M * BLOCK_N, src_rank)` | `consGetBlock_lower` |

## Model geometry and explicit reduction order

Geometry: 2 ranks (`Fin 2`), 1 token (`ntokens = 1`), `TOPK = 2` expert slots, `N = 2` hidden columns, `N_CHUNKS = 1`, 6 CTA actors (`4` producers `tsProd r s` + `2` consumers `tsCons r`, matching `with T.Kernel(1, threads=threads)` in `moe_reduce_ar.py` and D5's `(2 ranks, 1 token, 2 slots, 2 cols)` `Inputs` shape).

The reduction order is explicitly stated and proved at both stages in [Contract.lean](Contract.lean) and [Proofs.lean](Proofs.lean):

1. **Intra-rank top-k slot order (`tsSlotOrder`):**
   `tsSlotOrder : ReduceOrder (Fin 2) := .add (.input 0) (.input 1)` (slot `0` added before slot `1`, matching `for k in T.serial(TOPK):`). Proven `tsSlotOrder_covers : tsSlotOrder.Covers`.
2. **Cross-rank all-reduce order (`tsRankOrder`):**
   `tsRankOrder : Fin 2 → Fin 1 × Fin 2 → ReduceOrder (Fin 2) := fun _ _ => .add (.input 0) (.input 1)` (rank `0`'s `symm_reduce_buffer` added before rank `1`'s `symm_reduce_buffer`, matching `for src_rank in T.serial(num_ranks):`). Proven `tsRankOrder_covers : ∀ r c, (tsRankOrder r (0, c)).Covers`.
3. **S7.3 specification match (`TSPost`):**
   Every completed run of `tsLaunch .sys Bool.true reach w vals` writes to every `outAddr r col = ⟨.global r.val, "symm_output_buffer", col.val⟩` (`r, col : Fin 2`) BOTH:
   - the signed S7.3 `VeriTile.Dist.allReduce` / `Bench.MoeReduceAR.Reference.output tsRankOrder (toRefRows vals) r (0, col)`, AND
   - the explicit two-level tree `(tsRankOrder r (0, col)).eval (fun src => tsSlotOrder.eval (fun slot => vals src slot col))`,
   with rank-invariance `ts_post_rank_invariant : f.mem.cell (outAddr 0 col) = f.mem.cell (outAddr 1 col)`.
4. **Reflected tile interpreter witness ([Kernels.lean](Kernels.lean)):**
   `reduceTopkTileKernel` and `allReduceTileKernel` are reflected via `reflect_kernel` (`reduceTopkTileKernel.toReal_mirror`, `allReduceTileKernel.toReal_mirror`) and verified on `TWO_RANK_AR_FIXTURE` (`#[#[13.0, 19.0], #[13.0, 19.0]]`) via `VeriTile.Interp.Run.runGrid Binary64.algebra`.
5. **BF16 exactness (`ts_bf16_exact_coordinate`, `fixture_bf16_exact`):**
   When the inputs, local two-slot sums in `tsSlotOrder`, and cross-rank sum in `tsRankOrder` are BF16-representable, the output matches software nearest-even BF16 arithmetic `FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1)) (FP.add .ieeeValue (words 1 0) (words 1 1))`.

## Verified theorems

| File | Theorem / Definition | Statement summary | `#axiomsClean` | `#print_trust_assumptions` |
| --- | --- | --- | --- | --- |
| [Kernels.lean](Kernels.lean) | `rankQuery_eq_dl` .. `consGetBlock_lower` | Exact `.tileScale71e7145` S2 lowerings for all 8 anchors (`T.get_rank`, `T.get_num_ranks`, `T.atom_add`, `T.st`, `T.wait_eq`, `T.get_block`), plus positive/negative `SyncEdge` controls, reflected `VeriTile.Interp` witness, `fixture_matches_reference`, and `fixture_bf16_exact`. | Pass | `none` |
| [Contract.lean](Contract.lean) | `tsLaunch_events_match_tilescale_lowerings` | Links every communicating PC's `.next` transition of `tsLaunch .sys true` AND its emitted event directly to `Kernels.lean`'s `.tileScale71e7145` lowering theorems. | Pass | `none` |
| [Contract.lean](Contract.lean) | `tsScopeConsistent_sys`, `tsScopeConsistent_gpu_fails` | Static S5 `scopeConsistent`: `.sys`/`.sys` passes (`= true`); `.gpu`/`.gpu`, `.gpu`/`.sys`, `.sys`/`.gpu` fail (`= false`) for every `reach`. | Pass | `none` |
| [Contract.lean](Contract.lean) | `ts_sound_launch` | Unconditional `SoundLaunch (tsLaunch crossScope prodRepair reach w vals)` (singleton non-CAS emissions, empty barrier roster, `w.local_frame`). | Pass | `none` |
| [Inv.lean](Inv.lean) | `TSHB.toHB`, `init_inv` | Counting-edge-free happens-before `TSHB` embeds into signed `VeriTile.Dist.HB` for arbitrary `reach` and `p`; `TSInvAt` holds at initial state under `ClearedTSFlags s₀`. | Pass | `none` |
| [InvStep.lean](InvStep.lean) | `inv_step`, `run_inv` | `TSInvAt` is preserved by every S4 `step` and holds across every reachable run of `tsLaunch .sys true reach w vals`. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_drf`, `ts_no_fault`, `ts_safe` | All-interleavings `DRF` (zero `CountingEdge`s, including winner's relaxed counter reset), fault freedom `¬ Fault`, and signed `Safe`. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_run_length_le` | Closed-form step bound: every reachable run has `sched.length ≤ 42`. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_can_complete_from_every_prefix`, `ts_completes` | Progress from every reachable prefix and existence of a race-free completed run. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_post`, `ts_post_rank_invariant`, `ts_implements_all`, `ts_moe_reduce_ar` | Universal S4 `ImplementsAll` against `TSPost` (explicit `tsRankOrder` + `tsSlotOrder` + S7.3 `Reference.output`, rank-invariance, counter self-reset to `0`, tight frame outside `IsTSCell`), paired with `Completes`, `CanCompleteFromEveryPrefix`, `scopeConsistent`, and `sched.length ≤ 42`. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_bf16_exact_coordinate` | Exact software nearest-even BF16 arithmetic under representability premises. | Pass | `none` |
| [Negative.lean](Negative.lean) | `ts_scope_downgrade_fails_scopeCheck` | Static S5 scope-downgrade negative: downgrading `sys → gpu` on cross-rank `topk_done_flag` fails `scopeConsistent` (both-sided and single-sided) for every `reach`. | Pass | `none` |
| [Negative.lean](Negative.lean) | `ts_scope_downgrade_not_drf`, `ts_scope_downgrade_not_safe`, `ts_scope_downgrade_not_implementsAll` | Dynamic S4 scope-downgrade negative: explicit 23-step reachable execution of `tsLaunch .gpu true reach w vals` proves a rank-crossing obstruction (`¬ HB` from rank 0's local-reduce store at index 8 to rank 1's `T.get_block` all-reduce load at index 22 on `reduceAddr 0 0`), refuting `DRF`, `Safe`, and `ImplementsAll`. | Pass | `none` |
| [Negative.lean](Negative.lean) | `ts_stale_flag_not_drf` | Stale `flagAddr 0 = 1` admits a 4-step `DataRace` on `gemmAddr 0 0 0` (`¬ DRF`). | Pass | `none` |
| [Check.lean](Check.lean) | `check_ts_ar_fixture_judgment`, `check_ts_ar_fixture_readback`, `check_ts_ar_scope_downgrade_negative`, `check_ts_ar_stale_flag_negative` | Zero-binder concrete witnesses on `Kernels.fixtureRows` (`[[13, 19], [13, 19]]`, tight exterior frame `42`, counter reset `0`, scope-downgrade refutation, stale-flag refutation). | Pass | `none` |

## Honest boundaries and non-claims

1. **Authored port at `71e71457` (no upstream source, no DeepEP v1 coverage):** `moe_reduce_ar.py` is a project-authored TileScale port targeting `71e71457d40ed6e6a2dad297936bfdbff21d104b`. It has no upstream TileScale source, does not run at DeepEP v1 pin `9ba8a605`, and is not covered by `deepep_v1_calls_read_by_main_rows`.
2. **Abstract model / hand-written transcription (`DL-31`, `#1606`, `A1(a)/(b)`, `A14`):** `tsLaunch` is a hand-written 6-actor real-valued S4 launch (`WORLD_SIZE = 2`, `ntokens = 1`, `TOPK = 2`, `N = 2`, `N_CHUNKS = 1`). Although `#print_trust_assumptions` reports `none` on the hand model itself, representing the authored TileScale source (`moe_reduce_ar.py`) rests on:
   - **A1(a)/(b):** the scope and semantic vocabulary of the producer's `.gpu` `.acqRel` counter `T.atom_add` and its returned old value (`prodAfterRmw` branches on `old_cnt`);
   - **A14 CTA-collapse boundary:** collapsing thread-level constructs (`T.sync_threads()`, `tx = T.get_thread_binding(0)`, `if tx == 0:` around `T.atom_add`, `T.st`, and `T.wait_eq`, and `T.Parallel` tile loops) into one whole-CTA agent per producer/consumer CTA (default A14 refuses `tid`/`tx`-guarded communication) alongside abstracting the producer GEMM matmul body to `prodStoreSeg` and `T.get_block` + `peer_stage` to `consAllReduceSeg` (`DL-31`).
3. **Dtype-erased real semantics:** `TSPost` is proved over real-valued `.bf16` cells; finite-precision BF16 agreement is proved only under the representability hypotheses of `ts_bf16_exact_coordinate` (not for arbitrary rounding inputs).
4. **Single-call precondition:** `ClearedTSFlags s₀` is taken as a start-state precondition. Host stream sequencing (`gemm_counter.zero_()`, `gemm_done_flag.zero_()`, `topk_done_flag.zero_()`, `torch.distributed.barrier()`, `reduce_stream.wait_stream`) is checked syntactically by `check_sources.py` and not modelled as a CUDA host-stream primitive in `tsLaunch`; multi-call reuse across invocations is out of scope.
5. **GPU run (evidence, not a theorem):** `tilescale-moe-ar-002` ([#2545](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2545), judged under [#197](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197)) passed on 2x H800: `exact` and `normal` bit-identical in 5 of 5 repeats and in agreement with Triton-distributed D5; the negative controls matched their predictions.
