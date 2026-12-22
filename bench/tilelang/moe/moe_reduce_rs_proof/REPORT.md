# TileScale `moe_reduce_rs`: Universal S4 + S7 Correctness and Scope-Downgrade Refutation (K-M.17 / #196)

## Scope and status

- **Ticket:** K-M.17 (`#196`), Epic K-M (All-to-all MoE).
- **Target kernel:** Authored TileScale `moe_reduce_rs` ([moe_reduce_rs.py](../moe_reduce_rs/moe_reduce_rs.py), K-M.16 `#195`), targeting TileScale API pin `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` (`71e71457`; no upstream `moe_reduce_rs` exists at this pin; does not run at the DeepEP v1 pin `9ba8a605`, and `deepep_v1_calls_read_by_main_rows` does not cover these calls).
- **Hand-written transcription boundary:** TileScale front-end admission (`#1606`) landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented. The proof verifies the 6-actor real-valued S4 launch model `tsLaunch` ([Contract.lean](Contract.lean)), whose emitted events are proved equal to `#195`'s `.tileScale71e7145` primitive lowerings (`tsLaunch_events_match_tilescale_lowerings`). Address selection, segment payloads, and host stream reset ordering are model-level rather than front-end elaborated.
- **Cross-frontend equivalence:** Companion multi-rank equivalence against Triton-distributed D4 (`#187`) lives in [bench/equiv/moe_reduce_rs/REPORT.md](../../../equiv/moe_reduce_rs/REPORT.md).
- **Status:** UNSIGNED, evidence only. Zero `sorry`, zero `axiom`, zero `native_decide`, zero `open private`, zero new `CountingEdge`s, `#print_trust_assumptions` = `none` across every theorem.

## Model geometry and explicit reduction order

Geometry: 2 ranks (`Fin 2`), 2 tokens total (`ntokens_per_rank = 1`, `chunk = 1`), `TOPK = 2` expert slots, `N = 2` hidden columns, `N_CHUNKS = 1`, 6 CTA actors (`4` producers `tsProd r s` + `2` consumers `tsCons r`, matching `#195`'s `twoRankLaunch` / `twoProdLaunch`).

The reduction order is explicitly stated and proved at both stages in [Contract.lean](Contract.lean) and [Proofs.lean](Proofs.lean):

1. **Intra-rank top-k slot order (`tsSlotOrder`):**
   `tsSlotOrder : ReduceOrder (Fin 2) := .add (.input 0) (.input 1)` (slot `0` added before slot `1`, matching `for slot in T.serial(TOPK):`). Proven `tsSlotOrder_covers : tsSlotOrder.Covers`.
2. **Cross-rank reduce-scatter order (`tsRankOrder`):**
   `tsRankOrder : Fin 2 → Fin 1 × Fin 2 → ReduceOrder (Fin 2) := fun _ _ => .add (.input 0) (.input 1)` (rank `0`'s scattered subtotal added before rank `1`'s scattered subtotal, matching `for src_rank in T.serial(num_ranks):`). Proven `tsRankOrder_covers : ∀ r c, (tsRankOrder r c).Covers`.
3. **S7 specification match (`TSPost`):**
   Every completed run of `tsLaunch .sys Bool.true reach w vals` writes to every `outAddr r col` (`r, col : Fin 2`) BOTH:
   - the signed S7 `VeriTile.Dist.reduceScatter` / `Bench.MoeReduceRS.Reference.output (chunk := 1) tsRankOrder vals r (0, col)`, AND
   - the explicit two-level tree `(tsRankOrder r (0, col)).eval (fun src => tsSlotOrder.eval (fun slot => vals src r slot col))`.
4. **BF16 exactness (`ts_bf16_exact_coordinate`):**
   When the inputs, local two-slot sums in `tsSlotOrder`, and cross-rank sum in `tsRankOrder` are BF16-representable, the output matches software nearest-even BF16 arithmetic `FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1)) (FP.add .ieeeValue (words 1 0) (words 1 1))`.

## Verified theorems

| File | Theorem / Definition | Statement summary | `#axiomsClean` | `#print_trust_assumptions` |
| --- | --- | --- | --- | --- |
| [Contract.lean](Contract.lean) | `tsLaunch_events_match_tilescale_lowerings` | Every atomic/sync event emitted by `tsLaunch .sys true` matches `#195`'s `.tileScale71e7145` lowering theorems (`Kernels.lean`). | Pass | `none` |
| [Contract.lean](Contract.lean) | `tsScopeConsistent_sys` | Static S5 `scopeConsistent reach (tsReliances .sys .sys) = Bool.true` for every `reach : ShmemReach`. | Pass | `none` |
| [Contract.lean](Contract.lean) | `tsScopeConsistent_gpu_fails` | Static S5 `scopeConsistent reach (tsReliances .gpu .gpu) = Bool.false` (and single-sided `.gpu`/`.sys`, `.sys`/`.gpu` also `= Bool.false`) for every `reach`. | Pass | `none` |
| [Contract.lean](Contract.lean) | `ts_sound_launch` | Unconditional `SoundLaunch (tsLaunch crossScope prodRepair reach w vals)` (singleton non-CAS emissions, empty barrier roster, `w.local_frame`). | Pass | `none` |
| [Inv.lean](Inv.lean) | `TSHB.toHB`, `init_inv` | Counting-edge-free happens-before `TSHB` embeds into signed `VeriTile.Dist.HB` for arbitrary `reach` and `p`; `TSInvAt` holds at initial state under `ClearedTSFlags s₀`. | Pass | `none` |
| [InvStep.lean](InvStep.lean) | `inv_step`, `run_inv` | `TSInvAt` is preserved by every S4 `step` and holds across every reachable run of `tsLaunch .sys true reach w vals`. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_drf`, `ts_no_fault`, `ts_safe` | All-interleavings `DRF` (including winner's relaxed counter reset), fault freedom `¬ Fault`, and signed `Safe`. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_run_length_le` | Closed-form step bound: every reachable run has `sched.length ≤ 42`. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_can_complete_from_every_prefix`, `ts_completes` | Progress from every reachable prefix and existence of a race-free completed run. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_post`, `ts_implements_all`, `ts_moe_reduce_rs` | Universal S4 `ImplementsAll` against `TSPost` (explicit `tsRankOrder` + `tsSlotOrder` + S7 `Reference.output`, counter self-reset to `0`, tight frame outside `IsTSCell`), paired with `Completes`, `CanCompleteFromEveryPrefix`, `scopeConsistent`, and `sched.length ≤ 42`. | Pass | `none` |
| [Proofs.lean](Proofs.lean) | `ts_bf16_exact_coordinate` | Exact software nearest-even BF16 arithmetic under representability premises. | Pass | `none` |
| [Negative.lean](Negative.lean) | `ts_scope_downgrade_fails_scopeCheck` | **Required scope-downgrade negative (static):** downgrading `sys → gpu` on cross-rank `symm_ready` fails S5 `scopeConsistent` (both-sided and single-sided) for every `reach`. | Pass | `none` |
| [Negative.lean](Negative.lean) | `ts_scope_downgrade_not_drf`, `ts_scope_downgrade_not_safe`, `ts_scope_downgrade_not_implementsAll` | **Required scope-downgrade negative (dynamic S4):** explicit 23-step reachable execution of `tsLaunch .gpu true reach w vals` proves a rank-crossing obstruction (`¬ HB` from rank 0's scatter at index 8 to rank 1's final reduction at index 22 on `symmAddr 1 0 0`), refuting `DRF`, `Safe`, and `ImplementsAll` for every `reach`, `w`, `vals`, and `ClearedTSFlags s₀`. | Pass | `none` |
| [Negative.lean](Negative.lean) | `ts_stale_flag_not_drf` | Stale `flagAddr 0 = 1` admits a 4-step `DataRace` on `gemmAddr 0 0 0 0` (`¬ DRF`). | Pass | `none` |
| [Check.lean](Check.lean) | `check_ts_fixture_judgment`, `check_ts_fixture_readback`, `check_ts_scope_downgrade_negative`, `check_ts_stale_flag_negative` | Zero-binder concrete witnesses on `#195`'s `Kernels.fixtureRows` (`[[13, 19], [17, 21]]`, tight exterior frame `42`, counter reset `0`, scope-downgrade refutation, stale-flag refutation). | Pass | `none` |

## Honest boundaries and non-claims

1. **Abstract model / hand-written transcription (DL-31, A1, A14):** `tsLaunch` is a hand-written 6-actor real-valued S4 launch (`WORLD_SIZE = 2`, `ntokens = 2`, `TOPK = 2`, `N = 2`, `N_CHUNKS = 1`). Although `#print_trust_assumptions` reports `none` on the hand model itself, representing the authored TileScale source (`moe_reduce_rs.py`) rests on the same two source-reading boundaries as D4: (i) **A1(a)/(b)** for the producer's `.gpu` `.acqRel` counter `T.atom_add` and its returned old value (`prodAfterRmw` branches on the returned value, `moe_reduce_rs.py:173–178`), and (ii) **A14** for collapsing `T.sync_threads(); if tx == 0: T.atom_add(...)` into one whole-CTA producer agent (default A14 refuses `tid`/`tx`-guarded communication) alongside abstracting the producer GEMM body to `prodStoreSeg` and CTA-internal threads to one agent per CTA (DL-31).
2. **Dtype-erased real semantics:** `TSPost` is proved over real-valued `.bf16` cells; finite-precision BF16 agreement is proved only under the representability hypotheses of `ts_bf16_exact_coordinate` (not for arbitrary rounding inputs).
3. **Single-call precondition:** `ClearedTSFlags s₀` is taken as a start-state precondition. Host stream sequencing (`ctx.gemm_done_flag.zero_()` before `reduce_stream.wait_stream`) is checked syntactically by `#195`'s `check_sources.py` and not modelled as a CUDA host-stream primitive in `tsLaunch`; multi-call reuse across invocations is out of scope.
4. **GPU run (evidence, not a theorem):** `tilescale-moe-005` ([#2544](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2544), judged under [#197](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197)) passed on 2x H800: `exact` and `normal` bit-identical in 5 of 5 repeats and in agreement with Triton-distributed D4; the negative controls matched their predictions.
