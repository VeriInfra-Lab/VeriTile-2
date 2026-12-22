# Multi-Rank Equivalence: Triton-Distributed D5 `moe_reduce_ar` ≡ TileScale `moe_reduce_ar` (K-M.22 / #287)

## Scope and status

- **Ticket:** K-M.22 (`#287`), Epic K-M (All-to-all MoE).
- **Compared frontends:**
  - **Triton-distributed D5** (`#188`): compiled unified producer+consumer launch ([UnifiedCompiled.lean](../../dist/moe/moe_reduce_ar/Proofs/UnifiedCompiled.lean): `unifiedLaunch`, both `persistent = false` and `persistent = true`) and parametric-`reach` 8-actor model ([RepairedDistributed.lean](../../dist/moe/moe_reduce_ar/Proofs/RepairedDistributed.lean): `repLaunch`).
  - **TileScale `moe_reduce_ar`** (`#287`): 6-actor real-valued S4 launch ([Proofs.lean](../../tilelang/moe/moe_reduce_ar/Proofs.lean)) for the authored TileScale kernel ([moe_reduce_ar.py](../../tilelang/moe/moe_reduce_ar/moe_reduce_ar.py)) at API pin `71e71457`.
- **Equivalence judgments used:**
  - Signed V0.1 `VeriTile.Dist.DistEquiv` on all four shared physical output addresses `outAddr r col = ⟨.global r.val, "symm_output_buffer", col.val⟩` (`r, col : Fin 2`).
  - V2.2 `VeriTile.Equiv.DistCrossFrontendEquiv` (`VeriTile/Equiv/CrossFrontendSegments.lean`, `#247`) across distinct program-counter types (`UnifiedCompiled.UnifiedPC` vs `TileScale.MoeReduceAR.Proof.PC`).
- **Status:** UNSIGNED, evidence only. Zero `sorry`, zero `axiom`, zero `native_decide`, zero `open private`, `#print_trust_assumptions` = `none` across every theorem.

## Shared observable interface and explicit reduction order

1. **Shared physical output addresses (`sharedOutAddrs`):**
   `[outAddr 0 0, outAddr 0 1, outAddr 1 0, outAddr 1 1]`, where `D5.RepairedSourceConsumer.outCell r col = D5.Contract.outCell r col = TS.outAddr r col = ⟨.global r.val, "symm_output_buffer", col.val⟩` definitionally (`sharedOutAddr_eq_d5_unified`, `sharedOutAddr_eq_d5_contract`).
2. **Explicit reduction order (`sharedRankOrder` + `TS.tsSlotOrder`):**
   - Intra-rank expert slots: `tsSlotOrder = .add (.input 0) (.input 1)` (slot `0` added before slot `1`).
   - Cross-rank all-reduce: `sharedRankOrder = D5.Contract.canonOrder = TS.tsRankOrder = fun _ _ => .add (.input 0) (.input 1)` (rank `0` added before rank `1`).
   - Both frontends match signed S7.3 `VeriTile.Dist.allReduce` / `Bench.MoeReduceAR.Reference.output sharedRankOrder` on every rank and column, and under BF16 representability premises match the exact software nearest-even BF16 tree (`tritonDist_tileScale_bf16_exact_agree`).

## Verified theorems

| File | Theorem | Summary | `#axiomsClean` | `#print_trust_assumptions` |
| --- | --- | --- | --- | --- |
| [Equiv.lean](Equiv.lean) | `tritonDist_unified_equiv_tileScale_distEquiv` | Signed V0.1 `DistEquiv` between Triton-distributed D5 compiled unified launch (`persistent ∈ {false, true}`) and TileScale (6-actor) on all 4 `symm_output_buffer` cells, for arbitrary `reachTS : ShmemReach`, arbitrary `wD, wTS : CellWrites`, arbitrary `vals`, and any `SharedUnifiedInit s₀`. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_unified_equiv_tileScale_crossFrontend` | V2.2 `DistCrossFrontendEquiv` across `UnifiedCompiled.UnifiedPC` and `TS.PC` on `sharedOutAddrs`. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_unified_tileScale_safe_crossFrontend` | Combined `Safe` (`SoundLaunch`, `DRF`, `¬ Fault`), `Completes`, `CanCompleteFromEveryPrefix`, static S5 `scopeConsistent`, `DistEquiv`, and `DistCrossFrontendEquiv`. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_repaired8_agree_with_tileScale` | Parametric-`reach` bridge between D5 8-actor `Repaired.repLaunch` (arbitrary `reachD`) and TileScale (arbitrary `reachTS`): `Safe`, `Completes`, `CanCompleteFromEveryPrefix`, real-valued `DistEquiv` (`observeSharedReals`), and coordinate-wise real agreement with S7.3 `Reference.output`. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_tileScale_bf16_exact_agree` | Cell-for-cell agreement with exact software nearest-even BF16 tree under representability premises. | Pass | `none` |
| [Negative.lean](Negative.lean) | `scopeDowngrade_breaks_safe_crossFrontend` | Downgrading TileScale's cross-rank scope `sys → gpu` fails static S5 `scopeConsistent`, breaks `DRF`/`Safe`, and refutes safe cross-frontend equivalence. | Pass | `none` |
| [Negative.lean](Negative.lean) | `wrongPayload_not_distEquiv`, `wrongPayload_not_crossFrontendEquiv` | Dropping rank `1`'s contribution (`droppedPeerVals`) breaks raw `DistEquiv` and `DistCrossFrontendEquiv`. | Pass | `none` |
| [Negative.lean](Negative.lean) | `missingWait_not_distEquiv`, `missingWait_not_crossFrontendEquiv` | Dropping `consWaitPeer` from TileScale (`tsLaunchNoWait`) admits a 30-step complete run reading rank `1`'s zeroed `symm_reduce_buffer`, breaking raw `DistEquiv` and `DistCrossFrontendEquiv` directly. | Pass | `none` |
| [Negative.lean](Negative.lean) | `bf16_reductionOrder_separates` | Kernel-checked `((256 + 1) + 1) = 256 ≠ 258 = (256 + (1 + 1))` in software nearest-even BF16. | Pass | `none` |
| [Check.lean](Check.lean) | `check_tritonDist_unified_equiv_tileScale_fixture`, `check_tritonDist_repaired8_agree_tileScale_fixture`, `check_equiv_ar_negatives` | Zero-binder concrete witnesses on `fixtureVals` (`[[13, 19], [13, 19]]` across both `persistent` settings and both D5 models) and all four negative controls. | Pass | `none` |

## Architectural differences and honest boundaries

1. **Actor topology and sync regions:**
   - **Triton-distributed D5 compiled unified (`unifiedLaunch`):** 8 actors (4 compiled elected-thread producers `prod r k` + 4 compiled cooperative consumer CTAs `cta r p`), synchronized via `gemm_counter[r]`, `gemm_done_flag_ptr[r]`, two-phase single-counter cooperative grid barrier `gridBar r = .rendezvous (2 * r)`, and CTA-0 `topk_done_ptr[r]` release/poll.
   - **Triton-distributed D5 8-actor (`repLaunch`):** 8 CTA actors (`prod r k`, `cons r p`) with parametric `reachD : ShmemReach`, writing `MemCell.real` payloads to `symm_output_buffer`.
   - **TileScale `moe_reduce_ar` (`tsLaunch`):** 6 CTA actors (4 producers `tsProd r s` + 2 single-CTA-per-rank consumers `tsCons r`), synchronized via `gemm_counter[r]`, `gemm_done_flag[r]`, and explicit system-scope `topk_done_flag[dst, src]` release/acquire handshake (avoiding `T.barrier_blocks` under E-TS19 and eliminating D5's multi-CTA grid-barrier hazard by construction).
   - Equivalence is stated on the shared physical outputs `symm_output_buffer[r, col]` (`sharedOutAddrs`), NOT on internal sync/scratchpad memory, which legitimately differs between the two implementations.
2. **Adequacy-by-construction on `DistCrossFrontendEquiv`:**
   - Because TileScale front-end admission (`#1606`) landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented, and `UnifiedCompiled.unifiedLaunch` wraps compiled Triton-dist bodies in a guarded `UnifiedPC` launch (while `Repaired.repLaunch` is a hand-built abstract model), `tritonDistUnifiedFrontend.complete` and `tileScaleMoEARFrontend.complete` are defined directly from their lowered `Dist.Launch`es, so `DistSegmentProjection.adequate` holds by construction of the adapter rather than proving an independent source-language operational semantics theorem.
3. **Inherited source-reading assumptions:**
   - All theorems report `#print_trust_assumptions`: `none`. Representing the two source files rests on their respective documented source-reading boundaries: A1(a)/(b), A3(b), A8, A9 on D5 (`UnifiedCompiled` / `Contract`), and DL-31, A1(a)/(b), A14 on TileScale (`moe_reduce_ar/REPORT.md`).
4. **Why `scopeDowngrade_breaks_safe_crossFrontend` uses `Safe` while `missingWait_not_distEquiv` breaks raw `DistEquiv`:**
   - Under S4's interleaved sequential execution semantics, downgrading `.sys` → `.gpu` preserves all control-flow waits (`Fire.wait` still checks `topk_done_flag = 1`), so the `.gpu` launch still has complete runs with the right outputs — the defect manifests as a `DataRace` (`¬ DRF`, `¬ Safe`, and static S5 `scopeConsistent = false`). Coupling `DistCrossFrontendEquiv` with `Safe` rejects the scope downgrade, while `tsLaunchNoWait` (`missingWait_not_distEquiv`) and `droppedPeerVals` (`wrongPayload_not_distEquiv`) refute raw `DistEquiv` and `DistCrossFrontendEquiv` directly.
