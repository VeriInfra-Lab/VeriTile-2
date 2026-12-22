# Multi-Rank Equivalence: Triton-Distributed D4 `moe_reduce_rs` ≡ TileScale `moe_reduce_rs` (K-M.17 / #196)

## Scope and status

- **Ticket:** K-M.17 (`#196`), Epic K-M (All-to-all MoE).
- **Compared frontends:**
  - **Triton-distributed D4** (`#187`): 14-actor full-mesh model ([Distributed.lean](../../dist/moe/moe_reduce_rs/Proofs/Distributed.lean)) and signed compiled host-call consumers ([ConsumerComposition.lean](../../dist/moe/moe_reduce_rs/Proofs/ConsumerComposition.lean): A2A full-mesh and Ring).
  - **TileScale `moe_reduce_rs`** (`#195` / `#196`): 6-actor real-valued S4 launch ([Proofs.lean](../../tilelang/moe/moe_reduce_rs_proof/Proofs.lean)) for the authored TileScale kernel ([moe_reduce_rs.py](../../tilelang/moe/moe_reduce_rs/moe_reduce_rs.py)) at API pin `71e71457`.
- **Equivalence judgments used:**
  - Signed V0.1 `VeriTile.Dist.DistEquiv` on all four shared physical output addresses `outAddr r col = ⟨.global r.val, "moe_out", col.val⟩` (`r, col : Fin 2`).
  - V2.2 `VeriTile.Equiv.DistCrossFrontendEquiv` (`VeriTile/Equiv/CrossFrontendSegments.lean`, `#247`) across distinct program-counter types (`Distributed.PC` vs `TileScale.MoeReduceRS.Proof.PC`).
- **Status:** UNSIGNED, evidence only. Zero `sorry`, zero `axiom`, zero `native_decide`, zero `open private`.

## Shared observable interface and explicit reduction order

1. **Shared physical output addresses (`sharedOutAddrs`):**
   `[outAddr 0 0, outAddr 0 1, outAddr 1 0, outAddr 1 1]`, where `D4.outAddr r col = TS.outAddr r col = ⟨.global r.val, "moe_out", col.val⟩` definitionally (`sharedOutAddr_eq_d4`).
2. **Explicit reduction order (`sharedRankOrder` + `TS.tsSlotOrder`):**
   - Intra-rank expert slots: `tsSlotOrder = .add (.input 0) (.input 1)` (slot `0` added before slot `1`).
   - Cross-rank reduce-scatter: `sharedRankOrder = TS.tsRankOrder = fun _ _ => .add (.input 0) (.input 1)` (rank `0` added before rank `1`).
   - Both frontends match signed S7 `VeriTile.Dist.reduceScatter` / `Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder` on every rank and column, and under BF16 representability premises match the exact software nearest-even BF16 tree (`tritonDist_tileScale_bf16_exact_agree`).

## Verified theorems

| File | Theorem | Summary | `#axiomsClean` | `#print_trust_assumptions` |
| --- | --- | --- | --- | --- |
| [Equiv.lean](Equiv.lean) | `tritonDist_equiv_tileScale_distEquiv` | Signed V0.1 `DistEquiv` between Triton-distributed D4 (14-actor full-mesh) and TileScale (6-actor) on all 4 `outAddr r col` cells, for arbitrary `reachD, reachTS : ShmemReach`, arbitrary `wD, wTS : CellWrites`, arbitrary `vals`, and any `SharedClearedFlags s₀`. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_equiv_tileScale_crossFrontend` | V2.2 `DistCrossFrontendEquiv` across `D4.PC` and `TS.PC` on `sharedOutAddrs`. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_tileScale_safe_crossFrontend` | Combined `Safe` (`SoundLaunch`, `DRF`, `¬ Fault`), `Completes`, `CanCompleteFromEveryPrefix`, static S5 `scopeConsistent`, `DistEquiv`, and `DistCrossFrontendEquiv`. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_tileScale_bf16_exact_agree` | Cell-for-cell agreement with exact software nearest-even BF16 tree under representability premises. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_compiled_a2a_agree_with_tileScale` | Bridges signed compiled D4 A2A (`reach = .global`, `N = 1`, FP16, `ConsumerComposition.hostLaunch true`) with TileScale (`reach = reachTS`, `N = 2`, BF16) on column `0`. | Pass | `none` |
| [Equiv.lean](Equiv.lean) | `tritonDist_compiled_ring_agree_with_tileScale` | Bridges signed compiled D4 Ring (`reach = .ownRank`, `N = 1`, FP16, `ConsumerComposition.hostLaunch false`) with TileScale on column `0`. | Pass | `d4_ring_signal_fence_cumulative` (A21), `d4_ring_signal_wait_acquire` (A22) |
| [Negative.lean](Negative.lean) | `scopeDowngrade_breaks_safe_crossFrontend` | Downgrading TileScale's cross-rank scope `sys → gpu` fails static S5 `scopeConsistent`, breaks `DRF`/`Safe`, and refutes safe cross-frontend equivalence. | Pass | `none` |
| [Negative.lean](Negative.lean) | `wrongChunk_not_distEquiv`, `wrongChunk_not_crossFrontendEquiv` | Swapping rank `0` and rank `1` chunks (`swappedVals`) breaks raw `DistEquiv` and `DistCrossFrontendEquiv`. | Pass | `none` |
| [Negative.lean](Negative.lean) | `missingWait_not_distEquiv`, `missingWait_not_crossFrontendEquiv` | Dropping `consWaitPeer` from TileScale (`tsLaunchNoWait`) admits a 30-step complete run reading rank `1`'s zeroed symmetric buffer slot, breaking raw `DistEquiv` and `DistCrossFrontendEquiv` directly. | Pass | `none` |
| [Negative.lean](Negative.lean) | `bf16_reductionOrder_separates` | Kernel-checked `((256 + 1) + 1) = 256 ≠ 258 = (256 + (1 + 1))` in software nearest-even BF16. | Pass | `none` |
| [Check.lean](Check.lean) | `check_tritonDist_equiv_tileScale_fixture`, `check_compiled_a2a_equiv_tileScale`, `check_compiled_ring_equiv_tileScale`, `check_equiv_negatives` | Zero-binder concrete witnesses on `fixtureVals` (`[[13, 19], [17, 21]]`), compiled nonzero fixture (`29`, `48`), and all four negative controls. | Pass | `none` (A21 + A22 on ring check) |

## Architectural differences and honest boundaries

1. **Actor topology and sync regions:**
   - **Triton-distributed D4 (14-actor full-mesh):** 8 producers (`prod r g s`, split by group `g : Fin 2`), 4 consumers (`cons r g`), and 2 separate reduce CTAs (`reduce r`), synchronized via `gemm_counter[r, g]`, `gemm_done_flag[r, g]`, `grid_flag[r, g]`, and K11 `k11_barrier[d, src]`.
   - **TileScale `moe_reduce_rs` (6-actor):** 4 producers (`tsProd r s`, `N_CHUNKS = 1`) and 2 fused consumer+reduce CTAs (`tsCons r`), synchronized via `gemm_counter[r]`, `gemm_done_flag[r]`, and explicit system-scope `symm_ready[dst, src]` release/acquire handshake (avoiding `T.barrier_blocks` under E-TS19).
   - Equivalence is stated on the shared physical outputs `moe_out[r, col]` (`sharedOutAddrs`), NOT on internal sync/scratchpad memory, which legitimately differs between the two implementations.
2. **Geometry, dtype, and reach differences on the compiled D4 bridges:**
   - The signed compiled D4 consumers (`ConsumerComposition`) operate at `N = 1`, FP16 cells, and output region `"output"` (`RingConsumerFoot.outAddr r 0`), with A2A fixed at `reach = .global` (plus host-side `torch.sum` modelled by `hostOutputMem true`) and Ring fixed at `reach = .ownRank` (writing `"output"` directly in-kernel).
   - TileScale operates at `N = 2`, BF16 cells, output region `"moe_out"` (`TS.outAddr r col`), and arbitrary `reachTS : ShmemReach` (`.global` or `.ownRank`). The compiled bridges compare real payload values (`fp16Val` vs `bf16RealVal`) on column `0` via `embedN1`.
3. **Adequacy-by-construction on `DistCrossFrontendEquiv`:**
   - Because TileScale front-end admission (`#1606`) landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented, and D4's 14-actor full-mesh launch is a hand-built abstract model, `tritonDistMoEFrontend.complete` and `tileScaleMoEFrontend.complete` are defined directly from their lowered `Dist.Launch`es, so `DistSegmentProjection.adequate` holds by construction of the adapter rather than proving an independent source-language operational semantics theorem.
4. **Inherited trust assumptions:**
   - `tritonDist_equiv_tileScale_distEquiv`, `tritonDist_equiv_tileScale_crossFrontend`, `tritonDist_tileScale_safe_crossFrontend`, and `tritonDist_compiled_a2a_agree_with_tileScale` all report `#print_trust_assumptions`: `none`.
   - `tritonDist_compiled_ring_agree_with_tileScale` transparently inherits the two signed D4 Ring assumptions A21 (`d4_ring_signal_fence_cumulative`) and A22 (`d4_ring_signal_wait_acquire`), pinned via `#guard_msgs`.
5. **Why `scopeDowngrade_breaks_safe_crossFrontend` uses `Safe` while `missingWait_not_distEquiv` breaks raw `DistEquiv`:**
   - Under S4's interleaved sequential execution semantics, downgrading `.sys` → `.gpu` preserves all control-flow waits (`Fire.wait` still checks `symm_ready = 1`), so the `.gpu` launch still has complete runs with the right outputs — the defect manifests as a `DataRace` (`¬ DRF`, `¬ Safe`, and static S5 `scopeConsistent = false`), not a wrong value on every run. Coupling `DistCrossFrontendEquiv` with `Safe` rejects the scope downgrade, while `tsLaunchNoWait` (`missingWait_not_distEquiv`) and `swappedVals` (`wrongChunk_not_distEquiv`) refute raw `DistEquiv` and `DistCrossFrontendEquiv` directly.
