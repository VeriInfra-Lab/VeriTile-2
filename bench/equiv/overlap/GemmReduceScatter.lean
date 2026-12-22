import bench.dist.tutorials.T08.Proofs.RingHandoff
import bench.dist.tutorials.T08.Proofs.RingHandoffN
import bench.equiv.gemm_rs_overlap.Negative
import bench.equiv.gemm_rs_overlap.Concrete
import bench.tilelang.overlap.gemm_reducescatter_proof.Correct
import VeriTile.Equiv.CrossFrontendSegments
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-S.6 (`#295`): Cross-Frontend Equivalence — Triton-Distributed T08 ≡ TileScale `gemm_reducescatter`

Establishes multi-rank cross-frontend equivalence between:
- **Triton-distributed T08** (`bench.dist.tutorials.T08.Proofs.RingHandoff` signed `N = 4` and
  `RingHandoffN` symbolic `N ≥ 2`, unmodified), and
- **TileScale `gemm_reducescatter`** (`bench.tilelang.overlap.gemm_reducescatter_proof.Correct`,
  unmodified two-phase `stage` → `job`, `after_scatter`, `shared_counter_scope`, plus a BF16-cell
  `Job` projection `tsReduceBF16Job` for V2.2 `DistCrossFrontendEquiv` on raw `MemCell`s).

## Main results
1. **Exact-real reduction-order agreement (`reductionOrders_agree_real`):**
   T08's clockwise right-associated `RingHandoffN.ringOrder hN r` and TileScale's counter-clockwise
   left-associated `AllReduceTritonDist.ringOrder N r` (T6 L187–196) both cover `Fin N` exactly
   once (`ringOrder_covers`), so they produce identical exact-real `gemmReduceScatter` outputs
   for arbitrary `N ≥ 2`, `K`, `A`, `B`, and every rank `r : Fin N`.
2. **Direct unmodified two-phase agreement (`t08_ringN_agrees_with_tileScale_twoPhase`,
   `t08_signed4_agrees_with_tileScale_twoPhase`):**
   From one single physical initial state `s` (zero region collision between T08 and TileScale!),
   unmodified T08 (`RingHandoffN.launch` / signed `N = 4` `RingHandoff.launch`) and unmodified
   TileScale two-phase `(stage N K w).launch` → `(job N w).launch` are both `Safe` and `Completes`,
   and agree on every rank `r : Fin N` against signed S7 `gemmReduceScatter`.
3. **Direct unmodified V0.1 `DistEquiv` (`t08_ringN_distEquiv_tileScale_job`,
   `t08_signed4_distEquiv_tileScale_job`):**
   On a single post-scatter physical state `s` with cleared T08 flags and untyped output sentinels,
   unmodified T08 (`RingHandoffN.launch` / signed `N = 4` `RingHandoff.launch`) and unmodified
   TileScale `(job N w).launch` satisfy signed V0.1 `DistEquiv` under `observeRS N` / `observeRS4`.
4. **Raw-`MemCell` V0.1 `DistEquiv` & V2.2 `DistCrossFrontendEquiv`
   (`t08_ringN_tileScale_distCrossFrontendEquiv`, `t08_signed4_tileScale_distCrossFrontendEquiv`):**
   Connects unmodified T08 (`RingHandoffN.launch` / signed `N = 4` `RingHandoff.launch`) with
   TileScale's BF16-cell reduction job `tsReduceBF16Job` on the identical declared output list
   `sharedRSOutAddrs N` / `sharedRSOutAddrs4`.
5. **Discriminating negative controls (each explicitly paired with the unmodified pair passing on
   the exact same state):**
   - `t08_noWait_breaks_equiv_same_state`: dropping `waitInEmit` on signed `N = 4` T08
     (`noWaitLaunch`) breaks `DRF`, `Safe`, unmodified `DistEquiv` (`observeRS4`), raw `DistEquiv`,
     and `DistCrossFrontendEquiv` on the exact same `sharedRSInit4` where unmodified passes.
   - `tileScale_truncatedReduce_breaks_equiv_same_state`: a `Safe`, `Completes` TileScale job
     omitting rank `0`'s partial product refutes raw `DistEquiv` and `DistCrossFrontendEquiv`
     against unmodified `RingHandoffN.launch` on the exact same state where unmodified passes.
   - `tileScale_preScatter_stale_breaks_equiv`: running unmodified `(job 4 w).launch` without
     Phase 1 `stage` reads stale `-7` slots (`-28 ≠ 98`), refuting `DistEquiv` against signed `N = 4`
     T08 on `sharedRSInit4PreScatter` (whereas completing Phase 1 `stage` first makes `job 4 w` pass!).
   - `tileScale_sharedCounter_scope_negative`: T4's `gpu`/`release` shared counter fails S5
     `scopeConsistent .ownRank` (`Correct.shared_counter_scope`).
   - `bf16_t08_vs_tilescale_order_separates`: kernel-checked proof (`decide +kernel`) that T08's
     `RingHandoff.ringOrder 0` and TileScale's `AllReduceTritonDist.ringOrder 4 0` produce distinct
     software nearest-even BF16 values (`258 ≠ 256`) on `[0, 256, 1, 1]`.

## Honest boundaries
- Adequacy-by-construction on `DistCrossFrontendEquiv`.
- Theorems invoking signed T08 `ring_implements_all` / `ringN_implements_all` transparently carry
  signed A24 (`t08_ring_wait_acquire (semantic source)`), pinned via `#guard_msgs`; TileScale-side
  and BF16-separation theorems carry `none`.
- Inherits T08's producer-cut boundary (precomputed `gemmVals`) and TileScale K-S.5's explicit
  two-phase bulk boundary (`stage` completes before `job`), exact real arithmetic, single call,
  UNSIGNED. GPU (`ks-xfe-gemm-rs-t08-001` #2354 with `ks-gemm-rs-002` #2391): the two-phase
  control and `overlapped/exact` pairs agreed bit for bit; the upstream overlapped kernel gave
  wrong outputs (`ks-gemm-rs-004` #2492), a #1709 candidate, not confirmed.
-/

namespace VeriTile.Bench.Equiv.Overlap.GemmReduceScatter

open VeriTile VeriTile.Triton VeriTile.Triton.FP VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Bench.T06.HostShard.Stream.Sweep
open VeriTile.Bench.T08
open VeriTile.Bench.Equiv.GemmRsOverlap
open VeriTile.Bench.TileScale.GemmReduceScatter
open scoped BigOperators

open Classical
noncomputable section

/-! ## 1. Input embeddings, real reduction-order agreement, and cell decoders -/

/-- Embed a single-column RHS tensor `B : RankTensor N (TileIndex [K, 1])` into T08's two-column
RHS tensor `RankTensor N (TileIndex [K, 2])` (both columns carry `B`). -/
def embedB1 {N K : Nat} (B : RankTensor N (TileIndex [K, 1])) :
    RankTensor N (TileIndex [K, 2]) :=
  fun p idx => B p (idx.1, 0, PUnit.unit)

/-- T08 symbolic-`N` precomputed GEMM values matching `(A, embedB1 B)`. -/
def gemmValsN {N K : Nat} (A : RankTensor N (TileIndex [N * 1, K]))
    (B : RankTensor N (TileIndex [K, 1])) : Fin N → Fin N → Bool → ℝ :=
  fun p s q => gemm (A p) (embedB1 B p)
    (finProdFinEquiv (s, ⟨0, by decide⟩), RingHandoffN.colFin q, PUnit.unit)

/-- T08 signed `N = 4` precomputed GEMM values matching `(A, embedB1 B)`. -/
def gemmVals4 {K : Nat} (A : RankTensor 4 (TileIndex [4 * 1, K]))
    (B : RankTensor 4 (TileIndex [K, 1])) : Fin 4 → Fin 4 → Bool → ℝ :=
  fun p s q => gemm (A p) (embedB1 B p)
    (finProdFinEquiv (s, ⟨0, by decide⟩), RingHandoff.colFin q, PUnit.unit)

/-- Exact-real reduction-order agreement: T08's clockwise right-associated `RingHandoffN.ringOrder`
and TileScale's counter-clockwise left-associated `AllReduceTritonDist.ringOrder` produce the exact
same real-valued `gemmReduceScatter` output for arbitrary `N ≥ 2`, `K`, `A`, `B`, and rank `r`. -/
theorem reductionOrders_agree_real {N K : Nat} (hN : 2 ≤ N)
    (A : RankTensor N (TileIndex [N * 1, K])) (B : RankTensor N (TileIndex [K, 1])) (r : Fin N) :
    gemmReduceScatter (fun r' _ => RingHandoffN.ringOrder hN r') A (embedB1 B) r (0, 0, PUnit.unit) =
      gemmReduceScatter (fun r' _ => ringOrder N r') A B r (0, 0, PUnit.unit) ∧
    gemmReduceScatter (fun r' _ => ringOrder N r') A B r (0, 0, PUnit.unit) =
      ∑ p : Fin N, ∑ k : Fin K,
        A p (finProdFinEquiv (r, (0 : Fin 1)), k, PUnit.unit) * B p (k, 0, PUnit.unit) := by
  have hT08 := gemmReduceScatter_eq_sum_of_covers (fun r' _ => RingHandoffN.ringOrder hN r')
    A (embedB1 B) r 0 0 (RingHandoffN.ringOrder_covers hN r)
  have hTS := gemmReduceScatter_eq_sum_of_covers (fun r' _ => ringOrder N r')
    A B r 0 0 (ringOrder_covers N r)
  refine ⟨hT08.trans hTS.symm, hTS⟩

/-- Exact-real reduction-order agreement for signed `N = 4` (`RingHandoff.ringOrder` vs
TileScale `ringOrder 4`). -/
theorem reductionOrders_agree_real_4 {K : Nat}
    (A : RankTensor 4 (TileIndex [4 * 1, K])) (B : RankTensor 4 (TileIndex [K, 1])) (r : Fin 4) :
    gemmReduceScatter (fun r' _ => RingHandoff.ringOrder r') A (embedB1 B) r (0, 0, PUnit.unit) =
      gemmReduceScatter (fun r' _ => ringOrder 4 r') A B r (0, 0, PUnit.unit) ∧
    gemmReduceScatter (fun r' _ => ringOrder 4 r') A B r (0, 0, PUnit.unit) =
      ∑ p : Fin 4, ∑ k : Fin K,
        A p (finProdFinEquiv (r, (0 : Fin 1)), k, PUnit.unit) * B p (k, 0, PUnit.unit) := by
  have hT08 := gemmReduceScatter_eq_sum_of_covers (fun r' _ => RingHandoff.ringOrder r')
    A (embedB1 B) r 0 0 (RingHandoff.ringOrder_covers r)
  have hTS := gemmReduceScatter_eq_sum_of_covers (fun r' _ => ringOrder 4 r')
    A B r 0 0 (ringOrder_covers 4 r)
  refine ⟨hT08.trans hTS.symm, hTS⟩

/-- Decode a `.bf16` cell to `Option ℝ` (absent/ill-typed stays `none`). -/
def decodeBF16Cell (c : MemCell) : Option ℝ :=
  (c.readAs .bf16).join

/-- Decode a `.real` cell to `Option ℝ` (absent/ill-typed stays `none`). -/
def decodeRealCell (c : MemCell) : Option ℝ :=
  (c.readAs .real).join

@[simp] theorem decodeBF16Cell_of (x : ℝ) : decodeBF16Cell (.of .bf16 (some x)) = some x := rfl
@[simp] theorem decodeRealCell_of (x : ℝ) : decodeRealCell (.real x) = some x := rfl

/-! ## 2. Direct unmodified two-phase agreement (`T08` ↔ TileScale `stage` → `job`) -/

/-- **Direct Unmodified Two-Phase Equivalence (arbitrary `N ≥ 2`, `K`):**
From any single physical state `s` satisfying T08's `ClearedRingFlags N s`, `RingK21Env N s`, and
TileScale's `initialData A B s`, BOTH unmodified T08 (`RingHandoffN.launch hN w (gemmValsN A B)`)
and unmodified TileScale two-phase (`stage N K w` → `job N w`) are `Safe` and `Completes`, and
every completed T08 run `fT08` and every completed TileScale two-phase run `mid → fTS` decode to
the exact same signed S7 `gemmReduceScatter` value on every rank `r : Fin N`. -/
theorem t08_ringN_agrees_with_tileScale_twoPhase {N K : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (A : RankTensor N (TileIndex [N * 1, K])) (B : RankTensor N (TileIndex [K, 1]))
    (s : DistState)
    (hClr : RingHandoffN.ClearedRingFlags N s) (hEnv : RingHandoffN.RingK21Env N s)
    (hData : initialData A B s)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let lT08 := RingHandoffN.launch hN w (gemmValsN A B)
    let lStg := (stage N K w).launch
    let lJob := (job N w).launch
    Safe lT08 s ∧
    Completes lT08 s ∧
    Safe lStg s ∧
    Completes lStg s ∧
    (∀ schedT fT sched1 mid,
      Run lT08 (lT08.initial s) schedT fT → Complete fT →
      Run lStg (lStg.initial s) sched1 mid → Complete mid →
      Safe lJob mid.mem ∧ Completes lJob mid.mem ∧
      ∀ sched2 fS,
        Run lJob (lJob.initial mid.mem) sched2 fS → Complete fS →
        ∀ r : Fin N,
          decodeBF16Cell (fT.mem.cell (RingHandoffN.outAddr r Bool.false)) =
            decodeRealCell (fS.mem.cell (out r)) ∧
          decodeRealCell (fS.mem.cell (out r)) =
            some (gemmReduceScatter (fun r' _ => ringOrder N r') A B r (0, 0, PUnit.unit))) := by
  intro lT08 lStg lJob
  obtain ⟨hSafeT, _⟩ := RingHandoffN.ringN_implements_all (hN := hN) (w := w)
    (vals := gemmValsN A B) hClr hEnv hA24
  have hCompT := RingHandoffN.ringN_completes (hN := hN) (w := w)
    (vals := gemmValsN A B) hClr hEnv hA24
  obtain ⟨hComp1, hSafe1, hPost1⟩ := two_phase w A B s hData
  refine ⟨hSafeT, hCompT, hSafe1, hComp1, ?_⟩
  intro schedT fT sched1 mid hRT hDT hR1 hD1
  obtain ⟨⟨hSafe2, hPost2⟩, hComp2⟩ := hPost1 sched1 mid hR1 hD1
  refine ⟨hSafe2, hComp2, fun sched2 fS hR2 hD2 r => ?_⟩
  have hT := (RingHandoffN.ringN_gemm_reduce_scatter hN w A (embedB1 B) s hClr hEnv hRT hDT).1 r Bool.false
  have hS := hPost2 sched2 fS hR2 hD2 r
  have hOrd := (reductionOrders_agree_real hN A B r).1
  rw [hT.1, hS, decodeBF16Cell_of, decodeRealCell_of]
  change some (gemmReduceScatter (fun r' _ => RingHandoffN.ringOrder hN r') A (embedB1 B) r (0, 0, PUnit.unit)) = _ ∧ _
  rw [hOrd]
  exact ⟨rfl, rfl⟩

/-- **Direct Unmodified Two-Phase Equivalence (signed `N = 4` D-row `RingHandoff.launch` ↔
TileScale `stage 4 K w` → `job 4 w`):** -/
theorem t08_signed4_agrees_with_tileScale_twoPhase {K : Nat} (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, K])) (B : RankTensor 4 (TileIndex [K, 1]))
    (s : DistState)
    (hClr : RingHandoff.ClearedRingFlags s) (hEnv : RingHandoff.RingK21Env s)
    (hData : initialData A B s)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let lT08 := RingHandoff.launch w (gemmVals4 A B)
    let lStg := (stage 4 K w).launch
    let lJob := (job 4 w).launch
    Safe lT08 s ∧
    Completes lT08 s ∧
    Safe lStg s ∧
    Completes lStg s ∧
    (∀ schedT fT sched1 mid,
      Run lT08 (lT08.initial s) schedT fT → Complete fT →
      Run lStg (lStg.initial s) sched1 mid → Complete mid →
      Safe lJob mid.mem ∧ Completes lJob mid.mem ∧
      ∀ sched2 fS,
        Run lJob (lJob.initial mid.mem) sched2 fS → Complete fS →
        ∀ r : Fin 4,
          decodeBF16Cell (fT.mem.cell (RingHandoff.outAddr r Bool.false)) =
            decodeRealCell (fS.mem.cell (out r)) ∧
          decodeRealCell (fS.mem.cell (out r)) =
            some (gemmReduceScatter (fun r' _ => ringOrder 4 r') A B r (0, 0, PUnit.unit))) := by
  intro lT08 lStg lJob
  obtain ⟨hSafeT, _⟩ := RingHandoff.ring_implements_all (w := w)
    (vals := gemmVals4 A B) hClr hEnv hA24
  have hCompT := RingHandoff.ring_completes (w := w) (vals := gemmVals4 A B) hClr hEnv hA24
  obtain ⟨hComp1, hSafe1, hPost1⟩ := two_phase w A B s hData
  refine ⟨hSafeT, hCompT, hSafe1, hComp1, ?_⟩
  intro schedT fT sched1 mid hRT hDT hR1 hD1
  obtain ⟨⟨hSafe2, hPost2⟩, hComp2⟩ := hPost1 sched1 mid hR1 hD1
  refine ⟨hSafe2, hComp2, fun sched2 fS hR2 hD2 r => ?_⟩
  have hT := (RingHandoff.ring_gemm_reduce_scatter w A (embedB1 B) s hClr hEnv hRT hDT).1 r Bool.false
  have hS := hPost2 sched2 fS hR2 hD2 r
  have hOrd := (reductionOrders_agree_real_4 A B r).1
  rw [hT.1, hS, decodeBF16Cell_of, decodeRealCell_of]
  change some (gemmReduceScatter (fun r' _ => RingHandoff.ringOrder r') A (embedB1 B) r (0, 0, PUnit.unit)) = _ ∧ _
  rw [hOrd]
  exact ⟨rfl, rfl⟩

/-! ## 3. Direct unmodified V0.1 `DistEquiv` (`T08` ↔ unmodified TileScale `(job N w).launch`) -/

/-- Tagged real observer for unmodified symbolic-`N` T08 (`outAddr r false` `.bf16`) vs
unmodified TileScale `(job N w).launch` (`out r` `.real`). When initial `"out"` is non-`.bf16`,
`observeRS N` reads T08's output after T08 runs and TileScale's output after TileScale runs,
keeping unwritten/sentinel cells `none`. -/
def observeRS (N : Nat) (m : Addr → MemCell) (r : Fin N) : Option ℝ :=
  match decodeBF16Cell (m (RingHandoffN.outAddr r Bool.false)) with
  | some x => some x
  | none => decodeRealCell (m (out r))

/-- Tagged real observer for unmodified signed `N = 4` T08 (`RingHandoff.outAddr r false` `.bf16`)
vs unmodified TileScale `(job 4 w).launch` (`out r` `.real`). -/
def observeRS4 (m : Addr → MemCell) (r : Fin 4) : Option ℝ :=
  match decodeBF16Cell (m (RingHandoff.outAddr r Bool.false)) with
  | some x => some x
  | none => decodeRealCell (m (out r))

/-- **Direct Unmodified V0.1 `DistEquiv` (symbolic `N ≥ 2`):**
On any single physical state `s` with cleared T08 flags, K21 env, post-scatter `slot r q`, and
non-`.bf16` initial `outAddr r false`, the **100% unmodified** launches
`RingHandoffN.launch hN w (gemmValsN A B)` and `(job N w).launch` are both `Safe` and `Completes`
and satisfy signed V0.1 `DistEquiv` under `observeRS N`. -/
theorem t08_ringN_distEquiv_tileScale_job {N K : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (A : RankTensor N (TileIndex [N * 1, K])) (B : RankTensor N (TileIndex [K, 1]))
    (s : DistState)
    (hClr : RingHandoffN.ClearedRingFlags N s) (hEnv : RingHandoffN.RingK21Env N s)
    (hSlots : ∀ r q : Fin N, s.cell (slot r q) = MemCell.real (partialProduct A B r q))
    (hOutInit : ∀ r : Fin N, decodeBF16Cell (s.cell (RingHandoffN.outAddr r Bool.false)) = none)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let lT08 := RingHandoffN.launch hN w (gemmValsN A B)
    let lTS := (job N w).launch
    Safe lT08 s ∧ Safe lTS s ∧ Completes lT08 s ∧ Completes lTS s ∧
    DistEquiv lT08 lTS s (observeRS N) := by
  intro lT08 lTS
  obtain ⟨hSafeT, _⟩ := RingHandoffN.ringN_implements_all (hN := hN) (w := w)
    (vals := gemmValsN A B) hClr hEnv hA24
  have hCompT := RingHandoffN.ringN_completes (hN := hN) (w := w)
    (vals := gemmValsN A B) hClr hEnv hA24
  obtain ⟨⟨hSafeS, hPostS⟩, hCompS⟩ := after_scatter w A B s hSlots
  have hObsT : ∀ sched f, Run lT08 (lT08.initial s) sched f → Complete f →
      observeRS N f.mem.cell = fun r =>
        some (gemmReduceScatter (fun r' _ => ringOrder N r') A B r (0, 0, PUnit.unit)) := by
    intro sched f hR hD
    funext r
    have hT := (RingHandoffN.ringN_gemm_reduce_scatter hN w A (embedB1 B) s hClr hEnv hR hD).1 r Bool.false
    unfold observeRS
    rw [hT.1, decodeBF16Cell_of]
    change some (gemmReduceScatter (fun r' _ => RingHandoffN.ringOrder hN r') A (embedB1 B) r (0, 0, PUnit.unit)) = _
    rw [(reductionOrders_agree_real hN A B r).1]
  have hObsS : ∀ sched f, Run lTS (lTS.initial s) sched f → Complete f →
      observeRS N f.mem.cell = fun r =>
        some (gemmReduceScatter (fun r' _ => ringOrder N r') A B r (0, 0, PUnit.unit)) := by
    intro sched f hR hD
    have hRef := (independent w N).refines s
    have hFrame := (hRef.2.2 sched f hR).1
    funext r
    have hNotWritten : ∀ a ∈ (job N w).lanes, RingHandoffN.outAddr r Bool.false ∉ (job N w).writes a := by
      rintro a _ ⟨r', _, hEq⟩
      have hReg := congrArg Addr.region hEq
      exact (by decide : RingHandoffN.outReg ≠ ⟨"result"⟩) hReg
    have hOutUntouched : f.mem.cell (RingHandoffN.outAddr r Bool.false) =
        s.cell (RingHandoffN.outAddr r Bool.false) :=
      hFrame (RingHandoffN.outAddr r Bool.false) hNotWritten
    have hS := hPostS sched f hR hD r
    unfold observeRS
    rw [hOutUntouched, hOutInit r, hS, decodeRealCell_of]
  have hEquiv : DistEquiv lT08 lTS s (observeRS N) := by
    obtain ⟨sT0, fT0, rT0, cT0, _⟩ := hCompT
    obtain ⟨sS0, fS0, rS0, cS0, _⟩ := hCompS
    intro obsOut
    constructor
    · rintro ⟨sT, fT, hRT, hDT, rfl⟩
      exact ⟨sS0, fS0, rS0, cS0, (hObsS sS0 fS0 rS0 cS0).trans (hObsT sT fT hRT hDT).symm⟩
    · rintro ⟨sS, fS, hRS, hDS, rfl⟩
      exact ⟨sT0, fT0, rT0, cT0, (hObsT sT0 fT0 rT0 cT0).trans (hObsS sS fS hRS hDS).symm⟩
  exact ⟨hSafeT, hSafeS, hCompT, hCompS, hEquiv⟩

/-- **Direct Unmodified V0.1 `DistEquiv` (signed `N = 4` D-row `RingHandoff.launch` ↔
unmodified TileScale `(job 4 w).launch`):** -/
theorem t08_signed4_distEquiv_tileScale_job {K : Nat} (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, K])) (B : RankTensor 4 (TileIndex [K, 1]))
    (s : DistState)
    (hClr : RingHandoff.ClearedRingFlags s) (hEnv : RingHandoff.RingK21Env s)
    (hSlots : ∀ r q : Fin 4, s.cell (slot r q) = MemCell.real (partialProduct A B r q))
    (hOutInit : ∀ r : Fin 4, decodeBF16Cell (s.cell (RingHandoff.outAddr r Bool.false)) = none)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let lT08 := RingHandoff.launch w (gemmVals4 A B)
    let lTS := (job 4 w).launch
    Safe lT08 s ∧ Safe lTS s ∧ Completes lT08 s ∧ Completes lTS s ∧
    DistEquiv lT08 lTS s observeRS4 := by
  intro lT08 lTS
  obtain ⟨hSafeT, _⟩ := RingHandoff.ring_implements_all (w := w) (vals := gemmVals4 A B) hClr hEnv hA24
  have hCompT := RingHandoff.ring_completes (w := w) (vals := gemmVals4 A B) hClr hEnv hA24
  obtain ⟨⟨hSafeS, hPostS⟩, hCompS⟩ := after_scatter w A B s hSlots
  have hObsT : ∀ sched f, Run lT08 (lT08.initial s) sched f → Complete f →
      observeRS4 f.mem.cell = fun r =>
        some (gemmReduceScatter (fun r' _ => ringOrder 4 r') A B r (0, 0, PUnit.unit)) := by
    intro sched f hR hD
    funext r
    have hT := (RingHandoff.ring_gemm_reduce_scatter w A (embedB1 B) s hClr hEnv hR hD).1 r Bool.false
    unfold observeRS4
    rw [hT.1, decodeBF16Cell_of]
    change some (gemmReduceScatter (fun r' _ => RingHandoff.ringOrder r') A (embedB1 B) r (0, 0, PUnit.unit)) = _
    rw [(reductionOrders_agree_real_4 A B r).1]
  have hObsS : ∀ sched f, Run lTS (lTS.initial s) sched f → Complete f →
      observeRS4 f.mem.cell = fun r =>
        some (gemmReduceScatter (fun r' _ => ringOrder 4 r') A B r (0, 0, PUnit.unit)) := by
    intro sched f hR hD
    have hRef := (independent w 4).refines s
    have hFrame := (hRef.2.2 sched f hR).1
    funext r
    have hNotWritten : ∀ a ∈ (job 4 w).lanes, RingHandoff.outAddr r Bool.false ∉ (job 4 w).writes a := by
      rintro a _ ⟨r', _, hEq⟩
      have hReg := congrArg Addr.region hEq
      exact (by decide : RingHandoff.outReg ≠ ⟨"result"⟩) hReg
    have hOutUntouched : f.mem.cell (RingHandoff.outAddr r Bool.false) =
        s.cell (RingHandoff.outAddr r Bool.false) :=
      hFrame (RingHandoff.outAddr r Bool.false) hNotWritten
    have hS := hPostS sched f hR hD r
    unfold observeRS4
    rw [hOutUntouched, hOutInit r, hS, decodeRealCell_of]
  have hEquiv : DistEquiv lT08 lTS s observeRS4 := by
    obtain ⟨sT0, fT0, rT0, cT0, _⟩ := hCompT
    obtain ⟨sS0, fS0, rS0, cS0, _⟩ := hCompS
    intro obsOut
    constructor
    · rintro ⟨sT, fT, hRT, hDT, rfl⟩
      exact ⟨sS0, fS0, rS0, cS0, (hObsS sS0 fS0 rS0 cS0).trans (hObsT sT fT hRT hDT).symm⟩
    · rintro ⟨sS, fS, hRS, hDS, rfl⟩
      exact ⟨sT0, fT0, rT0, cT0, (hObsT sT0 fT0 rT0 cT0).trans (hObsS sS fS hRS hDS).symm⟩
  exact ⟨hSafeT, hSafeS, hCompT, hCompS, hEquiv⟩

/-! ## 4. Raw-`MemCell` V0.1 `DistEquiv` and V2.2 `DistCrossFrontendEquiv` (zero `open private`) -/

/-- Self-contained sweep invariant for any `Independent j` (avoids any `open private`). -/
private structure LocalSweepInv (j : Job) (m : DistState) (s : Config Unit) : Prop where
  pc : ∀ a, s.pc a = none ∨ a ∈ j.lanes ∧ s.pc a = some (.ready ())
  empty : s.pending = []
  log : ∀ o ∈ s.history, ∃ a ∈ j.lanes, o = .segment a (j.reads a) (j.writes a)

private theorem localSweep_start (j : Job) (m : DistState) :
    LocalSweepInv j m (j.launch.initial m) := by
  refine ⟨fun a => ?_, rfl, by simp [Launch.initial]⟩
  by_cases ha : a ∈ j.lanes <;> simp [Launch.initial, Job.launch, ha]

private theorem localSweep_step {j : Job} {m : DistState} {s t : Config Unit} {c : Choice}
    (inv : LocalSweepInv j m s) (st : step j.launch s c t) : LocalSweepInv j m t := by
  cases st with
  | @fire a _ _ _ _ _ here =>
    rcases inv.pc a with off | ⟨_, on⟩
    · rw [off] at here; cases here
    · rw [on] at here; cases here
  | deliver out => simp [inv.empty] at out
  | @segment a pc seg mem here code _ _ success =>
    have ha : a ∈ j.lanes := by
      rcases inv.pc a with off | ⟨live, _⟩
      · rw [off] at here; cases here
      · exact live
    subst seg
    refine ⟨fun b => ?_, inv.empty, fun o seen => ?_⟩
    · by_cases eq : b = a
      · subst eq; left; simp [Next.cursor, Job.launch]
      · simpa only [Function.update_of_ne eq] using inv.pc b
    · rcases List.mem_append.mp seen with prev | last
      · exact inv.log o prev
      · exact ⟨a, ha, List.mem_singleton.mp last⟩

private theorem localSweep_reachable {j : Job} {m cs f}
    (run : Run j.launch (j.launch.initial m) cs f) : LocalSweepInv j m f := by
  have hStart := localSweep_start j m
  generalize hEq : j.launch.initial m = s at run hStart
  clear hEq
  induction run with
  | nil => exact hStart
  | cons st _ ih => exact ih (localSweep_step hStart st)

private theorem localSweep_noFault {j : Job} (ind : Independent j) (m : DistState)
    (cs : Schedule) (f : Config Unit) (run : Run j.launch (j.launch.initial m) cs f) :
    ¬ Fault j.launch f := by
  obtain ⟨pc, empty, log⟩ := localSweep_reachable run
  rintro (⟨a, cur, here, stuck, _⟩ | ⟨o, mem, _⟩)
  · rcases pc a with off | ⟨ha, ready⟩
    · rw [off] at here; cases here
    have tr : f.trace = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro x hit
      obtain ⟨o, seen, ev⟩ := List.mem_filterMap.mp hit
      obtain ⟨b, _, rfl⟩ := log o seen
      cases ev
    apply stuck
    let mem' : DistState := { f.mem with
      cell := fun p => if p ∈ j.writes a then (j.eval a f.mem).cell p else f.mem.cell p }
    refine ⟨{ f with
      mem := mem'
      history := f.history ++ [.segment a (j.reads a) (j.writes a)]
      pc := Function.update f.pc a none },
      step.segment (seg := part a (j.reads a) (j.writes a) (j.eval a))
        (mem := mem') ready rfl rfl ?_ rfl⟩
    intro p hit
    exact ⟨ind.access a ha p hit, by simp [tr, InFlight, Transfer.pending]⟩
  · simp [empty] at mem

private theorem localSweep_sound {j : Job} {n : Nat} (ind : Independent j)
    (ranks : j.lanes = (List.finRange n).map lane)
    (output : ∀ a p, p ∈ j.writes a →
      a ∈ j.lanes ∧ ∃ r name offset, p = ⟨.global r, name, offset⟩) :
    SoundLaunch j.launch where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := by
    intro a _
    change (part a (j.reads a) (j.writes a) (j.eval a)).FootprintSound
    by_cases ha : a ∈ j.lanes
    · have hlan := ha
      rw [ranks] at ha
      obtain ⟨r, _, rfl⟩ := List.mem_map.mp ha
      apply part_sound
      · intro p hp
        obtain ⟨_, _, _, rfl⟩ := (output _ p hp).2
        exact ViewName.visible_global ..
      · exact ind.depends _ hlan
    · have hw : j.writes a = ∅ := Set.eq_empty_of_forall_notMem fun p hp => ha (output a p hp).1
      rw [hw]
      have idRun : ∀ s, (part a (j.reads a) ∅ (j.eval a)).run s = some s := fun s => by simp [part]
      refine ⟨fun s t h _ _ => by rw [idRun] at h; cases h; rfl,
        fun s t h => by rw [idRun] at h; cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩,
        fun s t _ hl => ⟨rfl, rfl, fun u h => by rw [idRun] at h; cases h; exact ⟨t, idRun t, fun _ h => h.elim, hl⟩⟩⟩
  pidLength := by
    intro a c h e
    simp only [Job.launch, ranks] at h
    split at h
    · rename_i hmem
      obtain ⟨r, _, rfl⟩ := List.mem_map.mp hmem
      cases e; rfl
    · cases h
  groups := by intro a pc s h t k eq; cases eq
  nestedPath := by
    intro s cs f run x hx y hy a px py
    obtain ⟨_, _, log⟩ := localSweep_reachable run
    obtain ⟨b, hb, rfl⟩ := log x hx
    obtain ⟨d, _, rfl⟩ := log y hy
    rw [ranks] at hb
    obtain ⟨r, _, rfl⟩ := List.mem_map.mp hb
    simp only [Occurrence.program?, Option.some.injEq] at px py
    subst a d; exact Or.inl rfl
  uniqueThreadPath := by
    intro s cs f run x hx y hy c g t h
    obtain ⟨_, _, log⟩ := localSweep_reachable run
    obtain ⟨b, hb, rfl⟩ := log x hx
    rw [ranks] at hb
    obtain ⟨r, _, rfl⟩ := List.mem_map.mp hb
    cases h
  rosters := by
    apply Launch.BarrierFree.rosters
    rintro x ⟨a, pc, s, h, t, k, e, _⟩
    cases e

/-- TileScale reduction job writing `.of .bf16 (some (TileScale.GemmReduceScatter.reduce r m))`
to the shared output address `RingHandoffN.outAddr r false = ⟨.global r.val, "out", 0⟩`
(same `slot`, `lane`, and T6 L187–196 `ringOrder` reduction as `TileScale.GemmReduceScatter.job`).
When `truncateRank0 = true`, omits rank `0`'s partial product (discriminating negative control). -/
def tsReduceBF16Val (n : Nat) (truncateRank0 : Bool) (r : Fin n) (m : DistState) : MemCell :=
  MemCell.of .bf16 (some (if truncateRank0 then
    TileScale.GemmReduceScatter.reduce r m -
      scalar (m.cell (slot r ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt⟩))
  else TileScale.GemmReduceScatter.reduce r m))

def tsReduceBF16Job (n : Nat) (w : CellWrites) (truncateRank0 : Bool := Bool.false) : Job where
  lanes := (List.finRange n).map lane
  reads a := {p | ∃ r q : Fin n, a = lane r ∧ p = slot r q}
  writes a := {p | ∃ r : Fin n, a = lane r ∧ p = RingHandoffN.outAddr r Bool.false}
  eval a m := { m with cell := fun _ =>
    if h : a.rankOf < n then tsReduceBF16Val n truncateRank0 ⟨a.rankOf, h⟩ m else 0 }
  cells := w

theorem tsReduceBF16Job_eval (n : Nat) (w : CellWrites) (trunc : Bool) (r : Fin n) (m : DistState) :
    ((tsReduceBF16Job n w trunc).eval (lane r) m).cell (RingHandoffN.outAddr r Bool.false) =
      MemCell.of .bf16 (some (if trunc then
        TileScale.GemmReduceScatter.reduce r m -
          scalar (m.cell (slot r ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt⟩))
      else TileScale.GemmReduceScatter.reduce r m)) := by
  simp only [tsReduceBF16Job, tsReduceBF16Val, lane, Agent.rankOf, dif_pos r.isLt]

theorem tsReduceBF16Job_independent (n : Nat) (w : CellWrites) (trunc : Bool) :
    Independent (tsReduceBF16Job n w trunc) where
  access := by
    rintro a _ p (⟨r, q, _, rfl⟩ | ⟨r, _, rfl⟩) <;> exact ⟨trivial, Or.inr rfl⟩
  inputs := by
    rintro a _ b _ p ⟨r, q, _, rfl⟩ ⟨s, _, he⟩
    have ne := congrArg Addr.region he
    exact (by decide : (⟨"scattered"⟩ : RegionName) ≠ RingHandoffN.outReg) ne
  unique := by
    rintro a _ b _ p ⟨r, rfl, rfl⟩ ⟨s, rfl, he⟩
    have eq : r = s := Fin.ext (Space.global.inj (congrArg Addr.space he))
    subst s; rfl
  depends := by
    rintro a _ s t h p ⟨r, rfl, rfl⟩
    rw [tsReduceBF16Job_eval, tsReduceBF16Job_eval]
    have slots : (fun q => scalar (s.cell (slot r q))) = (fun q => scalar (t.cell (slot r q))) := by
      funext q; rw [h _ ⟨r, q, rfl, rfl⟩]
    have h0 : s.cell (slot r ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt⟩) =
        t.cell (slot r ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt⟩) :=
      h _ ⟨r, ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt⟩, rfl, rfl⟩
    simp only [TileScale.GemmReduceScatter.reduce, slots, h0]

/-- All-schedule safety, completion, and postcondition for `tsReduceBF16Job` (`#print_trust_assumptions: none`). -/
theorem tsReduceBF16Job_correct {N K : Nat} (w : CellWrites) (trunc : Bool)
    (A : RankTensor N (TileIndex [N * 1, K])) (B : RankTensor N (TileIndex [K, 1]))
    (s : DistState)
    (hSlots : ∀ r q : Fin N, s.cell (slot r q) = MemCell.real (partialProduct A B r q)) :
    ImplementsAll (tsReduceBF16Job N w trunc).launch s (fun f =>
      ∀ r : Fin N, f.mem.cell (RingHandoffN.outAddr r Bool.false) =
        .of .bf16 (some (if trunc then
          gemmReduceScatter (fun r' _ => ringOrder N r') A B r (0, 0, PUnit.unit) -
            partialProduct A B r ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt⟩
        else gemmReduceScatter (fun r' _ => ringOrder N r') A B r (0, 0, PUnit.unit)))) ∧
    Completes (tsReduceBF16Job N w trunc).launch s := by
  have ind := tsReduceBF16Job_independent N w trunc
  have hSound : SoundLaunch (tsReduceBF16Job N w trunc).launch := by
    apply localSweep_sound (n := N) ind rfl
    rintro a p ⟨r, rfl, rfl⟩
    exact ⟨List.mem_map.mpr ⟨r, by simp, rfl⟩, r.val, RingHandoffN.outReg, 0, rfl⟩
  obtain ⟨drf, ⟨cs, f, run, done⟩, res⟩ := ind.refines s
  refine ⟨⟨⟨hSound, drf, localSweep_noFault ind s⟩, ?_⟩, ⟨cs, f, run, done, drf cs f run⟩⟩
  intro sched final hr hc r
  rw [(res sched final hr).2 hc]
  change (tsReduceBF16Job N w trunc).result s (RingHandoffN.outAddr r Bool.false) = _
  have hLane : lane r ∈ (tsReduceBF16Job N w trunc).lanes := List.mem_map.mpr ⟨r, by simp, rfl⟩
  have write : RingHandoffN.outAddr r Bool.false ∈ (tsReduceBF16Job N w trunc).writes (lane r) :=
    ⟨r, rfl, rfl⟩
  have owned : ∃ a ∈ (tsReduceBF16Job N w trunc).lanes,
      RingHandoffN.outAddr r Bool.false ∈ (tsReduceBF16Job N w trunc).writes a :=
    ⟨_, hLane, write⟩
  have actor := ind.unique _ owned.choose_spec.1 _ hLane _ owned.choose_spec.2 write
  rw [Job.result, dif_pos owned, actor, tsReduceBF16Job_eval]
  have hRed : TileScale.GemmReduceScatter.reduce r s =
      gemmReduceScatter (fun r' _ => ringOrder N r') A B r (0, 0, PUnit.unit) := by
    rw [gemmReduceScatter_apply]
    have cells : (fun q => scalar (s.cell (slot r q))) = partialProduct A B r := by
      funext q; rw [hSlots]; rfl
    rw [TileScale.GemmReduceScatter.reduce, cells]; rfl
  have hSlot0 : scalar (s.cell (slot r ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt⟩)) =
      partialProduct A B r ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt⟩ := by
    rw [hSlots]; rfl
  rw [hRed, hSlot0]

/-- Shared declared physical output addresses across all `N` ranks:
`RingHandoffN.outAddr r false = ⟨.global r.val, "out", 0⟩` (coincides with
`RingHandoff.outAddr r false` for `N = 4` definitionally!). -/
def sharedRSOutAddrs (N : Nat) : List Addr :=
  (List.finRange N).map fun r => RingHandoffN.outAddr r Bool.false

theorem ringHandoff4_outAddr_eq (r : Fin 4) :
    RingHandoff.outAddr r Bool.false = RingHandoffN.outAddr r Bool.false := rfl

/-- Raw `MemCell` observer over `sharedRSOutAddrs N`. -/
def observeRSOutAddrs (N : Nat) (mem : Addr → MemCell) :
    Fin (sharedRSOutAddrs N).length → MemCell :=
  fun i => mem ((sharedRSOutAddrs N).get i)

theorem sharedRSOutAddrs_get (N : Nat) (i : Fin (sharedRSOutAddrs N).length) :
    (sharedRSOutAddrs N).get i =
      RingHandoffN.outAddr ⟨i.val, by simpa [sharedRSOutAddrs] using i.isLt⟩ Bool.false := by
  simp [sharedRSOutAddrs]

/-! ### V2.2 `DistCrossFrontendEquiv` adapters (`VeriTile.Equiv.CrossFrontendSegments`) -/

/-- Source-side descriptor for symbolic-`N` Triton-distributed T08 ring launch. -/
structure TritonDistT08NSpec (N : Nat) (hN : 2 ≤ N) where
  w : CellWrites
  vals : Fin N → Fin N → Bool → ℝ

/-- Source-side descriptor for signed `N = 4` Triton-distributed T08 ring launch
(`dropWait = false` selects signed `RingHandoff.launch`; `true` selects `noWaitLaunch`). -/
structure TritonDistT08FourSpec where
  w : CellWrites
  vals : Fin 4 → Fin 4 → Bool → ℝ
  dropWait : Bool := Bool.false

/-- Source-side descriptor for TileScale BF16-cell reduce-scatter job (`truncateRank0 = false`
is unmodified; `true` omits rank `0`'s partial product). -/
structure TileScaleRSSpec (N : Nat) where
  w : CellWrites
  truncateRank0 : Bool := Bool.false

def tritonDistT08NFrontend (N : Nat) (hN : 2 ≤ N) :
    DistFrontendSemantics (TritonDistT08NSpec N hN) where
  outputs _ := sharedRSOutAddrs N
  complete spec s mem :=
    let l := RingHandoffN.launch hN spec.w spec.vals
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

def tritonDistT08NProjection (N : Nat) (hN : 2 ≤ N) :
    DistSegmentProjection (P := RingHandoffN.PC N) (tritonDistT08NFrontend N hN) where
  lower spec := some (RingHandoffN.launch hN spec.w spec.vals)
  adequate spec l hl s mem := by cases hl; exact Iff.rfl

/-- Sum PC type unifying signed `N = 4` `RingHandoff.PC` and `noWaitLaunch`'s `NoWaitPC`. -/
def tritonDistT08FourFrontend : DistFrontendSemantics TritonDistT08FourSpec where
  outputs _ := sharedRSOutAddrs 4
  complete spec s mem :=
    if spec.dropWait then
      let l := noWaitLaunch spec.w spec.vals
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem
    else
      let l := RingHandoff.launch spec.w spec.vals
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

def tritonDistT08FourGoodFrontend : DistFrontendSemantics (CellWrites × (Fin 4 → Fin 4 → Bool → ℝ)) where
  outputs _ := sharedRSOutAddrs 4
  complete spec s mem :=
    let l := RingHandoff.launch spec.1 spec.2
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

def tritonDistT08FourGoodProjection :
    DistSegmentProjection (P := RingHandoff.PC) tritonDistT08FourGoodFrontend where
  lower spec := some (RingHandoff.launch spec.1 spec.2)
  adequate spec l hl s mem := by cases hl; exact Iff.rfl

def tritonDistT08FourNoWaitFrontend : DistFrontendSemantics (CellWrites × (Fin 4 → Fin 4 → Bool → ℝ)) where
  outputs _ := sharedRSOutAddrs 4
  complete spec s mem :=
    let l := noWaitLaunch spec.1 spec.2
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

def tritonDistT08FourNoWaitProjection :
    DistSegmentProjection (P := NoWaitPC) tritonDistT08FourNoWaitFrontend where
  lower spec := some (noWaitLaunch spec.1 spec.2)
  adequate spec l hl s mem := by cases hl; exact Iff.rfl

def tileScaleRSFrontend (N : Nat) : DistFrontendSemantics (TileScaleRSSpec N) where
  outputs _ := sharedRSOutAddrs N
  complete spec s mem :=
    let l := (tsReduceBF16Job N spec.w spec.truncateRank0).launch
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

def tileScaleRSProjection (N : Nat) :
    DistSegmentProjection (P := Unit) (tileScaleRSFrontend N) where
  lower spec := some (tsReduceBF16Job N spec.w spec.truncateRank0).launch
  adequate spec l hl s mem := by cases hl; exact Iff.rfl

/-- **Headline Symbolic-`N` (`N ≥ 2`) V0.1 `DistEquiv` + V2.2 `DistCrossFrontendEquiv` (GEMM+RS):**
Connects unmodified `RingHandoffN.launch hN w (gemmValsN A B)` with `tsReduceBF16Job N w false`
on `sharedRSOutAddrs N` across arbitrary `N ≥ 2`, `K`, `A`, `B`, `w`, and shared initial state `s`. -/
theorem t08_ringN_tileScale_distCrossFrontendEquiv {N K : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (A : RankTensor N (TileIndex [N * 1, K])) (B : RankTensor N (TileIndex [K, 1]))
    (s : DistState)
    (hClr : RingHandoffN.ClearedRingFlags N s) (hEnv : RingHandoffN.RingK21Env N s)
    (hSlots : ∀ r q : Fin N, s.cell (slot r q) = MemCell.real (partialProduct A B r q))
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let lT08 := RingHandoffN.launch hN w (gemmValsN A B)
    let lTS := (tsReduceBF16Job N w Bool.false).launch
    Safe lT08 s ∧ Safe lTS s ∧ Completes lT08 s ∧ Completes lTS s ∧
    DistEquiv lT08 lTS s (observeRSOutAddrs N) ∧
    DistCrossFrontendEquiv (tritonDistT08NProjection N hN) (tileScaleRSProjection N)
      ⟨w, gemmValsN A B⟩ ⟨w, Bool.false⟩ s := by
  intro lT08 lTS
  obtain ⟨hSafeT, _⟩ := RingHandoffN.ringN_implements_all (hN := hN) (w := w)
    (vals := gemmValsN A B) hClr hEnv hA24
  have hCompT := RingHandoffN.ringN_completes (hN := hN) (w := w)
    (vals := gemmValsN A B) hClr hEnv hA24
  obtain ⟨⟨hSafeS, hPostS⟩, hCompS⟩ := tsReduceBF16Job_correct w Bool.false A B s hSlots
  have hObsEq : ∀ schedT fT schedS fS,
      Run lT08 (lT08.initial s) schedT fT → Complete fT →
      Run lTS (lTS.initial s) schedS fS → Complete fS →
      observeRSOutAddrs N fT.mem.cell = observeRSOutAddrs N fS.mem.cell := by
    intro sT fT sS fS hRT hDT hRS hDS
    funext i
    simp only [observeRSOutAddrs, sharedRSOutAddrs_get]
    let r : Fin N := ⟨i.val, by simpa [sharedRSOutAddrs] using i.isLt⟩
    have hT := (RingHandoffN.ringN_gemm_reduce_scatter hN w A (embedB1 B) s hClr hEnv hRT hDT).1 r Bool.false
    have hS := hPostS sS fS hRS hDS r
    simp only [Bool.false_eq_true, ↓reduceIte] at hS
    rw [hT.1, hS]
    change MemCell.of .bf16 (some (gemmReduceScatter (fun r' _ => RingHandoffN.ringOrder hN r') A (embedB1 B) r (0, 0, PUnit.unit))) = _
    rw [(reductionOrders_agree_real hN A B r).1]
  have ⟨sT0, fT0, rT0, cT0, _⟩ := hCompT
  have ⟨sS0, fS0, rS0, cS0, _⟩ := hCompS
  have hEquiv : DistEquiv lT08 lTS s (observeRSOutAddrs N) := by
    intro obsOut
    constructor
    · rintro ⟨sT, fT, hRT, hDT, rfl⟩
      exact ⟨sS0, fS0, rS0, cS0, (hObsEq sT fT sS0 fS0 hRT hDT rS0 cS0).symm⟩
    · rintro ⟨sS, fS, hRS, hDS, rfl⟩
      exact ⟨sT0, fT0, rT0, cT0, hObsEq sT0 fT0 sS fS rT0 cT0 hRS hDS⟩
  have hCFE : DistCrossFrontendEquiv (tritonDistT08NProjection N hN) (tileScaleRSProjection N)
      ⟨w, gemmValsN A B⟩ ⟨w, Bool.false⟩ s :=
    ⟨lT08, lTS, rfl, rfl, rfl,
     ⟨fT0.mem.cell, sT0, fT0, rT0, cT0, rfl⟩,
     ⟨fS0.mem.cell, sS0, fS0, rS0, cS0, rfl⟩,
     hEquiv⟩
  exact ⟨hSafeT, hSafeS, hCompT, hCompS, hEquiv, hCFE⟩

/-- **Headline Signed `N = 4` V0.1 `DistEquiv` + V2.2 `DistCrossFrontendEquiv` (GEMM+RS):**
Connects unmodified signed `N = 4` `RingHandoff.launch w (gemmVals4 A B)` with
`tsReduceBF16Job 4 w false` on `sharedRSOutAddrs 4`. -/
theorem t08_signed4_tileScale_distCrossFrontendEquiv {K : Nat} (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, K])) (B : RankTensor 4 (TileIndex [K, 1]))
    (s : DistState)
    (hClr : RingHandoff.ClearedRingFlags s) (hEnv : RingHandoff.RingK21Env s)
    (hSlots : ∀ r q : Fin 4, s.cell (slot r q) = MemCell.real (partialProduct A B r q))
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let lT08 := RingHandoff.launch w (gemmVals4 A B)
    let lTS := (tsReduceBF16Job 4 w Bool.false).launch
    Safe lT08 s ∧ Safe lTS s ∧ Completes lT08 s ∧ Completes lTS s ∧
    DistEquiv lT08 lTS s (observeRSOutAddrs 4) ∧
    DistCrossFrontendEquiv tritonDistT08FourGoodProjection (tileScaleRSProjection 4)
      (w, gemmVals4 A B) ⟨w, Bool.false⟩ s := by
  intro lT08 lTS
  obtain ⟨hSafeT, _⟩ := RingHandoff.ring_implements_all (w := w) (vals := gemmVals4 A B) hClr hEnv hA24
  have hCompT := RingHandoff.ring_completes (w := w) (vals := gemmVals4 A B) hClr hEnv hA24
  obtain ⟨⟨hSafeS, hPostS⟩, hCompS⟩ := tsReduceBF16Job_correct w Bool.false A B s hSlots
  have hObsEq : ∀ schedT fT schedS fS,
      Run lT08 (lT08.initial s) schedT fT → Complete fT →
      Run lTS (lTS.initial s) schedS fS → Complete fS →
      observeRSOutAddrs 4 fT.mem.cell = observeRSOutAddrs 4 fS.mem.cell := by
    intro sT fT sS fS hRT hDT hRS hDS
    funext i
    simp only [observeRSOutAddrs, sharedRSOutAddrs_get]
    let r : Fin 4 := ⟨i.val, by simpa [sharedRSOutAddrs] using i.isLt⟩
    have hT := (RingHandoff.ring_gemm_reduce_scatter w A (embedB1 B) s hClr hEnv hRT hDT).1 r Bool.false
    have hS := hPostS sS fS hRS hDS r
    simp only [Bool.false_eq_true, ↓reduceIte] at hS
    rw [hS, ← ringHandoff4_outAddr_eq r, hT.1]
    change MemCell.of .bf16 (some (gemmReduceScatter (fun r' _ => RingHandoff.ringOrder r') A (embedB1 B) r (0, 0, PUnit.unit))) = _
    rw [(reductionOrders_agree_real_4 A B r).1]
  have ⟨sT0, fT0, rT0, cT0, _⟩ := hCompT
  have ⟨sS0, fS0, rS0, cS0, _⟩ := hCompS
  have hEquiv : DistEquiv lT08 lTS s (observeRSOutAddrs 4) := by
    intro obsOut
    constructor
    · rintro ⟨sT, fT, hRT, hDT, rfl⟩
      exact ⟨sS0, fS0, rS0, cS0, (hObsEq sT fT sS0 fS0 hRT hDT rS0 cS0).symm⟩
    · rintro ⟨sS, fS, hRS, hDS, rfl⟩
      exact ⟨sT0, fT0, rT0, cT0, hObsEq sT0 fT0 sS fS rT0 cT0 hRS hDS⟩
  have hCFE : DistCrossFrontendEquiv tritonDistT08FourGoodProjection (tileScaleRSProjection 4)
      (w, gemmVals4 A B) ⟨w, Bool.false⟩ s :=
    ⟨lT08, lTS, rfl, rfl, rfl,
     ⟨fT0.mem.cell, sT0, fT0, rT0, cT0, rfl⟩,
     ⟨fS0.mem.cell, sS0, fS0, rS0, cS0, rfl⟩,
     hEquiv⟩
  exact ⟨hSafeT, hSafeS, hCompT, hCompS, hEquiv, hCFE⟩

/-! ## 5. Shared physical fixtures (`sharedRSInit`) for concrete & discriminating negatives -/

/-- Shared physical initial state for arbitrary `N`, `K`, `(A, B)`:
- `"A"` and `"B"` hold `initialData A B` (TileScale Phase 1);
- `"scattered"` holds either `partialProduct A B` (`preScatter = false`) or stale `-7`
  (`preScatter = true`);
- `"cnt"`, `"in_flag"`, `"red_flag"`, `"out"`, `"result"` start at `.of .nat 0` (cleared T08 flags
  and non-`.bf16`/non-`.real` output sentinels);
- `in0..in3` start at `.of .bf16 (some 0)` (stale pre-GEMM sentinel for `noWaitLaunch`). -/
def sharedRSInit (N K : Nat) (A : RankTensor N (TileIndex [N * 1, K]))
    (B : RankTensor N (TileIndex [K, 1])) (preScatter : Bool) : DistState where
  numRanks := N
  context := fun _ => concreteRingCtx
  cell p :=
    match p with
    | ⟨.global r, reg, off⟩ =>
      if hr : r < N then
        if reg = ⟨"A"⟩ then
          if hrow : off / K < N then
            if hk : off % K < K then
              MemCell.real (A ⟨r, hr⟩ (finProdFinEquiv (⟨off / K, hrow⟩, (0 : Fin 1)), ⟨off % K, hk⟩, PUnit.unit))
            else .of .nat 0
          else .of .nat 0
        else if reg = ⟨"B"⟩ then
          if hk : off < K then
            MemCell.real (B ⟨r, hr⟩ (⟨off, hk⟩, 0, PUnit.unit))
          else .of .nat 0
        else if reg = ⟨"scattered"⟩ then
          if preScatter then MemCell.real (-7)
          else if hq : off < N then
            MemCell.real (partialProduct A B ⟨r, hr⟩ ⟨off, hq⟩)
          else .of .nat 0
        else if isInRegion reg then
          .of .bf16 (some 0)
        else .of .nat 0
      else .of .nat 0
    | _ => .of .nat 0

theorem sharedRSInit_clearedN (N K : Nat) (A : RankTensor N (TileIndex [N * 1, K]))
    (B : RankTensor N (TileIndex [K, 1])) (preScatter : Bool) :
    RingHandoffN.ClearedRingFlags N (sharedRSInit N K A B preScatter) where
  cntZero r s' := by
    have h1 : isInRegion ("cnt" : RegionName) = Bool.false := by decide
    simp [sharedRSInit, RingHandoffN.cntAddr, r.isLt, h1]
  inFlagZero r s' := by
    have h1 : isInRegion ("in_flag" : RegionName) = Bool.false := by decide
    simp [sharedRSInit, RingHandoffN.inFlagAddr, r.isLt, h1]
  redFlagZero r s' := by
    have h1 : isInRegion ("red_flag" : RegionName) = Bool.false := by decide
    simp [sharedRSInit, RingHandoffN.redFlagAddr, r.isLt, h1]

theorem sharedRSInit_envN (N K : Nat) (A : RankTensor N (TileIndex [N * 1, K]))
    (B : RankTensor N (TileIndex [K, 1])) (preScatter : Bool) :
    RingHandoffN.RingK21Env N (sharedRSInit N K A B preScatter) where
  pidZero _ := rfl
  numPidOne _ := rfl
  nTwo _ := rfl

theorem sharedRSInit_cleared4 (K : Nat) (A : RankTensor 4 (TileIndex [4 * 1, K]))
    (B : RankTensor 4 (TileIndex [K, 1])) (preScatter : Bool) :
    RingHandoff.ClearedRingFlags (sharedRSInit 4 K A B preScatter) where
  cntZero r s' := by
    have h1 : isInRegion ("cnt" : RegionName) = Bool.false := by decide
    simp [sharedRSInit, RingHandoff.cntAddr, r.isLt, h1]
  inFlagZero r s' := by
    have h1 : isInRegion ("in_flag" : RegionName) = Bool.false := by decide
    simp [sharedRSInit, RingHandoff.inFlagAddr, r.isLt, h1]
  redFlagZero r s' := by
    have h1 : isInRegion ("red_flag" : RegionName) = Bool.false := by decide
    simp [sharedRSInit, RingHandoff.redFlagAddr, r.isLt, h1]

theorem sharedRSInit_env4 (K : Nat) (A : RankTensor 4 (TileIndex [4 * 1, K]))
    (B : RankTensor 4 (TileIndex [K, 1])) (preScatter : Bool) :
    RingHandoff.RingK21Env (sharedRSInit 4 K A B preScatter) where
  pidZero _ := rfl
  numPidOne _ := rfl
  nTwo _ := rfl

theorem sharedRSInit_initialData (N K : Nat) (A : RankTensor N (TileIndex [N * 1, K]))
    (B : RankTensor N (TileIndex [K, 1])) (preScatter : Bool) :
    initialData A B (sharedRSInit N K A B preScatter) := by
  refine ⟨fun r q i => ?_, fun q i => ?_⟩
  · have hK : 0 < K := Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt
    have hdiv : (r.val * K + i.val) / K = r.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hK, Nat.div_eq_of_lt i.isLt, Nat.zero_add]
    have hmod : (r.val * K + i.val) % K = i.val := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt i.isLt]
    simp [sharedRSInit, leftCell, q.isLt, hdiv, hmod, r.isLt, i.isLt]
  · simp [sharedRSInit, rightCell, q.isLt, i.isLt]

theorem sharedRSInit_postSlots (N K : Nat) (A : RankTensor N (TileIndex [N * 1, K]))
    (B : RankTensor N (TileIndex [K, 1])) (r q : Fin N) :
    (sharedRSInit N K A B Bool.false).cell (slot r q) = MemCell.real (partialProduct A B r q) := by
  simp [sharedRSInit, slot, r.isLt, q.isLt]

theorem sharedRSInit_outInit (N K : Nat) (A : RankTensor N (TileIndex [N * 1, K]))
    (B : RankTensor N (TileIndex [K, 1])) (preScatter : Bool) (r : Fin N) :
    decodeBF16Cell ((sharedRSInit N K A B preScatter).cell (RingHandoffN.outAddr r Bool.false)) = none := by
  have h1 : isInRegion ({ name := "out" } : RegionName) = Bool.false := by decide
  simp [sharedRSInit, RingHandoffN.outAddr, RingHandoffN.outReg, r.isLt, h1, decodeBF16Cell,
    MemCell.readAs, MemCell.of]
  rfl

theorem sharedRSInit_inZero4 (K : Nat) (A : RankTensor 4 (TileIndex [4 * 1, K]))
    (B : RankTensor 4 (TileIndex [K, 1])) (preScatter : Bool) (r s : Fin 4) (q : Bool) :
    (sharedRSInit 4 K A B preScatter).cell (RingHandoff.inAddr r s q) = .of .bf16 (some 0) := by
  have h1 : isInRegion (RingHandoff.inReg s) = Bool.true := by
    fin_cases s <;> decide
  have hA : RingHandoff.inReg s ≠ ⟨"A"⟩ := by fin_cases s <;> decide
  have hB : RingHandoff.inReg s ≠ ⟨"B"⟩ := by fin_cases s <;> decide
  have hS : RingHandoff.inReg s ≠ ⟨"scattered"⟩ := by fin_cases s <;> decide
  simp [sharedRSInit, RingHandoff.inAddr, r.isLt, hA, hB, hS, h1]

/-- Column-0 slice of `concreteB` from `bench.equiv.gemm_rs_overlap.Concrete` (outputs
`98, 122, 146, 170` across ranks `0..3`). -/
def concreteBCol0 : RankTensor 4 (TileIndex [2, 1]) :=
  fun p idx => concreteB p (idx.1, 0, PUnit.unit)

theorem concreteCol0_expected (r : Fin 4) :
    gemmReduceScatter (fun r' _ => ringOrder 4 r') concreteA concreteBCol0 r (0, 0, PUnit.unit) =
      match r.val with
      | 0 => 98
      | 1 => 122
      | 2 => 146
      | _ => 170 := by
  rw [gemmReduceScatter_eq_sum_of_covers _ _ _ _ _ _ (ringOrder_covers 4 r)]
  fin_cases r <;>
    simp [concreteA, concreteBCol0, concreteB, Fin.sum_univ_four, Fin.sum_univ_two] <;>
    norm_num

/-! ## 6. Discriminating negative controls (unmodified pair passes on the exact same state) -/

/-- **Negative Control 1 (Signed `N = 4` T08 drops ready wait on `sharedRSInit 4 2 concreteA concreteBCol0 false`):**
On the exact same physical state where BOTH unmodified pairs pass
(`DistEquiv` against unmodified `(job 4 w).launch` under `observeRS4`, AND `DistEquiv` +
`DistCrossFrontendEquiv` against `tsReduceBF16Job 4 w false` under `observeRSOutAddrs 4`),
dropping `waitInEmit` on T08 (`noWaitLaunch`) breaks `DRF`, `Safe`, outputs stale `0 ≠ 98` at
rank 0, and refutes BOTH `DistEquiv` judgments AND `DistCrossFrontendEquiv`. -/
theorem t08_noWait_breaks_equiv_same_state (w : CellWrites)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let init := sharedRSInit 4 2 concreteA concreteBCol0 Bool.false
    let vals := gemmVals4 concreteA concreteBCol0
    let lT08Good := RingHandoff.launch w vals
    let lT08Bad := noWaitLaunch w vals
    let lTSUnmod := (job 4 w).launch
    let lTSBF16 := (tsReduceBF16Job 4 w Bool.false).launch
    -- Unmodified pairs PASS on the exact same `init`:
    (Safe lT08Good init ∧ Safe lTSUnmod init ∧ Safe lTSBF16 init ∧
      DistEquiv lT08Good lTSUnmod init observeRS4 ∧
      DistEquiv lT08Good lTSBF16 init (observeRSOutAddrs 4) ∧
      DistCrossFrontendEquiv tritonDistT08FourGoodProjection (tileScaleRSProjection 4)
        (w, vals) ⟨w, Bool.false⟩ init) ∧
    -- Mutated T08 (`noWaitLaunch`) FAILS on that exact same `init`:
    ¬ DRF lT08Bad init ∧
    ¬ Safe lT08Bad init ∧
    (∃ sched f, Run lT08Bad (lT08Bad.initial init) sched f ∧ Complete f ∧
      f.mem.cell (RingHandoff.outAddr 0 Bool.false) = .of .bf16 (some 0)) ∧
    ¬ DistEquiv lT08Bad lTSUnmod init observeRS4 ∧
    ¬ DistEquiv lT08Bad lTSBF16 init (observeRSOutAddrs 4) ∧
    ¬ DistCrossFrontendEquiv tritonDistT08FourNoWaitProjection (tileScaleRSProjection 4)
        (w, vals) ⟨w, Bool.false⟩ init := by
  intro init vals lT08Good lT08Bad lTSUnmod lTSBF16
  have hClr := sharedRSInit_cleared4 2 concreteA concreteBCol0 Bool.false
  have hEnv := sharedRSInit_env4 2 concreteA concreteBCol0 Bool.false
  have hSlots := sharedRSInit_postSlots 4 2 concreteA concreteBCol0
  have hOutInit : ∀ r : Fin 4, decodeBF16Cell (init.cell (RingHandoff.outAddr r Bool.false)) = none :=
    sharedRSInit_outInit 4 2 concreteA concreteBCol0 Bool.false
  obtain ⟨hSafeT, hSafeUnmod, _, _, hDEUnmod⟩ :=
    t08_signed4_distEquiv_tileScale_job w concreteA concreteBCol0 init hClr hEnv hSlots hOutInit hA24
  obtain ⟨_, hSafeBF16, _, _, hDEBF16, hCFEGood⟩ :=
    t08_signed4_tileScale_distCrossFrontendEquiv w concreteA concreteBCol0 init hClr hEnv hSlots hA24
  obtain ⟨hNotDRF, hNotSafe⟩ := noWait_not_drf_not_safe w vals init
  obtain ⟨schedB, fB, runB, doneB, hOutB⟩ :=
    noWait_stale_complete w vals (fun _ _ _ => 0) init hEnv
      (sharedRSInit_inZero4 2 concreteA concreteBCol0 Bool.false)
  have hB0 : fB.mem.cell (RingHandoff.outAddr 0 Bool.false) = .of .bf16 (some 0) := by
    have h0 := hOutB 0 Bool.false
    rw [ReduceOrder.eval_eq_sum_of_covers _ (RingHandoff.ringOrder_covers 0)] at h0
    simpa using h0
  have hNotDEUnmod : ¬ DistEquiv lT08Bad lTSUnmod init observeRS4 := by
    intro hDE
    have hCO : CompleteOutput lT08Bad init observeRS4 (observeRS4 fB.mem.cell) :=
      ⟨schedB, fB, runB, doneB, rfl⟩
    obtain ⟨schedS, fS, runS, doneS, hObs⟩ := (hDE _).mp hCO
    have hAt := congrFun hObs 0
    have hBVal : observeRS4 fB.mem.cell 0 = some 0 := by
      unfold observeRS4; rw [hB0, decodeBF16Cell_of]
    have hRef := (independent w 4).refines init
    have hOutUntouched : fS.mem.cell (RingHandoff.outAddr 0 Bool.false) =
        init.cell (RingHandoff.outAddr 0 Bool.false) :=
      (hRef.2.2 schedS fS runS).1 _ (by
        rintro a _ ⟨r', _, hEq⟩
        exact (by decide : RingHandoff.outReg ≠ ⟨"result"⟩) (congrArg Addr.region hEq))
    have hS98 : observeRS4 fS.mem.cell 0 = some 98 := by
      unfold observeRS4
      rw [hOutUntouched, hOutInit 0,
        (after_scatter w concreteA concreteBCol0 init hSlots).1.2 schedS fS runS doneS 0,
        decodeRealCell_of, concreteCol0_expected 0]
    rw [hS98, hBVal] at hAt
    norm_num at hAt
  have hNotDEBF16 : ¬ DistEquiv lT08Bad lTSBF16 init (observeRSOutAddrs 4) := by
    intro hDE
    have hCO : CompleteOutput lT08Bad init (observeRSOutAddrs 4) (observeRSOutAddrs 4 fB.mem.cell) :=
      ⟨schedB, fB, runB, doneB, rfl⟩
    obtain ⟨schedS, fS, runS, doneS, hObs⟩ := (hDE _).mp hCO
    have hAt := congrFun hObs ⟨0, by decide⟩
    simp only [observeRSOutAddrs, sharedRSOutAddrs_get] at hAt
    change fS.mem.cell (RingHandoffN.outAddr 0 Bool.false) =
      fB.mem.cell (RingHandoffN.outAddr 0 Bool.false) at hAt
    have hS98 := (tsReduceBF16Job_correct w Bool.false concreteA concreteBCol0 init hSlots).1.2
      schedS fS runS doneS 0
    simp only [Bool.false_eq_true, ↓reduceIte, concreteCol0_expected 0] at hS98
    rw [hS98, ← ringHandoff4_outAddr_eq 0, hB0] at hAt
    have hbf := congrArg decodeBF16Cell hAt
    simp only [decodeBF16Cell_of, Option.some.injEq] at hbf
    norm_num at hbf
  have hNotCFE : ¬ DistCrossFrontendEquiv tritonDistT08FourNoWaitProjection (tileScaleRSProjection 4)
      (w, vals) ⟨w, Bool.false⟩ init := by
    rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
    cases hl₁; cases hl₂
    exact hNotDEBF16 hde
  exact ⟨⟨hSafeT, hSafeUnmod, hSafeBF16, hDEUnmod, hDEBF16, hCFEGood⟩,
    hNotDRF, hNotSafe, ⟨schedB, fB, runB, doneB, hB0⟩, hNotDEUnmod, hNotDEBF16, hNotCFE⟩

/-- **Negative Control 2 (Safe/DRF truncated TileScale reduction on `sharedRSInit N K A B false`):**
For arbitrary `N ≥ 2`, `K`, `A`, `B`, `w` with `partialProduct A B ⟨0, _⟩ ⟨0, _⟩ ≠ 0`, on the
exact same state where the unmodified pair PASSES `DistEquiv` and `DistCrossFrontendEquiv`,
omitting rank `0`'s partial product (`truncateRank0 = true`) remains `Safe` and `Completes`, yet
refutes BOTH raw `DistEquiv` and `DistCrossFrontendEquiv` against unmodified `RingHandoffN.launch`. -/
theorem tileScale_truncatedReduce_breaks_equiv_same_state {N K : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (A : RankTensor N (TileIndex [N * 1, K])) (B : RankTensor N (TileIndex [K, 1]))
    (hNonzero : partialProduct A B ⟨0, by omega⟩ ⟨0, by omega⟩ ≠ 0)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let init := sharedRSInit N K A B Bool.false
    let lT08 := RingHandoffN.launch hN w (gemmValsN A B)
    let lTSGood := (tsReduceBF16Job N w Bool.false).launch
    let lTSBad := (tsReduceBF16Job N w Bool.true).launch
    -- Unmodified pair PASSES on the exact same `init`:
    (Safe lT08 init ∧ Safe lTSGood init ∧
      DistEquiv lT08 lTSGood init (observeRSOutAddrs N) ∧
      DistCrossFrontendEquiv (tritonDistT08NProjection N hN) (tileScaleRSProjection N)
        ⟨w, gemmValsN A B⟩ ⟨w, Bool.false⟩ init) ∧
    -- Truncated TileScale is STILL `Safe` and `Completes`, yet FAILS equivalence:
    Safe lTSBad init ∧
    Completes lTSBad init ∧
    ¬ DistEquiv lT08 lTSBad init (observeRSOutAddrs N) ∧
    ¬ DistCrossFrontendEquiv (tritonDistT08NProjection N hN) (tileScaleRSProjection N)
        ⟨w, gemmValsN A B⟩ ⟨w, Bool.true⟩ init := by
  intro init lT08 lTSGood lTSBad
  have hClr := sharedRSInit_clearedN N K A B Bool.false
  have hEnv := sharedRSInit_envN N K A B Bool.false
  have hSlots := sharedRSInit_postSlots N K A B
  obtain ⟨hSafeT, hSafeGood, _, _, hDEGood, hCFEGood⟩ :=
    t08_ringN_tileScale_distCrossFrontendEquiv hN w A B init hClr hEnv hSlots hA24
  obtain ⟨⟨hSafeBad, hPostBad⟩, hCompBad⟩ := tsReduceBF16Job_correct w Bool.true A B init hSlots
  have hNotDE : ¬ DistEquiv lT08 lTSBad init (observeRSOutAddrs N) := by
    intro hDE
    obtain ⟨sB, fB, rB, cB, _⟩ := hCompBad
    have hCO : CompleteOutput lTSBad init (observeRSOutAddrs N) (observeRSOutAddrs N fB.mem.cell) :=
      ⟨sB, fB, rB, cB, rfl⟩
    obtain ⟨sT, fT, rT, cT, hObs⟩ := (hDE _).mpr hCO
    let r0 : Fin N := ⟨0, by omega⟩
    have hIdx : 0 < (sharedRSOutAddrs N).length := by simp [sharedRSOutAddrs]; omega
    have hAt := congrFun hObs ⟨0, hIdx⟩
    simp only [observeRSOutAddrs, sharedRSOutAddrs_get] at hAt
    have hT := (RingHandoffN.ringN_gemm_reduce_scatter hN w A (embedB1 B) init hClr hEnv rT cT).1 r0 Bool.false
    have hS := hPostBad sB fB rB cB r0
    simp only [↓reduceIte] at hS
    change fT.mem.cell (RingHandoffN.outAddr r0 Bool.false) =
      fB.mem.cell (RingHandoffN.outAddr r0 Bool.false) at hAt
    rw [hT.1, hS] at hAt
    have hbf := congrArg decodeBF16Cell hAt
    simp only [decodeBF16Cell_of, Option.some.injEq] at hbf
    change gemmReduceScatter (fun r' _ => RingHandoffN.ringOrder hN r') A (embedB1 B) r0 (0, 0, PUnit.unit) = _ at hbf
    rw [(reductionOrders_agree_real hN A B r0).1] at hbf
    exact hNonzero (by linarith)
  have hNotCFE : ¬ DistCrossFrontendEquiv (tritonDistT08NProjection N hN) (tileScaleRSProjection N)
      ⟨w, gemmValsN A B⟩ ⟨w, Bool.true⟩ init := by
    rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
    cases hl₁; cases hl₂
    exact hNotDE hde
  exact ⟨⟨hSafeT, hSafeGood, hDEGood, hCFEGood⟩, hSafeBad, hCompBad, hNotDE, hNotCFE⟩

/-- **Negative Control 3 (Skipping Phase 1 `stage` in TileScale):**
Running unmodified `(job 4 w).launch` directly on `sharedRSInit 4 2 concreteA concreteBCol0 true`
(stale `-7` scatter slots, skipping Phase 1 `stage`) is `Safe` and `Completes` yet outputs
`-28 ≠ 98` at rank 0, refuting `DistEquiv` against signed `N = 4` `RingHandoff.launch`
(whereas after Phase 1 `stage` completes, `(job 4 w).launch` agrees with `RingHandoff.launch` on
that exact same `sharedRSInit 4 2 concreteA concreteBCol0 true` via `t08_signed4_agrees_with_tileScale_twoPhase`!). -/
theorem tileScale_preScatter_stale_breaks_equiv (w : CellWrites) :
    let initPre := sharedRSInit 4 2 concreteA concreteBCol0 Bool.true
    let lT08 := RingHandoff.launch w (gemmVals4 concreteA concreteBCol0)
    let lJob := (job 4 w).launch
    -- Skipping Phase 1 `stage` gives stale `-28 ≠ 98` and refutes `DistEquiv`:
    Safe lJob initPre ∧ Completes lJob initPre ∧
    (∃ sched f, Run lJob (lJob.initial initPre) sched f ∧ Complete f ∧
      f.mem.cell (out (0 : Fin 4)) = MemCell.real (-28)) ∧
    ¬ DistEquiv lT08 lJob initPre observeRS4 := by
  intro initPre lT08 lJob
  have hClr := sharedRSInit_cleared4 2 concreteA concreteBCol0 Bool.true
  have hEnv := sharedRSInit_env4 2 concreteA concreteBCol0 Bool.true
  have hOutInit : ∀ r : Fin 4, decodeBF16Cell (initPre.cell (RingHandoff.outAddr r Bool.false)) = none :=
    sharedRSInit_outInit 4 2 concreteA concreteBCol0 Bool.true
  have hInd := independent w 4
  obtain ⟨drf, ⟨cs, f, run, done⟩, res⟩ := hInd.refines initPre
  have hSafeJob : Safe lJob initPre := ⟨sound w 4, drf, localSweep_noFault hInd initPre⟩
  have hCompJob : Completes lJob initPre := ⟨cs, f, run, done, drf cs f run⟩
  have hOut28 : f.mem.cell (out (0 : Fin 4)) = MemCell.real (-28) := by
    rw [(res cs f run).2 done]
    change (job 4 w).result initPre (out (0 : Fin 4)) = _
    have write : out (0 : Fin 4) ∈ (job 4 w).writes (lane (0 : Fin 4)) := ⟨0, rfl, rfl⟩
    have owned : ∃ a ∈ (job 4 w).lanes, out (0 : Fin 4) ∈ (job 4 w).writes a := ⟨_, lane_mem w (0 : Fin 4), write⟩
    have actor := hInd.unique _ owned.choose_spec.1 _ (lane_mem w (0 : Fin 4)) _ owned.choose_spec.2 write
    rw [Job.result, dif_pos owned, actor, eval_lane]
    have hRed : TileScale.GemmReduceScatter.reduce (0 : Fin 4) initPre = (-28 : ℝ) := by
      unfold TileScale.GemmReduceScatter.reduce
      rw [ReduceOrder.eval_eq_sum_of_covers _ (ringOrder_covers 4 0)]
      have hSlot : ∀ q : Fin 4, scalar (initPre.cell (slot (0 : Fin 4) q)) = (-7 : ℝ) := fun q => by
        simp [initPre, sharedRSInit, slot]
        rfl
      simp only [hSlot]
      norm_num [Fin.sum_univ_four]
    rw [hRed]
  have hNotDE : ¬ DistEquiv lT08 lJob initPre observeRS4 := by
    intro hDE
    have hCO : CompleteOutput lJob initPre observeRS4 (observeRS4 f.mem.cell) := ⟨cs, f, run, done, rfl⟩
    obtain ⟨sT, fT, rT, cT, hObs⟩ := (hDE _).mpr hCO
    have hAt := congrFun hObs 0
    have hT98 : observeRS4 fT.mem.cell 0 = some 98 := by
      have hT := (RingHandoff.ring_gemm_reduce_scatter w concreteA (embedB1 concreteBCol0) initPre hClr hEnv rT cT).1 0 Bool.false
      unfold observeRS4
      rw [hT.1, decodeBF16Cell_of]
      change some (gemmReduceScatter (fun r' _ => RingHandoff.ringOrder r') concreteA (embedB1 concreteBCol0) 0 (0, 0, PUnit.unit)) = _
      rw [(reductionOrders_agree_real_4 concreteA concreteBCol0 0).1, concreteCol0_expected 0]
    have hOutUntouched : f.mem.cell (RingHandoff.outAddr 0 Bool.false) =
        initPre.cell (RingHandoff.outAddr 0 Bool.false) :=
      (res cs f run).1 _ (by
        rintro a _ ⟨r', _, hEq⟩
        exact (by decide : RingHandoff.outReg ≠ ⟨"result"⟩) (congrArg Addr.region hEq))
    have hS28 : observeRS4 f.mem.cell 0 = some (-28) := by
      unfold observeRS4
      rw [hOutUntouched, hOutInit 0, hOut28, decodeRealCell_of]
    rw [hT98, hS28] at hAt
    norm_num at hAt
  exact ⟨hSafeJob, hCompJob, ⟨cs, f, run, done, hOut28⟩, hNotDE⟩

/-- **Negative Control 4 (TileScale shared-counter scope downgrade):**
Re-exports `Correct.shared_counter_scope`: moving rank 0's T4 `gpu`/`release` `atom_add` counter
to rank 1 fails S5 `scopeConsistent .ownRank` (`#print_trust_assumptions: none`). -/
theorem tileScale_sharedCounter_scope_negative :
    let p : Addr := ⟨.global 1, ⟨"counter"⟩, 0⟩
    let add := Event.access .update p (.atomic .gpu .release)
    sharedCounter = some ⟨⟨.global 0, ⟨"C"⟩, 0⟩, (.rank 0, add), (.rank 1, add)⟩ ∧
    sharedCounter.map (fun r => scopeConsistent .ownRank [r]) = some Bool.false :=
  shared_counter_scope

/-- Evaluate a `ReduceOrder (Fin 4)` in software nearest-even BF16 arithmetic. -/
def evalBF16Order (t : ReduceOrder (Fin 4)) (v : Fin 4 → FP.Value .bf16) : FP.Value .bf16 :=
  match t with
  | .zero => FP.round .bf16 .ieeeValue (0 : Rat) Bool.false
  | .input i => v i
  | .add l r => FP.add .ieeeValue (evalBF16Order l v) (evalBF16Order r v)

/-- **Negative Control 5 (Software nearest-even BF16 reduction-order separation):**
On concrete 4-rank inputs `[0, 256, 1, 1]`, T08's `RingHandoff.ringOrder 0` (`0 + (256 + (1 + 1))`)
evaluates to `258`, whereas TileScale's `AllReduceTritonDist.ringOrder 4 0` (`((256 + 1) + 1) + 0`)
evaluates to `256` (`258 ≠ 256`). Exact-real agreement holds unconditionally (`reductionOrders_agree_real`),
while rounded BF16 genuinely separates the two front ends' reduction trees (`decide +kernel`). -/
theorem bf16_t08_vs_tilescale_order_separates :
    let vals : Fin 4 → FP.Value .bf16 := fun r =>
      match r.val with
      | 0 => FP.round .bf16 .ieeeValue (0 : Rat) Bool.false
      | 1 => FP.round .bf16 .ieeeValue (256 : Rat) Bool.false
      | 2 => FP.round .bf16 .ieeeValue (1 : Rat) Bool.false
      | _ => FP.round .bf16 .ieeeValue (1 : Rat) Bool.false
    (evalBF16Order (RingHandoff.ringOrder 0) vals).toRat? = some (258 : Rat) ∧
    (evalBF16Order (ringOrder 4 0) vals).toRat? = some (256 : Rat) ∧
    evalBF16Order (RingHandoff.ringOrder 0) vals ≠ evalBF16Order (ringOrder 4 0) vals := by
  decide +kernel

/-! ## 7. Axiom and trust-assumption pins -/

#axiomsClean reductionOrders_agree_real
/--
info: Trust assumptions used by reductionOrders_agree_real:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrders_agree_real

#axiomsClean tsReduceBF16Job_correct
/--
info: Trust assumptions used by tsReduceBF16Job_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions tsReduceBF16Job_correct

#axiomsClean t08_ringN_agrees_with_tileScale_twoPhase
/--
info: Trust assumptions used by t08_ringN_agrees_with_tileScale_twoPhase:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t08_ringN_agrees_with_tileScale_twoPhase

#axiomsClean t08_signed4_agrees_with_tileScale_twoPhase
/--
info: Trust assumptions used by t08_signed4_agrees_with_tileScale_twoPhase:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t08_signed4_agrees_with_tileScale_twoPhase

#axiomsClean t08_ringN_distEquiv_tileScale_job
/--
info: Trust assumptions used by t08_ringN_distEquiv_tileScale_job:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t08_ringN_distEquiv_tileScale_job

#axiomsClean t08_signed4_distEquiv_tileScale_job
/--
info: Trust assumptions used by t08_signed4_distEquiv_tileScale_job:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t08_signed4_distEquiv_tileScale_job

#axiomsClean t08_ringN_tileScale_distCrossFrontendEquiv
/--
info: Trust assumptions used by t08_ringN_tileScale_distCrossFrontendEquiv:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t08_ringN_tileScale_distCrossFrontendEquiv

#axiomsClean t08_signed4_tileScale_distCrossFrontendEquiv
/--
info: Trust assumptions used by t08_signed4_tileScale_distCrossFrontendEquiv:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t08_signed4_tileScale_distCrossFrontendEquiv

#axiomsClean t08_noWait_breaks_equiv_same_state
/--
info: Trust assumptions used by t08_noWait_breaks_equiv_same_state:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t08_noWait_breaks_equiv_same_state

#axiomsClean tileScale_truncatedReduce_breaks_equiv_same_state
/--
info: Trust assumptions used by tileScale_truncatedReduce_breaks_equiv_same_state:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions tileScale_truncatedReduce_breaks_equiv_same_state

#axiomsClean tileScale_preScatter_stale_breaks_equiv
/--
info: Trust assumptions used by tileScale_preScatter_stale_breaks_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions tileScale_preScatter_stale_breaks_equiv

#axiomsClean tileScale_sharedCounter_scope_negative
/--
info: Trust assumptions used by tileScale_sharedCounter_scope_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions tileScale_sharedCounter_scope_negative

#axiomsClean bf16_t08_vs_tilescale_order_separates
/--
info: Trust assumptions used by bf16_t08_vs_tilescale_order_separates:
  none
-/
#guard_msgs in
#print_trust_assumptions bf16_t08_vs_tilescale_order_separates

end
end VeriTile.Bench.Equiv.Overlap.GemmReduceScatter
