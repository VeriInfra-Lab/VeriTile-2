import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanBridge
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#1468), part 4b: strictly `i32`-scoped A16 premises and operand-range proofs

Closes the `Int` vs `i32` mismatch (A16 link (f) for shuffle operands, PrimitiveSources.md
§7 A16 clauses 2 & 5):

1. **`FitsI32`**: `-(2^31 : Int) ≤ v ∧ v < 2^31`.
2. **Strictly `i32`-scoped A16 premises**:
   - `CudaShflUpI32Premise`: model-level `__shfl_up_sync_i32` clause-2 contract asserted
     **only** when every lane's operand vector satisfies `FitsI32`.
   - `CudaShflUpOracleStepI32`: frontend `WarpPremiseOracle` contract at a single dynamic
     `(site, step)` with uniform non-negative stride `delta : Nat`, asserted **only** when
     every lane of warp `w` satisfies `FitsI32`.
   - `D2ScanPremisesI32`: two-level scan premises using `CudaShflUpI32Premise` instead of
     unbounded `CudaShflUpPremise`.
3. **Inductive `i32` operand invariant (`windowSumInt_fits_i32`, `warp_loopRun_i32`,
   `scan_exclScan_i32`, `scan_all_operands_fit_i32`)**:
   Whenever total row count `Route.exclScan x nsplits < 2^31`, every single intermediate
   value and shuffle operand across all 32 lanes and all 5 unrolled steps `k = 0..4` in
   both phase 1 and phase 2, plus every `partial_sum_ptr` entry and every `res_ptr` entry,
   stays in `[0, 2^31)` (`FitsI32`), and `res j = Route.exclScan x j` for all `j < nsplits`.
4. **`v1_scan_allToAllV_i32`**: discharges `ScanGap` into signed S7 `AllToAllV` using A16
   strictly within its `i32` scope (`hfit : ∀ d < p.W, Route.exclScan ... < 2^31`).
5. **Sharpness negative (`overflow_breaks_i32_oracle`)**: an oracle that obeys
   `CudaShflUpI32Premise` on every `FitsI32` vector but returns `0` on out-of-range
   vectors produces a wrong table violating `ScanGap` when `Route.exclScan x nsplits ≥ 2^31`. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.ScanI32
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open scoped BigOperators

/-! ## `FitsI32` and strictly `i32`-scoped A16 premises -/

/-- Signed 32-bit integer range `[-(2^31), 2^31)` (A16 clauses 2 & 5). -/
def FitsI32 (v : Int) : Prop :=
  -(2 ^ 31 : Int) ≤ v ∧ v < (2 ^ 31 : Int)

theorem fitsI32_of_nonneg_lt {v : Int} (h0 : 0 ≤ v) (hlt : v < (2 ^ 31 : Int)) : FitsI32 v :=
  ⟨by omega, hlt⟩

theorem fitsI32_ofNat {n : Nat} (hlt : n < 2 ^ 31) : FitsI32 (n : Int) :=
  ⟨by omega, by omega⟩

/-- Model-level `__shfl_up_sync_i32` clause-2 premise restricted strictly to `i32`-range
operand vectors (`∀ l : Fin 32, FitsI32 (cur l)`). Never applies A16 to unbounded `Int`. -/
def CudaShflUpI32Premise (bound : Int) (oracle : Nat → WarpVec Int → Fin 32 → Int) : Prop :=
  ∀ (i : Nat), (i : Int) < bound → ∀ (cur : WarpVec Int),
    (∀ l : Fin 32, FitsI32 (cur l)) →
    ∀ (l : Fin 32),
      oracle i cur l = if h : i ≤ l.val then cur ⟨l.val - i, by omega⟩ else cur l

/-- Frontend `WarpPremiseOracle` `__shfl_up_sync_i32` premise at a single dynamic
occurrence `(site, step)` with uniform non-negative stride `delta : Nat`, restricted
strictly to warps whose 32-lane operand vector `inp` fits in `i32` (A16 clauses 2 & 5). -/
def CudaShflUpOracleStepI32 (numWarps site step delta : Nat) (inp : Nat → Int)
    (oracle : WarpPremiseOracle) : Prop :=
  ∀ w, w < numWarps →
    (∀ l', l' < 32 → FitsI32 (inp (w * 32 + l'))) →
    ∀ l, l < 32 →
      oracle.shuffle .up site (w * 32 + l) step =
        if delta ≤ l then inp (w * 32 + (l - delta)) else inp (w * 32 + l)

/-- Model-level two-level D2 scan premises using strictly `i32`-scoped `CudaShflUpI32Premise`. -/
structure D2ScanPremisesI32 (nsplits numWarps iters : Nat)
    (phase1Oracle : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int)
    (phase1Active : Nat → Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → Nat → WarpVec Int → Fin 32 → Int)
    (phase2Active : Nat → Nat → Fin 32 → Bool) : Prop where
  geometry : WarpGeometry (numWarps * 32)
  warpsBound : numWarps ≤ 32
  phase1Uniform : ∀ iter < iters, ∀ w < numWarps,
    let validLen := min 32 (nsplits - (iter * numWarps + w) * 32)
    WarpUniformControl (min ((validLen : Int) * 2) 32) (phase1Active iter w)
  phase1ShflUp : ∀ iter < iters, ∀ w < numWarps,
    let validLen := min 32 (nsplits - (iter * numWarps + w) * 32)
    CudaShflUpI32Premise (min ((validLen : Int) * 2) 32) (phase1Oracle iter w)
  phase2Uniform : ∀ iter < iters,
    let numTiles := min numWarps (cdiv nsplits 32 - iter * numWarps)
    WarpUniformControl (min ((numTiles : Int) * 2) 32) (phase2Active iter)
  phase2ShflUp : ∀ iter < iters,
    let numTiles := min numWarps (cdiv nsplits 32 - iter * numWarps)
    CudaShflUpI32Premise (min ((numTiles : Int) * 2) 32) (phase2Oracle iter)

theorem exactShflUp_satisfies_i32 (bound : Int) :
    CudaShflUpI32Premise bound (exactShflUp (α := Int)) :=
  fun _ _ _ _ _ => rfl

theorem exact_premises_i32 (nsplits numWarps : Nat) (h0 : 0 < numWarps) (h32 : numWarps ≤ 32) :
    D2ScanPremisesI32 nsplits numWarps (iters nsplits numWarps)
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive) :=
  { geometry := ⟨by omega, by omega⟩
    warpsBound := h32
    phase1Uniform := fun _ _ _ _ _ _ _ => rfl
    phase1ShflUp := fun _ _ _ _ => exactShflUp_satisfies_i32 _
    phase2Uniform := fun _ _ _ _ _ => rfl
    phase2ShflUp := fun _ _ => exactShflUp_satisfies_i32 _ }

/-! ## Hillis-Steele window sums and inductive `i32` operand invariant -/

/-- Hillis-Steele partial window sum after `k` doubling steps on a 32-lane warp. -/
def windowSumInt (k : Nat) (init : WarpVec Int) (l : Fin 32) : Int :=
  ∑ j ∈ (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ k),
    if h : j < 32 then init ⟨j, h⟩ else 0

theorem windowSumInt_zero (init : WarpVec Int) (l : Fin 32) :
    windowSumInt 0 init l = init l := by
  unfold windowSumInt
  have hset : (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ 0) = {l.val} := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_singleton, pow_zero]
    omega
  rw [hset, Finset.sum_singleton]
  simp [l.isLt]

theorem windowSumInt_succ (k : Nat) (init : WarpVec Int) (l : Fin 32) :
    windowSumInt (k + 1) init l =
      if h : 2 ^ k ≤ l.val then
        windowSumInt k init l + windowSumInt k init ⟨l.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le _ _) l.isLt⟩
      else
        windowSumInt k init l := by
  unfold windowSumInt
  split_ifs with h
  · have hunion :
        (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ (k + 1)) =
        (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ k) ∪
        (Finset.range (l.val - 2 ^ k + 1)).filter (fun j => (l.val - 2 ^ k) - j < 2 ^ k) := by
      ext j
      simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_range, pow_succ]
      omega
    have hdisj :
        Disjoint
          ((Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ k))
          ((Finset.range (l.val - 2 ^ k + 1)).filter (fun j => (l.val - 2 ^ k) - j < 2 ^ k)) := by
      rw [Finset.disjoint_left]
      intro j hj1 hj2
      simp only [Finset.mem_filter, Finset.mem_range] at hj1 hj2
      omega
    rw [hunion, Finset.sum_union hdisj]
  · congr 1
    ext j
    simp only [Finset.mem_filter, Finset.mem_range, pow_succ]
    omega

/-- Total sum across all 32 lanes of a warp vector. -/
def warpTotalInt (init : WarpVec Int) : Int :=
  ∑ j ∈ Finset.range 32, if h : j < 32 then init ⟨j, h⟩ else 0

/-- Every intermediate Hillis-Steele window sum `windowSumInt k init l` (for all `k` and
all 32 lanes `l`) lies in `[0, warpTotalInt init]`. -/
theorem windowSumInt_nonneg_le_total (init : WarpVec Int)
    (hnn : ∀ j : Fin 32, 0 ≤ init j) (k : Nat) (l : Fin 32) :
    0 ≤ windowSumInt k init l ∧ windowSumInt k init l ≤ warpTotalInt init := by
  unfold windowSumInt warpTotalInt
  have hfnn : ∀ j ∈ Finset.range 32, (0 : Int) ≤ if h : j < 32 then init ⟨j, h⟩ else 0 := by
    intro j _
    split_ifs with hj
    · exact hnn ⟨j, hj⟩
    · exact le_refl 0
  have hsub : (Finset.range (l.val + 1)).filter (fun j => l.val - j < 2 ^ k) ⊆ Finset.range 32 := by
    intro j hj
    simp only [Finset.mem_filter, Finset.mem_range] at hj ⊢
    have := l.isLt
    omega
  constructor
  · exact Finset.sum_nonneg fun j hj => hfnn j (hsub hj)
  · exact Finset.sum_le_sum_of_subset_of_nonneg hsub fun j hj _ => hfnn j hj

/-- Whenever `init` is non-negative and its 32-lane total is `< 2^31`, every intermediate
shuffle operand `windowSumInt k init l` at every stage `k` and every lane `l : Fin 32`
stays in `[0, 2^31)` (`FitsI32`). -/
theorem windowSumInt_fits_i32 (init : WarpVec Int)
    (hnn : ∀ j : Fin 32, 0 ≤ init j) (htot : warpTotalInt init < (2 ^ 31 : Int))
    (k : Nat) (l : Fin 32) :
    0 ≤ windowSumInt k init l ∧ windowSumInt k init l < (2 ^ 31 : Int) ∧
      FitsI32 (windowSumInt k init l) := by
  have ⟨h0, hle⟩ := windowSumInt_nonneg_le_total init hnn k l
  have hlt : windowSumInt k init l < (2 ^ 31 : Int) := lt_of_le_of_lt hle htot
  exact ⟨h0, hlt, fitsI32_of_nonneg_lt h0 hlt⟩

private theorem unrollRun_windowSum_i32
    (bound : Int) (oracle : Nat → WarpVec Int → Fin 32 → Int)
    (active : Nat → Fin 32 → Bool)
    (hUniform : WarpUniformControl bound active)
    (hPremise : CudaShflUpI32Premise bound oracle)
    (init : WarpVec Int)
    (hnn : ∀ j : Fin 32, 0 ≤ init j) (htot : warpTotalInt init < (2 ^ 31 : Int)) :
    ∀ (fuel k : Nat) (out : WarpVec Int),
      UnrollRun bound (warpStep oracle active) fuel (2 ^ k) (windowSumInt k init) out →
      ∀ l : Fin 32, (l.val : Int) < bound →
        bound ≤ (2 ^ (k + fuel) : Nat) →
        out l = warpInclusivePrefix init l := by
  intro fuel
  induction fuel with
  | zero =>
    intro k out hrun l hl hbound
    cases hrun
    simp only [Nat.add_zero] at hbound
    have hlt : l.val < 2 ^ k := by omega
    unfold windowSumInt warpInclusivePrefix
    congr 1
    ext j
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  | succ fuel ih =>
    intro k out hrun l hl hbound
    cases hrun with
    | stop hnot =>
      have hlt : l.val < 2 ^ k := by omega
      unfold windowSumInt warpInclusivePrefix
      congr 1
      ext j
      simp only [Finset.mem_filter, Finset.mem_range]
      omega
    | next hguard hstep hrest =>
      rename_i mid
      have hfitK : ∀ lane : Fin 32, FitsI32 (windowSumInt k init lane) :=
        fun lane => (windowSumInt_fits_i32 init hnn htot k lane).2.2
      have hmid : mid = windowSumInt (k + 1) init := by
        funext lane
        rw [hstep lane, hUniform (2 ^ k) hguard lane,
          hPremise (2 ^ k) hguard (windowSumInt k init) hfitK lane]
        simp only [ite_true]
        rw [windowSumInt_succ k init lane]
        split_ifs <;> rfl
      subst hmid
      have hpow : 2 ^ k * 2 = 2 ^ (k + 1) := by rw [pow_succ]
      rw [hpow] at hrest
      have hbound' : bound ≤ (2 ^ ((k + 1) + fuel) : Nat) := by
        simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hbound
      exact ih (k + 1) out hrest l hl hbound'

/-- Single-warp inclusive prefix theorem strictly under `CudaShflUpI32Premise` (never
applying A16 outside `FitsI32`): valid whenever `init` is non-negative and sums to `< 2^31`. -/
theorem warp_loopRun_inclusivePrefix_i32
    (validLen : Nat) (_hLen : validLen ≤ 32)
    (oracle : Nat → WarpVec Int → Fin 32 → Int)
    (active : Nat → Fin 32 → Bool)
    (hUniform : WarpUniformControl (min ((validLen : Int) * 2) 32) active)
    (hPremise : CudaShflUpI32Premise (min ((validLen : Int) * 2) 32) oracle)
    (init out : WarpVec Int)
    (hnn : ∀ j : Fin 32, 0 ≤ init j) (htot : warpTotalInt init < (2 ^ 31 : Int))
    (hrun : LoopRun (min ((validLen : Int) * 2) 32) (warpStep oracle active) 1 init out) :
    ∀ l : Fin 32, l.val < validLen → out l = warpInclusivePrefix init l := by
  intro l hl
  have hunroll : UnrollRun (min ((validLen : Int) * 2) 32) (warpStep oracle active)
      unrollFuel 1 init out :=
    (sourceLoop ((validLen : Int) * 2) (warpStep oracle active) init out).mp hrun
  have hinit : init = windowSumInt 0 init := by
    funext j; exact (windowSumInt_zero init j).symm
  rw [hinit] at hunroll
  have hlBound : (l.val : Int) < min ((validLen : Int) * 2) 32 := by
    have := l.isLt
    omega
  exact unrollRun_windowSum_i32 (min ((validLen : Int) * 2) 32) oracle active hUniform hPremise
    init hnn htot unrollFuel 0 out hunroll l hlBound (by norm_num [unrollFuel])

/-! ## Sum-bound helpers for D2 tiles -/

private theorem sum_range_split_int (f : Nat → Int) (a b : Nat) :
    ∑ m ∈ Finset.range (a + b), f m =
      (∑ m ∈ Finset.range a, f m) + ∑ j ∈ Finset.range b, f (a + j) := by
  induction b with
  | zero => simp
  | succ b ih =>
    rw [← Nat.add_assoc, Finset.sum_range_succ, Finset.sum_range_succ, ih, add_assoc]

private theorem sum_tile_blocks_int (f : Nat → Int) (start count : Nat) :
    ∑ t ∈ Finset.range count, (∑ j ∈ Finset.range 32, f ((start + t) * 32 + j)) =
      ∑ j ∈ Finset.range (count * 32), f (start * 32 + j) := by
  induction count with
  | zero => simp
  | succ count ih =>
    rw [Finset.sum_range_succ, ih, Nat.succ_mul, sum_range_split_int]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    congr 1
    ring

theorem sum_subinterval_le_exclScan (x : Nat → Nat) (start len nsplits : Nat)
    (hle : start + len ≤ nsplits) :
    ∑ j ∈ Finset.range len, (x (start + j) : Int) ≤ (Route.exclScan x nsplits : Int) := by
  rw [exclScan_eq_sum]
  have h1 : ∑ m ∈ Finset.range (start + len), (x m : Int) ≤
      ∑ m ∈ Finset.range nsplits, (x m : Int) :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hle) (fun _ _ _ => Int.natCast_nonneg _)
  rw [sum_range_split_int] at h1
  have hpre : (0 : Int) ≤ ∑ m ∈ Finset.range start, (x m : Int) :=
    Finset.sum_nonneg fun _ _ => Int.natCast_nonneg _
  omega

/-- Phase-1 initial warp vector for tile `tileStart = (iter * numWarps + w) * 32`. -/
def phase1InitVec (nsplits : Nat) (x : Nat → Nat) (tileStart : Nat) : WarpVec Int :=
  fun l : Fin 32 => if l.val < min 32 (nsplits - tileStart) then (x (tileStart + l.val) : Int) else 0

theorem phase1InitVec_nonneg (nsplits : Nat) (x : Nat → Nat) (tileStart : Nat) (l : Fin 32) :
    0 ≤ phase1InitVec nsplits x tileStart l := by
  unfold phase1InitVec
  split_ifs
  · exact Int.natCast_nonneg _
  · exact le_refl 0

theorem phase1InitVec_total_le (nsplits : Nat) (x : Nat → Nat) (tileStart : Nat) :
    warpTotalInt (phase1InitVec nsplits x tileStart) ≤ (Route.exclScan x nsplits : Int) := by
  set vl := min 32 (nsplits - tileStart)
  have hsum : warpTotalInt (phase1InitVec nsplits x tileStart) =
      ∑ j ∈ Finset.range vl, (x (tileStart + j) : Int) := by
    unfold warpTotalInt phase1InitVec
    have hsplit : Finset.range 32 = Finset.range vl ∪ (Finset.range 32 \ Finset.range vl) := by
      ext j; simp only [Finset.mem_union, Finset.mem_sdiff, Finset.mem_range]; omega
    rw [hsplit, Finset.sum_union Finset.disjoint_sdiff]
    have h1 : ∑ j ∈ Finset.range vl, (if h : j < 32 then if j < vl then (x (tileStart + j) : Int) else 0 else 0) =
        ∑ j ∈ Finset.range vl, (x (tileStart + j) : Int) := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [Finset.mem_range] at hj
      have hj32 : j < 32 := by omega
      simp [hj32, hj]
    have h2 : ∑ j ∈ Finset.range 32 \ Finset.range vl,
        (if h : j < 32 then if j < vl then (x (tileStart + j) : Int) else 0 else 0) = 0 := by
      apply Finset.sum_eq_zero
      intro j hj
      simp only [Finset.mem_sdiff, Finset.mem_range] at hj
      simp [hj.1, hj.2]
    rw [h1, h2, add_zero]
  rw [hsum]
  by_cases h0 : vl = 0
  · simp [h0]
  · exact sum_subinterval_le_exclScan x tileStart vl nsplits (by omega)

/-- Exact tile sum of tile `tileIdx` (`∑_{j < min 32 (nsplits - tileIdx * 32)} x (tileIdx * 32 + j)`). -/
def tileSum (nsplits : Nat) (x : Nat → Nat) (tileIdx : Nat) : Int :=
  ∑ j ∈ Finset.range (min 32 (nsplits - tileIdx * 32)), (x (tileIdx * 32 + j) : Int)

/-- Phase-2 initial warp vector for warp 0 in iteration `iter`. -/
def phase2InitVec (nsplits numWarps iter : Nat) (x : Nat → Nat) : WarpVec Int :=
  let numTiles := min numWarps (cdiv nsplits 32 - iter * numWarps)
  fun l : Fin 32 => if l.val < numTiles then tileSum nsplits x (iter * numWarps + l.val) else 0

theorem phase2InitVec_nonneg (nsplits numWarps iter : Nat) (x : Nat → Nat) (l : Fin 32) :
    0 ≤ phase2InitVec nsplits numWarps iter x l := by
  unfold phase2InitVec tileSum
  split_ifs
  · exact Finset.sum_nonneg fun _ _ => Int.natCast_nonneg _
  · exact le_refl 0

theorem sum_tileSums_eq (nsplits : Nat) (x : Nat → Nat) (base count : Nat)
    (hbound : base + count ≤ cdiv nsplits 32) :
    ∑ t ∈ Finset.range count, tileSum nsplits x (base + t) =
      ∑ j ∈ Finset.range (min nsplits ((base + count) * 32) - base * 32),
        (x (base * 32 + j) : Int) := by
  cases count with
  | zero => simp
  | succ c =>
    have hlastStartLt : (base + c) * 32 < nsplits := by
      unfold cdiv at hbound
      have : base + c + 1 ≤ (nsplits + 32 - 1) / 32 := hbound
      have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
      omega
    rw [Finset.sum_range_succ]
    have hfirst : ∑ t ∈ Finset.range c, tileSum nsplits x (base + t) =
        ∑ j ∈ Finset.range (c * 32), (x (base * 32 + j) : Int) := by
      rw [← sum_tile_blocks_int (fun m => (x m : Int)) base c]
      apply Finset.sum_congr rfl
      intro t ht
      rw [Finset.mem_range] at ht
      unfold tileSum
      have hfull : min 32 (nsplits - (base + t) * 32) = 32 := by omega
      rw [hfull]
    rw [hfirst]
    unfold tileSum
    have hlenEq : min nsplits ((base + (c + 1)) * 32) - base * 32 =
        c * 32 + min 32 (nsplits - (base + c) * 32) := by omega
    rw [hlenEq, sum_range_split_int]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    congr 1
    ring

theorem phase2InitVec_total_le (nsplits numWarps iter : Nat) (hWle : numWarps ≤ 32) (x : Nat → Nat) :
    warpTotalInt (phase2InitVec nsplits numWarps iter x) ≤ (Route.exclScan x nsplits : Int) := by
  set nt := min numWarps (cdiv nsplits 32 - iter * numWarps)
  have hnt32 : nt ≤ 32 := le_trans (Nat.min_le_left _ _) hWle
  have hsum : warpTotalInt (phase2InitVec nsplits numWarps iter x) =
      ∑ t ∈ Finset.range nt, tileSum nsplits x (iter * numWarps + t) := by
    unfold warpTotalInt phase2InitVec
    have hsplit : Finset.range 32 = Finset.range nt ∪ (Finset.range 32 \ Finset.range nt) := by
      ext j; simp only [Finset.mem_union, Finset.mem_sdiff, Finset.mem_range]; omega
    rw [hsplit, Finset.sum_union Finset.disjoint_sdiff]
    have h1 : ∑ j ∈ Finset.range nt,
        (if h : j < 32 then if j < nt then tileSum nsplits x (iter * numWarps + j) else 0 else 0) =
        ∑ j ∈ Finset.range nt, tileSum nsplits x (iter * numWarps + j) := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [Finset.mem_range] at hj
      have hj32 : j < 32 := by omega
      simp [hj32, hj]
    have h2 : ∑ j ∈ Finset.range 32 \ Finset.range nt,
        (if h : j < 32 then if j < nt then tileSum nsplits x (iter * numWarps + j) else 0 else 0) = 0 := by
      apply Finset.sum_eq_zero
      intro j hj
      simp only [Finset.mem_sdiff, Finset.mem_range] at hj
      simp [hj.1, hj.2]
    rw [h1, h2, add_zero]
  rw [hsum]
  by_cases hnt0 : nt = 0
  · simp [hnt0]
  · have hbound : iter * numWarps + nt ≤ cdiv nsplits 32 := by omega
    rw [sum_tileSums_eq nsplits x (iter * numWarps) nt hbound]
    have hstartLt : iter * numWarps * 32 < nsplits := by
      have : iter * numWarps < cdiv nsplits 32 := by omega
      unfold cdiv at this
      have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
      omega
    exact sum_subinterval_le_exclScan x (iter * numWarps * 32)
      (min nsplits ((iter * numWarps + nt) * 32) - iter * numWarps * 32) nsplits (by omega)

/-- **Item 3a (All shuffle operands in both phases stay in `[0, 2^31)`).**
Whenever `Route.exclScan x nsplits < 2^31` and `numWarps ≤ 32`, EVERY intermediate
Hillis-Steele shuffle operand across ALL 32 lanes and ALL stages `k = 0..4` (in fact all `k`),
in BOTH phase 1 (every iteration `iter`, every warp `w`) and phase 2 (every iteration `iter`,
warp 0), stays in `[0, 2^31)` (`FitsI32`). -/
theorem scan_all_operands_fit_i32 (nsplits numWarps : Nat) (hWle : numWarps ≤ 32)
    (x : Nat → Nat) (hfit : Route.exclScan x nsplits < 2 ^ 31) :
    (∀ iter w k (l : Fin 32),
      let v := windowSumInt k (phase1InitVec nsplits x ((iter * numWarps + w) * 32)) l
      0 ≤ v ∧ v < (2 ^ 31 : Int) ∧ FitsI32 v) ∧
    (∀ iter k (l : Fin 32),
      let v := windowSumInt k (phase2InitVec nsplits numWarps iter x) l
      0 ≤ v ∧ v < (2 ^ 31 : Int) ∧ FitsI32 v) := by
  have hfitInt : (Route.exclScan x nsplits : Int) < (2 ^ 31 : Int) := by omega
  refine ⟨fun iter w k l => ?_, fun iter k l => ?_⟩
  · exact windowSumInt_fits_i32 _ (phase1InitVec_nonneg nsplits x _)
      (lt_of_le_of_lt (phase1InitVec_total_le nsplits x _) hfitInt) k l
  · exact windowSumInt_fits_i32 _ (phase2InitVec_nonneg nsplits numWarps iter x)
      (lt_of_le_of_lt (phase2InitVec_total_le nsplits numWarps iter hWle x) hfitInt) k l

/-! ## Strictly `i32`-scoped two-level D2 scan correctness & `AllToAllV` -/

private theorem warpInclusivePrefix_tile_int
    (x : Nat → Nat) (tileStart validLen : Nat) (_hLen : validLen ≤ 32)
    (l : Fin 32) (hl : l.val < validLen) :
    warpInclusivePrefix
      (fun j : Fin 32 => if j.val < validLen then (x (tileStart + j.val) : Int) else 0) l =
      ∑ j ∈ Finset.range (l.val + 1), (x (tileStart + j) : Int) := by
  unfold warpInclusivePrefix
  apply Finset.sum_congr rfl
  intro j hj
  rw [Finset.mem_range] at hj
  have hj32 : j < 32 := by omega
  have hjv : j < validLen := by omega
  simp [hj32, hjv]

private theorem d2_scan_i32_invariant
    (nsplits numWarps itersN : Nat) (exclusive : Bool) (x : Nat → Nat)
    (hfit : Route.exclScan x nsplits < 2 ^ 31)
    (phase1Oracle : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int)
    (phase1Active : Nat → Nat → Nat → Fin 32 → Bool)
    (phase2Oracle : Nat → Nat → WarpVec Int → Fin 32 → Int)
    (phase2Active : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremisesI32 nsplits numWarps itersN
      phase1Oracle phase1Active phase2Oracle phase2Active) :
    ∀ {k : Nat} {p r : Nat → Int}, k ≤ itersN →
      D2ScanRun nsplits numWarps exclusive (fun m => (x m : Int))
        phase1Oracle phase1Active phase2Oracle phase2Active k p r →
      (∀ idx, idx < min (k * numWarps) (cdiv nsplits 32) →
        p idx = ∑ m ∈ Finset.range (min nsplits ((idx + 1) * 32)), (x m : Int) ∧
        FitsI32 (p idx)) ∧
      (∀ j, j < min nsplits (k * numWarps * 32) →
        r j = (if exclusive then ∑ m ∈ Finset.range j, (x m : Int)
               else ∑ m ∈ Finset.range (j + 1), (x m : Int)) ∧
        FitsI32 (r j)) := by
  have hfitInt : (Route.exclScan x nsplits : Int) < (2 ^ 31 : Int) := by omega
  have hsumFit : ∀ n, n ≤ nsplits → FitsI32 (∑ m ∈ Finset.range n, (x m : Int)) := by
    intro n hn
    have h0 : (0 : Int) ≤ ∑ m ∈ Finset.range n, (x m : Int) :=
      Finset.sum_nonneg fun _ _ => Int.natCast_nonneg _
    have hle : ∑ m ∈ Finset.range n, (x m : Int) ≤ (Route.exclScan x nsplits : Int) := by
      rw [exclScan_eq_sum]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hn)
        (fun _ _ _ => Int.natCast_nonneg _)
    exact fitsI32_of_nonneg_lt h0 (lt_of_le_of_lt hle hfitInt)
  intro k p r hk hrun
  induction hrun with
  | zero =>
    constructor <;> intro y hy <;> omega
  | @succ iter pPrev rPrev pNext rNext hprev hstepNe ih =>
    obtain ⟨hstep⟩ := hstepNe
    have hiter : iter < itersN := by omega
    obtain ⟨ihP, ihR⟩ := ih (by omega)
    have hWpos : 0 < numWarps := by have := hPrem.geometry.1; omega
    have hWle : numWarps ≤ 32 := hPrem.warpsBound
    have hPhase1 : ∀ w, w < numWarps → ∀ l : Fin 32,
        let warpTaskId := iter * numWarps + w
        let tileStart := warpTaskId * 32
        let validLen := min 32 (nsplits - tileStart)
        l.val < validLen →
          hstep.phase1Out w l = ∑ j ∈ Finset.range (l.val + 1), (x (tileStart + j) : Int) := by
      intro w hw l warpTaskId tileStart validLen hl
      have hpos : 0 < validLen := by omega
      have hvl : validLen ≤ 32 := Nat.min_le_left _ _
      have hOut := warp_loopRun_inclusivePrefix_i32 validLen hvl
        (phase1Oracle iter w) (phase1Active iter w)
        (hPrem.phase1Uniform iter hiter w hw)
        (hPrem.phase1ShflUp iter hiter w hw)
        (phase1InitVec nsplits x tileStart) (hstep.phase1Out w)
        (phase1InitVec_nonneg nsplits x tileStart)
        (lt_of_le_of_lt (phase1InitVec_total_le nsplits x tileStart) hfitInt)
        (hstep.phase1Run w hw hpos) l hl
      rw [hOut]
      exact warpInclusivePrefix_tile_int x tileStart validLen hvl l hl
    have hTilePartial : ∀ w, w < numWarps →
        iter * numWarps + w < cdiv nsplits 32 →
        hstep.phase1Partial (iter * numWarps + w) = tileSum nsplits x (iter * numWarps + w) := by
      intro w hw htile
      have hstartLt : (iter * numWarps + w) * 32 < nsplits := by
        unfold cdiv at htile
        have : iter * numWarps + w + 1 ≤ (nsplits + 32 - 1) / 32 := htile
        have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
        omega
      have hpos : 0 < min 32 (nsplits - (iter * numWarps + w) * 32) := by omega
      rw [hstep.phase1Partial_spec w hw hpos]
      have hl : (⟨min 32 (nsplits - (iter * numWarps + w) * 32) - 1, by omega⟩ : Fin 32).val <
          min 32 (nsplits - (iter * numWarps + w) * 32) := by dsimp; omega
      have h1 := hPhase1 w hw ⟨min 32 (nsplits - (iter * numWarps + w) * 32) - 1, by omega⟩ hl
      dsimp at h1
      have hadd : min 32 (nsplits - (iter * numWarps + w) * 32) - 1 + 1 =
          min 32 (nsplits - (iter * numWarps + w) * 32) := by omega
      unfold tileSum
      simpa [hadd] using h1
    have hp2InitEq :
        (fun l : Fin 32 =>
          if l.val < min numWarps (cdiv nsplits 32 - iter * numWarps) then
            hstep.phase1Partial (iter * numWarps + l.val)
          else 0) = phase2InitVec nsplits numWarps iter x := by
      funext l
      unfold phase2InitVec
      split_ifs with hl
      · exact hTilePartial l.val (by omega) (by omega)
      · rfl
    have hPhase2 : ∀ idx, idx < min ((iter + 1) * numWarps) (cdiv nsplits 32) →
        pNext idx = ∑ m ∈ Finset.range (min nsplits ((idx + 1) * 32)), (x m : Int) ∧
        FitsI32 (pNext idx) := by
      intro idx hidx
      by_cases hprevIdx : idx < iter * numWarps
      · rw [hstep.partialAfter_prev idx hprevIdx]
        exact ihP idx (by omega)
      · have hw : idx - iter * numWarps < numWarps := by
          have : (iter + 1) * numWarps = iter * numWarps + numWarps := by ring
          omega
        have hltTiles : idx < cdiv nsplits 32 := by omega
        set w := idx - iter * numWarps
        have hidxEq : idx = iter * numWarps + w := by omega
        have hnt : min numWarps (cdiv nsplits 32 - iter * numWarps) ≤ 32 := by omega
        have hwLtNt : w < min numWarps (cdiv nsplits 32 - iter * numWarps) := by omega
        have hfin : (⟨w, by omega⟩ : Fin 32).val <
            min numWarps (cdiv nsplits 32 - iter * numWarps) := hwLtNt
        have hval : pNext idx = ∑ m ∈ Finset.range (min nsplits ((idx + 1) * 32)), (x m : Int) := by
          rw [hidxEq, hstep.partialAfter_cur ⟨w, by omega⟩ hfin]
          have hp2Run := hstep.phase2Run
          dsimp only at hp2Run
          rw [hp2InitEq] at hp2Run
          have hOut2 := warp_loopRun_inclusivePrefix_i32
            (min numWarps (cdiv nsplits 32 - iter * numWarps)) hnt
            (phase2Oracle iter) (phase2Active iter)
            (hPrem.phase2Uniform iter hiter) (hPrem.phase2ShflUp iter hiter)
            (phase2InitVec nsplits numWarps iter x) hstep.phase2Out
            (phase2InitVec_nonneg nsplits numWarps iter x)
            (lt_of_le_of_lt (phase2InitVec_total_le nsplits numWarps iter hWle x) hfitInt)
            hp2Run ⟨w, by omega⟩ hfin
          rw [hOut2]
          have hsum2 : warpInclusivePrefix (phase2InitVec nsplits numWarps iter x) ⟨w, by omega⟩ =
              ∑ t ∈ Finset.range (w + 1), tileSum nsplits x (iter * numWarps + t) := by
            unfold warpInclusivePrefix phase2InitVec
            apply Finset.sum_congr rfl
            intro t ht
            rw [Finset.mem_range] at ht
            have ht32 : t < 32 := by omega
            have htNt : t < min numWarps (cdiv nsplits 32 - iter * numWarps) := by omega
            simp [ht32, htNt]
          rw [hsum2, sum_tileSums_eq nsplits x (iter * numWarps) (w + 1) (by omega)]
          have heq1 : iter * numWarps + (w + 1) = iter * numWarps + w + 1 := by omega
          rw [heq1]
          split_ifs with hiterPos
          · have hprevTile : iter * numWarps - 1 < min (iter * numWarps) (cdiv nsplits 32) := by
              have : 1 ≤ iter * numWarps := Nat.mul_pos hiterPos hWpos
              omega
            rw [(ihP (iter * numWarps - 1) hprevTile).1]
            have hlastStartLt : (iter * numWarps + w) * 32 < nsplits := by
              unfold cdiv at hltTiles
              have : iter * numWarps + w + 1 ≤ (nsplits + 32 - 1) / 32 := by omega
              have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
              omega
            have hprevEnd : min nsplits ((iter * numWarps - 1 + 1) * 32) = iter * numWarps * 32 := by
              have : 1 ≤ iter * numWarps := Nat.mul_pos hiterPos hWpos
              have hsub : iter * numWarps - 1 + 1 = iter * numWarps := by omega
              rw [hsub]; omega
            rw [hprevEnd, add_comm, ← sum_range_split_int]
            congr 1
            have hleEnd : iter * numWarps * 32 ≤ min nsplits ((iter * numWarps + w + 1) * 32) := by
              have : iter * numWarps * 32 ≤ (iter * numWarps + w) * 32 :=
                Nat.mul_le_mul_right 32 (Nat.le_add_right _ _)
              have : iter * numWarps * 32 ≤ (iter * numWarps + w + 1) * 32 :=
                Nat.mul_le_mul_right 32 (by omega)
              omega
            exact congrArg Finset.range (Nat.add_sub_cancel' hleEnd)
          · have hiter0 : iter = 0 := by omega
            subst hiter0
            simp
        exact ⟨hval, hval ▸ hsumFit _ (Nat.min_le_left _ _)⟩
    refine ⟨hPhase2, ?_⟩
    intro j hj
    by_cases hprevJ : j < iter * numWarps * 32
    · rw [hstep.resAfter_prev j hprevJ]
      exact ihR j (by omega)
    · have hjN : j < nsplits := by omega
      have hjBound : j < (iter + 1) * numWarps * 32 := by omega
      set warpTaskId := j / 32
      set lNat := j % 32
      have hw : warpTaskId - iter * numWarps < numWarps := by
        have : (iter + 1) * numWarps * 32 = iter * numWarps * 32 + numWarps * 32 := by ring
        omega
      set w := warpTaskId - iter * numWarps
      have hjDecomp : j = (iter * numWarps + w) * 32 + lNat := by omega
      have hl32 : lNat < 32 := Nat.mod_lt j (by decide)
      have hlValid : lNat < min 32 (nsplits - (iter * numWarps + w) * 32) := by omega
      have hres : rNext j =
          if exclusive then ∑ m ∈ Finset.range j, (x m : Int)
          else ∑ m ∈ Finset.range (j + 1), (x m : Int) := by
        rw [hjDecomp, hstep.resAfter_cur w hw ⟨lNat, hl32⟩ hlValid]
        have hp1 := hPhase1 w hw ⟨lNat, hl32⟩ hlValid
        dsimp at hp1
        rw [hp1]
        have hprefixTarget :
            (if exclusive then
                (∑ m ∈ Finset.range (lNat + 1), (x ((iter * numWarps + w) * 32 + m) : Int)) -
                  (x ((iter * numWarps + w) * 32 + lNat) : Int)
              else ∑ m ∈ Finset.range (lNat + 1), (x ((iter * numWarps + w) * 32 + m) : Int)) =
            if exclusive then ∑ m ∈ Finset.range lNat, (x ((iter * numWarps + w) * 32 + m) : Int)
            else ∑ m ∈ Finset.range (lNat + 1), (x ((iter * numWarps + w) * 32 + m) : Int) := by
          cases exclusive <;> simp [Finset.sum_range_succ]
        rw [hprefixTarget]
        by_cases hwtPos : 0 < iter * numWarps + w
        · simp only [hwtPos, ↓reduceIte]
          have hprevTileLt : iter * numWarps + w - 1 < min ((iter + 1) * numWarps) (cdiv nsplits 32) := by
            have : (iter * numWarps + w) * 32 < nsplits := by omega
            unfold cdiv
            have hdiv : iter * numWarps + w < (nsplits + 32 - 1) / 32 := by
              have : (iter * numWarps + w + 1) * 32 ≤ nsplits + 32 - 1 := by omega
              exact (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mpr this
            have : (iter + 1) * numWarps = iter * numWarps + numWarps := by ring
            omega
          rw [(hPhase2 (iter * numWarps + w - 1) hprevTileLt).1]
          have hprevEnd : min nsplits ((iter * numWarps + w - 1 + 1) * 32) =
              (iter * numWarps + w) * 32 := by
            have hsub : iter * numWarps + w - 1 + 1 = iter * numWarps + w := by omega
            rw [hsub]; omega
          rw [hprevEnd]
          cases exclusive
          · simp only [Bool.false_eq_true, ↓reduceIte]
            rw [add_comm, ← sum_range_split_int]; congr 1
          · simp only [↓reduceIte]
            rw [add_comm, ← sum_range_split_int]
        · simp only [hwtPos, ↓reduceIte]
          have hwt0 : iter * numWarps + w = 0 := by omega
          rw [hwt0]
          cases exclusive <;> simp
      refine ⟨hres, ?_⟩
      rw [hres]
      cases exclusive
      · exact hsumFit (j + 1) (by omega)
      · exact hsumFit j (by omega)

/-- **Item 3b (`scan_exclScan_i32`).** Under strictly `i32`-scoped `D2ScanPremisesI32` and
`hfit : Route.exclScan x nsplits < 2^31`, every run of the two-level scan computes
`res j = Route.exclScan x j` for every `j < nsplits`, and every `partial_sum_ptr` and
`res_ptr` entry stays in `FitsI32`. -/
theorem scan_exclScan_i32 (nsplits numWarps : Nat) (x : Nat → Nat)
    (hfit : Route.exclScan x nsplits < 2 ^ 31)
    (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int) (a1 : Nat → Nat → Nat → Fin 32 → Bool)
    (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int) (a2 : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremisesI32 nsplits numWarps (iters nsplits numWarps) o1 a1 o2 a2)
    (pFinal res : Nat → Int)
    (hrun : D2ScanRun nsplits numWarps Bool.true (fun m => (x m : Int)) o1 a1 o2 a2
      (iters nsplits numWarps) pFinal res) :
    (∀ j < nsplits, res j = Route.exclScan x j ∧ FitsI32 (res j)) ∧
    (∀ idx < cdiv nsplits 32, FitsI32 (pFinal idx)) := by
  have hInv := d2_scan_i32_invariant nsplits numWarps (iters nsplits numWarps) Bool.true x hfit
    o1 a1 o2 a2 hPrem (le_refl _) hrun
  have hWpos : 0 < numWarps := by have := hPrem.geometry.1; omega
  have htiles : cdiv nsplits 32 ≤ iters nsplits numWarps * numWarps := by
    unfold iters cdiv
    set t := (nsplits + 32 - 1) / 32
    have hdm := Nat.div_add_mod (t + numWarps - 1) numWarps
    rw [Nat.mul_comm] at hdm
    have hmod := Nat.mod_lt (t + numWarps - 1) hWpos
    omega
  have hcover : nsplits ≤ iters nsplits numWarps * numWarps * 32 := by
    have h2 : nsplits ≤ cdiv nsplits 32 * 32 := by
      unfold cdiv
      have := Nat.div_add_mod (nsplits + 32 - 1) 32
      have hmod := Nat.mod_lt (nsplits + 32 - 1) (by decide : 0 < 32)
      omega
    exact Nat.le_trans h2 (Nat.mul_le_mul_right 32 htiles)
  refine ⟨fun j hj => ?_, fun idx hidx => ?_⟩
  · have ⟨heq, hf⟩ := hInv.2 j (by omega)
    rw [if_pos rfl, ← exclScan_eq_sum] at heq
    exact ⟨heq, hf⟩
  · exact (hInv.1 idx (by omega)).2

/-- Strictly `i32`-scoped per-receiver scan bundle. -/
structure ReceiverScansI32 (p : Route) (inSplits : Nat → Nat → Nat) (numWarps : Nat)
    (res : Nat → Nat → Int) : Prop where
  run : ∀ d < p.W, ∃ (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int)
      (a1 : Nat → Nat → Nat → Fin 32 → Bool) (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int)
      (a2 : Nat → Nat → Fin 32 → Bool) (pFinal : Nat → Int),
    D2ScanPremisesI32 p.nsplits numWarps (iters p.nsplits numWarps) o1 a1 o2 a2 ∧
    D2ScanRun p.nsplits numWarps Bool.true (fun m => (p.outSplits inSplits d m : Int)) o1 a1 o2 a2
      (iters p.nsplits numWarps) pFinal (res d)

variable {ι : Type}

/-- **Item 3c (`v1_scan_allToAllV_i32`).** Under A16 strictly within its `i32` scope
(`hfit : ∀ d < p.W, Route.exclScan (p.outSplits inSplits d) p.nsplits < 2^31`), V1's
completed gets satisfy signed S7 `AllToAllV` for every expert with the scan's own table,
and every table entry equals `localOffSpec` and fits in `i32`. -/
theorem v1_scan_allToAllV_i32 (_a16 : Assumption.cuda_warp_shuffle_premise)
    (p : Route) (A numWarps numPid : Nat) (hA : A ≤ 1) (hnp : 0 < numPid)
    (inSplits inOff : Nat → Nat → Nat) (res : Nat → Nat → Int)
    (hfit : ∀ d < p.W, Route.exclScan (p.outSplits inSplits d) p.nsplits < 2 ^ 31)
    (hscan : ReceiverScansI32 p inSplits numWarps res)
    (send init : RankTensor p.W (Nat × ι)) {e : Nat} (he : e < p.E) :
    (∀ d < p.W, ∀ k < p.nsplits,
      table (res d) k = p.localOffSpec A inSplits d k ∧ FitsI32 (res d k)) ∧
    AllToAllV (p.layout inSplits inOff (fun d => table (res d)) e) send
      (p.pull inSplits inOff (fun d => table (res d)) (fun d => p.v1Order d numPid) send init) := by
  refine ⟨?_, ?_⟩
  · intro d hd k hk
    obtain ⟨o1, a1, o2, a2, pF, hPrem, hrun⟩ := hscan.run d hd
    have ⟨heq, hf⟩ := (scan_exclScan_i32 _ _ _ (hfit d hd) o1 a1 o2 a2 hPrem pF _ hrun).1 k hk
    exact ⟨by simp only [table, heq, Int.toNat_natCast, Route.localOffSpec, if_pos hA], hf⟩
  · apply p.pull_allToAllV
    · intro d hd k hk hk1
      obtain ⟨o1, a1, o2, a2, pF, hPrem, hrun⟩ := hscan.run d hd
      have h := (scan_exclScan_i32 _ _ _ (hfit d hd) o1 a1 o2 a2 hPrem pF _ hrun).1
      simp only [table, (h k hk).1, (h (k + 1) hk1).1, Int.toNat_natCast, Route.exclScan, Nat.le_refl]
    · intro d _ k hk; exact (p.mem_v1Order d numPid hnp k).mpr hk
    · intro d _ k hk; exact (p.mem_v1Order d numPid hnp k).mp hk
    · exact he

/-! ## Negative control: `i32` overflow breaks an `i32`-scoped A16 oracle -/

/-- An oracle that satisfies `CudaShflUpI32Premise` (exact on every `FitsI32` warp vector)
but returns `0` whenever some lane overflows `i32`. -/
noncomputable def overflowZeroShflUp : Nat → WarpVec Int → Fin 32 → Int :=
  fun i cur l =>
    haveI := Classical.propDecidable
    if ∀ j : Fin 32, FitsI32 (cur j) then exactShflUp i cur l else 0

theorem overflowZeroShflUp_satisfies_i32 (bound : Int) :
    CudaShflUpI32Premise bound overflowZeroShflUp := by
  intro i _ cur hfit l
  simp [overflowZeroShflUp, hfit, exactShflUp]

/-- Overflowing split counts `[2^30, 2^30, 1]` (`nsplits = 3`, total `2^31 + 1 ≥ 2^31`). -/
def overflowSplits : Nat → Nat
  | 0 => 2 ^ 30
  | 1 => 2 ^ 30
  | 2 => 1
  | _ => 0

/-- **Negative control (sharpness of `hfit < 2^31`).**
`overflowZeroShflUp` satisfies `D2ScanPremisesI32`, yet on `overflowSplits = [2^30, 2^30, 1]`
(where `Route.exclScan overflowSplits 3 = 2^31 + 1 ≥ 2^31`) lane 1 overflows `FitsI32` after
stride 1 (`2^30 + 2^30 = 2^31`), so stride 2 receives `0` instead of `2^30`, leaving
`res 2 = 2^30 ≠ 2^31` and breaking `Route.ScanGap`. -/
theorem overflow_breaks_i32_oracle :
    D2ScanPremisesI32 3 1 (iters 3 1)
      (fun _ _ => overflowZeroShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive) ∧
    ¬ (Route.exclScan overflowSplits 3 < 2 ^ 31) ∧
    ∀ pF res : Nat → Int,
      D2ScanRun 3 1 Bool.true (fun m => (overflowSplits m : Int))
        (fun _ _ => overflowZeroShflUp) (fun _ _ => allActive)
        (fun _ => exactShflUp) (fun _ => allActive)
        (iters 3 1) pF res →
      res 2 = (2 ^ 30 : Int) ∧ ¬ Route.ScanGap (table res) overflowSplits 3 := by
  refine ⟨?_, by decide, fun pF res hrun => ?_⟩
  · exact
      { geometry := ⟨by decide, by decide⟩
        warpsBound := by decide
        phase1Uniform := fun _ _ _ _ _ _ _ => rfl
        phase1ShflUp := fun _ _ _ _ => overflowZeroShflUp_satisfies_i32 _
        phase2Uniform := fun _ _ _ _ _ => rfl
        phase2ShflUp := fun _ _ => exactShflUp_satisfies_i32 _ }
  · have h2 : res 2 = (2 ^ 30 : Int) := by
      have hi : iters 3 1 = 0 + 1 := rfl
      rw [hi] at hrun
      cases hrun with
      | succ hprev hit =>
        cases hprev
        obtain ⟨it⟩ := hit
        have hr := it.resAfter_cur 0 (by decide) ⟨2, by decide⟩ (by decide)
        have hl := it.phase1Run 0 (by decide) (by decide)
        try simp only [Nat.zero_mul, Nat.zero_add, Nat.add_zero, Nat.lt_irrefl, ↓reduceIte] at hr
        try simp only [Nat.zero_mul, Nat.add_zero, Nat.sub_zero] at hl
        refine hr.trans ?_
        generalize it.phase1Out 0 = out at hl ⊢
        -- bound = min (3 * 2) 32 = 6; strides 1, 2, 4 run, stride 8 stops
        cases hl with
        | stop hs => exact absurd (by decide) hs
        | next hg1 s1 hl =>
          rename_i v1
          cases hl with
          | stop hs => exact absurd (by decide) hs
          | next hg2 s2 hl =>
            rename_i v2
            cases hl with
            | stop hs => exact absurd (by decide) hs
            | next hg4 s4 hl =>
              cases hl with
              | next hg _ _ => exact absurd hg (by decide)
              | stop _ =>
                have hv0Fit : ∀ j : Fin 32,
                    FitsI32 (if j.val < min 32 3 then (overflowSplits (0 + j.val) : Int) else 0) := by
                  intro j
                  fin_cases j <;> simp [overflowSplits, FitsI32]
                have hv1_1 : v1 ⟨1, by decide⟩ = (2 ^ 31 : Int) := by
                  have h := s1 ⟨1, by decide⟩
                  simp only [allActive, overflowZeroShflUp, exactShflUp, Nat.zero_add,
                    ↓reduceIte] at h
                  rw [if_pos hv0Fit] at h
                  simpa [overflowSplits] using h
                have hv1_2 : v1 ⟨2, by decide⟩ = (2 ^ 30 : Int) + 1 := by
                  have h := s1 ⟨2, by decide⟩
                  simp only [allActive, overflowZeroShflUp, exactShflUp, Nat.zero_add,
                    ↓reduceIte] at h
                  rw [if_pos hv0Fit] at h
                  simpa [overflowSplits] using h
                have hv1NotFit : ¬ ∀ j : Fin 32, FitsI32 (v1 j) := by
                  intro hf
                  have h1 := hf ⟨1, by decide⟩
                  rw [hv1_1] at h1
                  unfold FitsI32 at h1
                  omega
                have hv2_2 : v2 ⟨2, by decide⟩ = (2 ^ 30 : Int) + 1 := by
                  have h := s2 ⟨2, by decide⟩
                  simp only [allActive, overflowZeroShflUp, ↓reduceIte] at h
                  rw [if_neg hv1NotFit] at h
                  omega
                have hv4_2 : out ⟨2, by decide⟩ = (2 ^ 30 : Int) + 1 := by
                  have h := s4 ⟨2, by decide⟩
                  simp only [allActive, ↓reduceIte] at h
                  omega
                rw [hv4_2]
                simp [overflowSplits]
    have h1 : res 1 = (2 ^ 30 : Int) := by
      have hi : iters 3 1 = 0 + 1 := rfl
      rw [hi] at hrun
      cases hrun with
      | succ hprev hit =>
        cases hprev
        obtain ⟨it⟩ := hit
        have hr := it.resAfter_cur 0 (by decide) ⟨1, by decide⟩ (by decide)
        have hl := it.phase1Run 0 (by decide) (by decide)
        try simp only [Nat.zero_mul, Nat.zero_add, Nat.add_zero, Nat.lt_irrefl, ↓reduceIte] at hr
        try simp only [Nat.zero_mul, Nat.add_zero, Nat.sub_zero] at hl
        refine hr.trans ?_
        generalize it.phase1Out 0 = out at hl ⊢
        cases hl with
        | stop hs => exact absurd (by decide) hs
        | next hg1 s1 hl =>
          rename_i v1
          cases hl with
          | stop hs => exact absurd (by decide) hs
          | next hg2 s2 hl =>
            rename_i v2
            cases hl with
            | stop hs => exact absurd (by decide) hs
            | next hg4 s4 hl =>
              cases hl with
              | next hg _ _ => exact absurd hg (by decide)
              | stop _ =>
                have hv0Fit : ∀ j : Fin 32,
                    FitsI32 (if j.val < min 32 3 then (overflowSplits (0 + j.val) : Int) else 0) := by
                  intro j; fin_cases j <;> simp [overflowSplits, FitsI32]
                have hv1_1 : v1 ⟨1, by decide⟩ = (2 ^ 31 : Int) := by
                  have h := s1 ⟨1, by decide⟩
                  simp only [allActive, overflowZeroShflUp, exactShflUp, Nat.zero_add,
                    ↓reduceIte] at h
                  rw [if_pos hv0Fit] at h
                  simpa [overflowSplits] using h
                have hv2_1 : v2 ⟨1, by decide⟩ = (2 ^ 31 : Int) := by
                  have h := s2 ⟨1, by decide⟩
                  simp only [allActive, ↓reduceIte] at h
                  omega
                have hv4_1 : out ⟨1, by decide⟩ = (2 ^ 31 : Int) := by
                  have h := s4 ⟨1, by decide⟩
                  simp only [allActive, ↓reduceIte] at h
                  omega
                rw [hv4_1]; simp [overflowSplits]
    refine ⟨h2, fun hg => ?_⟩
    have := hg 1 (by decide) (by decide)
    simp only [table, h1, h2, overflowSplits] at this
    omega

#axiomsClean windowSumInt_fits_i32
#axiomsClean warp_loopRun_inclusivePrefix_i32
#axiomsClean scan_all_operands_fit_i32
#axiomsClean scan_exclScan_i32
#axiomsClean v1_scan_allToAllV_i32
#axiomsClean overflow_breaks_i32_oracle
#print_trust_assumptions scan_all_operands_fit_i32
#print_trust_assumptions scan_exclScan_i32
#print_trust_assumptions v1_scan_allToAllV_i32
#print_trust_assumptions overflow_breaks_i32_oracle

end VeriTile.Bench.AllToAllVdev2DOffset.ScanI32
