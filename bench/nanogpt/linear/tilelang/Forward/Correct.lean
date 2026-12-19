import bench.nanogpt.linear.Spec
import bench.nanogpt.linear.tilelang.Forward.Kernels
import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Gemm
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.EraseGemm
import VeriTile.TileLang.Parallel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic

/-! Parametric real-semantics correctness of TileLang Linear forward (`Kernels.lean`,
K-N.7, #204) against the shared, unchanged nanoGPT specification
`VeriTile.NanoGPT.Linear.forward` (`bench/nanogpt/linear/Spec.lean`):

- **All `num_stages` and block sizes:** proved parametrically for EVERY
  `numStages : Nat`, EVERY positive tile triple `(blockM, blockN, blockK)`,
  EVERY grid geometry `(gridM, gridN, numKTiles)` with `M = gridM * blockM`,
  `N = gridN * blockN`, `K = numKTiles * blockK`, BOTH optional bias modes
  (`bias = some b` and `bias = none`), ALL supported storage dtypes
  (`LinearDType`: `fp16`, `bf16`, `fp32` with `fp32` accumulation), and EVERY
  `RoundingModel R`.
- **Conservative GEMM support (`supportConservative`):**
  * Only `ss` (`linear_forward_nobias`, `linear_forward_bias`) and `rs` with
    `transpose_A = false` (`linear_forward_rs_nobias`) operand combinations are
    used, and every `T.gemm` site is proved to satisfy
    `VeriTile.TileLang.Ops.supportConservative`.
  * Negative controls prove `sr`, `rr`, and `rs` with `transpose_A = true` are
    rejected by `supportConservative` and fail `gemmContract.run = none`.
- **Signed A5 contract & pipelining composition:**
  * `T.clear` executes via signed A5.5 `Ops.clearContract`.
  * `T.copy` executes via signed A5.2 `Ops.copyContract R`.
  * `T.gemm` executes via signed A5.3 `Ops.gemmContract supportConservative`
    (dispatched from `Ops.gemmBuilder supportConservative`).
  * `T.Pipelined(..., num_stages=numStages)` executes via `EraseGemm.GemmTileConfig`
    and reduces to the unpipelined serial loop for every `numStages : Nat` via
    `EraseGemm.GemmTileConfig.pipelinedGemmLoop_eq_serialGemmLoop`.
  * The bias epilogue `for i, j in T.Parallel(blockM, blockN)` executes its AST
    body via A3.4-f `Expr.step` and discharges signed A5.7 `Parallel.Obligation`,
    `Parallel.runAll_perm`, and `Parallel.runAll_threads`.
- **Whole-grid multi-CTA correctness:** arbitrary `Nodup` covering CTA schedule
  over `Fin gridN × Fin gridM` with exact output readback and full global frame
  preservation.
- **Negative controls:** `sr`/`rr`/`rs (trans_A=true)` support rejection, omitting
  bias vs biased spec, truncated K-tile loop, un-transposed `W` (`transpose_B=false`),
  and invalid pipelining stage schedule `[1, 1, 0]`.

Claim boundary: real-number arithmetic with rounding abstracted at shared/global
stores via `RoundingModel R` (and representability premises on global inputs
when `R ≠ .triv`); no IEEE-754 rounding error bound or GPU execution is claimed. -/
namespace VeriTile.Bench.NanoGPT.Linear.TileLang.Forward

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.TileLang.EraseGemm VeriTile.TileLang.EraseGemm.GemmTileConfig VeriTile.Triton
open VeriTile.NanoGPT.Linear

noncomputable section
set_option maxHeartbeats 2000000

/-! ## 1. Addresses, in-kernel region separation, and `LinearDType` cell helpers -/

/-- Global memory address for buffer `name` at offset `off` on rank 0. -/
def addr (name : Name) (off : Nat := 0) : Addr :=
  ⟨.global 0, ⟨name.toString⟩, off⟩

/-- CTA-private fragment address for buffer `name` at offset `off`. -/
def fragAddr (cta : Cta) (name : Name) (off : Nat := 0) : Addr :=
  ⟨.fragment cta, ⟨name.toString⟩, off⟩

/-- CTA-private shared address for buffer `name` at offset `off`. -/
def sharedAddr (cta : Cta) (name : Name) (off : Nat := 0) : Addr :=
  ⟨.shared cta, ⟨name.toString⟩, off⟩

/-- Typed floating-point `MemCell` for storage dtype `d : LinearDType` holding real `v`. -/
def cellOf : LinearDType → ℝ → MemCell
  | .fp16, v => ⟨.fp16, some v⟩
  | .bf16, v => ⟨.bf16, some v⟩
  | .fp32, v => ⟨.fp32, some v⟩

theorem cellOf_realValue (d : LinearDType) (v : ℝ) :
    realValue (cellOf d v) = some v := by
  cases d <;> rfl

theorem cellOf_readFloat (d : LinearDType) (v : ℝ) :
    readFloat d.toFloatDType (cellOf d v) = some v := by
  cases d <;> rfl

theorem linearDType_floatDType? (d : LinearDType) :
    floatDType? d.toTileDType = some d.toFloatDType := by
  cases d <;> rfl

theorem linearDType_gemmDTypes (d : LinearDType) :
    gemmDTypes d.toTileDType d.toTileDType .fp32 = true := by
  cases d <;> rfl

theorem linearDType_copyDTypes_self (d : LinearDType) (r₁ r₂ : Expr.Region)
    (h1 : r₁.dtype = d.toTileDType) (h2 : r₂.dtype = d.toTileDType)
    (hi1 : r₁.int64 = false) (hi2 : r₂.int64 = false) :
    copyDTypes r₁ r₂ = true := by
  cases d <;> simp [copyDTypes, LinearDType.toTileDType, h1, h2, hi1, hi2]

theorem linearDType_copyDTypes_fp32_to (d : LinearDType) (r₁ r₂ : Expr.Region)
    (h1 : r₁.dtype = .fp32) (h2 : r₂.dtype = d.toTileDType)
    (hi1 : r₁.int64 = false) (hi2 : r₂.int64 = false) :
    copyDTypes r₁ r₂ = true := by
  cases d <;> simp [copyDTypes, castDType, LinearDType.toTileDType, h1, h2, hi1, hi2]

theorem copyCell_shared_eq (R : RoundingModel) (cta : Cta) (d : LinearDType) (v : ℝ)
    (hv : R.round d.toFloatDType v = v) :
    copyCell R (.shared cta) d.toTileDType d.toTileDType (cellOf d v) = cellOf d v := by
  cases d <;> (
    simp only [LinearDType.toFloatDType] at hv
    simp [copyCell, cellOf, LinearDType.toTileDType, floatDType?, readFloat, Expr.storeCell,
      MemCell.readAs, MemCell.of, FloatDType.ofReal, FloatDType.toWithBot, FloatDType.ofWithBot,
      RoundingModel.storeValue, FloatDType.storeValue, hv])

theorem copyCell_fragment_eq (R : RoundingModel) (cta : Cta) (d : LinearDType) (v : ℝ) :
    copyCell R (.fragment cta) d.toTileDType d.toTileDType (cellOf d v) = cellOf d v := by
  cases d <;>
    simp [copyCell, cellOf, LinearDType.toTileDType, floatDType?, readFloat, Expr.storeCell,
      MemCell.readAs, MemCell.of, FloatDType.toWithBot, FloatDType.ofWithBot]

theorem copyCell_global_from_fp32 (R : RoundingModel) (d : LinearDType) (v : ℝ) :
    copyCell R (.global 0) .fp32 d.toTileDType ⟨.fp32, some v⟩ =
      Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some v) := by
  cases d <;> rfl

theorem storeCell_triv_eq_cellOf (d : LinearDType) (v : ℝ) :
    Expr.storeCell .triv (.global 0) d.toFloatDType .fp32 (some v) = cellOf d v := by
  cases d <;>
    simp [cellOf, LinearDType.toFloatDType, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofWithBot,
      MemCell.of, FloatDType.ofReal]

theorem addr_ne_of_region {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : addr a i ≠ addr b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

theorem addr_ne_of_offset {a : Name} {i j : Nat}
    (h : i ≠ j) : addr a i ≠ addr a j :=
  fun heq => h (congrArg Addr.offset heq)

theorem global_ne_frag {cta : Cta} {a b : Name} {i j : Nat} :
    addr a i ≠ fragAddr cta b j := by
  intro heq
  have hs := congrArg Addr.space heq
  cases hs

theorem global_ne_shared {cta : Cta} {a b : Name} {i j : Nat} :
    addr a i ≠ sharedAddr cta b j := by
  intro heq
  have hs := congrArg Addr.space heq
  cases hs

theorem frag_ne_shared {cta : Cta} {a b : Name} {i j : Nat} :
    fragAddr cta a i ≠ sharedAddr cta b j := by
  intro heq
  have hs := congrArg Addr.space heq
  cases hs

/-! ## 2. Parametric `Nodup`, `copyAdmits`, and `gemmAdmits` for arbitrary tile sizes -/

theorem indices_nodup (ns : List Nat) : (indices ns).Nodup := by
  induction ns with
  | nil => simp [indices]
  | cons n ns ih =>
    simp only [indices]
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => ?_, ?_⟩
    · exact ih.map fun a b h => List.cons.inj h |>.2
    · exact (List.nodup_range : (List.range n).Nodup).imp fun {a b} hne => by
        dsimp [Function.onFun]
        rw [List.disjoint_left]
        intro xs hx hy
        obtain ⟨as, _, rfl⟩ := List.mem_map.1 hx
        obtain ⟨bs, _, heq⟩ := List.mem_map.1 hy
        exact hne (List.cons.inj heq).1.symm

theorem rank2_addrAt_inj {r : Expr.Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride)
    {idx₁ idx₂ : List Nat}
    (h1 : inBounds idx₁ r.extents = true)
    (h2 : inBounds idx₂ r.extents = true)
    (heq : r.addrAt idx₁ = r.addrAt idx₂) : idx₁ = idx₂ := by
  have hext : r.extents = [rows, cols] := by simp [Region.extents, hax]
  rw [hext] at h1 h2
  rcases idx₁ with _ | ⟨i₁, _ | ⟨j₁, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at h1
  rcases idx₂ with _ | ⟨i₂, _ | ⟨j₂, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at h2
  have hoff := congrArg Addr.offset heq
  simp only [Region.addrAt, hax, offsetOf, Nat.mul_one, Nat.add_zero] at hoff
  have hlin : i₁ * stride + j₁ = i₂ * stride + j₂ := by omega
  have hstr : 0 < stride := by omega
  have hi : i₁ = i₂ := by
    have hdiv := congrArg (· / stride) hlin
    simpa [Nat.mul_comm _ stride, Nat.mul_add_div hstr,
      Nat.div_eq_of_lt (Nat.lt_of_lt_of_le h1.2 hcs),
      Nat.div_eq_of_lt (Nat.lt_of_lt_of_le h2.2 hcs)] using hdiv
  subst hi
  have hj : j₁ = j₂ := by omega
  rw [hj]

theorem rank2_addrs_nodup {r : Expr.Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride) :
    r.addrs.Nodup := by
  unfold Region.addrs
  rw [List.nodup_map_iff_inj_on (indices_nodup r.extents)]
  intro a ha b hb heq
  exact rank2_addrAt_inj hax hcs (mem_indices.1 ha) (mem_indices.1 hb) heq

private theorem expand_inj_on {ns : List Nat} {j₁ j₂ : List Nat}
    (h1 : inBounds j₁ (squeeze ns) = true)
    (h2 : inBounds j₂ (squeeze ns) = true)
    (heq : expand ns j₁ = expand ns j₂) : j₁ = j₂ := by
  induction ns generalizing j₁ j₂ with
  | nil =>
    simp only [squeeze, List.filter_nil] at h1 h2
    cases j₁ <;> cases j₂ <;> simp [inBounds] at h1 h2 ⊢
  | cons n ns ih =>
    by_cases hn : n = 1
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_true_eq_false, decide_false,
        Bool.false_eq_true, ↓reduceIte] at h1 h2
      simp only [expand, hn, ↓reduceIte, List.cons.injEq, true_and] at heq
      exact ih h1 h2 heq
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_false_eq_true, decide_true,
        ↓reduceIte] at h1 h2
      cases j₁ with
      | nil => simp [inBounds] at h1
      | cons a as =>
        cases j₂ with
        | nil => simp [inBounds] at h2
        | cons b bs =>
          simp only [inBounds, Bool.and_eq_true, decide_eq_true_eq] at h1 h2
          simp only [expand, hn, ↓reduceIte, List.headD_cons, List.tail_cons,
            List.cons.injEq] at heq
          rw [heq.1, ih h1.2 h2.2 heq.2]

theorem rank2_copyIndices_nodup {r : Expr.Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride) :
    ((copyIndices r).map (fun j => r.addrAt (expand r.extents j))).Nodup := by
  unfold copyIndices
  rw [List.nodup_map_iff_inj_on (indices_nodup (squeeze r.extents))]
  intro j₁ hj₁ j₂ hj₂ heq
  have hb1 := mem_indices.1 hj₁
  have hb2 := mem_indices.1 hj₂
  have hexpEq := rank2_addrAt_inj hax hcs (inBounds_expand hb1) (inBounds_expand hb2) heq
  exact expand_inj_on hb1 hb2 hexpEq

theorem copyAdmits_rank2_diff_space {cta : Cta} {src dst : Expr.Region}
    {rows cols stride : Nat}
    (hspS : copySpace cta src.base.space = true)
    (hspD : copySpace cta dst.base.space = true)
    (hdiff : src.base.space ≠ dst.base.space)
    (hty : copyDTypes src dst = true)
    (hext : src.extents = dst.extents)
    (hax : dst.axes = [⟨rows, stride⟩, ⟨cols, 1⟩])
    (hcs : cols ≤ stride) :
    copyAdmits (.cta cta) src dst = true := by
  unfold copyAdmits
  have hfrag : (!(isFragment src.base.space && isFragment dst.base.space) ||
      src.layout == dst.layout) = true := by
    cases hs : src.base.space <;> cases hd : dst.base.space <;>
      simp_all [isFragment, copySpace]
  have hdisj : src.addrs.all (fun p => !dst.addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    cases hc : dst.addrs.contains p with
    | false => rfl
    | true =>
      have h1 := space_of_mem_addrs hp
      have h2 := space_of_mem_addrs (List.contains_iff_mem.1 hc)
      exact absurd (h1.symm.trans h2) hdiff
  have hnd := rank2_copyIndices_nodup hax hcs
  simp only [Agent.cta?, hspS, hspD, hty, hext, beq_self_eq_true, hfrag, hdisj, hnd,
    decide_true, Bool.true_or, Bool.and_self]

theorem dense2_isFull (r : Expr.Region) (m n : Nat)
    (hoff : r.base.offset = 0) (hax : r.axes = denseAxes [m, n]) :
    r.isFull [m, n] = true := by
  rw [Region.isFull_iff]
  exact ⟨hoff, by simp [Region.layout, hax]⟩

theorem gemmAdmits_parametric {cta : Cta} {A B C : Expr.Region} {blockM blockN blockK : Nat}
    {d : LinearDType} {transA transB : Bool}
    (hsupp : supportConservative A B C transA transB = true)
    (hownA : ownTile cta A.base.space = true)
    (hownB : ownTile cta B.base.space = true)
    (hspC : C.base.space = .fragment cta)
    (hdtA : A.dtype = d.toTileDType)
    (hdtB : B.dtype = d.toTileDType)
    (hdtC : C.dtype = .fp32)
    (hdims : gemmDims? A B C transA transB = some (blockM, blockN, blockK))
    (hfullA : fragmentSpace A.base.space = true → A.isFull A.extents = true)
    (hfullB : fragmentSpace B.base.space = true → B.isFull B.extents = true)
    (hoffC : C.base.offset = 0)
    (haxC : C.axes = denseAxes [blockM, blockN])
    (hdisjA : C.base.space ≠ A.base.space ∨ C.base.region ≠ A.base.region)
    (hdisjB : C.base.space ≠ B.base.space ∨ C.base.region ≠ B.base.region) :
    gemmAdmits supportConservative (.cta cta) A B C A.extents B.extents C.extents transA transB =
      true := by
  unfold gemmAdmits
  have htA : tileSpace A.base.space = true := by
    cases hs : A.base.space <;> simp_all [ownTile, tileSpace]
  have htB : tileSpace B.base.space = true := by
    cases hs : B.base.space <;> simp_all [ownTile, tileSpace]
  have hfC : fragmentSpace C.base.space = true := by simp [hspC, fragmentSpace]
  have hownC : ownTile cta C.base.space = true := by simp [hspC, ownTile]
  have hdt : gemmDTypes A.dtype B.dtype C.dtype = true := by
    rw [hdtA, hdtB, hdtC]; exact linearDType_gemmDTypes d
  have hCe : C.extents = [blockM, blockN] := (gemmDims?_eq_some.1 hdims).1
  have hfullC : C.isFull C.extents = true := by
    rw [hCe]; exact dense2_isFull C blockM blockN hoffC haxC
  have hfa : (!fragmentSpace A.base.space || A.isFull A.extents) = true := by
    cases h : fragmentSpace A.base.space
    · rfl
    · simp [hfullA h]
  have hfb : (!fragmentSpace B.base.space || B.isFull B.extents) = true := by
    cases h : fragmentSpace B.base.space
    · rfl
    · simp [hfullB h]
  have hdisj : C.addrs.all (fun p => !A.addrs.contains p && !B.addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    have hnotA : A.addrs.contains p = false := by
      cases hc : A.addrs.contains p with
      | false => rfl
      | true =>
        have hpC : p ∈ C.cells := mem_cells.2 hp
        have hpA : p ∈ A.cells := mem_cells.2 (List.contains_iff_mem.1 hc)
        exact absurd hpA (Set.disjoint_left.1 (disjoint_cells_of_space_or_region hdisjA) hpC)
    have hnotB : B.addrs.contains p = false := by
      cases hc : B.addrs.contains p with
      | false => rfl
      | true =>
        have hpC : p ∈ C.cells := mem_cells.2 hp
        have hpB : p ∈ B.cells := mem_cells.2 (List.contains_iff_mem.1 hc)
        exact absurd hpB (Set.disjoint_left.1 (disjoint_cells_of_space_or_region hdisjB) hpC)
    simp only [hnotA, hnotB, Bool.not_false, Bool.and_self]
  have haxC' : C.axes = [⟨blockM, blockN⟩, ⟨blockN, 1⟩] := by
    simp [haxC, denseAxes]
  have hnd : C.addrs.Nodup := rank2_addrs_nodup haxC' (Nat.le_refl blockN)
  simp only [Agent.cta?, hsupp, htA, htB, hfC, hownA, hownB, hownC, hdt, hdims, Option.isSome_some,
    hfa, hfb, hfullC, hdisj, hnd, decide_true, Bool.and_self]

/-! ## 3. Explicit `supportConservative` theorems (positive `ss`/`rs` and negative `sr`/`rr`/`rs trans_A=true`) -/

/-- Positive (`ss`): every `T.gemm(A_shared, B_shared, C_local, transpose_B=True)` site in
`linear_forward_nobias` and `linear_forward_bias` satisfies `supportConservative`. -/
theorem linear_ss_supportConservative (cta : Cta) (A B C : Expr.Region)
    (hA : A.base.space = .shared cta) (hB : B.base.space = .shared cta) (transB : Bool) :
    supportConservative A B C false transB = true :=
  (supportConservative_iff A B C false transB).2 (Or.inl ⟨cta, cta, hA, hB⟩)

/-- Positive (`rs`, `trans_A = false`): every `T.gemm(A_local, B_shared, C_local, transpose_B=True)`
site in `linear_forward_rs_nobias` satisfies `supportConservative`. -/
theorem linear_rs_supportConservative (cta : Cta) (A B C : Expr.Region)
    (hA : A.base.space = .fragment cta) (hB : B.base.space = .shared cta) (transB : Bool) :
    supportConservative A B C false transB = true :=
  (supportConservative_iff A B C false transB).2 (Or.inr ⟨cta, cta, hA, hB, rfl⟩)

/-- Negative control 1 (`sr`): shared `A` and fragment `B` is rejected by `supportConservative`
and fails `gemmContract.run = none` for every shape, transpose flags, and `DistState`. -/
theorem negative_sr_rejected (cta : Cta) (A B C : Expr.Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool)
    (hA : A.base.space = .shared cta) (hB : B.base.space = .fragment cta) (σ : DistState) :
    supportConservative A B C transA transB = false ∧
    (gemmContract supportConservative (.cta cta) A B C allocA allocB allocC
      transA transB clearAccum).run σ = none := by
  have hs : supportConservative A B C transA transB = false := by
    simp [supportConservative, hA, hB, sharedSpace, fragmentSpace]
  exact ⟨hs, gemmContract_unsupported_fails (.cta cta) allocA allocB allocC clearAccum hs σ⟩

/-- Negative control 2 (`rr`): fragment `A` and fragment `B` is rejected by `supportConservative`
and fails `gemmContract.run = none` for every shape, transpose flags, and `DistState`. -/
theorem negative_rr_rejected (cta : Cta) (A B C : Expr.Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool)
    (hA : A.base.space = .fragment cta) (hB : B.base.space = .fragment cta) (σ : DistState) :
    supportConservative A B C transA transB = false ∧
    (gemmContract supportConservative (.cta cta) A B C allocA allocB allocC
      transA transB clearAccum).run σ = none := by
  have hs : supportConservative A B C transA transB = false := by
    simp [supportConservative, hA, hB, sharedSpace, fragmentSpace]
  exact ⟨hs, gemmContract_unsupported_fails (.cta cta) allocA allocB allocC clearAccum hs σ⟩

/-- Negative control 3 (`rs` with `transpose_A = true`): fragment `A` and shared `B` with
`transpose_A = true` is rejected by `supportConservative` and fails `gemmContract.run = none`. -/
theorem negative_rs_transA_rejected (cta : Cta) (A B C : Expr.Region)
    (allocA allocB allocC : List Nat) (transB clearAccum : Bool)
    (hA : A.base.space = .fragment cta) (hB : B.base.space = .shared cta) (σ : DistState) :
    supportConservative A B C true transB = false ∧
    (gemmContract supportConservative (.cta cta) A B C allocA allocB allocC
      true transB clearAccum).run σ = none := by
  have hs : supportConservative A B C true transB = false := by
    simp [supportConservative, hA, hB, sharedSpace, fragmentSpace]
  exact ⟨hs, gemmContract_unsupported_fails (.cta cta) allocA allocB allocC clearAccum hs σ⟩

/-! ## 4. Global tile regions, `EraseGemm.GemmTileConfig`, and AST region-resolution bridge -/

/-- Full global tensor region `buf` of shape `[rows, cols]` and dtype `d` on rank 0. -/
def globalMatRegion (name : Name) (rows cols : Nat) (d : LinearDType) : Expr.Region :=
  { base := addr name 0
    axes := denseAxes [rows, cols]
    dtype := d.toTileDType }

/-- Full global bias vector region `B` of shape `[cols]` and dtype `d` on rank 0. -/
def globalBiasRegion (cols : Nat) (d : LinearDType) : Expr.Region :=
  { base := addr `B 0
    axes := denseAxes [cols]
    dtype := d.toTileDType }

/-- Global slice `X[by * blockM : (by + 1) * blockM, kt * blockK : (kt + 1) * blockK]`. -/
def tileX (numKTiles blockM blockK : Nat) (d : LinearDType) (byIdx kt : Nat) : Expr.Region :=
  { base := addr `X (byIdx * blockM * (numKTiles * blockK) + kt * blockK)
    axes := [⟨blockM, numKTiles * blockK⟩, ⟨blockK, 1⟩]
    dtype := d.toTileDType }

/-- Global slice `W[bx * blockN : (bx + 1) * blockN, kt * blockK : (kt + 1) * blockK]`. -/
def tileW (numKTiles blockN blockK : Nat) (d : LinearDType) (bxIdx kt : Nat) : Expr.Region :=
  { base := addr `W (bxIdx * blockN * (numKTiles * blockK) + kt * blockK)
    axes := [⟨blockN, numKTiles * blockK⟩, ⟨blockK, 1⟩]
    dtype := d.toTileDType }

/-- Global output tile `Y[by * blockM : (by + 1) * blockM, bx * blockN : (bx + 1) * blockN]`. -/
def tileY (gridN blockM blockN : Nat) (d : LinearDType) (bxIdx byIdx : Nat) : Expr.Region :=
  { base := addr `Y (byIdx * blockM * (gridN * blockN) + bxIdx * blockN)
    axes := [⟨blockM, gridN * blockN⟩, ⟨blockN, 1⟩]
    dtype := d.toTileDType }

/-- CTA identifier `⟨0, [bx, by]⟩` matching `with T.Kernel(..., ...) as (bx, by)`. -/
def linearCta (bx by_ : Nat) : Cta := ⟨0, [bx, by_]⟩

/-- `EraseGemm.GemmTileConfig` instantiated for CTA `(bx, by)` of `linear_forward_nobias` /
`linear_forward_bias` (`ss`, `transA = false`, `transB = true`, `accumDType = .fp32`). -/
def linearGemmCfg (gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ : Nat) : GemmTileConfig where
  cta := linearCta bx by_
  blockM := blockM
  blockN := blockN
  blockK := blockK
  inputDType := d.toTileDType
  accumDType := .fp32
  transA := false
  transB := true
  tileA kt := tileX numKTiles blockM blockK d by_ kt
  tileB kt := tileW numKTiles blockN blockK d bx kt
  accumName := ⟨(`C_local).toString⟩
  tileC := tileY gridN blockM blockN d bx by_
  tileA_global _ := rfl
  tileB_global _ := rfl
  tileC_global := rfl

/-- Fragment `A_local` of CTA `(bx, by)` in `linear_forward_rs_nobias` (`rs`, `transA = false`). -/
def fragA (blockM blockK : Nat) (d : LinearDType) (bx by_ : Nat) : Expr.Region :=
  { base := fragAddr (linearCta bx by_) `A_local 0
    axes := denseAxes [blockM, blockK]
    dtype := d.toTileDType }

/-- Shared `B_shared` of CTA `(bx, by)` in `linear_forward_rs_nobias`. -/
def sharedBRs (blockN blockK : Nat) (d : LinearDType) (bx by_ : Nat) : Expr.Region :=
  { base := sharedAddr (linearCta bx by_) `B_shared 0
    axes := denseAxes [blockN, blockK]
    dtype := d.toTileDType }

/-- Fragment `C_local` of CTA `(bx, by)` (shared by `ss` and `rs` kernels). -/
def accumC (blockM blockN : Nat) (bx by_ : Nat) : Expr.Region :=
  { base := fragAddr (linearCta bx by_) `C_local 0
    axes := denseAxes [blockM, blockN]
    dtype := .fp32 }

private theorem select_tile2D (name : Name) (g1 b1 g2 b2 : Nat) (d : LinearDType)
    (i1 : Fin g1) (i2 : Fin g2) :
    (globalMatRegion name (g1 * b1) (g2 * b2) d).select
      [.range (some (Int.ofNat (i1.val * b1))) (some (Int.ofNat ((i1.val + 1) * b1))),
       .range (some (Int.ofNat (i2.val * b2))) (some (Int.ofNat ((i2.val + 1) * b2)))] =
      .ok { base := addr name (i1.val * b1 * (g2 * b2) + i2.val * b2)
            axes := [⟨b1, g2 * b2⟩, ⟨b2, 1⟩]
            dtype := d.toTileDType } := by
  have h1 : (i1.val + 1) * b1 ≤ g1 * b1 := Nat.mul_le_mul_right b1 i1.isLt
  have h2 : (i2.val + 1) * b2 ≤ g2 * b2 := Nat.mul_le_mul_right b2 i2.isLt
  have h1le : i1.val * b1 ≤ (i1.val + 1) * b1 := Nat.mul_le_mul_right b1 (Nat.le_succ _)
  have h2le : i2.val * b2 ≤ (i2.val + 1) * b2 := Nat.mul_le_mul_right b2 (Nat.le_succ _)
  have h1i : ((i1.val * b1 : Nat) : Int) ≤ (((i1.val + 1) * b1 : Nat) : Int) := by exact_mod_cast h1le
  have h1u : (((i1.val + 1) * b1 : Nat) : Int) ≤ (g1 * b1 : Nat) := by exact_mod_cast h1
  have h2i : ((i2.val * b2 : Nat) : Int) ≤ (((i2.val + 1) * b2 : Nat) : Int) := by exact_mod_cast h2le
  have h2u : (((i2.val + 1) * b2 : Nat) : Int) ≤ (g2 * b2 : Nat) := by exact_mod_cast h2
  have h1' : ((((i1.val + 1) * b1 : Nat) : Int) - ((i1.val * b1 : Nat) : Int)).toNat = b1 := by
    have : (((i1.val + 1) * b1 : Nat) : Int) - ((i1.val * b1 : Nat) : Int) = (b1 : Int) := by
      push_cast; ring
    rw [this]; exact Int.toNat_natCast b1
  have h2' : ((((i2.val + 1) * b2 : Nat) : Int) - ((i2.val * b2 : Nat) : Int)).toNat = b2 := by
    have : (((i2.val + 1) * b2 : Nat) : Int) - ((i2.val * b2 : Nat) : Int) = (b2 : Int) := by
      push_cast; ring
    rw [this]; exact Int.toNat_natCast b2
  simp only [globalMatRegion, Region.select, denseAxes, List.prod_cons, List.prod_nil, Nat.mul_one,
    List.length_cons, List.length_nil, beq_self_eq_true, ↓reduceIte, List.zip_cons_cons,
    List.zip_nil_right, List.forIn_cons, List.forIn_nil, Option.getD_some, Int.ofNat_eq_natCast,
    Nat.cast_nonneg, h1i, h1u, h2i, h2u, h1', h2', decide_true, Bool.and_self, Int.toNat_natCast,
    Nat.zero_add, List.nil_append, List.cons_append, pure, Except.pure, bind, Except.bind, addr]

/-- AST bridge: selecting the exact half-open slice of `X`, `W`, `Y` from `tileSlice2D` yields
`tileX`, `tileW`, `tileY` used in `linearGemmCfg`. -/
theorem ast_slices_match_linearGemmCfg
    (gridM gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (bx : Fin gridN) (by_ : Fin gridM) (kt : Fin numKTiles) :
    (globalMatRegion `X (gridM * blockM) (numKTiles * blockK) d).select
      [.range (some (Int.ofNat (by_.val * blockM))) (some (Int.ofNat ((by_.val + 1) * blockM))),
       .range (some (Int.ofNat (kt.val * blockK))) (some (Int.ofNat ((kt.val + 1) * blockK)))] =
        .ok ((linearGemmCfg gridN numKTiles blockM blockN blockK d bx.val by_.val).tileA kt.val) ∧
    (globalMatRegion `W (gridN * blockN) (numKTiles * blockK) d).select
      [.range (some (Int.ofNat (bx.val * blockN))) (some (Int.ofNat ((bx.val + 1) * blockN))),
       .range (some (Int.ofNat (kt.val * blockK))) (some (Int.ofNat ((kt.val + 1) * blockK)))] =
        .ok ((linearGemmCfg gridN numKTiles blockM blockN blockK d bx.val by_.val).tileB kt.val) ∧
    (globalMatRegion `Y (gridM * blockM) (gridN * blockN) d).select
      [.range (some (Int.ofNat (by_.val * blockM))) (some (Int.ofNat ((by_.val + 1) * blockM))),
       .range (some (Int.ofNat (bx.val * blockN))) (some (Int.ofNat ((bx.val + 1) * blockN)))] =
        .ok ((linearGemmCfg gridN numKTiles blockM blockN blockK d bx.val by_.val).tileC) :=
  ⟨select_tile2D `X gridM blockM numKTiles blockK d by_ kt,
   select_tile2D `W gridN blockN numKTiles blockK d bx kt,
   select_tile2D `Y gridM blockM gridN blockN d by_ bx⟩

/-- AST bridge: `Ops.gemmBuilder supportConservative` on the elaborated `expectedGemmCall false`
(`ss`, `transpose_B = True`) builds the exact `gemmContract` executed by `linearGemmCfg`. -/
theorem ast_gemmBuilder_ss_eq (gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ v : Nat) :
    let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_
    let sA := cfg.sharedA v
    let sB := cfg.sharedB v
    let names : List (Name × Scalar) :=
      [(`A_shared, .region sA), (`B_shared, .region sB), (`C_local, .region cfg.accumC)]
    gemmBuilder supportConservative (.cta cfg.cta) names (expectedGemmCall false) =
      .ok (gemmContract supportConservative (.cta cfg.cta) sA sB cfg.accumC
        sA.extents sB.extents cfg.accumC.extents false true false) := by
  intro cfg sA sB names
  refine gemmBuilder_ok ?_ ?_ ?_ rfl rfl rfl rfl
  · exact gemmOperand_ident rfl
  · exact gemmOperand_ident rfl
  · exact gemmOperand_ident rfl

/-- AST bridge: `Ops.gemmBuilder supportConservative` on the elaborated `expectedGemmCall true`
(`rs`, `transpose_A = False`, `transpose_B = True`) builds the exact `rs` `gemmContract`. -/
theorem ast_gemmBuilder_rs_eq (blockM blockN blockK : Nat) (d : LinearDType) (bx by_ : Nat) :
    let rA := fragA blockM blockK d bx by_
    let sB := sharedBRs blockN blockK d bx by_
    let rC := accumC blockM blockN bx by_
    let names : List (Name × Scalar) :=
      [(`A_local, .region rA), (`B_shared, .region sB), (`C_local, .region rC)]
    gemmBuilder supportConservative (.cta (linearCta bx by_)) names (expectedGemmCall true) =
      .ok (gemmContract supportConservative (.cta (linearCta bx by_)) rA sB rC
        rA.extents sB.extents rC.extents false true false) := by
  intro rA sB rC names
  refine gemmBuilder_ok ?_ ?_ ?_ rfl rfl rfl rfl
  · exact gemmOperand_ident rfl
  · exact gemmOperand_ident rfl
  · exact gemmOperand_ident rfl

/-- Exact `T.ceildiv` alignment when dimensions are exact multiples of positive tile sizes. -/
theorem ceildiv_mul_eq (g b : Nat) (hb : 0 < b) : Params.ceilDiv (g * b) b = g := by
  unfold Params.ceilDiv
  have h : g * b + b - 1 = b * g + (b - 1) := by rw [Nat.mul_comm]; omega
  rw [h, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega), Nat.add_zero]

/-! ## 5. Parametric contract admission for `linearGemmCfg` (all block sizes, all `numStages`) -/

theorem linearGemmCfg_clear_runs (gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ : Nat) (σ : DistState) :
    ((clearContract (.cta (linearCta bx by_))
      (linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_).accumC).run σ).isSome = true := by
  let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_
  have hpre : FillOk (.cta (linearCta bx by_)) cfg.accumC
      (MemCell.of cfg.accumC.dtype (BlockState.defaultCarrier cfg.accumC.dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [cfg, linearGemmCfg, GemmTileConfig.accumC, Accessible, Agent.within, Agent.cta?]
  change ((clearContract (.cta (linearCta bx by_)) cfg.accumC).run σ).isSome = true
  simp only [clearContract, fillContract, writeContract, Contract.run, hpre, ↓reduceIte,
    Option.isSome_some]

theorem linearGemmCfg_copyA_admits (gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ kt v : Nat) :
    copyAdmits (.cta (linearCta bx by_))
      ((linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_).tileA kt)
      ((linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_).sharedA v) = true := by
  refine copyAdmits_rank2_diff_space (rows := blockM) (cols := blockK) (stride := blockK)
    (by simp [linearGemmCfg, tileX, addr, copySpace, linearCta])
    (by simp [linearGemmCfg, GemmTileConfig.sharedA, copySpace])
    (by simp [linearGemmCfg, tileX, addr, GemmTileConfig.sharedA])
    (linearDType_copyDTypes_self d _ _ rfl rfl rfl rfl)
    (by simp [linearGemmCfg, tileX, GemmTileConfig.sharedA, Region.extents, denseAxes])
    (by simp [linearGemmCfg, GemmTileConfig.sharedA, denseAxes])
    (Nat.le_refl blockK)

theorem linearGemmCfg_copyB_admits (gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ kt v : Nat) :
    copyAdmits (.cta (linearCta bx by_))
      ((linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_).tileB kt)
      ((linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_).sharedB v) = true := by
  refine copyAdmits_rank2_diff_space (rows := blockN) (cols := blockK) (stride := blockK)
    (by simp [linearGemmCfg, tileW, addr, copySpace, linearCta])
    (by simp [linearGemmCfg, GemmTileConfig.sharedB, copySpace])
    (by simp [linearGemmCfg, tileW, addr, GemmTileConfig.sharedB])
    (linearDType_copyDTypes_self d _ _ rfl rfl rfl rfl)
    (by simp [linearGemmCfg, tileW, GemmTileConfig.sharedB, Region.extents, denseAxes])
    (by simp [linearGemmCfg, GemmTileConfig.sharedB, denseAxes])
    (Nat.le_refl blockK)

theorem linearGemmCfg_gemm_admits (gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ v : Nat) :
    let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_
    gemmAdmits supportConservative (.cta cfg.cta) (cfg.sharedA v) (cfg.sharedB v) cfg.accumC
      (cfg.sharedA v).extents (cfg.sharedB v).extents cfg.accumC.extents false true = true := by
  intro cfg
  refine gemmAdmits_parametric (d := d) (blockM := blockM) (blockN := blockN) (blockK := blockK)
    (linear_ss_supportConservative cfg.cta _ _ _ rfl rfl true)
    (by simp [cfg, linearGemmCfg, GemmTileConfig.sharedA, ownTile])
    (by simp [cfg, linearGemmCfg, GemmTileConfig.sharedB, ownTile])
    rfl rfl rfl rfl ?_
    (by simp [cfg, linearGemmCfg, GemmTileConfig.sharedA, fragmentSpace])
    (by simp [cfg, linearGemmCfg, GemmTileConfig.sharedB, fragmentSpace])
    rfl rfl
    (Or.inl (by simp [cfg, linearGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedA]))
    (Or.inl (by simp [cfg, linearGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedB]))
  rw [gemmDims?_eq_some]
  simp [cfg, linearGemmCfg, GemmTileConfig.sharedA, GemmTileConfig.sharedB, GemmTileConfig.accumC,
    Region.extents, denseAxes]

theorem linearGemmCfg_epilogue_admits (gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (hgridN : 0 < gridN) (bx by_ : Nat) :
    copyAdmits (.cta (linearCta bx by_))
      (linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_).accumC
      (linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_).tileC = true := by
  have hle : blockN ≤ gridN * blockN := Nat.le_mul_of_pos_left blockN hgridN
  refine copyAdmits_rank2_diff_space (rows := blockM) (cols := blockN) (stride := gridN * blockN)
    (by simp [linearGemmCfg, GemmTileConfig.accumC, copySpace])
    (by simp [linearGemmCfg, tileY, addr, copySpace, linearCta])
    (by simp [linearGemmCfg, GemmTileConfig.accumC, tileY, addr])
    (linearDType_copyDTypes_fp32_to d _ _ rfl rfl rfl rfl)
    (by simp [linearGemmCfg, GemmTileConfig.accumC, tileY, Region.extents, denseAxes])
    rfl hle

/-! ## 6. Optional bias `T.Parallel(blockM, blockN)` loop: AST `Expr.step` + signed A5.7 -/

/-- Exact body statement of `biasParallelStmt`:
`C_local[i, j] = C_local[i, j] + B[bx * blockN + j]`. -/
def biasIterStmt (blockN : Nat) : Statement :=
  .assign (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
    (.binary .add
      (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
      (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))]))

/-- Frame used to evaluate one iteration `(i, j)` of the `T.Parallel(blockM, blockN)` bias loop. -/
def biasIterFrame (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ : DistState) : Expr.Frame :=
  { memory := σ
    names :=
      [ (`j, .integer j),
        (`i, .integer i),
        (`bx, .integer bx),
        (`C_local, .region (accumC blockM blockN bx by_)),
        (`B, .region (globalBiasRegion (gridN * blockN) d)) ]
    fixed := [`bx, `C_local, `B]
    floats := some (.real R) }

/-- Execute one iteration `(i, j)` of `biasParallelStmt` directly via A3.4-f `Expr.step`. -/
def execBiasIter (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ : DistState) : Option DistState :=
  match Expr.step (biasIterFrame R gridN blockM blockN d bx by_ i j σ) (biasIterStmt blockN) with
  | .ok f' => some f'.memory
  | .error _ => none

open private read floats floatOfTile from VeriTile.TileLang.DSL.Expr in
private theorem read_linear_cell (R : RoundingModel) (names : List (Name × Scalar))
    (fixed : List Name) (σ : DistState) (p : Addr) (d : LinearDType) :
    read ⟨σ, names, fixed, some (.real R)⟩ { base := p, axes := [], dtype := d.toTileDType } =
      match (σ.cell p).readAs d.toFloatDType.toTileDType with
      | some v => .ok (.float d.toFloatDType (d.toFloatDType.toWithBot v))
      | none => .error "buffer cell does not hold the buffer dtype" := by
  have hread : ∀ (f : Frame) (r : Expr.Region), read f r = (do
      unless r.axes.isEmpty do throw "vector-valued slice load is unsupported"
      let cell := f.memory.cell r.base
      match r.dtype with
      | .int =>
        let some i := cell.readAs .int | throw "buffer cell is not an integer"
        return if r.int64 then .int64 (Int64.ofInt i).toInt else .integer ((Int32.ofInt i).toInt)
      | .bool =>
        let some b := cell.readAs .bool | throw "buffer cell is not boolean"
        return .boolean b
      | t =>
        let some d := floatOfTile t | throw "unsupported buffer element dtype"
        let _ ← floats f
        let some v := cell.readAs d.toTileDType | throw "buffer cell does not hold the buffer dtype"
        return .float d (d.toWithBot v)) := fun _ _ => rfl
  rw [hread]
  cases d <;> (
    dsimp only [LinearDType.toTileDType, LinearDType.toFloatDType, FloatDType.toTileDType,
      floatOfTile, floats, List.isEmpty, bind, Except.bind, pure, Except.pure]
    cases (σ.cell p).readAs _ <;> rfl)

open private int32 from VeriTile.TileLang.DSL.Expr in
private theorem int32_of_nat (k : Nat) (hk : k < 2 ^ 31) :
    int32 (k : Int) = .ok (.integer (k : Int)) := by
  unfold int32
  split
  · rfl
  · rename_i h
    exfalso
    apply h
    rw [Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq]
    omega

open private int32 from VeriTile.TileLang.DSL.Expr in
private theorem int32_eq_ok (x : Int) (s : Scalar) (hs : int32 x = .ok s) :
    s = .integer x := by
  unfold int32 at hs
  split at hs
  · simp only [bind, Except.bind, pure, Except.pure] at hs
    injection hs with hs'
    exact hs'.symm
  · simp only [bind, Except.bind] at hs
    cases hs

private theorem eval_bias_bx (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ : DistState) :
    Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) (.ident `bx) =
      .ok (.integer (bx : Int)) := by
  rw [Expr.eval]
  simp only [biasIterFrame, List.lookup,
    show (`bx == `j) = false by decide, show (`bx == `i) = false by decide,
    beq_self_eq_true]
  rfl

private theorem eval_bias_j (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ : DistState) :
    Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) (.ident `j) =
      .ok (.integer (j : Int)) := by
  rw [Expr.eval]
  simp only [biasIterFrame, List.lookup, beq_self_eq_true]
  rfl

private theorem eval_bias_i (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ : DistState) :
    Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) (.ident `i) =
      .ok (.integer (i : Int)) := by
  rw [Expr.eval]
  simp only [biasIterFrame, List.lookup,
    show (`i == `j) = false by decide, beq_self_eq_true]
  rfl

private theorem eval_bias_bN_of_lt (R : RoundingModel) (gridN blockM blockN : Nat)
    (d : LinearDType) (bx by_ i j : Nat) (σ : DistState) (h : blockN < 2 ^ 31) :
    Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) (.integer blockN) =
      .ok (.integer (blockN : Int)) := by
  rw [Expr.eval]
  simp only [h, ↓reduceIte, bind, Except.bind, pure, Except.pure]

private theorem eval_bias_bN_eq_ok (R : RoundingModel) (gridN blockM blockN : Nat)
    (d : LinearDType) (bx by_ i j : Nat) (σ : DistState) (s : Scalar)
    (hs : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) (.integer blockN) = .ok s) :
    s = .integer (blockN : Int) := by
  rw [Expr.eval] at hs
  split at hs
  · simp only [bind, Except.bind, pure, Except.pure] at hs
    injection hs with hs'
    exact hs'.symm
  · simp only [bind, Except.bind] at hs
    cases hs

open private binary from VeriTile.TileLang.DSL.Expr in
private theorem eval_bias_bin (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ : DistState) (op : Binary) (a b : Value)
    (h1 : op ≠ .and) (h2 : op ≠ .or) :
    Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) (.binary op a b) =
      match Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) a with
      | .error e => .error e
      | .ok x => match Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) b with
        | .error e => .error e
        | .ok y => binary (some (.real R)) op x y := by
  rw [Expr.eval]
  · cases Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) a
    · rfl
    · cases Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) b <;> rfl
  · exact h1
  · exact h2

open private binary int32 from VeriTile.TileLang.DSL.Expr in
private theorem binary_int_mul (fl : Option Floats) (a b : Int) :
    binary fl .mul (.integer a) (.integer b) = int32 (a * b) := rfl

open private binary int32 from VeriTile.TileLang.DSL.Expr in
private theorem binary_int_add (fl : Option Floats) (a b : Int) :
    binary fl .add (.integer a) (.integer b) = int32 (a + b) := rfl

private theorem eval_bias_idx_val (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ : DistState)
    (hblockN31 : blockN < 2 ^ 31) (hbxN31 : bx * blockN < 2 ^ 31)
    (hcol31 : bx * blockN + j < 2 ^ 31) :
    Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ)
      (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j)) =
      .ok (.integer ((bx * blockN + j : Nat) : Int)) := by
  have hmul : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ)
      (.binary .mul (.ident `bx) (.integer blockN)) =
      .ok (.integer ((bx * blockN : Nat) : Int)) := by
    rw [eval_bias_bin _ _ _ _ _ _ _ _ _ _ .mul _ _ (fun h => by cases h) (fun h => by cases h),
        eval_bias_bx, eval_bias_bN_of_lt _ _ _ _ _ _ _ _ _ _ hblockN31]
    dsimp only
    rw [binary_int_mul, ← Nat.cast_mul]
    exact int32_of_nat (bx * blockN) hbxN31
  rw [eval_bias_bin _ _ _ _ _ _ _ _ _ _ .add _ _ (fun h => by cases h) (fun h => by cases h),
      hmul, eval_bias_j]
  dsimp only
  rw [binary_int_add, ← Nat.cast_add]
  exact int32_of_nat (bx * blockN + j) hcol31

private theorem eval_bias_idx_eq_ok (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ : DistState) (sc : Scalar)
    (hidx : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ)
      (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j)) = .ok sc) :
    sc = .integer ((bx * blockN + j : Nat) : Int) := by
  rw [eval_bias_bin _ _ _ _ _ _ _ _ _ _ .add _ _ (fun h => by cases h) (fun h => by cases h),
      eval_bias_j] at hidx
  cases hm : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ)
      (.binary .mul (.ident `bx) (.integer blockN)) with
  | error _ => rw [hm] at hidx; cases hidx
  | ok vm =>
    rw [hm] at hidx
    dsimp only at hidx
    rw [eval_bias_bin _ _ _ _ _ _ _ _ _ _ .mul _ _ (fun h => by cases h) (fun h => by cases h),
        eval_bias_bx] at hm
    cases hbN : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ) (.integer blockN) with
    | error _ => rw [hbN] at hm; cases hm
    | ok vbN =>
      rw [hbN] at hm
      dsimp only at hm
      have hv := eval_bias_bN_eq_ok _ _ _ _ _ _ _ _ _ _ vbN hbN
      subst hv
      rw [binary_int_mul] at hm
      have hvm := int32_eq_ok _ _ hm
      subst hvm
      rw [binary_int_add] at hidx
      have hsc := int32_eq_ok _ _ hidx
      rw [hsc]
      congr 1

private theorem eval_bias_idx_indep (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ i j : Nat) (σ₁ σ₂ : DistState) :
    Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ₁)
      (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j)) =
    Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ₂)
      (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j)) := by
  have hbN : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ₁) (.integer blockN) =
      Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ₂) (.integer blockN) := by
    rw [Expr.eval, Expr.eval]
  have hmul : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ₁)
      (.binary .mul (.ident `bx) (.integer blockN)) =
      Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ i j σ₂)
      (.binary .mul (.ident `bx) (.integer blockN)) := by
    rw [eval_bias_bin _ _ _ _ _ _ _ _ _ _ .mul _ _ (fun h => by cases h) (fun h => by cases h),
        eval_bias_bin _ _ _ _ _ _ _ _ _ _ .mul _ _ (fun h => by cases h) (fun h => by cases h),
        eval_bias_bx, eval_bias_bx, hbN]
  rw [eval_bias_bin _ _ _ _ _ _ _ _ _ _ .add _ _ (fun h => by cases h) (fun h => by cases h),
      eval_bias_bin _ _ _ _ _ _ _ _ _ _ .add _ _ (fun h => by cases h) (fun h => by cases h),
      hmul, eval_bias_j, eval_bias_j]

open private assign lookupView binary integer floatBinary floatPair
  target wider castTo floats floatOfTile from VeriTile.TileLang.DSL.Expr in
/-- Exact `Expr.step` evaluation of one bias-addition iteration `(lm, ln)`. -/
theorem execBiasIter_eq (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (hNBound : gridN * blockN < 2 ^ 31) (_hMBound : blockM < 2 ^ 31)
    (bx : Fin gridN) (by_ : Nat) (lm : Fin blockM) (ln : Fin blockN)
    (acc bval : ℝ) (σ : DistState)
    (hC : σ.cell ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val]) = ⟨.fp32, some acc⟩)
    (hB : σ.cell (addr `B (bx.val * blockN + ln.val)) = cellOf d bval)
    (hRoundB : d ≠ .fp32 → R.round .fp32 bval = bval) :
    execBiasIter R gridN blockM blockN d bx.val by_ lm.val ln.val σ =
      some (σ.putCell ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val])
        ⟨.fp32, some (acc + bval)⟩) := by
  have hcol : bx.val * blockN + ln.val < gridN * blockN := by
    have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hblockN31 : blockN < 2 ^ 31 := by
    have : blockN ≤ gridN * blockN := Nat.le_mul_of_pos_left blockN (Nat.zero_lt_of_lt bx.isLt)
    omega
  have hbxN31 : bx.val * blockN < 2 ^ 31 := by omega
  have hcol31 : bx.val * blockN + ln.val < 2 ^ 31 := Nat.lt_trans hcol hNBound
  let fr := biasIterFrame R gridN blockM blockN d bx.val by_ lm.val ln.val σ
  have h_eval_idx := eval_bias_idx_val R gridN blockM blockN d bx.val by_ lm.val ln.val σ
    hblockN31 hbxN31 hcol31
  have h_sub_ij : Expr.subscripts fr [.atIndex (.ident `i), .atIndex (.ident `j)] =
      .ok [.point (lm.val : Int), .point (ln.val : Int)] := by
    simp only [Expr.subscripts, fr, eval_bias_i, eval_bias_j, integer,
      bind, Except.bind, pure, Except.pure]
  have h_lk_C : lookupView fr `C_local = .ok (accumC blockM blockN bx.val by_) := by
    simp only [lookupView, fr, biasIterFrame, List.lookup,
      show (`C_local == `j) = false by decide, show (`C_local == `i) = false by decide,
      show (`C_local == `bx) = false by decide, beq_self_eq_true]
  have h_lk_B : lookupView fr `B = .ok (globalBiasRegion (gridN * blockN) d) := by
    simp only [lookupView, fr, biasIterFrame, List.lookup,
      show (`B == `j) = false by decide, show (`B == `i) = false by decide,
      show (`B == `bx) = false by decide, show (`B == `C_local) = false by decide,
      beq_self_eq_true]
  have h_sel_C : (accumC blockM blockN bx.val by_).select
      [.point (lm.val : Int), .point (ln.val : Int)] =
      .ok { accumC blockM blockN bx.val by_ with
            base := (accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val], axes := [] } :=
    (select_points (v := accumC blockM blockN bx.val by_) (idx := [lm.val, ln.val])).2
      ⟨by simp [accumC, Region.extents, denseAxes, inBounds, lm.isLt, ln.isLt], rfl⟩
  have h_sel_B : (globalBiasRegion (gridN * blockN) d).select
      [.point ((bx.val * blockN + ln.val : Nat) : Int)] =
      .ok { globalBiasRegion (gridN * blockN) d with
            base := (globalBiasRegion (gridN * blockN) d).addrAt [bx.val * blockN + ln.val],
            axes := [] } :=
    (select_points (v := globalBiasRegion (gridN * blockN) d)
      (idx := [bx.val * blockN + ln.val])).2
      ⟨by simp [globalBiasRegion, Region.extents, denseAxes, inBounds, hcol], rfl⟩
  have hB_addr : (globalBiasRegion (gridN * blockN) d).addrAt [bx.val * blockN + ln.val] =
      addr `B (bx.val * blockN + ln.val) := by
    simp [globalBiasRegion, Region.addrAt, denseAxes, offsetOf, addr]
  have h_eval_C : Expr.eval fr
      (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)]) =
      .ok (.float .fp32 (some acc)) := by
    rw [Expr.eval, h_lk_C, h_sub_ij]
    simp only [bind, Except.bind, h_sel_C]
    rw [show ({ accumC blockM blockN bx.val by_ with
        base := (accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val], axes := [] } : Expr.Region) =
        { base := (accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val], axes := [],
          dtype := LinearDType.fp32.toTileDType } from rfl]
    dsimp only [fr, biasIterFrame]
    rw [read_linear_cell (d := .fp32), hC]
    rfl
  have h_sub_B : Expr.subscripts fr
      [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))] =
      .ok [.point ((bx.val * blockN + ln.val : Nat) : Int)] := by
    simp only [Expr.subscripts, fr, h_eval_idx, bind, Except.bind, integer, pure, Except.pure]
  have h_eval_B : Expr.eval fr
      (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))]) =
      .ok (.float d.toFloatDType (some bval)) := by
    rw [Expr.eval, h_lk_B, h_sub_B]
    simp only [bind, Except.bind, h_sel_B]
    rw [show ({ globalBiasRegion (gridN * blockN) d with
        base := (globalBiasRegion (gridN * blockN) d).addrAt [bx.val * blockN + ln.val], axes := [] } : Expr.Region) =
        { base := addr `B (bx.val * blockN + ln.val), axes := [], dtype := d.toTileDType } from by
          rw [hB_addr]; rfl]
    dsimp only [fr, biasIterFrame]
    rw [read_linear_cell (d := d), hB]
    cases d <;> rfl
  have h_eval_rhs : Expr.eval fr
      (.binary .add
        (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
        (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))])) =
      .ok (.float .fp32 (some (acc + bval))) := by
    rw [eval_bias_bin _ _ _ _ _ _ _ _ _ _ .add _ _ (fun h => by cases h) (fun h => by cases h)]
    rw [show biasIterFrame R gridN blockM blockN d bx.val by_ lm.val ln.val σ = fr from rfl]
    rw [h_eval_C, h_eval_B]
    dsimp only
    cases d with
    | fp32 =>
      simp only [LinearDType.toFloatDType, binary, floatBinary, floatPair,
        target, wider, castTo, WithBot.realAdd, beq_self_eq_true, ↓reduceIte, bind, Except.bind,
        pure, Except.pure]
      rfl
    | fp16 =>
      have hrb := hRoundB (by decide)
      have h1 : (FloatDType.fp32 == FloatDType.fp16) = false := rfl
      have h2 : (FloatDType.fp16 == FloatDType.fp32) = false := rfl
      have h3 : (FloatDType.fp16 == FloatDType.real) = false := rfl
      simp only [LinearDType.toFloatDType, binary, floatBinary, floatPair,
        target, wider, castTo, h1, h2, h3, beq_self_eq_true, Bool.false_eq_true, Bool.true_or,
        Bool.false_or, ↓reduceIte, RoundingModel.roundW, WithBot.realAdd,
        bind, Except.bind, pure, Except.pure]
      dsimp only [Floats.real, WithBot.map, Option.map]
      rw [hrb]
      rfl
    | bf16 =>
      have hrb := hRoundB (by decide)
      have h1 : (FloatDType.fp32 == FloatDType.bf16) = false := rfl
      have h2 : (FloatDType.bf16 == FloatDType.fp32) = false := rfl
      have h3 : (FloatDType.bf16 == FloatDType.real) = false := rfl
      simp only [LinearDType.toFloatDType, binary, floatBinary, floatPair,
        target, wider, castTo, h1, h2, h3, beq_self_eq_true, Bool.false_eq_true, Bool.true_or,
        Bool.false_or, ↓reduceIte, RoundingModel.roundW, WithBot.realAdd,
        bind, Except.bind, pure, Except.pure]
      dsimp only [Floats.real, WithBot.map, Option.map]
      rw [hrb]
      rfl
  unfold execBiasIter
  let resMem := σ.putCell ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val])
    ⟨.fp32, some (acc + bval)⟩
  have hstep_eq : Expr.step fr (biasIterStmt blockN) = .ok { fr with memory := resMem } := by
    unfold biasIterStmt
    rw [Expr.step, h_eval_rhs]
    simp only [bind, Except.bind, assign, h_lk_C, h_sub_ij, h_sel_C]
    have hdtype : (accumC blockM blockN bx.val by_).dtype = .fp32 := rfl
    have hspace : ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val]).space =
        .fragment (linearCta bx.val by_) := rfl
    simp only [fr, biasIterFrame, hdtype, hspace, List.isEmpty, ↓reduceIte, floatOfTile, floats,
      Expr.storeCell, beq_self_eq_true, show (FloatDType.fp32 == FloatDType.real) = false by rfl,
      Bool.false_eq_true, MemCell.of, FloatDType.ofWithBot, FloatDType.toTileDType,
      pure, Except.pure, resMem]
  rw [hstep_eq]

/-- Canonical 2D iteration order `(lm, ln)` for `for i, j in T.Parallel(blockM, blockN)`. -/
def tileCoords (blockM blockN : Nat) : List (Fin blockM × Fin blockN) :=
  (List.finRange blockM).flatMap fun lm => (List.finRange blockN).map fun ln => (lm, ln)

theorem tileCoords_nodup (blockM blockN : Nat) : (tileCoords blockM blockN).Nodup := by
  unfold tileCoords
  rw [List.nodup_flatMap]
  refine ⟨fun lm _ => (List.nodup_finRange blockN).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
  exact (List.nodup_finRange blockM).imp fun {a b} hne => by
    dsimp [Function.onFun]
    rw [List.disjoint_left]
    intro p hp hq
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hp
    obtain ⟨_, _, heq⟩ := List.mem_map.1 hq
    exact hne (Prod.mk.inj heq).1.symm

theorem mem_tileCoords (blockM blockN : Nat) (p : Fin blockM × Fin blockN) :
    p ∈ tileCoords blockM blockN := by
  rcases p with ⟨lm, ln⟩
  unfold tileCoords
  rw [List.mem_flatMap]
  exact ⟨lm, List.mem_finRange lm, List.mem_map.2 ⟨ln, List.mem_finRange ln, rfl⟩⟩

/-- S3 `Segment` for one iteration `(lm, ln)` of the `T.Parallel(blockM, blockN)` bias loop,
backed by `execBiasIter` (A3.4-f `Expr.step`) so signed A5.7 `Parallel.Obligation`,
`Parallel.runAll_perm`, and `Parallel.runAll_threads` apply directly. -/
def biasIterSegment (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ : Nat) (agent : Agent) (p : Fin blockM × Fin blockN) : Segment where
  agent := agent
  reads _ := {(accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val],
              addr `B (bx * blockN + p.2.val)}
  writes _ := {(accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]}
  run σ := execBiasIter R gridN blockM blockN d bx by_ p.1.val p.2.val σ

private theorem distState_ext {σ τ : DistState} (hn : σ.numRanks = τ.numRanks)
    (hc : σ.cell = τ.cell) (hx : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ; simp_all

private theorem setView_putCell_local {a : Agent} {c : Cta} (ha : a.cta? = some c) {dst : Addr}
    (hv : ViewName.Visible a dst) (σ : DistState) (v : MemCell) :
    σ.setView a ((σ.putCell dst v).view a) = σ.putCell dst v := by
  conv => rhs; rw [← DistState.setView_view (σ.putCell dst v) a]
  apply distState_ext
  · cases a <;> rfl
  · funext p
    rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
    by_cases hp : ViewName.Visible a p
    · rw [DistState.cell_setSubView_of_visible _ ha _ _ hp,
          DistState.cell_setSubView_of_visible _ ha _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
          DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
      have hne : p ≠ dst := fun e => hp (e ▸ hv)
      exact (DistState.cell_putCell_ne σ hne v).symm
  · cases a <;> rfl

open private assign lookupView integer floats floatOfTile from VeriTile.TileLang.DSL.Expr in
private theorem execBiasIter_eq_putCell (R : RoundingModel) (gridN blockM blockN : Nat)
    (d : LinearDType) (bx by_ : Nat) (p : Fin blockM × Fin blockN) (σ σ' : DistState)
    (h : execBiasIter R gridN blockM blockN d bx by_ p.1.val p.2.val σ = some σ') :
    ∃ val : MemCell, σ' = σ.putCell ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) val := by
  unfold execBiasIter at h
  cases hs : Expr.step (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ)
      (biasIterStmt blockN) with
  | error e => rw [hs] at h; cases h
  | ok f' =>
    rw [hs] at h
    injection h with hmem
    subst hmem
    unfold Expr.step biasIterStmt at hs
    dsimp only at hs
    let rhs : Value :=
      .binary .add
        (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
        (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))])
    cases he : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ) rhs with
    | error _ =>
      change (Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ) rhs >>=
        fun v => assign (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ)
          (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)]) v) = .ok f' at hs
      rw [he] at hs; cases hs
    | ok v =>
      change (Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ) rhs >>=
        fun v => assign (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ)
          (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)]) v) = .ok f' at hs
      rw [he] at hs
      have hsubs : Expr.subscripts (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ)
          [.atIndex (.ident `i), .atIndex (.ident `j)] =
          .ok [.point (Int.ofNat p.1.val), .point (Int.ofNat p.2.val)] := by
        simp only [Expr.subscripts, Expr.eval, biasIterFrame, List.lookup,
          show (`i == `j) = false by decide, beq_self_eq_true,
          integer, bind, Except.bind, pure, Except.pure]
        rfl
      have hsel : (accumC blockM blockN bx by_).select
          [.point (Int.ofNat p.1.val), .point (Int.ofNat p.2.val)] =
          .ok { accumC blockM blockN bx by_ with
                base := (accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val], axes := [] } :=
        (select_points (v := accumC blockM blockN bx by_) (idx := [p.1.val, p.2.val])).2
          ⟨by simp [accumC, Region.extents, denseAxes, inBounds, p.1.isLt, p.2.isLt], rfl⟩
      have hlkC : lookupView (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ) `C_local =
          .ok (accumC blockM blockN bx by_) := by
        simp only [lookupView, biasIterFrame, List.lookup,
          show (`C_local == `j) = false by decide, show (`C_local == `i) = false by decide,
          show (`C_local == `bx) = false by decide, beq_self_eq_true]
      simp only [bind, Except.bind, assign, hlkC, hsubs, hsel] at hs
      simp only [biasIterFrame, accumC, List.isEmpty, ↓reduceIte, floatOfTile, floats,
        pure, Except.pure] at hs
      cases v with
      | integer _ | int64 _ | float _ _ =>
        injection hs with hf; subst hf; exact ⟨_, rfl⟩
      | _ => cases hs

private theorem biasIterSegment_keepsLocal (R : RoundingModel) (gridN blockM blockN : Nat)
    (d : LinearDType) (bx by_ : Nat) (agent : Agent) (p : Fin blockM × Fin blockN) :
    Parallel.KeepsLocal (biasIterSegment R gridN blockM blockN d bx by_ agent p) := by
  intro σ σ' hrun
  obtain ⟨val, rfl⟩ := execBiasIter_eq_putCell R gridN blockM blockN d bx by_ p σ σ' hrun
  rfl

open private assign lookupView integer floats floatOfTile
  from VeriTile.TileLang.DSL.Expr in
private theorem biasIterSegment_sound (R : RoundingModel) (gridN blockM blockN : Nat)
    (d : LinearDType) (bx by_ : Nat) (agent : Agent)
    (hact : agent.cta? = some (linearCta bx by_))
    (p : Fin blockM × Fin blockN) :
    (biasIterSegment R gridN blockM blockN d bx by_ agent p).FootprintSound := by
  have hvis : ViewName.Visible agent ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) := by
    rw [ViewName.visible_iff_accessible]
    cases agent <;> simp [Agent.cta?, Accessible, Agent.within, accumC, Region.addrAt, fragAddr] at hact ⊢
    all_goals exact hact
  refine ⟨?_, ?_, ?_⟩
  · -- frame
    intro σ σ' hrun q hq
    have hq' : q ≠ (accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val] := by
      simpa [biasIterSegment] using hq
    obtain ⟨val, rfl⟩ := execBiasIter_eq_putCell R gridN blockM blockN d bx by_ p σ σ' hrun
    exact DistState.cell_putCell_ne σ hq' val
  · -- confined
    intro σ σ' hrun
    obtain ⟨val, rfl⟩ := execBiasIter_eq_putCell R gridN blockM blockN d bx by_ p σ σ' hrun
    exact ⟨⟨_, (setView_putCell_local hact hvis σ val).symm⟩,
      fun b _ _ => DistState.sameLocal_putCell σ _ _ b⟩
  · -- reads_determine
    intro σ₁ σ₂ hread hloc
    refine ⟨rfl, rfl, ?_⟩
    intro σ₁' hrun₁
    have hCeq : σ₁.cell ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) =
        σ₂.cell ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) :=
      hread _ (Or.inl rfl)
    have hBeq : σ₁.cell (addr `B (bx * blockN + p.2.val)) =
        σ₂.cell (addr `B (bx * blockN + p.2.val)) :=
      hread _ (Or.inr rfl)
    have hC_sel : (accumC blockM blockN bx by_).select
        [.point (Int.ofNat p.1.val), .point (Int.ofNat p.2.val)] =
        .ok { accumC blockM blockN bx by_ with
              base := (accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val], axes := [] } :=
      (select_points (v := accumC blockM blockN bx by_) (idx := [p.1.val, p.2.val])).2
        ⟨by simp [accumC, Region.extents, denseAxes, inBounds, p.1.isLt, p.2.isLt], rfl⟩
    let rhs : Value :=
      .binary .add
        (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
        (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))])
    have hsubs_eq : ∀ σ, Expr.subscripts (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ)
        [.atIndex (.ident `i), .atIndex (.ident `j)] =
        .ok [.point (Int.ofNat p.1.val), .point (Int.ofNat p.2.val)] := fun _ => by
      simp only [Expr.subscripts, eval_bias_i, eval_bias_j, integer,
        bind, Except.bind, pure, Except.pure]
      rfl
    have hlkC : ∀ σ, lookupView (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ) `C_local =
        .ok (accumC blockM blockN bx by_) := fun _ => by
      simp only [lookupView, biasIterFrame, List.lookup,
        show (`C_local == `j) = false by decide, show (`C_local == `i) = false by decide,
        show (`C_local == `bx) = false by decide, beq_self_eq_true]
    have hlkB : ∀ σ, lookupView (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ) `B =
        .ok (globalBiasRegion (gridN * blockN) d) := fun _ => by
      simp only [lookupView, biasIterFrame, List.lookup,
        show (`B == `j) = false by decide, show (`B == `i) = false by decide,
        show (`B == `bx) = false by decide, show (`B == `C_local) = false by decide,
        beq_self_eq_true]
    have heval_eq :
        Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₁) rhs =
        Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₂) rhs := by
      have hidx_eq := eval_bias_idx_indep R gridN blockM blockN d bx by_ p.1.val p.2.val σ₁ σ₂
      have hB_eval_eq :
          Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₁)
            (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))]) =
          Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₂)
            (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))]) := by
        rw [Expr.eval, Expr.eval, hlkB σ₁, hlkB σ₂]
        simp only [Expr.subscripts, bind, Except.bind, pure, Except.pure]
        rw [← hidx_eq]
        cases hidx : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₁)
            (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j)) with
        | error _ => rfl
        | ok sc =>
          have hsc := eval_bias_idx_eq_ok R gridN blockM blockN d bx by_ p.1.val p.2.val σ₁ sc hidx
          subst hsc
          simp only [integer]
          cases hselB : (globalBiasRegion (gridN * blockN) d).select
              [.point ((bx * blockN + p.2.val : Nat) : Int)] with
          | error _ => rfl
          | ok regB =>
            have hregB_eq : regB = { base := addr `B (bx * blockN + p.2.val), axes := [],
                                     dtype := d.toTileDType } := by
              have hpt := (select_points (v := globalBiasRegion (gridN * blockN) d)
                (idx := [bx * blockN + p.2.val])).1 hselB
              simpa [globalBiasRegion, Region.addrAt, denseAxes, offsetOf, addr] using hpt.2
            subst hregB_eq
            dsimp only [biasIterFrame]
            rw [read_linear_cell (d := d), read_linear_cell (d := d), hBeq]
      have hC_eval_eq :
          Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₁)
            (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)]) =
          Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₂)
            (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)]) := by
        rw [Expr.eval, Expr.eval, hlkC σ₁, hlkC σ₂, hsubs_eq σ₁, hsubs_eq σ₂]
        simp only [bind, Except.bind, hC_sel]
        rw [show ({ accumC blockM blockN bx by_ with
            base := (accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val], axes := [] } : Expr.Region) =
            { base := (accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val], axes := [],
              dtype := LinearDType.fp32.toTileDType } from rfl]
        dsimp only [biasIterFrame]
        rw [read_linear_cell (d := .fp32), read_linear_cell (d := .fp32), hCeq]
      unfold rhs
      rw [eval_bias_bin _ _ _ _ _ _ _ _ _ _ .add _ _ (fun h => by cases h) (fun h => by cases h),
          eval_bias_bin _ _ _ _ _ _ _ _ _ _ .add _ _ (fun h => by cases h) (fun h => by cases h),
          hC_eval_eq, hB_eval_eq]
    unfold biasIterSegment execBiasIter at hrun₁ ⊢
    dsimp only at hrun₁ ⊢
    unfold Expr.step biasIterStmt at hrun₁ ⊢
    dsimp only at hrun₁ ⊢
    cases he : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₁) rhs with
    | error e =>
      simp only [rhs] at he
      simp only [he, bind, Except.bind] at hrun₁
      cases hrun₁
    | ok v =>
      have he₂ : Expr.eval (biasIterFrame R gridN blockM blockN d bx by_ p.1.val p.2.val σ₂) rhs = .ok v :=
        heval_eq.symm.trans he
      simp only [rhs] at he he₂
      simp only [he, he₂, bind, Except.bind, assign, hlkC, hsubs_eq, hC_sel] at hrun₁ ⊢
      simp only [biasIterFrame, accumC, pure, Except.pure, List.isEmpty, ↓reduceIte,
        floatOfTile, floats] at hrun₁ ⊢
      have hsame_put : ∀ val : MemCell,
          DistState.SameLocal agent
            (σ₁.putCell ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) val)
            (σ₂.putCell ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) val) := by
        intro val
        have hlv : ∀ (s : DistState) (p0 : Addr) (c0 : MemCell),
            ((s.putCell p0 c0).view agent).regs = (s.view agent).regs ∧
            ((s.putCell p0 c0).view agent).pids = (s.view agent).pids ∧
            ((s.putCell p0 c0).view agent).undef = (s.view agent).undef ∧
            ((s.putCell p0 c0).view agent).numPids = (s.view agent).numPids := by
          intro s p0 c0; cases agent <;> exact ⟨rfl, rfl, rfl, rfl⟩
        have hv1 := hlv σ₁ ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) val
        have hv2 := hlv σ₂ ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) val
        dsimp only [biasIterSegment] at hloc
        unfold DistState.SameLocal at hloc ⊢
        cases hv1_eq : (σ₁.putCell ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) val).view agent
        cases hv2_eq : (σ₂.putCell ((accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val]) val).view agent
        cases h1_eq : σ₁.view agent
        cases h2_eq : σ₂.view agent
        simp_all
      cases v with
      | integer _ | int64 _ | float _ _ =>
        injection hrun₁ with h1
        subst h1
        refine ⟨_, rfl, fun q hq => by simp [Set.mem_singleton_iff.1 hq], hsame_put _⟩
      | _ => cases hrun₁

/-- Signed A5.7 `Parallel.Obligation` for the 2D `for i, j in T.Parallel(blockM, blockN)` bias loop
in `linear_forward_bias`. -/
theorem bias_parallel_obligation (R : RoundingModel) (gridN blockM blockN : Nat)
    (d : LinearDType) (bx by_ : Nat) (σ : DistState) :
    Parallel.Obligation
      (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_)))
      (tileCoords blockM blockN) σ where
  nodup := tileCoords_nodup blockM blockN
  sound p _ := biasIterSegment_sound R gridN blockM blockN d bx by_ (.cta (linearCta bx by_)) rfl p
  apart p _ q _ hpq := by
    rw [Set.disjoint_left]
    intro a ha hb
    have ha' : a = (accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val] := by
      simpa [biasIterSegment] using ha
    subst ha'
    have hax : (accumC blockM blockN bx by_).axes = [⟨blockM, blockN⟩, ⟨blockN, 1⟩] := by
      simp [accumC, denseAxes]
    have hneq_C : (accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val] ≠
        (accumC blockM blockN bx by_).addrAt [q.1.val, q.2.val] := by
      intro heq
      have hidx := rank2_addrAt_inj hax (Nat.le_refl blockN)
        (by simp [accumC, Region.extents, denseAxes, inBounds, p.1.isLt, p.2.isLt])
        (by simp [accumC, Region.extents, denseAxes, inBounds, q.1.isLt, q.2.isLt]) heq
      apply hpq
      ext
      · exact (List.cons.inj hidx).1
      · exact (List.cons.inj (List.cons.inj hidx).2).1
    have hneq_B : (accumC blockM blockN bx by_).addrAt [p.1.val, p.2.val] ≠
        addr `B (bx * blockN + q.2.val) := by
      intro heq
      have hs := congrArg Addr.space heq
      simp [accumC, Region.addrAt, fragAddr, addr] at hs
    simp only [biasIterSegment, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hb
    rcases hb with (h | h) | h
    · exact hneq_C h
    · exact hneq_B h
    · exact hneq_C h
  agents p _ q _ _ :=
    Or.inr ⟨biasIterSegment_keepsLocal R gridN blockM blockN d bx by_ _ p,
            biasIterSegment_keepsLocal R gridN blockM blockN d bx by_ _ q⟩

/-- Signed A5.7 permutation & thread-independence corollary: every permutation `perm` of the
`blockM * blockN` iterations and every thread assignment `who` of `for i, j in T.Parallel(blockM, blockN)`
produces the exact same `DistState` as sequential row-major execution. -/
theorem bias_parallel_perm_and_threads (R : RoundingModel) (gridN blockM blockN : Nat)
    (d : LinearDType) (bx by_ : Nat)
    (perm : List (Fin blockM × Fin blockN)) (hperm : perm.Perm (tileCoords blockM blockN))
    (who : Fin blockM × Fin blockN → Nat × Nat) (σ : DistState) :
    Parallel.runAll
      (perm.map (fun p => biasIterSegment R gridN blockM blockN d bx by_
        (.thread (linearCta bx by_) (who p).1 (who p).2) p)) σ =
    Parallel.runAll
      ((tileCoords blockM blockN).map
        (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_)))) σ := by
  have hob := bias_parallel_obligation R gridN blockM blockN d bx by_ σ
  have h1 := Parallel.runAll_perm hob hperm
  have h2 : Parallel.runAll
      (perm.map (fun p => biasIterSegment R gridN blockM blockN d bx by_
        (.thread (linearCta bx by_) (who p).1 (who p).2) p)) σ =
      Parallel.runAll
        (perm.map (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_)))) σ := by
    have haux : ∀ (ls : List (Fin blockM × Fin blockN)) (s : DistState),
        Parallel.runAll
          (ls.map (fun p => biasIterSegment R gridN blockM blockN d bx by_
            (.thread (linearCta bx by_) (who p).1 (who p).2) p)) s =
        Parallel.runAll
          (ls.map (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_)))) s := by
      intro ls
      induction ls with
      | nil => intro _; rfl
      | cons p rest ih =>
        intro s
        simp only [List.map_cons, Parallel.runAll, biasIterSegment]
        cases execBiasIter R gridN blockM blockN d bx by_ p.1.val p.2.val s with
        | none => rfl
        | some s' => exact ih s'
    exact haux perm σ
  rw [h2, h1]

/-- Run the 2D `T.Parallel(blockM, blockN)` bias loop over `tileCoords blockM blockN`. -/
def runBiasLoop (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (bx by_ : Nat) (s : Option DistState) : Option DistState :=
  s.bind (Parallel.runAll
    ((tileCoords blockM blockN).map
      (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_)))))

open private DistState.project from VeriTile.Dist.State in
theorem runBiasLoop_agreesOutsideShared (R : RoundingModel) (gridN blockM blockN : Nat)
    (d : LinearDType) (bx by_ : Nat) {s₁ s₂ : Option DistState}
    (hag : OptAgreesOutsideShared (linearCta bx by_) s₁ s₂) :
    OptAgreesOutsideShared (linearCta bx by_)
      (runBiasLoop R gridN blockM blockN d bx by_ s₁)
      (runBiasLoop R gridN blockM blockN d bx by_ s₂) := by
  have hstep : ∀ (ls : List (Fin blockM × Fin blockN)) (o₁ o₂ : Option DistState),
      OptAgreesOutsideShared (linearCta bx by_) o₁ o₂ →
      OptAgreesOutsideShared (linearCta bx by_)
        (o₁.bind (Parallel.runAll (ls.map
          (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_))))))
        (o₂.bind (Parallel.runAll (ls.map
          (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_)))))) := by
    intro ls
    induction ls with
    | nil =>
      intro o₁ o₂ h
      cases o₁ <;> cases o₂ <;> exact h
    | cons p rest ih =>
      intro o₁ o₂ h
      have hbind : ∀ o : Option DistState,
          o.bind (Parallel.runAll ((p :: rest).map
            (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_))))) =
          (o.bind (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_)) p).run).bind
            (Parallel.runAll (rest.map
              (biasIterSegment R gridN blockM blockN d bx by_ (.cta (linearCta bx by_))))) := by
        intro o; cases o <;> rfl
      rw [hbind o₁, hbind o₂]
      apply ih
      cases o₁ with
      | none =>
        cases o₂ with
        | none => trivial
        | some _ => cases h
      | some σ₁ =>
        cases o₂ with
        | none => cases h
        | some σ₂ =>
          have hsound := biasIterSegment_sound R gridN blockM blockN d bx by_
            (.cta (linearCta bx by_)) rfl p
          have hloc : DistState.SameLocal (.cta (linearCta bx by_)) σ₁ σ₂ := by
            unfold DistState.SameLocal DistState.view DistState.block DistState.project
            simp [h.2.1]
          have hloc_symm : DistState.SameLocal (.cta (linearCta bx by_)) σ₂ σ₁ := by
            unfold DistState.SameLocal DistState.view DistState.block DistState.project
            simp [h.2.1]
          have hread : DistState.AgreesOn ((biasIterSegment R gridN blockM blockN d bx by_
              (.cta (linearCta bx by_)) p).reads σ₁) σ₁ σ₂ := by
            intro q hq
            simp only [biasIterSegment, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
            rcases hq with rfl | rfl
            · exact h.2.2 _ (by simp [accumC, Region.addrAt, fragAddr])
            · exact h.2.2 _ (by simp [addr])
          have hread_symm : DistState.AgreesOn ((biasIterSegment R gridN blockM blockN d bx by_
              (.cta (linearCta bx by_)) p).reads σ₂) σ₂ σ₁ := fun q hq => (hread q hq).symm
          have hdep₁ := (hsound.reads_determine σ₁ σ₂ hread hloc).2.2
          have hdep₂ := (hsound.reads_determine σ₂ σ₁ hread_symm hloc_symm).2.2
          simp only [Option.bind_some]
          cases hr1 : (biasIterSegment R gridN blockM blockN d bx by_
              (.cta (linearCta bx by_)) p).run σ₁ with
          | none =>
            cases hr2 : (biasIterSegment R gridN blockM blockN d bx by_
                (.cta (linearCta bx by_)) p).run σ₂ with
            | none => trivial
            | some σ₂' =>
              obtain ⟨_, h1, _, _⟩ := hdep₂ σ₂' hr2
              rw [hr1] at h1; cases h1
          | some σ₁' =>
            obtain ⟨σ₂', hr2, hagw, _⟩ := hdep₁ σ₁' hr1
            rw [hr2]
            have hkl1 := biasIterSegment_keepsLocal R gridN blockM blockN d bx by_ _ p σ₁ σ₁' hr1
            have hkl2 := biasIterSegment_keepsLocal R gridN blockM blockN d bx by_ _ p σ₂ σ₂' hr2
            refine ⟨?_, ?_, ?_⟩
            · rw [congrArg DistState.numRanks hkl1, congrArg DistState.numRanks hkl2]; exact h.1
            · rw [congrArg DistState.context hkl1, congrArg DistState.context hkl2]; exact h.2.1
            · intro q hq
              by_cases hqw : q ∈ (biasIterSegment R gridN blockM blockN d bx by_
                  (.cta (linearCta bx by_)) p).writes σ₁
              · exact hagw q hqw
              · rw [hsound.frame σ₁ σ₁' hr1 q hqw, hsound.frame σ₂ σ₂' hr2 q hqw]
                exact h.2.2 q hq
  exact hstep (tileCoords blockM blockN) s₁ s₂ hag

theorem runBiasLoop_spec (R : RoundingModel) (gridN blockM blockN : Nat) (d : LinearDType)
    (hNBound : gridN * blockN < 2 ^ 31) (hMBound : blockM < 2 ^ 31)
    (bx : Fin gridN) (by_ : Nat)
    (acc : Fin blockM → Fin blockN → ℝ) (b : Fin (gridN * blockN) → ℝ) (σ : DistState)
    (hC : ∀ (lm : Fin blockM) (ln : Fin blockN),
      σ.cell ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val]) = ⟨.fp32, some (acc lm ln)⟩)
    (hB : ∀ o : Fin (gridN * blockN), σ.cell (addr `B o.val) = cellOf d (b o))
    (hRoundB : ∀ o : Fin (gridN * blockN), d ≠ .fp32 → R.round .fp32 (b o) = b o) :
    ∃ σ', runBiasLoop R gridN blockM blockN d bx.val by_ (some σ) = some σ' ∧
      (∀ (lm : Fin blockM) (ln : Fin blockN),
        let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
          have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        σ'.cell ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val]) =
          ⟨.fp32, some (acc lm ln + b o)⟩) ∧
      (∀ q, q ∉ (accumC blockM blockN bx.val by_).cells → σ'.cell q = σ.cell q) := by
  have haxC : (accumC blockM blockN bx.val by_).axes = [⟨blockM, blockN⟩, ⟨blockN, 1⟩] := by
    simp [accumC, denseAxes]
  have haux : ∀ (ls : List (Fin blockM × Fin blockN)) (s : DistState)
      (f : Fin blockM → Fin blockN → ℝ),
      ls.Nodup →
      (∀ (lm : Fin blockM) (ln : Fin blockN),
        s.cell ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val]) = ⟨.fp32, some (f lm ln)⟩) →
      (∀ o : Fin (gridN * blockN), s.cell (addr `B o.val) = cellOf d (b o)) →
      ∃ s', Parallel.runAll
        (ls.map (biasIterSegment R gridN blockM blockN d bx.val by_ (.cta (linearCta bx.val by_)))) s =
          some s' ∧
        (∀ (lm : Fin blockM) (ln : Fin blockN),
          let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
            have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          s'.cell ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val]) =
            if (lm, ln) ∈ ls then ⟨.fp32, some (f lm ln + b o)⟩ else ⟨.fp32, some (f lm ln)⟩) ∧
        (∀ q, q ∉ (accumC blockM blockN bx.val by_).cells → s'.cell q = s.cell q) := by
    intro ls
    induction ls with
    | nil =>
      intro s f _ hf _
      exact ⟨s, rfl, fun lm ln => by simp [hf lm ln], fun _ _ => rfl⟩
    | cons p rest ih =>
      intro s f hnd hf hBs
      obtain ⟨hp_not, hrest_nd⟩ := List.nodup_cons.1 hnd
      rcases p with ⟨pm, pn⟩
      have ho_lt : bx.val * blockN + pn.val < gridN * blockN := by
        have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega
      let op : Fin (gridN * blockN) := ⟨bx.val * blockN + pn.val, ho_lt⟩
      have hstep1 := execBiasIter_eq R gridN blockM blockN d hNBound hMBound bx by_ pm pn
        (f pm pn) (b op) s (hf pm pn) (hBs op) (hRoundB op)
      let pAddr := (accumC blockM blockN bx.val by_).addrAt [pm.val, pn.val]
      let s₁ := s.putCell pAddr ⟨.fp32, some (f pm pn + b op)⟩
      let f₁ : Fin blockM → Fin blockN → ℝ := fun lm ln =>
        if lm = pm ∧ ln = pn then f pm pn + b op else f lm ln
      have hf₁ : ∀ (lm : Fin blockM) (ln : Fin blockN),
          s₁.cell ((accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val]) =
            ⟨.fp32, some (f₁ lm ln)⟩ := by
        intro lm ln
        by_cases hmeq : lm = pm ∧ ln = pn
        · rcases hmeq with ⟨rfl, rfl⟩
          simp [s₁, pAddr, f₁, DistState.putCell]
        · have hne : (accumC blockM blockN bx.val by_).addrAt [lm.val, ln.val] ≠ pAddr := by
            intro heq
            have hidx := rank2_addrAt_inj haxC (Nat.le_refl blockN)
              (by simp [accumC, Region.extents, denseAxes, inBounds, lm.isLt, ln.isLt])
              (by simp [accumC, Region.extents, denseAxes, inBounds, pm.isLt, pn.isLt]) heq
            exact hmeq ⟨Fin.ext (List.cons.inj hidx).1,
                        Fin.ext (List.cons.inj (List.cons.inj hidx).2).1⟩
          simp [s₁, f₁, hmeq, DistState.putCell, Function.update_of_ne hne, hf lm ln]
      have hB₁ : ∀ o : Fin (gridN * blockN), s₁.cell (addr `B o.val) = cellOf d (b o) := by
        intro o
        have hne : addr `B o.val ≠ pAddr := by
          intro heq
          have hs := congrArg Addr.space heq
          simp [pAddr, accumC, Region.addrAt, fragAddr, addr] at hs
        simp [s₁, DistState.putCell, Function.update_of_ne hne, hBs o]
      obtain ⟨s', hrest, hvals, hfr⟩ := ih s₁ f₁ hrest_nd hf₁ hB₁
      refine ⟨s', ?_, ?_, ?_⟩
      · simp only [List.map_cons, Parallel.runAll, biasIterSegment, hstep1, Option.bind_some]
        exact hrest
      · intro lm ln
        rw [hvals lm ln]
        by_cases hmeq : lm = pm ∧ ln = pn
        · rcases hmeq with ⟨rfl, rfl⟩
          simp [hp_not, f₁, op]
        · have hnotHead : (lm, ln) ≠ (pm, pn) := fun h => hmeq ⟨(Prod.mk.inj h).1, (Prod.mk.inj h).2⟩
          simp [List.mem_cons, hnotHead, f₁, hmeq]
      · intro q hq
        rw [hfr q hq]
        have hne : q ≠ pAddr := by
          intro heq; apply hq; rw [heq]
          exact mem_cells.2 (List.mem_map.2 ⟨[pm.val, pn.val],
            mem_indices.2 (by simp [accumC, Region.extents, denseAxes, inBounds, pm.isLt, pn.isLt]),
            rfl⟩)
        simp [s₁, DistState.putCell, Function.update_of_ne hne]
  obtain ⟨σ', hrun, hvals, hfr⟩ := haux (tileCoords blockM blockN) σ acc
    (tileCoords_nodup blockM blockN) hC hB
  refine ⟨σ', hrun, fun lm ln => ?_, hfr⟩
  simpa [mem_tileCoords blockM blockN (lm, ln)] using hvals lm ln

/-! ## 7. Pipelined & serial CTA execution for `ss` (all `numStages`, optional bias) -/

/-- Run one CTA `(bx, by)` of `linear_forward_nobias` (`hasBias = false`) or
`linear_forward_bias` (`hasBias = true`) with `numStages`-pipelined K-loop via
`EraseGemm.GemmTileConfig` (signed A5.5 `clearContract`, signed A5.8 pipelining +
signed A5.2 `copyContract` + signed A5.3 `gemmContract supportConservative`,
optional A3.4-f/A5.7 `T.Parallel` bias loop, and epilogue signed A5.2 `copyContract`). -/
def runLinearCtaPipelined (R : RoundingModel)
    (gridN numKTiles blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hasBias : Bool) (bx by_ : Nat) (σ : DistState) : Option DistState :=
  let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_
  let s₁ := (clearContract (.cta cfg.cta) cfg.accumC).run σ
  let s₂ := cfg.runPipelinedLoop R supportConservative numKTiles numStages s₁
  let s₃ := if hasBias then runBiasLoop R gridN blockM blockN d bx by_ s₂ else s₂
  runContractOpt (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC) s₃

/-- Unpipelined single-buffer serial counterpart (`numStages = 0`, `serialSteps`). -/
def runLinearCtaSerial (R : RoundingModel)
    (gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (hasBias : Bool) (bx by_ : Nat) (σ : DistState) : Option DistState :=
  let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_
  let s₁ := (clearContract (.cta cfg.cta) cfg.accumC).run σ
  let s₂ := cfg.runSerialLoop R supportConservative numKTiles s₁
  let s₃ := if hasBias then runBiasLoop R gridN blockM blockN d bx by_ s₂ else s₂
  runContractOpt (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC) s₃

/-- Pipelining erasure for EVERY `numStages : Nat` and BOTH `hasBias ∈ {false, true}`:
`runLinearCtaPipelined` agrees with `runLinearCtaSerial` on success/failure and on every cell
outside CTA `(bx, by)`'s scratch shared memory (including `C_local` and all global tensors). -/
theorem linear_cta_pipelined_eq_serial (R : RoundingModel)
    (gridN numKTiles blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hasBias : Bool) (bx by_ : Nat) (σ : DistState) :
    OptAgreesOutsideShared (linearCta bx by_)
      (runLinearCtaPipelined R gridN numKTiles blockM blockN blockK numStages d hasBias bx by_ σ)
      (runLinearCtaSerial R gridN numKTiles blockM blockN blockK d hasBias bx by_ σ) := by
  let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx by_
  have hloop := cfg.pipelinedGemmLoop_eq_serialGemmLoop R supportConservative
    supportConservative_versionInvariant numKTiles numStages
    ((clearContract (.cta cfg.cta) cfg.accumC).run σ)
  have hmid : OptAgreesOutsideShared cfg.cta
      (if hasBias then runBiasLoop R gridN blockM blockN d bx by_
        (cfg.runPipelinedLoop R supportConservative numKTiles numStages
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ))
       else cfg.runPipelinedLoop R supportConservative numKTiles numStages
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ))
      (if hasBias then runBiasLoop R gridN blockM blockN d bx by_
        (cfg.runSerialLoop R supportConservative numKTiles
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ))
       else cfg.runSerialLoop R supportConservative numKTiles
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ)) := by
    cases hasBias
    · exact hloop
    · exact runBiasLoop_agreesOutsideShared R gridN blockM blockN d bx by_ hloop
  -- Epilogue `T.copy(C_local, Y_tile)` preserves `OptAgreesOutsideShared`
  unfold runLinearCtaPipelined runLinearCtaSerial
  dsimp only
  cases hs1 : (if hasBias then runBiasLoop R gridN blockM blockN d bx by_
        (cfg.runPipelinedLoop R supportConservative numKTiles numStages
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ))
       else cfg.runPipelinedLoop R supportConservative numKTiles numStages
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ)) with
  | none =>
    cases hs2 : (if hasBias then runBiasLoop R gridN blockM blockN d bx by_
          (cfg.runSerialLoop R supportConservative numKTiles
            ((clearContract (.cta cfg.cta) cfg.accumC).run σ))
         else cfg.runSerialLoop R supportConservative numKTiles
            ((clearContract (.cta cfg.cta) cfg.accumC).run σ)) with
    | none => simp [runContractOpt, OptAgreesOutsideShared]
    | some _ => rw [hs1, hs2] at hmid; cases hmid
  | some σ₁ =>
    cases hs2 : (if hasBias then runBiasLoop R gridN blockM blockN d bx by_
          (cfg.runSerialLoop R supportConservative numKTiles
            ((clearContract (.cta cfg.cta) cfg.accumC).run σ))
         else cfg.runSerialLoop R supportConservative numKTiles
            ((clearContract (.cta cfg.cta) cfg.accumC).run σ)) with
    | none => rw [hs1, hs2] at hmid; cases hmid
    | some σ₂ =>
      rw [hs1, hs2] at hmid
      simp only [runContractOpt, Option.bind_some]
      cases hc1 : (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).run σ₁ with
      | none =>
        cases hc2 : (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).run σ₂ with
        | none => trivial
        | some _ =>
          have h1s := copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₁
          have h2s := copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₂
          rw [hc1] at h1s; rw [hc2] at h2s; simp_all
      | some σ₁' =>
        cases hc2 : (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).run σ₂ with
        | none =>
          have h1s := copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₁
          have h2s := copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₂
          rw [hc1] at h1s; rw [hc2] at h2s; simp_all
        | some σ₂' =>
          have hkl1 := copyContract_keepsLocal R (.cta cfg.cta) cfg.accumC cfg.tileC σ₁ σ₁' hc1
          have hkl2 := copyContract_keepsLocal R (.cta cfg.cta) cfg.accumC cfg.tileC σ₂ σ₂' hc2
          refine ⟨?_, ?_, ?_⟩
          · rw [congrArg DistState.numRanks hkl1, congrArg DistState.numRanks hkl2]; exact hmid.1
          · rw [congrArg DistState.context hkl1, congrArg DistState.context hkl2]; exact hmid.2.1
          · intro p hp
            by_cases hpw : p ∈ (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC).writes σ₁
            · obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hpw
              have hjb := mem_indices.1 hj
              rw [copyContract_read_expand (.cta cfg.cta) hc1 hjb,
                  copyContract_read_expand (.cta cfg.cta) hc2 hjb]
              have hsp : (cfg.accumC.addrAt (expand cfg.accumC.extents j)).space ≠ .shared cfg.cta := by
                simp [cfg, linearGemmCfg, GemmTileConfig.accumC, addrAt_space]
              rw [hmid.2.2 _ hsp]
            · rw [(copyContract_sound R (.cta cfg.cta) cfg.accumC cfg.tileC).frame hc1 hpw,
                  (copyContract_sound R (.cta cfg.cta) cfg.accumC cfg.tileC).frame hc2 hpw]
              exact hmid.2.2 p hp

/-! ## 8. Serial K-tile accumulation invariant and per-CTA correctness (all `numStages`, all block sizes) -/

private theorem list_sum_withBot_some (xs : List ℝ) :
    (xs.map (fun r : ℝ => (r : WithBot ℝ))).sum = (xs.sum : WithBot ℝ) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rfl

private theorem list_sum_range_eq_fin_sum (K : Nat) (f : Fin K → ℝ) :
    ((List.range K).map fun k => if hk : k < K then f ⟨k, hk⟩ else 0).sum = ∑ k : Fin K, f k := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton,
      Fin.sum_univ_castSucc]
    simp only [Nat.lt_succ_self, ↓reduceDIte]
    congr 1
    have hcongr : (List.range K).map (fun k => if hk : k < K + 1 then f ⟨k, hk⟩ else 0) =
        (List.range K).map (fun k => if hk : k < K then f ⟨k, Nat.lt_succ_of_lt hk⟩ else 0) :=
      List.map_congr_left fun k hk => by
        have hk' : k < K := List.mem_range.1 hk
        simp [hk', Nat.lt_succ_of_lt hk']
    rw [hcongr]
    exact ih (fun k => f k.castSucc)

private theorem sum_tiled_fin (t b : Nat) (f : Fin (t * b) → ℝ) :
    (∑ kt : Fin t, ∑ lk : Fin b,
      f ⟨kt.val * b + lk.val, by
        have h1 : (kt.val + 1) * b ≤ t * b := Nat.mul_le_mul_right b kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩) =
      ∑ k : Fin (t * b), f k := by
  induction t with
  | zero =>
    haveI : IsEmpty (Fin (0 * b)) := ⟨fun k => by have := k.isLt; simp at this⟩
    simp
  | succ t ih =>
    rw [Fin.sum_univ_castSucc]
    have hsplit : ∑ k : Fin ((t + 1) * b), f k =
        (∑ k : Fin (t * b), f ⟨k.val, by have := k.isLt; rw [Nat.add_mul, Nat.one_mul]; omega⟩) +
        (∑ lk : Fin b, f ⟨t * b + lk.val, by have := lk.isLt; rw [Nat.add_mul, Nat.one_mul]; omega⟩) := by
      have heq : (t + 1) * b = t * b + b := by rw [Nat.add_mul, Nat.one_mul]
      have hcast : ∀ (n m : Nat) (h : n = m) (g : Fin n → ℝ),
          ∑ i : Fin n, g i = ∑ j : Fin m, g ⟨j.val, h ▸ j.isLt⟩ := by
        intro n m h g; subst h; rfl
      rw [hcast ((t + 1) * b) (t * b + b) heq f, Fin.sum_univ_add]
      rfl
    rw [hsplit]
    congr 1
    exact ih (fun k => f ⟨k.val, by have := k.isLt; rw [Nat.add_mul, Nat.one_mul]; omega⟩)

/-- Loaded global `X` matrix of shape `[gridM * blockM, numKTiles * blockK]` at dtype `d`. -/
def LoadedX {gridM numKTiles blockM blockK : Nat} (d : LinearDType)
    (x : Matrix (gridM * blockM) (numKTiles * blockK)) (σ : DistState) : Prop :=
  ∀ (r : Fin (gridM * blockM)) (k : Fin (numKTiles * blockK)),
    σ.cell (addr `X (r.val * (numKTiles * blockK) + k.val)) = cellOf d (x r k)

/-- Loaded global `W` weight matrix (output-by-input, `[gridN * blockN, numKTiles * blockK]`)
at dtype `d`. -/
def LoadedW {gridN numKTiles blockN blockK : Nat} (d : LinearDType)
    (w : Matrix (gridN * blockN) (numKTiles * blockK)) (σ : DistState) : Prop :=
  ∀ (o : Fin (gridN * blockN)) (k : Fin (numKTiles * blockK)),
    σ.cell (addr `W (o.val * (numKTiles * blockK) + k.val)) = cellOf d (w o k)

/-- Loaded optional global bias `B` of shape `[gridN * blockN]` at dtype `d`. -/
def LoadedBias {gridN blockN : Nat} (d : LinearDType)
    (bias : Option (Fin (gridN * blockN) → ℝ)) (σ : DistState) : Prop :=
  ∀ b, bias = some b → ∀ o : Fin (gridN * blockN), σ.cell (addr `B o.val) = cellOf d (b o)

private theorem runSteps_append_local {α σ : Type} (run : α → σ → σ) :
    ∀ (l₁ l₂ : List α) (s : σ),
      Erase.runSteps run (l₁ ++ l₂) s = Erase.runSteps run l₂ (Erase.runSteps run l₁ s)
  | [], _, _ => rfl
  | a :: l₁, l₂, s => by
    simp only [List.cons_append, Erase.runSteps_cons]
    exact runSteps_append_local run l₁ l₂ (run a s)

private theorem serialSteps_succ (t : Nat) :
    Erase.serialSteps (t + 1) 3 = Erase.serialSteps t 3 ++ [(t, 0), (t, 1), (t, 2)] := by
  unfold Erase.serialSteps
  rw [List.range_succ (n := t), List.flatMap_append, List.flatMap_singleton]
  rfl

private theorem copyContract_read_rank2 {R : RoundingModel} {cta : Cta}
    {src dst : Expr.Region} {σ σ' : DistState} {rows cols : Nat}
    (hrun : (copyContract R (.cta cta) src dst).run σ = some σ')
    (hsrcE : src.extents = [rows, cols]) (hdstE : dst.extents = [rows, cols])
    {i j : Nat} (hi : i < rows) (hj : j < cols) :
    σ'.cell (dst.addrAt [i, j]) =
      copyCell R dst.base.space src.dtype dst.dtype (σ.cell (src.addrAt [i, j])) := by
  have hb : inBounds [i, j] dst.extents = true := by simp [hdstE, inBounds, hi, hj]
  obtain ⟨hsq, hexp⟩ := squeezeIdx_spec hb
  have hr := copyContract_read_expand (.cta cta) hrun hsq
  have hexpS : expand src.extents (squeezeIdx dst.extents [i, j]) = [i, j] := by
    rw [hsrcE, ← hdstE]; exact hexp
  rw [hexp, hexpS] at hr
  exact hr

/-- Inductive K-tile loop invariant for the serial `ss` K-loop of CTA `(bx, by_)`:
after `t ≤ numKTiles` iterations, `C_local[lm, ln]` holds the partial tiled dot product over
the first `t` K-tiles, and every cell outside `.shared cta ∪ C_local.cells` is unchanged. -/
theorem linear_serial_kloop_invariant (R : RoundingModel)
    (gridM gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (x : Matrix (gridM * blockM) (numKTiles * blockK))
    (w : Matrix (gridN * blockN) (numKTiles * blockK))
    (bx : Fin gridN) (by_ : Fin gridM) (σ : DistState)
    (hX : LoadedX d x σ) (hW : LoadedW d w σ)
    (hRoundX : ∀ r k, R.round d.toFloatDType (x r k) = x r k)
    (hRoundW : ∀ o k, R.round d.toFloatDType (w o k) = w o k) :
    ∀ (t : Nat) (ht : t ≤ numKTiles),
      let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx.val by_.val
      ∃ σ_t,
        cfg.runSerialLoop R supportConservative t
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ) = some σ_t ∧
        (∀ (lm : Fin blockM) (ln : Fin blockN),
          let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
            have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
            have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          σ_t.cell (cfg.accumC.addrAt [lm.val, ln.val]) =
            ⟨.fp32, some (∑ kt : Fin t, ∑ lk : Fin blockK,
              let kk : Fin (numKTiles * blockK) := ⟨kt.val * blockK + lk.val, by
                have h1 : (kt.val + 1) * blockK ≤ numKTiles * blockK :=
                  Nat.mul_le_mul_right blockK (Nat.lt_of_lt_of_le kt.isLt ht)
                rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
              x r kk * w o kk)⟩) ∧
        (∀ p, p.space ≠ .shared cfg.cta → p ∉ cfg.accumC.cells → σ_t.cell p = σ.cell p) := by
  intro t ht
  let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx.val by_.val
  induction t with
  | zero =>
    obtain ⟨σ₀, hσ₀⟩ := Option.isSome_iff_exists.1
      (linearGemmCfg_clear_runs gridN numKTiles blockM blockN blockK d bx.val by_.val σ)
    refine ⟨σ₀, ?_, ?_, ?_⟩
    · simpa [GemmTileConfig.runSerialLoop, Erase.serialSteps, Erase.runSteps, cfg, linearGemmCfg] using hσ₀
    · intro lm ln
      have hmem : cfg.accumC.addrAt [lm.val, ln.val] ∈ cfg.accumC.cells :=
        mem_cells.2 (List.mem_map.2 ⟨[lm.val, ln.val],
          mem_indices.2 (by simp [cfg, linearGemmCfg, GemmTileConfig.accumC, Region.extents,
            denseAxes, inBounds, lm.isLt, ln.isLt]), rfl⟩)
      have hcl := clearContract_read (.cta cfg.cta) hσ₀ hmem
      simpa [cfg, linearGemmCfg, GemmTileConfig.accumC, MemCell.of, BlockState.defaultCarrier] using hcl
    · intro p _ hpC
      exact (clearContract_sound (.cta cfg.cta) cfg.accumC).frame hσ₀ hpC
  | succ t ih =>
    obtain ⟨σ_t, hloop_t, hacc_t, hfr_t⟩ := ih (Nat.le_of_succ_le ht)
    have ht_lt : t < numKTiles := ht
    have hcopyA_ok := linearGemmCfg_copyA_admits gridN numKTiles blockM blockN blockK d bx.val by_.val t 0
    have hcopyB_ok := linearGemmCfg_copyB_admits gridN numKTiles blockM blockN blockK d bx.val by_.val t 0
    have hgemm_ok := linearGemmCfg_gemm_admits gridN numKTiles blockM blockN blockK d bx.val by_.val 0
    obtain ⟨σA, hσA⟩ := Option.isSome_iff_exists.1
      ((copyContract_run_isSome R (.cta cfg.cta) (cfg.tileA t) (cfg.sharedA 0) σ_t).trans hcopyA_ok)
    obtain ⟨σB, hσB⟩ := Option.isSome_iff_exists.1
      ((copyContract_run_isSome R (.cta cfg.cta) (cfg.tileB t) (cfg.sharedB 0) σA).trans hcopyB_ok)
    obtain ⟨σG, hσG⟩ := Option.isSome_iff_exists.1
      ((gemmContract_run_isSome supportConservative (.cta cfg.cta)
        (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
        (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
        false true false σB).trans hgemm_ok)
    have hrun_succ : cfg.runSerialLoop R supportConservative (t + 1)
        ((clearContract (.cta cfg.cta) cfg.accumC).run σ) = some σG := by
      unfold GemmTileConfig.runSerialLoop
      rw [serialSteps_succ, runSteps_append_local]
      change Erase.runSteps (cfg.loopStep R supportConservative 0) [(t, 0), (t, 1), (t, 2)]
        (cfg.runSerialLoop R supportConservative t ((clearContract (.cta cfg.cta) cfg.accumC).run σ)) =
        some σG
      rw [hloop_t]
      have hslot0 : GemmTileConfig.slot 0 t = 0 := rfl
      simp only [Erase.runSteps_cons, Erase.runSteps_nil, GemmTileConfig.loopStep,
        runContractOpt, Option.bind_some, GemmTileConfig.loopContract, hslot0]
      change (((copyContract R (.cta cfg.cta) (cfg.tileA t) (cfg.sharedA 0)).run σ_t).bind
        (copyContract R (.cta cfg.cta) (cfg.tileB t) (cfg.sharedB 0)).run).bind
        (gemmContract supportConservative (.cta cfg.cta) (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
          (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents false true false).run =
        some σG
      rw [hσA, Option.bind_some, hσB, Option.bind_some, hσG]
    have hdims : gemmDims? (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC false true =
        some (blockM, blockN, blockK) := by
      rw [gemmDims?_eq_some]
      simp [cfg, linearGemmCfg, GemmTileConfig.sharedA, GemmTileConfig.sharedB,
        GemmTileConfig.accumC, Region.extents, denseAxes]
    refine ⟨σG, hrun_succ, ?_, ?_⟩
    · intro lm ln
      let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
        have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      rw [gemmContract_read hσG hdims lm.isLt ln.isLt]
      -- Old `C_local[lm, ln]` preserved by both copies
      have hC_old : σB.cell (cfg.accumC.addrAt [lm.val, ln.val]) =
          σ_t.cell (cfg.accumC.addrAt [lm.val, ln.val]) := by
        rw [(copyContract_sound R (.cta cfg.cta) (cfg.tileB t) (cfg.sharedB 0)).frame hσB (fun hw => by
          have hm := copyContract_writes_subset R (.cta cfg.cta) _ _ σA hw
          have hsp := Region.space_of_mem_cells hm
          simp [cfg, linearGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedB, addrAt_space] at hsp)]
        rw [(copyContract_sound R (.cta cfg.cta) (cfg.tileA t) (cfg.sharedA 0)).frame hσA (fun hw => by
          have hm := copyContract_writes_subset R (.cta cfg.cta) _ _ σ_t hw
          have hsp := Region.space_of_mem_cells hm
          simp [cfg, linearGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedA, addrAt_space] at hsp)]
      -- `A_shared[lm, lk]` holds `cellOf d (x r (t * blockK + lk))`
      have hA_val : ∀ (lk : Fin blockK),
          let kk : Fin (numKTiles * blockK) := ⟨t * blockK + lk.val, by
            have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          σB.cell (gemmA (cfg.sharedA 0) false lm.val lk.val) = cellOf d (x r kk) := by
        intro lk kk
        rw [(copyContract_sound R (.cta cfg.cta) (cfg.tileB t) (cfg.sharedB 0)).frame hσB (fun hw => by
          have hm := copyContract_writes_subset R (.cta cfg.cta) _ _ σA hw
          have hreg := region_of_mem_cells hm
          simp only [cfg, linearGemmCfg, GemmTileConfig.sharedA, GemmTileConfig.sharedB,
            gemmA, Region.addrAt] at hreg
          exact sharedAName_ne_sharedBName 0 0 hreg)]
        change σA.cell ((cfg.sharedA 0).addrAt [lm.val, lk.val]) = _
        rw [copyContract_read_rank2 hσA
          (by simp [cfg, linearGemmCfg, tileX, Region.extents])
          (by simp [cfg, linearGemmCfg, GemmTileConfig.sharedA, Region.extents, denseAxes])
          lm.isLt lk.isLt]
        have hX_addr : (cfg.tileA t).addrAt [lm.val, lk.val] =
            addr `X (r.val * (numKTiles * blockK) + kk.val) := by
          simp only [cfg, linearGemmCfg, tileX, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero,
            addr, r, kk]
          congr 1
          ring
        rw [hX_addr, hfr_t _ (by simp [addr]) (fun hc => by
          have hsp := Region.space_of_mem_cells hc
          simp [linearGemmCfg, GemmTileConfig.accumC, addr] at hsp), hX r kk]
        exact copyCell_shared_eq R cfg.cta d (x r kk) (hRoundX r kk)
      -- `B_shared[ln, lk]` holds `cellOf d (w o (t * blockK + lk))`
      have hB_val : ∀ (lk : Fin blockK),
          let kk : Fin (numKTiles * blockK) := ⟨t * blockK + lk.val, by
            have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          σB.cell (gemmB (cfg.sharedB 0) true lk.val ln.val) = cellOf d (w o kk) := by
        intro lk kk
        change σB.cell ((cfg.sharedB 0).addrAt [ln.val, lk.val]) = _
        rw [copyContract_read_rank2 hσB
          (by simp [cfg, linearGemmCfg, tileW, Region.extents])
          (by simp [cfg, linearGemmCfg, GemmTileConfig.sharedB, Region.extents, denseAxes])
          ln.isLt lk.isLt]
        have hW_addr : (cfg.tileB t).addrAt [ln.val, lk.val] =
            addr `W (o.val * (numKTiles * blockK) + kk.val) := by
          simp only [cfg, linearGemmCfg, tileW, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero,
            addr, o, kk]
          congr 1
          ring
        rw [hW_addr,
          (copyContract_sound R (.cta cfg.cta) (cfg.tileA t) (cfg.sharedA 0)).frame hσA (fun hw => by
            have hm := copyContract_writes_subset R (.cta cfg.cta) _ _ σ_t hw
            have hsp := Region.space_of_mem_cells hm
            simp [cfg, linearGemmCfg, GemmTileConfig.sharedA, addr] at hsp),
          hfr_t _ (by simp [addr]) (fun hc => by
            have hsp := Region.space_of_mem_cells hc
            simp [linearGemmCfg, GemmTileConfig.accumC, addr] at hsp),
          hW o kk]
        exact copyCell_shared_eq R cfg.cta d (w o kk) (hRoundW o kk)
      -- Evaluate `gemmDot` to `some (∑ lk : Fin blockK, x r (t * blockK + lk) * w o (t * blockK + lk))`
      have hdot : gemmDot (cfg.sharedA 0) (cfg.sharedB 0) false true blockK lm.val ln.val σB =
          (((∑ lk : Fin blockK,
            let kk : Fin (numKTiles * blockK) := ⟨t * blockK + lk.val, by
              have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
              rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
            x r kk * w o kk) : ℝ) : WithBot ℝ) := by
        unfold gemmDot
        let term : Fin blockK → ℝ := fun lk =>
          x r ⟨t * blockK + lk.val, by
            have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ *
          w o ⟨t * blockK + lk.val, by
            have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        have hmap : ((List.range blockK).map fun k =>
            wmul (realValue (σB.cell (gemmA (cfg.sharedA 0) false lm.val k)))
              (realValue (σB.cell (gemmB (cfg.sharedB 0) true k ln.val)))) =
            ((List.range blockK).map fun k =>
              if hk : k < blockK then term ⟨k, hk⟩ else 0).map (fun v : ℝ => (v : WithBot ℝ)) := by
          rw [List.map_map]
          refine List.map_congr_left fun k hk => ?_
          have hlt : k < blockK := List.mem_range.1 hk
          simp only [Function.comp_def, hlt, ↓reduceDIte, hA_val ⟨k, hlt⟩, hB_val ⟨k, hlt⟩,
            cellOf_realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, term]
          rfl
        rw [hmap, list_sum_withBot_some, list_sum_range_eq_fin_sum blockK term]
      rw [hC_old, hacc_t lm ln, hdot]
      simp only [Bool.false_eq_true, ↓reduceIte, realValue, accumCell, cfg, linearGemmCfg,
        GemmTileConfig.accumC]
      have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
        fun _ _ => rfl
      have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
      rw [hsome, hadd, Fin.sum_univ_castSucc]
      rfl
    · intro p hsp hpC
      rw [(gemmContract_sound supportConservative (.cta cfg.cta) _ _ _ _ _ _ _ _ _).frame hσG
            (fun hw => hpC (gemmContract_writes_subset supportConservative (.cta cfg.cta) _ _ _ _ _ _ _ _ _ σB hw)),
          (copyContract_sound R (.cta cfg.cta) (cfg.tileB t) (cfg.sharedB 0)).frame hσB
            (fun hw => hsp (Region.space_of_mem_cells (copyContract_writes_subset R (.cta cfg.cta) _ _ σA hw))),
          (copyContract_sound R (.cta cfg.cta) (cfg.tileA t) (cfg.sharedA 0)).frame hσA
            (fun hw => hsp (Region.space_of_mem_cells (copyContract_writes_subset R (.cta cfg.cta) _ _ σ_t hw))),
          hfr_t p hsp hpC]

/-- **Per-CTA headline correctness theorem (all `numStages`, all block sizes, both bias modes):**
For EVERY `numStages : Nat`, EVERY positive `(blockM, blockN, blockK)`, EVERY grid size
`(gridM, gridN, numKTiles)`, EVERY `d : LinearDType`, EVERY `hasBias : Bool` matching
`bias : Option (Fin (gridN * blockN) → ℝ)`, and EVERY `RoundingModel R`:
`runLinearCtaPipelined` succeeds in a state `σ'` where every entry `(lm, ln)` of CTA `(bx, by_)`'s
output tile holds `Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w bias r o))`
and every global cell outside CTA `(bx, by_)`'s output tile is preserved. -/
theorem linear_cta_correct (R : RoundingModel)
    (gridM gridN numKTiles blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hNBound : gridN * blockN < 2 ^ 31) (hMBound : blockM < 2 ^ 31)
    (hasBias : Bool) (bias : Option (Fin (gridN * blockN) → ℝ)) (hBias : bias.isSome = hasBias)
    (x : Matrix (gridM * blockM) (numKTiles * blockK))
    (w : Matrix (gridN * blockN) (numKTiles * blockK))
    (bx : Fin gridN) (by_ : Fin gridM) (σ : DistState)
    (hX : LoadedX d x σ) (hW : LoadedW d w σ) (hB : LoadedBias d bias σ)
    (hRoundX : ∀ r k, R.round d.toFloatDType (x r k) = x r k)
    (hRoundW : ∀ o k, R.round d.toFloatDType (w o k) = w o k)
    (hRoundB : ∀ b, bias = some b → ∀ o, d ≠ .fp32 → R.round .fp32 (b o) = b o) :
    ∃ σ', runLinearCtaPipelined R gridN numKTiles blockM blockN blockK numStages d hasBias
        bx.val by_.val σ = some σ' ∧
      (∀ (lm : Fin blockM) (ln : Fin blockN),
        let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
          have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
          have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        σ'.cell (addr `Y (r.val * (gridN * blockN) + o.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w bias r o))) ∧
      (∀ (reg : Name) (off : Nat),
        addr reg off ∉ (tileY gridN blockM blockN d bx.val by_.val).cells →
        σ'.cell (addr reg off) = σ.cell (addr reg off)) := by
  let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx.val by_.val
  have hgridN : 0 < gridN := Nat.zero_lt_of_lt bx.isLt
  -- Step 1: serial K-loop produces exact dot products in `C_local`
  obtain ⟨σK, hloopK, haccK, hfrK⟩ :=
    linear_serial_kloop_invariant R gridM gridN numKTiles blockM blockN blockK d x w bx by_ σ
      hX hW hRoundX hRoundW numKTiles (Nat.le_refl numKTiles)
  have haccK_full : ∀ (lm : Fin blockM) (ln : Fin blockN),
      let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
        have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      σK.cell (cfg.accumC.addrAt [lm.val, ln.val]) =
        ⟨.fp32, some (∑ k : Fin (numKTiles * blockK), x r k * w o k)⟩ := by
    intro lm ln r o
    rw [haccK lm ln]
    congr 2
    exact sum_tiled_fin numKTiles blockK (fun k => x r k * w o k)
  -- Step 2: optional bias loop produces `forward x w bias r o` in `C_local`
  have hmid : ∃ σM,
      (if hasBias then runBiasLoop R gridN blockM blockN d bx.val by_.val (some σK) else some σK) =
        some σM ∧
      (∀ (lm : Fin blockM) (ln : Fin blockN),
        let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
          have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
          have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        σM.cell (cfg.accumC.addrAt [lm.val, ln.val]) =
          ⟨.fp32, some (forward x w bias r o)⟩) ∧
      (∀ p, p.space ≠ .shared cfg.cta → p ∉ cfg.accumC.cells → σM.cell p = σ.cell p) := by
    cases bias with
    | none =>
      have hhb : hasBias = false := hBias.symm
      subst hhb
      refine ⟨σK, rfl, ?_, hfrK⟩
      intro lm ln r o
      rw [haccK_full lm ln]
      simp [forward]
      rfl
    | some b =>
      have hhb : hasBias = true := hBias.symm
      subst hhb
      have hB_K : ∀ o : Fin (gridN * blockN), σK.cell (addr `B o.val) = cellOf d (b o) := by
        intro o
        rw [hfrK (addr `B o.val) (by simp [addr]) (fun hc => by
          have hsp := Region.space_of_mem_cells hc
          simp [linearGemmCfg, GemmTileConfig.accumC, addr] at hsp)]
        exact hB b rfl o
      let accFn : Fin blockM → Fin blockN → ℝ := fun lm ln =>
        let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
          have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
          have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        ∑ k : Fin (numKTiles * blockK), x r k * w o k
      have hC_K : ∀ (lm : Fin blockM) (ln : Fin blockN),
          σK.cell ((accumC blockM blockN bx.val by_.val).addrAt [lm.val, ln.val]) =
            ⟨.fp32, some (accFn lm ln)⟩ := fun lm ln => haccK_full lm ln
      obtain ⟨σM, hrunB, hvalsB, hfrB⟩ :=
        runBiasLoop_spec R gridN blockM blockN d hNBound hMBound bx by_.val accFn b σK
          hC_K hB_K (hRoundB b rfl)
      refine ⟨σM, hrunB, ?_, ?_⟩
      · intro lm ln r o
        have hv := hvalsB lm ln
        simpa [cfg, linearGemmCfg, GemmTileConfig.accumC, accumC, accFn, forward] using hv
      · intro p hsp hpC
        rw [hfrB p hpC, hfrK p hsp hpC]
  obtain ⟨σM, hσM_run, haccM, hfrM⟩ := hmid
  -- Step 3: epilogue `T.copy(C_local, Y_tile)`
  have hepi_ok := linearGemmCfg_epilogue_admits gridN numKTiles blockM blockN blockK d hgridN
    bx.val by_.val
  obtain ⟨σ_s, hσ_s⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σM).trans hepi_ok)
  have hserial : runLinearCtaSerial R gridN numKTiles blockM blockN blockK d hasBias
      bx.val by_.val σ = some σ_s := by
    unfold runLinearCtaSerial
    change runContractOpt (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC)
      (if hasBias then runBiasLoop R gridN blockM blockN d bx.val by_.val
        (cfg.runSerialLoop R supportConservative numKTiles
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ))
       else cfg.runSerialLoop R supportConservative numKTiles
          ((clearContract (.cta cfg.cta) cfg.accumC).run σ)) = some σ_s
    rw [hloopK, hσM_run]
    exact hσ_s
  -- Step 4: lift from serial to `numStages`-pipelined via `linear_cta_pipelined_eq_serial`
  have hpip_eq := linear_cta_pipelined_eq_serial R gridN numKTiles blockM blockN blockK numStages
    d hasBias bx.val by_.val σ
  rw [hserial] at hpip_eq
  cases hpip : runLinearCtaPipelined R gridN numKTiles blockM blockN blockK numStages d hasBias
      bx.val by_.val σ with
  | none => rw [hpip] at hpip_eq; cases hpip_eq
  | some σ_p =>
    rw [hpip] at hpip_eq
    refine ⟨σ_p, rfl, ?_, ?_⟩
    · intro lm ln r o
      rw [hpip_eq.2.2 _ (by simp [addr])]
      have hY_addr : cfg.tileC.addrAt [lm.val, ln.val] =
          addr `Y (r.val * (gridN * blockN) + o.val) := by
        simp only [cfg, linearGemmCfg, tileY, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero,
          addr, r, o]
        congr 1
        ring
      rw [← hY_addr, copyContract_read_rank2 hσ_s
        (by simp [cfg, linearGemmCfg, GemmTileConfig.accumC, Region.extents, denseAxes])
        (by simp [cfg, linearGemmCfg, tileY, Region.extents])
        lm.isLt ln.isLt, haccM lm ln]
      exact copyCell_global_from_fp32 R d (forward x w bias r o)
    · intro reg off hnotY
      rw [hpip_eq.2.2 _ (by simp [addr])]
      rw [(copyContract_sound R (.cta cfg.cta) cfg.accumC cfg.tileC).frame hσ_s
        (fun hw => hnotY (copyContract_writes_subset R (.cta cfg.cta) cfg.accumC cfg.tileC σM hw))]
      exact hfrM _ (by simp [addr]) (fun hc => by
        have hsp := Region.space_of_mem_cells hc
        simp [cfg, linearGemmCfg, GemmTileConfig.accumC, addr] at hsp)

/-! ## 9. Multi-CTA whole-grid correctness (any `Nodup` covering schedule, full frame) -/

/-- Run a list of CTAs `(bx, by_)` sequentially under `runLinearCtaPipelined`. -/
def runLinearGridPipelined (R : RoundingModel)
    (gridM gridN numKTiles blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hasBias : Bool) (sched : List (Fin gridN × Fin gridM)) (σ : DistState) : Option DistState :=
  sched.foldlM (fun s p =>
    runLinearCtaPipelined R gridN numKTiles blockM blockN blockK numStages d hasBias
      p.1.val p.2.val s) σ

/-- Canonical 2D grid launch schedule over `Fin gridN × Fin gridM`. -/
def canonicalGrid (gridN gridM : Nat) : List (Fin gridN × Fin gridM) :=
  (List.finRange gridN).flatMap fun bx => (List.finRange gridM).map fun by_ => (bx, by_)

theorem canonicalGrid_nodup (gridN gridM : Nat) : (canonicalGrid gridN gridM).Nodup :=
  tileCoords_nodup gridN gridM

theorem mem_canonicalGrid (gridN gridM : Nat) (p : Fin gridN × Fin gridM) :
    p ∈ canonicalGrid gridN gridM :=
  mem_tileCoords gridN gridM p

private theorem tileY_disjoint_of_ne {gridM gridN blockM blockN : Nat} {d : LinearDType}
    {bx₁ bx₂ : Fin gridN} {by₁ by₂ : Fin gridM}
    (hne : (bx₁, by₁) ≠ (bx₂, by₂))
    {lm : Fin blockM} {ln : Fin blockN} :
    addr `Y ((by₁.val * blockM + lm.val) * (gridN * blockN) + (bx₁.val * blockN + ln.val)) ∉
      (tileY gridN blockM blockN d bx₂.val by₂.val).cells := by
  intro hm
  obtain ⟨idx, hidx, heq⟩ := List.mem_map.1 (mem_cells.1 hm)
  have hb := mem_indices.1 hidx
  simp only [tileY, Region.extents] at hb
  rcases idx with _ | ⟨i₂, _ | ⟨j₂, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hb
  have hoff := congrArg Addr.offset heq
  simp only [tileY, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero, addr] at hoff
  have hcol1 : bx₁.val * blockN + ln.val < gridN * blockN := by
    have h1 : (bx₁.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx₁.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  have hcol2 : bx₂.val * blockN + j₂ < gridN * blockN := by
    have h1 : (bx₂.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx₂.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  have hNpos : 0 < gridN * blockN := Nat.zero_lt_of_lt hcol1
  have hBpos : 0 < blockN := Nat.zero_lt_of_lt ln.isLt
  have hMpos : 0 < blockM := Nat.zero_lt_of_lt lm.isLt
  have hoff' : (by₂.val * blockM + i₂) * (gridN * blockN) + (bx₂.val * blockN + j₂) =
      (by₁.val * blockM + lm.val) * (gridN * blockN) + (bx₁.val * blockN + ln.val) := by
    linarith
  have hrowEq : by₂.val * blockM + i₂ = by₁.val * blockM + lm.val := by
    have hdiv := congrArg (· / (gridN * blockN)) hoff'
    simpa [Nat.mul_comm _ (gridN * blockN), Nat.mul_add_div hNpos,
      Nat.div_eq_of_lt hcol1, Nat.div_eq_of_lt hcol2] using hdiv
  have hcolEq : bx₂.val * blockN + j₂ = bx₁.val * blockN + ln.val := by
    rw [hrowEq] at hoff'; omega
  have hby : by₂.val = by₁.val := by
    have hdiv := congrArg (· / blockM) hrowEq
    simpa [Nat.mul_comm _ blockM, Nat.mul_add_div hMpos,
      Nat.div_eq_of_lt hb.1, Nat.div_eq_of_lt lm.isLt] using hdiv
  have hbx : bx₂.val = bx₁.val := by
    have hdiv := congrArg (· / blockN) hcolEq
    simpa [Nat.mul_comm _ blockN, Nat.mul_add_div hBpos,
      Nat.div_eq_of_lt hb.2, Nat.div_eq_of_lt ln.isLt] using hdiv
  exact hne (Prod.ext (Fin.ext hbx.symm) (Fin.ext hby.symm))

private theorem tileY_not_mem_other_reg {gridN blockM blockN : Nat} {d : LinearDType}
    {bx by_ : Nat} {reg : Name} {off : Nat} (hne : reg.toString ≠ (`Y).toString) :
    addr reg off ∉ (tileY gridN blockM blockN d bx by_).cells := by
  intro hm
  have hreg := region_of_mem_cells hm
  exact hne (congrArg VeriTile.Triton.Region.name hreg)

/-- **Whole-grid multi-CTA correctness theorem (all `numStages`, all block sizes, both bias modes):**
For EVERY `Nodup` covering CTA schedule `sched` of `Fin gridN × Fin gridM`, EVERY `numStages : Nat`,
EVERY positive `(blockM, blockN, blockK)`, EVERY `(gridM, gridN, numKTiles)`, EVERY
`d : LinearDType`, EVERY `hasBias` / `bias`, and EVERY `RoundingModel R`:
`runLinearGridPipelined` succeeds in a state `σFinal` where:
1. Every output cell `Y[r, o]` holds `Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w bias r o))`.
2. Every global cell outside the `Y` output tiles (`X`, `W`, `B`, sentinels, etc.) is unchanged. -/
theorem linear_forward_grid (R : RoundingModel)
    (gridM gridN numKTiles blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hBM : 0 < blockM) (hBN : 0 < blockN)
    (hNBound : gridN * blockN < 2 ^ 31) (hMBound : blockM < 2 ^ 31)
    (hasBias : Bool) (bias : Option (Fin (gridN * blockN) → ℝ)) (hBias : bias.isSome = hasBias)
    (x : Matrix (gridM * blockM) (numKTiles * blockK))
    (w : Matrix (gridN * blockN) (numKTiles * blockK))
    (sched : List (Fin gridN × Fin gridM))
    (hnd : sched.Nodup) (hcov : ∀ p : Fin gridN × Fin gridM, p ∈ sched)
    (σ : DistState)
    (hX : LoadedX d x σ) (hW : LoadedW d w σ) (hB : LoadedBias d bias σ)
    (hRoundX : ∀ r k, R.round d.toFloatDType (x r k) = x r k)
    (hRoundW : ∀ o k, R.round d.toFloatDType (w o k) = w o k)
    (hRoundB : ∀ b, bias = some b → ∀ o, d ≠ .fp32 → R.round .fp32 (b o) = b o) :
    ∃ σFinal, runLinearGridPipelined R gridM gridN numKTiles blockM blockN blockK numStages
        d hasBias sched σ = some σFinal ∧
      (∀ (r : Fin (gridM * blockM)) (o : Fin (gridN * blockN)),
        σFinal.cell (addr `Y (r.val * (gridN * blockN) + o.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w bias r o))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ (r : Fin (gridM * blockM)) (o : Fin (gridN * blockN)),
          addr reg off ≠ addr `Y (r.val * (gridN * blockN) + o.val)) →
        σFinal.cell (addr reg off) = σ.cell (addr reg off)) := by
  have haux : ∀ (ls : List (Fin gridN × Fin gridM)) (s : DistState),
      ls.Nodup →
      LoadedX d x s → LoadedW d w s → LoadedBias d bias s →
      ∃ s', runLinearGridPipelined R gridM gridN numKTiles blockM blockN blockK numStages
          d hasBias ls s = some s' ∧
        (∀ p ∈ ls, ∀ (lm : Fin blockM) (ln : Fin blockN),
          let r : Fin (gridM * blockM) := ⟨p.2.val * blockM + lm.val, by
            have h1 : (p.2.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM p.2.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          let o : Fin (gridN * blockN) := ⟨p.1.val * blockN + ln.val, by
            have h1 : (p.1.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN p.1.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          s'.cell (addr `Y (r.val * (gridN * blockN) + o.val)) =
            Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w bias r o))) ∧
        (∀ (reg : Name) (off : Nat),
          (∀ p ∈ ls, addr reg off ∉ (tileY gridN blockM blockN d p.1.val p.2.val).cells) →
          s'.cell (addr reg off) = s.cell (addr reg off)) := by
    intro ls
    induction ls with
    | nil =>
      intro s _ _ _ _
      exact ⟨s, rfl, (fun _ h => by cases h), fun _ _ _ => rfl⟩
    | cons p rest ih =>
      intro s hnd' hXs hWs hBs
      obtain ⟨hp_not, hrest_nd⟩ := List.nodup_cons.1 hnd'
      obtain ⟨s₁, hstep, hY₁, hfr₁⟩ :=
        linear_cta_correct R gridM gridN numKTiles blockM blockN blockK numStages d
          hNBound hMBound hasBias bias hBias x w p.1 p.2 s hXs hWs hBs hRoundX hRoundW hRoundB
      have hX₁ : LoadedX d x s₁ := fun r k => by
        rw [hfr₁ `X _ (tileY_not_mem_other_reg VeriTile.TileLang.DSL.atomicName_toString_ne)]
        exact hXs r k
      have hW₁ : LoadedW d w s₁ := fun o k => by
        rw [hfr₁ `W _ (tileY_not_mem_other_reg VeriTile.TileLang.DSL.atomicName_toString_ne)]
        exact hWs o k
      have hB₁ : LoadedBias d bias s₁ := fun b hb o => by
        rw [hfr₁ `B _ (tileY_not_mem_other_reg VeriTile.TileLang.DSL.atomicName_toString_ne)]
        exact hBs b hb o
      obtain ⟨s', hrest, hYrest, hfrRest⟩ := ih s₁ hrest_nd hX₁ hW₁ hB₁
      refine ⟨s', ?_, ?_, ?_⟩
      · unfold runLinearGridPipelined at hrest ⊢
        simp only [List.foldlM_cons, hstep, bind, Option.bind]
        exact hrest
      · intro q hq lm ln
        rcases List.mem_cons.1 hq with rfl | hq_rest
        · intro r o
          change s'.cell (addr `Y ((q.2.val * blockM + lm.val) * (gridN * blockN) + (q.1.val * blockN + ln.val))) = _
          rw [hfrRest `Y _ (fun q' hq' => tileY_disjoint_of_ne (bx₁ := q.1) (by₁ := q.2)
            (fun heq => hp_not (by
              have hqq : q = q' := Prod.ext (Prod.mk.inj heq).1 (Prod.mk.inj heq).2
              rwa [hqq])))]
          exact hY₁ lm ln
        · exact hYrest q hq_rest lm ln
      · intro reg off hnot
        rw [hfrRest reg off (fun q hq => hnot q (List.mem_cons_of_mem p hq)),
            hfr₁ reg off (hnot p (List.mem_cons_self ..))]
  obtain ⟨σFinal, hrun, htiles, hfr⟩ := haux sched σ hnd hX hW hB
  refine ⟨σFinal, hrun, ?_, ?_⟩
  · intro r o
    let by_ : Fin gridM := ⟨r.val / blockM, Nat.div_lt_of_lt_mul (Nat.mul_comm gridM blockM ▸ r.isLt)⟩
    let lm : Fin blockM := ⟨r.val % blockM, Nat.mod_lt r.val hBM⟩
    let bx : Fin gridN := ⟨o.val / blockN, Nat.div_lt_of_lt_mul (Nat.mul_comm gridN blockN ▸ o.isLt)⟩
    let ln : Fin blockN := ⟨o.val % blockN, Nat.mod_lt o.val hBN⟩
    have hr_eq : by_.val * blockM + lm.val = r.val := by
      simpa [by_, lm, Nat.mul_comm] using Nat.div_add_mod r.val blockM
    have ho_eq : bx.val * blockN + ln.val = o.val := by
      simpa [bx, ln, Nat.mul_comm] using Nat.div_add_mod o.val blockN
    have hv := htiles (bx, by_) (hcov (bx, by_)) lm ln
    have hrF : (⟨by_.val * blockM + lm.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ : Fin (gridM * blockM)) = r := Fin.ext hr_eq
    have hoF : (⟨bx.val * blockN + ln.val, by
        have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ : Fin (gridN * blockN)) = o := Fin.ext ho_eq
    simpa [hrF, hoF, hr_eq, ho_eq] using hv
  · intro reg off hnot
    apply hfr reg off
    intro p _ hm
    obtain ⟨idx, hidx, heq⟩ := List.mem_map.1 (mem_cells.1 hm)
    have hb := mem_indices.1 hidx
    simp only [tileY, Region.extents] at hb
    rcases idx with _ | ⟨i, _ | ⟨j, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hb
    let r : Fin (gridM * blockM) := ⟨p.2.val * blockM + i, by
      have h1 : (p.2.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM p.2.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    let o : Fin (gridN * blockN) := ⟨p.1.val * blockN + j, by
      have h1 : (p.1.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN p.1.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    apply hnot r o
    rw [← heq]
    simp only [tileY, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero, addr, r, o]
    congr 1
    ring

/-- Canonical-schedule corollary of `linear_forward_grid`. -/
theorem linear_forward_grid_canonical (R : RoundingModel)
    (gridM gridN numKTiles blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hBM : 0 < blockM) (hBN : 0 < blockN)
    (hNBound : gridN * blockN < 2 ^ 31) (hMBound : blockM < 2 ^ 31)
    (hasBias : Bool) (bias : Option (Fin (gridN * blockN) → ℝ)) (hBias : bias.isSome = hasBias)
    (x : Matrix (gridM * blockM) (numKTiles * blockK))
    (w : Matrix (gridN * blockN) (numKTiles * blockK))
    (σ : DistState)
    (hX : LoadedX d x σ) (hW : LoadedW d w σ) (hB : LoadedBias d bias σ)
    (hRoundX : ∀ r k, R.round d.toFloatDType (x r k) = x r k)
    (hRoundW : ∀ o k, R.round d.toFloatDType (w o k) = w o k)
    (hRoundB : ∀ b, bias = some b → ∀ o, d ≠ .fp32 → R.round .fp32 (b o) = b o) :
    ∃ σFinal, runLinearGridPipelined R gridM gridN numKTiles blockM blockN blockK numStages
        d hasBias (canonicalGrid gridN gridM) σ = some σFinal ∧
      (∀ (r : Fin (gridM * blockM)) (o : Fin (gridN * blockN)),
        σFinal.cell (addr `Y (r.val * (gridN * blockN) + o.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w bias r o))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ (r : Fin (gridM * blockM)) (o : Fin (gridN * blockN)),
          addr reg off ≠ addr `Y (r.val * (gridN * blockN) + o.val)) →
        σFinal.cell (addr reg off) = σ.cell (addr reg off)) :=
  linear_forward_grid R gridM gridN numKTiles blockM blockN blockK numStages d
    hBM hBN hNBound hMBound hasBias bias hBias x w (canonicalGrid gridN gridM)
    (canonicalGrid_nodup gridN gridM) (mem_canonicalGrid gridN gridM)
    σ hX hW hB hRoundX hRoundW hRoundB

/-! ## 10. `rs` (`A_local` fragment, `B_shared` shared, `trans_A = false`) CTA & grid correctness -/

/-- One K-tile iteration of `linear_forward_rs_nobias`:
`T.copy(X_tile, A_local)` → `T.copy(W_tile, B_shared)` →
`T.gemm(A_local, B_shared, C_local, transpose_B=True)` (`rs`, `trans_A = false`). -/
def rsKStep (R : RoundingModel) (numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ kt : Nat) (s : Option DistState) : Option DistState :=
  let cta := linearCta bx by_
  let rA := fragA blockM blockK d bx by_
  let sB := sharedBRs blockN blockK d bx by_
  let rC := accumC blockM blockN bx by_
  let s₁ := runContractOpt (copyContract R (.cta cta) (tileX numKTiles blockM blockK d by_ kt) rA) s
  let s₂ := runContractOpt (copyContract R (.cta cta) (tileW numKTiles blockN blockK d bx kt) sB) s₁
  runContractOpt (gemmContract supportConservative (.cta cta) rA sB rC
    rA.extents sB.extents rC.extents false true false) s₂

/-- Execute CTA `(bx, by_)` of `linear_forward_rs_nobias` (`T.clear` → K-loop → epilogue `T.copy`). -/
def runLinearRsCta (R : RoundingModel) (gridN numKTiles blockM blockN blockK : Nat)
    (d : LinearDType) (bx by_ : Nat) (σ : DistState) : Option DistState :=
  let cta := linearCta bx by_
  let rC := accumC blockM blockN bx by_
  let s₀ := (clearContract (.cta cta) rC).run σ
  let sK := (List.range numKTiles).foldl (fun s kt => rsKStep R numKTiles blockM blockN blockK d bx by_ kt s) s₀
  runContractOpt (copyContract R (.cta cta) rC (tileY gridN blockM blockN d bx by_)) sK

/-- Execute a CTA schedule of `linear_forward_rs_nobias`. -/
def runLinearRsGrid (R : RoundingModel) (gridM gridN numKTiles blockM blockN blockK : Nat)
    (d : LinearDType) (sched : List (Fin gridN × Fin gridM)) (σ : DistState) : Option DistState :=
  sched.foldlM (fun s p =>
    runLinearRsCta R gridN numKTiles blockM blockN blockK d p.1.val p.2.val s) σ

theorem rs_gemm_admits (blockM blockN blockK : Nat) (d : LinearDType) (bx by_ : Nat) :
    let cta := linearCta bx by_
    let rA := fragA blockM blockK d bx by_
    let sB := sharedBRs blockN blockK d bx by_
    let rC := accumC blockM blockN bx by_
    gemmAdmits supportConservative (.cta cta) rA sB rC
      rA.extents sB.extents rC.extents false true = true := by
  intro cta rA sB rC
  refine gemmAdmits_parametric (d := d) (blockM := blockM) (blockN := blockN) (blockK := blockK)
    (linear_rs_supportConservative cta rA sB rC rfl rfl true)
    (by simp [rA, fragA, fragAddr, ownTile, cta])
    (by simp [sB, sharedBRs, sharedAddr, ownTile, cta])
    rfl rfl rfl rfl ?_
    (fun _ => by
      have he : rA.extents = [blockM, blockK] := by simp [rA, fragA, Region.extents, denseAxes]
      rw [he]; exact dense2_isFull rA blockM blockK rfl rfl)
    (by simp [sB, sharedBRs, sharedAddr, fragmentSpace])
    rfl rfl
    (Or.inr (by
      intro heq
      have hne : (`C_local).toString ≠ (`A_local).toString :=
        VeriTile.TileLang.DSL.atomicName_toString_ne
      exact hne (by simpa [rC, accumC, fragAddr, rA, fragA] using congrArg VeriTile.Triton.Region.name heq)))
    (Or.inl (by simp [rC, accumC, fragAddr, sB, sharedBRs, sharedAddr]))
  rw [gemmDims?_eq_some]
  simp [rA, fragA, sB, sharedBRs, rC, accumC, Region.extents, denseAxes]

/-- **Per-CTA correctness of `linear_forward_rs_nobias` (`rs`, `trans_A = false`, `trans_B = true`):**
proved for ALL positive block sizes, ALL grid counts, ALL `d : LinearDType`, and EVERY
`RoundingModel R`. (Notice `X` needs no rounding hypothesis because `T.copy` into fragment
`A_local` of the same dtype is exact!) -/
theorem linear_rs_cta_correct (R : RoundingModel)
    (gridM gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (x : Matrix (gridM * blockM) (numKTiles * blockK))
    (w : Matrix (gridN * blockN) (numKTiles * blockK))
    (bx : Fin gridN) (by_ : Fin gridM) (σ : DistState)
    (hX : LoadedX d x σ) (hW : LoadedW d w σ)
    (hRoundW : ∀ o k, R.round d.toFloatDType (w o k) = w o k) :
    ∃ σ', runLinearRsCta R gridN numKTiles blockM blockN blockK d bx.val by_.val σ = some σ' ∧
      (∀ (lm : Fin blockM) (ln : Fin blockN),
        let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
          have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
          have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        σ'.cell (addr `Y (r.val * (gridN * blockN) + o.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w none r o))) ∧
      (∀ (reg : Name) (off : Nat),
        addr reg off ∉ (tileY gridN blockM blockN d bx.val by_.val).cells →
        σ'.cell (addr reg off) = σ.cell (addr reg off)) := by
  let cta := linearCta bx.val by_.val
  let rA := fragA blockM blockK d bx.val by_.val
  let sB := sharedBRs blockN blockK d bx.val by_.val
  let rC := accumC blockM blockN bx.val by_.val
  have hgridN : 0 < gridN := Nat.zero_lt_of_lt bx.isLt
  have hcl_ok : ((clearContract (.cta cta) rC).run σ).isSome = true :=
    linearGemmCfg_clear_runs gridN numKTiles blockM blockN blockK d bx.val by_.val σ
  have hloop : ∀ (t : Nat) (ht : t ≤ numKTiles),
      ∃ σ_t,
        (List.range t).foldl (fun s kt => rsKStep R numKTiles blockM blockN blockK d bx.val by_.val kt s)
          ((clearContract (.cta cta) rC).run σ) = some σ_t ∧
        (∀ (lm : Fin blockM) (ln : Fin blockN),
          let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
            have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
            have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          σ_t.cell (rC.addrAt [lm.val, ln.val]) =
            ⟨.fp32, some (∑ kt : Fin t, ∑ lk : Fin blockK,
              let kk : Fin (numKTiles * blockK) := ⟨kt.val * blockK + lk.val, by
                have h1 : (kt.val + 1) * blockK ≤ numKTiles * blockK :=
                  Nat.mul_le_mul_right blockK (Nat.lt_of_lt_of_le kt.isLt ht)
                rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
              x r kk * w o kk)⟩) ∧
        (∀ (reg : Name) (off : Nat), σ_t.cell (addr reg off) = σ.cell (addr reg off)) := by
    intro t ht
    induction t with
    | zero =>
      obtain ⟨σ₀, hσ₀⟩ := Option.isSome_iff_exists.1 hcl_ok
      refine ⟨σ₀, by simp [hσ₀], ?_, ?_⟩
      · intro lm ln
        have hmem : rC.addrAt [lm.val, ln.val] ∈ rC.cells :=
          mem_cells.2 (List.mem_map.2 ⟨[lm.val, ln.val],
            mem_indices.2 (by simp [rC, accumC, Region.extents, denseAxes, inBounds, lm.isLt, ln.isLt]), rfl⟩)
        simpa [rC, accumC, MemCell.of, BlockState.defaultCarrier] using
          clearContract_read (.cta cta) hσ₀ hmem
      · intro reg off
        exact (clearContract_sound (.cta cta) rC).frame hσ₀ (fun hc => by
          have hsp := Region.space_of_mem_cells hc
          simp [rC, accumC, fragAddr, addr] at hsp)
    | succ t ih =>
      obtain ⟨σ_t, hfold_t, hacc_t, hfr_t⟩ := ih (Nat.le_of_succ_le ht)
      have ht_lt : t < numKTiles := ht
      have hcopyA_ok : copyAdmits (.cta cta) (tileX numKTiles blockM blockK d by_.val t) rA = true :=
        copyAdmits_rank2_diff_space (rows := blockM) (cols := blockK) (stride := blockK)
          (by simp [tileX, addr, copySpace, cta, linearCta])
          (by simp [rA, fragA, fragAddr, copySpace, cta])
          (by simp [tileX, addr, rA, fragA, fragAddr])
          (linearDType_copyDTypes_self d _ _ rfl rfl rfl rfl)
          (by simp [tileX, rA, fragA, Region.extents, denseAxes])
          (by simp [rA, fragA, denseAxes]) (Nat.le_refl blockK)
      have hcopyB_ok : copyAdmits (.cta cta) (tileW numKTiles blockN blockK d bx.val t) sB = true :=
        copyAdmits_rank2_diff_space (rows := blockN) (cols := blockK) (stride := blockK)
          (by simp [tileW, addr, copySpace, cta, linearCta])
          (by simp [sB, sharedBRs, sharedAddr, copySpace, cta])
          (by simp [tileW, addr, sB, sharedBRs, sharedAddr])
          (linearDType_copyDTypes_self d _ _ rfl rfl rfl rfl)
          (by simp [tileW, sB, sharedBRs, Region.extents, denseAxes])
          (by simp [sB, sharedBRs, denseAxes]) (Nat.le_refl blockK)
      have hgemm_ok := rs_gemm_admits blockM blockN blockK d bx.val by_.val
      obtain ⟨σA, hσA⟩ := Option.isSome_iff_exists.1
        ((copyContract_run_isSome R (.cta cta) (tileX numKTiles blockM blockK d by_.val t) rA σ_t).trans hcopyA_ok)
      obtain ⟨σB, hσB⟩ := Option.isSome_iff_exists.1
        ((copyContract_run_isSome R (.cta cta) (tileW numKTiles blockN blockK d bx.val t) sB σA).trans hcopyB_ok)
      obtain ⟨σG, hσG⟩ := Option.isSome_iff_exists.1
        ((gemmContract_run_isSome supportConservative (.cta cta) rA sB rC
          rA.extents sB.extents rC.extents false true false σB).trans hgemm_ok)
      have hfold_succ : (List.range (t + 1)).foldl
          (fun s kt => rsKStep R numKTiles blockM blockN blockK d bx.val by_.val kt s)
          ((clearContract (.cta cta) rC).run σ) = some σG := by
        rw [List.range_succ, List.foldl_append, hfold_t, List.foldl_cons, List.foldl_nil]
        simp only [rsKStep, runContractOpt, Option.bind_some]
        change (((copyContract R (.cta cta) (tileX numKTiles blockM blockK d by_.val t) rA).run σ_t).bind
          (copyContract R (.cta cta) (tileW numKTiles blockN blockK d bx.val t) sB).run).bind
          (gemmContract supportConservative (.cta cta) rA sB rC
            rA.extents sB.extents rC.extents false true false).run = some σG
        rw [hσA, Option.bind_some, hσB, Option.bind_some, hσG]
      have hdims : gemmDims? rA sB rC false true = some (blockM, blockN, blockK) := by
        rw [gemmDims?_eq_some]; simp [rA, fragA, sB, sharedBRs, rC, accumC, Region.extents, denseAxes]
      refine ⟨σG, hfold_succ, ?_, ?_⟩
      · intro lm ln
        let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
          have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
          have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        rw [gemmContract_read hσG hdims lm.isLt ln.isLt]
        have hC_old : σB.cell (rC.addrAt [lm.val, ln.val]) = σ_t.cell (rC.addrAt [lm.val, ln.val]) := by
          rw [(copyContract_sound R (.cta cta) _ sB).frame hσB (fun hw => by
            have hsp := Region.space_of_mem_cells (copyContract_writes_subset R (.cta cta) _ sB σA hw)
            simp [rC, accumC, fragAddr, sB, sharedBRs, sharedAddr, addrAt_space] at hsp)]
          rw [(copyContract_sound R (.cta cta) _ rA).frame hσA (fun hw => by
            have hreg := region_of_mem_cells (copyContract_writes_subset R (.cta cta) _ rA σ_t hw)
            have hne : (`C_local).toString ≠ (`A_local).toString :=
              VeriTile.TileLang.DSL.atomicName_toString_ne
            have hreg' : (`C_local).toString = (`A_local).toString := by
              simpa [rC, accumC, fragAddr, rA, fragA, Region.addrAt] using
                congrArg VeriTile.Triton.Region.name hreg
            exact hne hreg')]
        have hA_val : ∀ (lk : Fin blockK),
            let kk : Fin (numKTiles * blockK) := ⟨t * blockK + lk.val, by
              have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
              rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
            σB.cell (gemmA rA false lm.val lk.val) = cellOf d (x r kk) := by
          intro lk kk
          rw [(copyContract_sound R (.cta cta) _ sB).frame hσB (fun hw => by
            have hsp := Region.space_of_mem_cells (copyContract_writes_subset R (.cta cta) _ sB σA hw)
            simp [rA, fragA, fragAddr, sB, sharedBRs, sharedAddr, gemmA, addrAt_space] at hsp)]
          change σA.cell (rA.addrAt [lm.val, lk.val]) = _
          rw [copyContract_read_rank2 hσA
            (by simp [tileX, Region.extents])
            (by simp [rA, fragA, Region.extents, denseAxes]) lm.isLt lk.isLt]
          have hX_addr : (tileX numKTiles blockM blockK d by_.val t).addrAt [lm.val, lk.val] =
              addr `X (r.val * (numKTiles * blockK) + kk.val) := by
            simp only [tileX, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero, addr, r, kk]
            congr 1; ring
          rw [hX_addr, hfr_t `X _, hX r kk]
          exact copyCell_fragment_eq R cta d (x r kk)
        have hB_val : ∀ (lk : Fin blockK),
            let kk : Fin (numKTiles * blockK) := ⟨t * blockK + lk.val, by
              have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
              rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
            σB.cell (gemmB sB true lk.val ln.val) = cellOf d (w o kk) := by
          intro lk kk
          change σB.cell (sB.addrAt [ln.val, lk.val]) = _
          rw [copyContract_read_rank2 hσB
            (by simp [tileW, Region.extents])
            (by simp [sB, sharedBRs, Region.extents, denseAxes]) ln.isLt lk.isLt]
          have hW_addr : (tileW numKTiles blockN blockK d bx.val t).addrAt [ln.val, lk.val] =
              addr `W (o.val * (numKTiles * blockK) + kk.val) := by
            simp only [tileW, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero, addr, o, kk]
            congr 1; ring
          rw [hW_addr,
            (copyContract_sound R (.cta cta) _ rA).frame hσA (fun hw => by
              have hsp := Region.space_of_mem_cells (copyContract_writes_subset R (.cta cta) _ rA σ_t hw)
              simp [rA, fragA, fragAddr, addr] at hsp),
            hfr_t `W _, hW o kk]
          exact copyCell_shared_eq R cta d (w o kk) (hRoundW o kk)
        have hdot : gemmDot rA sB false true blockK lm.val ln.val σB =
            (((∑ lk : Fin blockK,
              let kk : Fin (numKTiles * blockK) := ⟨t * blockK + lk.val, by
                have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
                rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
              x r kk * w o kk) : ℝ) : WithBot ℝ) := by
          unfold gemmDot
          let term : Fin blockK → ℝ := fun lk =>
            x r ⟨t * blockK + lk.val, by
              have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
              rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ *
            w o ⟨t * blockK + lk.val, by
              have h1 : (t + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK ht_lt
              rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          have hmap : ((List.range blockK).map fun k =>
              wmul (realValue (σB.cell (gemmA rA false lm.val k)))
                (realValue (σB.cell (gemmB sB true k ln.val)))) =
              ((List.range blockK).map fun k =>
                if hk : k < blockK then term ⟨k, hk⟩ else 0).map (fun v : ℝ => (v : WithBot ℝ)) := by
            rw [List.map_map]
            refine List.map_congr_left fun k hk => ?_
            have hlt : k < blockK := List.mem_range.1 hk
            simp only [Function.comp_def, hlt, ↓reduceDIte, hA_val ⟨k, hlt⟩, hB_val ⟨k, hlt⟩,
              cellOf_realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, term]
            rfl
          rw [hmap, list_sum_withBot_some, list_sum_range_eq_fin_sum blockK term]
        rw [hC_old, hacc_t lm ln, hdot]
        simp only [Bool.false_eq_true, ↓reduceIte, realValue, accumCell, rC, accumC]
        have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
          fun _ _ => rfl
        have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
        rw [hsome, hadd, Fin.sum_univ_castSucc]
        rfl
      · intro reg off
        rw [(gemmContract_sound supportConservative (.cta cta) _ _ _ _ _ _ _ _ _).frame hσG (fun hw => by
              have hsp := Region.space_of_mem_cells
                (gemmContract_writes_subset supportConservative (.cta cta) _ _ _ _ _ _ _ _ _ σB hw)
              simp [rC, accumC, fragAddr, addr] at hsp),
            (copyContract_sound R (.cta cta) _ sB).frame hσB (fun hw => by
              have hsp := Region.space_of_mem_cells (copyContract_writes_subset R (.cta cta) _ sB σA hw)
              simp [sB, sharedBRs, sharedAddr, addr] at hsp),
            (copyContract_sound R (.cta cta) _ rA).frame hσA (fun hw => by
              have hsp := Region.space_of_mem_cells (copyContract_writes_subset R (.cta cta) _ rA σ_t hw)
              simp [rA, fragA, fragAddr, addr] at hsp),
            hfr_t reg off]
  obtain ⟨σK, hfoldK, haccK, hfrK⟩ := hloop numKTiles (Nat.le_refl numKTiles)
  have hepi_ok : copyAdmits (.cta cta) rC (tileY gridN blockM blockN d bx.val by_.val) = true :=
    linearGemmCfg_epilogue_admits gridN numKTiles blockM blockN blockK d hgridN bx.val by_.val
  obtain ⟨σ', hσ'⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome R (.cta cta) rC (tileY gridN blockM blockN d bx.val by_.val) σK).trans hepi_ok)
  refine ⟨σ', ?_, ?_, ?_⟩
  · unfold runLinearRsCta
    change runContractOpt (copyContract R (.cta cta) rC (tileY gridN blockM blockN d bx.val by_.val))
      ((List.range numKTiles).foldl
        (fun s kt => rsKStep R numKTiles blockM blockN blockK d bx.val by_.val kt s)
        ((clearContract (.cta cta) rC).run σ)) = some σ'
    rw [hfoldK]; exact hσ'
  · intro lm ln r o
    have hY_addr : (tileY gridN blockM blockN d bx.val by_.val).addrAt [lm.val, ln.val] =
        addr `Y (r.val * (gridN * blockN) + o.val) := by
      simp only [tileY, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero, addr, r, o]
      congr 1; ring
    rw [← hY_addr, copyContract_read_rank2 hσ'
      (by simp [rC, accumC, Region.extents, denseAxes])
      (by simp [tileY, Region.extents]) lm.isLt ln.isLt, haccK lm ln]
    have hsum := sum_tiled_fin numKTiles blockK (fun k => x r k * w o k)
    have hsum' : (∑ kt : Fin numKTiles, ∑ lk : Fin blockK,
        x r ⟨kt.val * blockK + lk.val, by
          have h1 : (kt.val + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK kt.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ *
        w o ⟨kt.val * blockK + lk.val, by
          have h1 : (kt.val + 1) * blockK ≤ numKTiles * blockK := Nat.mul_le_mul_right blockK kt.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩) = forward x w none r o := by
      simpa [forward] using hsum
    rw [hsum']
    exact copyCell_global_from_fp32 R d (forward x w none r o)
  · intro reg off hnotY
    rw [(copyContract_sound R (.cta cta) rC (tileY gridN blockM blockN d bx.val by_.val)).frame hσ'
      (fun hw => hnotY (copyContract_writes_subset R (.cta cta) rC _ σK hw)),
      hfrK reg off]

/-- **Whole-grid multi-CTA correctness of `linear_forward_rs_nobias` (`rs`, `trans_A = false`):**
holds over any `Nodup` covering CTA schedule with exact readback and full global frame. -/
theorem linear_rs_grid (R : RoundingModel)
    (gridM gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (hBM : 0 < blockM) (hBN : 0 < blockN)
    (x : Matrix (gridM * blockM) (numKTiles * blockK))
    (w : Matrix (gridN * blockN) (numKTiles * blockK))
    (sched : List (Fin gridN × Fin gridM))
    (hnd : sched.Nodup) (hcov : ∀ p : Fin gridN × Fin gridM, p ∈ sched)
    (σ : DistState)
    (hX : LoadedX d x σ) (hW : LoadedW d w σ)
    (hRoundW : ∀ o k, R.round d.toFloatDType (w o k) = w o k) :
    ∃ σFinal, runLinearRsGrid R gridM gridN numKTiles blockM blockN blockK d sched σ = some σFinal ∧
      (∀ (r : Fin (gridM * blockM)) (o : Fin (gridN * blockN)),
        σFinal.cell (addr `Y (r.val * (gridN * blockN) + o.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w none r o))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ (r : Fin (gridM * blockM)) (o : Fin (gridN * blockN)),
          addr reg off ≠ addr `Y (r.val * (gridN * blockN) + o.val)) →
        σFinal.cell (addr reg off) = σ.cell (addr reg off)) := by
  have haux : ∀ (ls : List (Fin gridN × Fin gridM)) (s : DistState),
      ls.Nodup → LoadedX d x s → LoadedW d w s →
      ∃ s', runLinearRsGrid R gridM gridN numKTiles blockM blockN blockK d ls s = some s' ∧
        (∀ p ∈ ls, ∀ (lm : Fin blockM) (ln : Fin blockN),
          let r : Fin (gridM * blockM) := ⟨p.2.val * blockM + lm.val, by
            have h1 : (p.2.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM p.2.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          let o : Fin (gridN * blockN) := ⟨p.1.val * blockN + ln.val, by
            have h1 : (p.1.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN p.1.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          s'.cell (addr `Y (r.val * (gridN * blockN) + o.val)) =
            Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (forward x w none r o))) ∧
        (∀ (reg : Name) (off : Nat),
          (∀ p ∈ ls, addr reg off ∉ (tileY gridN blockM blockN d p.1.val p.2.val).cells) →
          s'.cell (addr reg off) = s.cell (addr reg off)) := by
    intro ls
    induction ls with
    | nil => intro s _ _ _; exact ⟨s, rfl, (fun _ h => by cases h), fun _ _ _ => rfl⟩
    | cons p rest ih =>
      intro s hnd' hXs hWs
      obtain ⟨hp_not, hrest_nd⟩ := List.nodup_cons.1 hnd'
      obtain ⟨s₁, hstep, hY₁, hfr₁⟩ :=
        linear_rs_cta_correct R gridM gridN numKTiles blockM blockN blockK d x w p.1 p.2 s hXs hWs hRoundW
      have hX₁ : LoadedX d x s₁ := fun r k => by
        rw [hfr₁ `X _ (tileY_not_mem_other_reg VeriTile.TileLang.DSL.atomicName_toString_ne)]
        exact hXs r k
      have hW₁ : LoadedW d w s₁ := fun o k => by
        rw [hfr₁ `W _ (tileY_not_mem_other_reg VeriTile.TileLang.DSL.atomicName_toString_ne)]
        exact hWs o k
      obtain ⟨s', hrest, hYrest, hfrRest⟩ := ih s₁ hrest_nd hX₁ hW₁
      refine ⟨s', ?_, ?_, ?_⟩
      · unfold runLinearRsGrid at hrest ⊢
        simp only [List.foldlM_cons, hstep, bind, Option.bind]
        exact hrest
      · intro q hq lm ln
        rcases List.mem_cons.1 hq with rfl | hq_rest
        · intro r o
          change s'.cell (addr `Y ((q.2.val * blockM + lm.val) * (gridN * blockN) + (q.1.val * blockN + ln.val))) = _
          rw [hfrRest `Y _ (fun q' hq' => tileY_disjoint_of_ne (bx₁ := q.1) (by₁ := q.2)
            (fun heq => hp_not (by
              have hqq : q = q' := Prod.ext (Prod.mk.inj heq).1 (Prod.mk.inj heq).2
              rwa [hqq])))]
          exact hY₁ lm ln
        · exact hYrest q hq_rest lm ln
      · intro reg off hnot
        rw [hfrRest reg off (fun q hq => hnot q (List.mem_cons_of_mem p hq)),
            hfr₁ reg off (hnot p (List.mem_cons_self ..))]
  obtain ⟨σFinal, hrun, htiles, hfr⟩ := haux sched σ hnd hX hW
  refine ⟨σFinal, hrun, ?_, ?_⟩
  · intro r o
    let by_ : Fin gridM := ⟨r.val / blockM, Nat.div_lt_of_lt_mul (Nat.mul_comm gridM blockM ▸ r.isLt)⟩
    let lm : Fin blockM := ⟨r.val % blockM, Nat.mod_lt r.val hBM⟩
    let bx : Fin gridN := ⟨o.val / blockN, Nat.div_lt_of_lt_mul (Nat.mul_comm gridN blockN ▸ o.isLt)⟩
    let ln : Fin blockN := ⟨o.val % blockN, Nat.mod_lt o.val hBN⟩
    have hr_eq : by_.val * blockM + lm.val = r.val := by
      simpa [by_, lm, Nat.mul_comm] using Nat.div_add_mod r.val blockM
    have ho_eq : bx.val * blockN + ln.val = o.val := by
      simpa [bx, ln, Nat.mul_comm] using Nat.div_add_mod o.val blockN
    have hv := htiles (bx, by_) (hcov (bx, by_)) lm ln
    have hrF : (⟨by_.val * blockM + lm.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ : Fin (gridM * blockM)) = r := Fin.ext hr_eq
    have hoF : (⟨bx.val * blockN + ln.val, by
        have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ : Fin (gridN * blockN)) = o := Fin.ext ho_eq
    simpa [hrF, hoF, hr_eq, ho_eq] using hv
  · intro reg off hnot
    apply hfr reg off
    intro p _ hm
    obtain ⟨idx, hidx, heq⟩ := List.mem_map.1 (mem_cells.1 hm)
    have hb := mem_indices.1 hidx
    simp only [tileY, Region.extents] at hb
    rcases idx with _ | ⟨i, _ | ⟨j, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hb
    let r : Fin (gridM * blockM) := ⟨p.2.val * blockM + i, by
      have h1 : (p.2.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM p.2.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    let o : Fin (gridN * blockN) := ⟨p.1.val * blockN + j, by
      have h1 : (p.1.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN p.1.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    apply hnot r o
    rw [← heq]
    simp only [tileY, Region.addrAt, offsetOf, Nat.mul_one, Nat.add_zero, addr, r, o]
    congr 1; ring

/-! ## 11. Mathematical & structural negative controls -/

/-- Negative control 4 (omitted bias): running `linear_forward_nobias` (`hasBias = false`)
produces a cell strictly disagreeing with `Spec.forward x w (some b) r o` whenever `b o ≠ 0`. -/
theorem negative_nobias_disagrees_biased_spec
    (gridM gridN numKTiles blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hBM : 0 < blockM) (hBN : 0 < blockN)
    (hNBound : gridN * blockN < 2 ^ 31) (hMBound : blockM < 2 ^ 31)
    (x : Matrix (gridM * blockM) (numKTiles * blockK))
    (w : Matrix (gridN * blockN) (numKTiles * blockK))
    (b : Fin (gridN * blockN) → ℝ)
    (r : Fin (gridM * blockM)) (o : Fin (gridN * blockN)) (hbne : b o ≠ 0)
    (σ : DistState) (hX : LoadedX d x σ) (hW : LoadedW d w σ) :
    ∃ σFinal, runLinearGridPipelined .triv gridM gridN numKTiles blockM blockN blockK numStages
        d false (canonicalGrid gridN gridM) σ = some σFinal ∧
      σFinal.cell (addr `Y (r.val * (gridN * blockN) + o.val)) ≠
        cellOf d (forward x w (some b) r o) := by
  obtain ⟨σFinal, hrun, hY, _⟩ :=
    linear_forward_grid_canonical .triv gridM gridN numKTiles blockM blockN blockK numStages d
      hBM hBN hNBound hMBound false none rfl x w σ hX hW
      (fun _ h => by cases h) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ h => by cases h)
  refine ⟨σFinal, hrun, ?_⟩
  rw [hY r o, storeCell_triv_eq_cellOf]
  intro heq
  have h1 := congrArg realValue heq
  simp only [cellOf_realValue] at h1
  have hval : forward x w none r o = forward x w (some b) r o := Option.some.inj h1
  simp [forward] at hval
  exact hbne hval

/-- Negative control 5 (truncated K-tile loop): running only `t < numKTiles` K-tiles disagrees
with `Spec.forward` whenever the dropped K-tiles contribute a nonzero partial sum. -/
theorem negative_truncated_k_tiles_disagrees
    (gridM gridN numKTiles blockM blockN blockK : Nat) (d : LinearDType)
    (t : Nat) (ht : t ≤ numKTiles)
    (x : Matrix (gridM * blockM) (numKTiles * blockK))
    (w : Matrix (gridN * blockN) (numKTiles * blockK))
    (bx : Fin gridN) (by_ : Fin gridM) (lm : Fin blockM) (ln : Fin blockN)
    (σ : DistState) (hX : LoadedX d x σ) (hW : LoadedW d w σ)
    (hdrop :
      let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
        have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      (∑ kt : Fin t, ∑ lk : Fin blockK,
        x r ⟨kt.val * blockK + lk.val, by
          have h1 : (kt.val + 1) * blockK ≤ numKTiles * blockK :=
            Nat.mul_le_mul_right blockK (Nat.lt_of_lt_of_le kt.isLt ht)
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ *
        w o ⟨kt.val * blockK + lk.val, by
          have h1 : (kt.val + 1) * blockK ≤ numKTiles * blockK :=
            Nat.mul_le_mul_right blockK (Nat.lt_of_lt_of_le kt.isLt ht)
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩) ≠ forward x w none r o) :
    let cfg := linearGemmCfg gridN numKTiles blockM blockN blockK d bx.val by_.val
    let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
      have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
      have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    ∃ σ_t,
      cfg.runSerialLoop .triv supportConservative t
        ((clearContract (.cta cfg.cta) cfg.accumC).run σ) = some σ_t ∧
      σ_t.cell (cfg.accumC.addrAt [lm.val, ln.val]) ≠ ⟨.fp32, some (forward x w none r o)⟩ := by
  intro cfg r o
  obtain ⟨σ_t, hrun, hacc, _⟩ :=
    linear_serial_kloop_invariant .triv gridM gridN numKTiles blockM blockN blockK d x w bx by_ σ
      hX hW (fun _ _ => rfl) (fun _ _ => rfl) t ht
  refine ⟨σ_t, hrun, ?_⟩
  rw [hacc lm ln]
  intro heq
  have h1 := congrArg realValue heq
  simp only [realValue] at h1
  exact hdrop (Option.some.inj h1)

/-- Negative control 6 (wrong `transpose_B = false`): running `T.gemm` with `transpose_B = false`
computes `X @ W` instead of `X @ W^T`, disagreeing with `VeriTile.NanoGPT.Linear.forward` on
a non-symmetric 2×2 weight matrix. -/
theorem negative_untransposed_w_disagrees (d : LinearDType) :
    let x : Matrix 2 2 := fun r k => match r.val, k.val with
      | 0, 0 => 1 | 0, 1 => 2 | 1, 0 => 3 | _, _ => 4
    let w : Matrix 2 2 := fun o k => match o.val, k.val with
      | 0, 0 => 1 | 0, 1 => 5 | 1, 0 => 0 | _, _ => 1
    let cta : Cta := linearCta 0 0
    let sA : Expr.Region := { base := sharedAddr cta `A_shared 0, axes := denseAxes [2, 2], dtype := d.toTileDType }
    let sB : Expr.Region := { base := sharedAddr cta `B_shared 0, axes := denseAxes [2, 2], dtype := d.toTileDType }
    let rC : Expr.Region := accumC 2 2 0 0
    let σ : DistState :=
      { DistState.single default with
        cell := fun p =>
          if p = sA.addrAt [0, 0] then cellOf d (x 0 0)
          else if p = sA.addrAt [0, 1] then cellOf d (x 0 1)
          else if p = sA.addrAt [1, 0] then cellOf d (x 1 0)
          else if p = sA.addrAt [1, 1] then cellOf d (x 1 1)
          else if p = sB.addrAt [0, 0] then cellOf d (w 0 0)
          else if p = sB.addrAt [0, 1] then cellOf d (w 0 1)
          else if p = sB.addrAt [1, 0] then cellOf d (w 1 0)
          else if p = sB.addrAt [1, 1] then cellOf d (w 1 1)
          else ⟨.fp32, some 0⟩ }
    ∃ σ', (gemmContract supportConservative (.cta cta) sA sB rC [2, 2] [2, 2] [2, 2]
        false false true).run σ = some σ' ∧
      σ'.cell (rC.addrAt [0, 0]) = ⟨.fp32, some 1⟩ ∧
      forward x w none 0 0 = 11 ∧
      σ'.cell (rC.addrAt [0, 0]) ≠ ⟨.fp32, some (forward x w none 0 0)⟩ := by
  intro x w cta sA sB rC σ
  have hadm : gemmAdmits supportConservative (.cta cta) sA sB rC [2, 2] [2, 2] [2, 2]
      false false = true :=
    gemmAdmits_parametric (d := d) (blockM := 2) (blockN := 2) (blockK := 2)
      (linear_ss_supportConservative cta sA sB rC rfl rfl false)
      (by simp [sA, sharedAddr, ownTile]) (by simp [sB, sharedAddr, ownTile])
      rfl rfl rfl rfl
      (by rw [gemmDims?_eq_some]; simp [sA, sB, rC, accumC, Region.extents, denseAxes])
      (by simp [sA, sharedAddr, fragmentSpace]) (by simp [sB, sharedAddr, fragmentSpace])
      rfl rfl (Or.inl (by simp [rC, accumC, fragAddr, sA, sharedAddr]))
      (Or.inl (by simp [rC, accumC, fragAddr, sB, sharedAddr]))
  obtain ⟨σ', hσ'⟩ := Option.isSome_iff_exists.1
    ((gemmContract_run_isSome supportConservative (.cta cta) sA sB rC [2, 2] [2, 2] [2, 2]
      false false true σ).trans hadm)
  have hdims : gemmDims? sA sB rC false false = some (2, 2, 2) := by
    rw [gemmDims?_eq_some]; simp [sA, sB, rC, accumC, Region.extents, denseAxes]
  have hAB : ∀ i j k l : Nat, sB.addrAt [i, j] ≠ sA.addrAt [k, l] := by
    intro i j k l heq
    have hreg := congrArg (fun a => a.region.name) heq
    have hne : (`B_shared).toString ≠ (`A_shared).toString :=
      VeriTile.TileLang.DSL.atomicName_toString_ne
    exact hne (by simpa [sB, sA, Region.addrAt, sharedAddr] using hreg)
  have hA00 : σ.cell (gemmA sA false 0 0) = cellOf d 1 := by simp [σ, gemmA, x]
  have hA01 : σ.cell (gemmA sA false 0 1) = cellOf d 2 := by
    have hne : sA.addrAt [0, 1] ≠ sA.addrAt [0, 0] := fun h => by
      have := congrArg Addr.offset h
      simp [sA, Region.addrAt, denseAxes, offsetOf, sharedAddr] at this
    simp [σ, gemmA, hne, x]
  have hB00 : σ.cell (gemmB sB false 0 0) = cellOf d 1 := by
    simp [σ, gemmB, hAB, w]
  have hB10 : σ.cell (gemmB sB false 1 0) = cellOf d 0 := by
    have h1 : sB.addrAt [1, 0] ≠ sB.addrAt [0, 0] := fun h => by
      have := congrArg Addr.offset h
      simp [sB, Region.addrAt, denseAxes, offsetOf, sharedAddr] at this
    have h2 : sB.addrAt [1, 0] ≠ sB.addrAt [0, 1] := fun h => by
      have := congrArg Addr.offset h
      simp [sB, Region.addrAt, denseAxes, offsetOf, sharedAddr] at this
    simp [σ, gemmB, hAB, h1, h2, w]
  have hread : σ'.cell (rC.addrAt [0, 0]) = ⟨.fp32, some 1⟩ := by
    rw [gemmContract_read hσ' hdims (by decide : 0 < 2) (by decide : 0 < 2)]
    simp only [↓reduceIte, gemmDot, List.range_succ, List.range_zero, List.map_append,
      List.map_cons, List.map_nil, List.sum_append, List.sum_cons, List.sum_nil]
    rw [hA00, hA01, hB00, hB10]
    simp only [cellOf_realValue, wmul, Option.map₂, Option.bind_some, Option.map_some,
      accumCell, rC, accumC]
    have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
      fun _ _ => rfl
    have hzero : (0 : WithBot ℝ) = ((0 : ℝ) : WithBot ℝ) := rfl
    have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
    rw [hzero]; simp only [hsome, hadd]; congr 2; norm_num
  have hspec : forward x w none 0 0 = 11 := by
    simp [forward, Fin.sum_univ_two, x, w]
    norm_num
  refine ⟨σ', hσ', hread, hspec, ?_⟩
  rw [hread, hspec]
  intro heq
  have h11 : (1 : ℝ) = 11 := Option.some.inj (congrArg realValue heq)
  norm_num at h11

/-- Negative control 7 (invalid pipelining schedule): delaying `T.copy` behind `T.gemm`
(`stage = [1, 1, 0]`) fails the A5.8 commutation obligation for every `numStages : Nat`. -/
theorem negative_pipeline_stage110_fails (numStages : Nat) :
    Erase.ValidStageOrder 3 [0, 1, 2] [1, 1, 0] ∧
    ¬ ∀ x y, [x, y].Sublist (Erase.pipelineSteps 2 3 [0, 1, 2] [1, 1, 0]) →
      [y, x].Sublist (Erase.serialSteps 2 3) →
      Erase.Commutes (concreteGemmCfg.loopStep exactRounding supportConservative numStages) x y :=
  gemm_stage110_fails_obligation numStages

/-! ## 12. Axiom and trust-assumption audits (all must print `none`) -/

#axiomsClean linear_ss_supportConservative
#axiomsClean linear_rs_supportConservative
#axiomsClean negative_sr_rejected
#axiomsClean negative_rr_rejected
#axiomsClean negative_rs_transA_rejected
#axiomsClean ast_slices_match_linearGemmCfg
#axiomsClean ast_gemmBuilder_ss_eq
#axiomsClean ast_gemmBuilder_rs_eq
#axiomsClean bias_parallel_obligation
#axiomsClean bias_parallel_perm_and_threads
#axiomsClean linear_cta_pipelined_eq_serial
#axiomsClean linear_cta_correct
#axiomsClean linear_forward_grid
#axiomsClean linear_forward_grid_canonical
#axiomsClean linear_rs_cta_correct
#axiomsClean linear_rs_grid
#axiomsClean negative_nobias_disagrees_biased_spec
#axiomsClean negative_truncated_k_tiles_disagrees
#axiomsClean negative_untransposed_w_disagrees
#axiomsClean negative_pipeline_stage110_fails

#print_trust_assumptions linear_ss_supportConservative
#print_trust_assumptions linear_rs_supportConservative
#print_trust_assumptions negative_sr_rejected
#print_trust_assumptions negative_rr_rejected
#print_trust_assumptions negative_rs_transA_rejected
#print_trust_assumptions bias_parallel_perm_and_threads
#print_trust_assumptions linear_cta_pipelined_eq_serial
#print_trust_assumptions linear_forward_grid
#print_trust_assumptions linear_rs_grid
#print_trust_assumptions negative_nobias_disagrees_biased_spec
#print_trust_assumptions negative_truncated_k_tiles_disagrees
#print_trust_assumptions negative_untransposed_w_disagrees
#print_trust_assumptions negative_pipeline_stage110_fails

end
end VeriTile.Bench.NanoGPT.Linear.TileLang.Forward
