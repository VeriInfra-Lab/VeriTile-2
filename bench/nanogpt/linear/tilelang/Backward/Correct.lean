import bench.nanogpt.linear.Spec
import bench.nanogpt.linear.tilelang.Backward.Correspondence
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic

/-! Parametric AST-driven real-semantics correctness of TileLang nanoGPT Linear
backward (`Kernels.lean`, `Correspondence.lean`, K-N.8, #205) against the shared,
unchanged specification `bench/nanogpt/linear/Spec.lean` (`gradX`, `gradW`, `gradB`,
and `forward`):

- **AST-driven execution:** every positive and negative correctness theorem executes
  the quoted `Program` directly via `runGemmProgramCta` / `runGemmProgramGrid` and
  `runReduceProgramCta` / `runReduceProgramGrid` (`Correspondence.lean`), dispatching
  every tile operator through signed A5 contracts (`clearContract`, `copyContract R`,
  `gemmContract supportConservative`, `reduceContract .sum`) and unsigned `#102` `EraseGemm`
  and `LoopForm.erasePipelining`, as in the merged forward (only `runSteps_eq_of_perm` /
  `pipelineSteps_eq_serial` underneath are signed), serialising `T.Pipelined` and the CTA grid.
- **`linear_bwd_dx` (`dX = dY @ W`, `transA = false`, `transB = false`):**
  per-CTA pipelining erasure (`dx_cta_pipelined_eq_serial`), per-CTA correctness
  (`linear_bwd_dx_cta_correct`), and arbitrary `Nodup` covering-schedule whole-grid
  correctness with full global frame preservation (`linear_bwd_dx_grid`,
  `linear_bwd_dx_grid_canonical`) for all `numStages : Nat`, all positive tile sizes,
  all grid counts, all storage dtypes (`fp16`/`bf16`/`fp32`), and all `RoundingModel R`.
- **`linear_bwd_dw` (`dW = dY^T @ X`, `transA = true`, `transB = false`):**
  per-CTA pipelining erasure (`dw_cta_pipelined_eq_serial`), per-CTA correctness
  (`linear_bwd_dw_cta_correct`), and arbitrary `Nodup` covering-schedule whole-grid
  correctness with full global frame preservation (`linear_bwd_dw_grid`,
  `linear_bwd_dw_grid_canonical`).
- **`linear_bwd_db` (`dB[o] = ∑_r dY[r, o]`):**
  per-CTA correctness (`linear_bwd_db_cta_correct`) and arbitrary `Nodup`
  covering-schedule whole-grid correctness with full global frame preservation
  (`linear_bwd_db_grid`, `linear_bwd_db_grid_canonical`) via signed A5.5
  `reduceContract .sum` (`dim = 0`, `clear = false`).
- **Adjoint & derivative identities (`Spec.forward` ↔ `gradX`, `gradW`, `gradB`):**
  exact bilinear/affine adjoint identities and `HasDerivAt` proofs linking the
  backward gradients to `VeriTile.NanoGPT.Linear.forward`.
- **Negative controls (all AST-driven):**
  1. `linear_bwd_dx_wrong_trans` (`transpose_B = True` on `dX`): silently produces a
     wrong gradient disagreeing with `Spec.gradX` on non-symmetric `W` when
     `blockN = blockK` (`negative_dx_wrong_trans_grid`, `negative_dx_wrong_trans_disagrees`),
     and fails `gemmDims? = none` (`run = none`) when `blockN ≠ blockK`
     (`negative_dx_wrong_trans_nonsquare_fails`).
  2. Live AST mutation `dwNoTransKernel` (dropping `transpose_A = True` on `dW`):
     disagrees with `Spec.gradW` when `blockM = blockN` (`negative_dw_no_trans_disagrees`)
     and fails when `blockM ≠ blockN` (`negative_dw_no_trans_nonsquare_fails`).
  3. Live AST mutation `dbClearTrueKernel` (`clear = True` on `T.reduce_sum`): retains
     only the last `M`-tile and disagrees with `Spec.gradB` on multi-tile `M`
     (`negative_db_clear_true_disagrees`).
  4. `supportConservative` rejects `rs` with `transpose_A = true` (`negative_dw_rs_transA_rejected`),
     explaining why `linear_bwd_dw` uses `ss` (`A_shared`, `B_shared`).
  5. Enabling `TL_ENABLE_FAST_MATH: True` is rejected by `runGemmProgramCta` / `runReduceProgramCta`.

Claim boundary: real-number arithmetic with rounding abstracted at shared/global
stores via `RoundingModel R`; no IEEE-754 rounding error bound or GPU execution is claimed. -/
namespace VeriTile.Bench.NanoGPT.Linear.TileLang.Backward

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.TileLang.EraseGemm VeriTile.TileLang.EraseGemm.GemmTileConfig VeriTile.Triton
open VeriTile.NanoGPT.Linear

noncomputable section
set_option maxHeartbeats 2000000

/-! ## 1. Cell, dtype, address-separation, and `Nodup` infrastructure -/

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

theorem ceildiv_mul_eq (g b : Nat) (hb : 0 < b) : Params.ceilDiv (g * b) b = g := by
  unfold Params.ceilDiv
  have h : g * b + b - 1 = b * g + (b - 1) := by rw [Nat.mul_comm]; omega
  rw [h, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega), Nat.add_zero]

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

theorem rank1_addrAt_inj {r : Expr.Region} {len : Nat}
    (hax : r.axes = [⟨len, 1⟩])
    {idx₁ idx₂ : List Nat}
    (h1 : inBounds idx₁ r.extents = true)
    (h2 : inBounds idx₂ r.extents = true)
    (heq : r.addrAt idx₁ = r.addrAt idx₂) : idx₁ = idx₂ := by
  have hext : r.extents = [len] := by simp [Region.extents, hax]
  rw [hext] at h1 h2
  rcases idx₁ with _ | ⟨i₁, _ | ⟨_, _⟩⟩ <;> simp [inBounds] at h1
  rcases idx₂ with _ | ⟨i₂, _ | ⟨_, _⟩⟩ <;> simp [inBounds] at h2
  have hoff := congrArg Addr.offset heq
  simp only [Region.addrAt, hax, offsetOf, Nat.mul_one, Nat.add_zero] at hoff
  have hi : i₁ = i₂ := by omega
  rw [hi]

theorem rank2_addrs_nodup {r : Expr.Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride) :
    r.addrs.Nodup := by
  unfold Region.addrs
  rw [List.nodup_map_iff_inj_on (indices_nodup r.extents)]
  intro a ha b hb heq
  exact rank2_addrAt_inj hax hcs (mem_indices.1 ha) (mem_indices.1 hb) heq

theorem rank1_pointAddr_inj {r : Expr.Region} {len : Nat}
    (hax : r.axes = [⟨len, 1⟩])
    {idx₁ idx₂ : List Nat}
    (h1 : inBounds idx₁ r.extents = true)
    (h2 : inBounds idx₂ r.extents = true)
    (heq : r.pointAddr idx₁ = r.pointAddr idx₂) : idx₁ = idx₂ := by
  have hext : r.extents = [len] := by simp [Region.extents, hax]
  rw [hext] at h1 h2
  rcases idx₁ with _ | ⟨i₁, _ | ⟨_, _⟩⟩ <;> simp [inBounds] at h1
  rcases idx₂ with _ | ⟨i₂, _ | ⟨_, _⟩⟩ <;> simp [inBounds] at h2
  have hoff := congrArg Addr.offset heq
  simp only [Region.pointAddr, hax, List.zip_cons_cons, List.zip_nil_right,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.mul_one, Nat.add_zero] at hoff
  have hi : i₁ = i₂ := by omega
  rw [hi]

theorem rank1_pointAddr_nodup {r : Expr.Region} {len : Nat}
    (hax : r.axes = [⟨len, 1⟩]) :
    ((indices r.extents).map r.pointAddr).Nodup := by
  rw [List.nodup_map_iff_inj_on (indices_nodup r.extents)]
  intro a ha b hb heq
  exact rank1_pointAddr_inj hax (mem_indices.1 ha) (mem_indices.1 hb) heq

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

theorem rank1_copyIndices_nodup {r : Expr.Region} {len : Nat}
    (hax : r.axes = [⟨len, 1⟩]) :
    ((copyIndices r).map (fun j => r.addrAt (expand r.extents j))).Nodup := by
  unfold copyIndices
  rw [List.nodup_map_iff_inj_on (indices_nodup (squeeze r.extents))]
  intro j₁ hj₁ j₂ hj₂ heq
  have hb1 := mem_indices.1 hj₁
  have hb2 := mem_indices.1 hj₂
  have hexpEq := rank1_addrAt_inj hax (inBounds_expand hb1) (inBounds_expand hb2) heq
  exact expand_inj_on hb1 hb2 hexpEq

theorem copyAdmits_diff_space_of_nodup {cta : Cta} {src dst : Expr.Region}
    (hspS : copySpace cta src.base.space = true)
    (hspD : copySpace cta dst.base.space = true)
    (hdiff : src.base.space ≠ dst.base.space)
    (hty : copyDTypes src dst = true)
    (hext : src.extents = dst.extents)
    (hnd : ((copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup) :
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
  simp only [Agent.cta?, hspS, hspD, hty, hext, beq_self_eq_true, hfrag, hdisj, hnd,
    decide_true, Bool.true_or, Bool.and_self]

theorem dense2_isFull (r : Expr.Region) (m n : Nat)
    (hoff : r.base.offset = 0) (hax : r.axes = denseAxes [m, n]) :
    r.isFull [m, n] = true := by
  rw [Region.isFull_iff]
  exact ⟨hoff, by simp [Region.layout, hax]⟩

theorem gemmAdmits_ss_parametric {cta : Cta} {A B C : Expr.Region} {blockM blockN blockK : Nat}
    {d : LinearDType} {transA transB : Bool}
    (hspA : A.base.space = .shared cta)
    (hspB : B.base.space = .shared cta)
    (hspC : C.base.space = .fragment cta)
    (hdtA : A.dtype = d.toTileDType)
    (hdtB : B.dtype = d.toTileDType)
    (hdtC : C.dtype = .fp32)
    (hdims : gemmDims? A B C transA transB = some (blockM, blockN, blockK))
    (hoffC : C.base.offset = 0)
    (haxC : C.axes = denseAxes [blockM, blockN]) :
    gemmAdmits supportConservative (.cta cta) A B C A.extents B.extents C.extents transA transB =
      true := by
  unfold gemmAdmits
  have hsupp : supportConservative A B C transA transB = true :=
    (supportConservative_iff A B C transA transB).2 (Or.inl ⟨cta, cta, hspA, hspB⟩)
  have hdt : gemmDTypes A.dtype B.dtype C.dtype = true := by
    rw [hdtA, hdtB, hdtC]; exact linearDType_gemmDTypes d
  have hCe : C.extents = [blockM, blockN] := (gemmDims?_eq_some.1 hdims).1
  have hfullC : C.isFull C.extents = true := by
    rw [hCe]; exact dense2_isFull C blockM blockN hoffC haxC
  have hdisj : C.addrs.all (fun p => !A.addrs.contains p && !B.addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    have hnotA : A.addrs.contains p = false := by
      cases hc : A.addrs.contains p with
      | false => rfl
      | true =>
        have h1 := space_of_mem_addrs hp
        have h2 := space_of_mem_addrs (List.contains_iff_mem.1 hc)
        rw [hspC] at h1; rw [hspA] at h2
        exact absurd (h1.symm.trans h2) (by simp)
    have hnotB : B.addrs.contains p = false := by
      cases hc : B.addrs.contains p with
      | false => rfl
      | true =>
        have h1 := space_of_mem_addrs hp
        have h2 := space_of_mem_addrs (List.contains_iff_mem.1 hc)
        rw [hspC] at h1; rw [hspB] at h2
        exact absurd (h1.symm.trans h2) (by simp)
    simp only [hnotA, hnotB, Bool.not_false, Bool.and_self]
  have haxC' : C.axes = [⟨blockM, blockN⟩, ⟨blockN, 1⟩] := by simp [haxC, denseAxes]
  have hnd : C.addrs.Nodup := rank2_addrs_nodup haxC' (Nat.le_refl blockN)
  simp only [Agent.cta?, hsupp, hspA, hspB, hspC, tileSpace, fragmentSpace, ownTile,
    beq_self_eq_true, hdt, hdims, Option.isSome_some, hfullC, hdisj, hnd,
    decide_true, Bool.not_false, Bool.true_or, Bool.and_self]

/-! ## 2. Helper algebra for `gemmDot`, `Fin` tiled sums, and `ReduceKind.sum.fold` -/

theorem list_sum_withBot_some (ls : List ℝ) :
    (ls.map (fun x : ℝ => (x : WithBot ℝ))).sum = (ls.sum : WithBot ℝ) := by
  induction ls with
  | nil => rfl
  | cons a as ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rfl

theorem list_range_sum_eq_fin_sum (n : Nat) (f : Nat → ℝ) :
    ((List.range n).map f).sum = ∑ i : Fin n, f i.val := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton,
      ih, Fin.sum_univ_castSucc]
    rfl

theorem tiled_sum_eq_fin_sum {g b : Nat} (f : Fin (g * b) → ℝ) :
    (∑ kt : Fin g, ∑ lk : Fin b,
      f ⟨kt.val * b + lk.val, by
        have h1 : (kt.val + 1) * b ≤ g * b := Nat.mul_le_mul_right b kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩) =
      ∑ idx : Fin (g * b), f idx := by
  induction g with
  | zero =>
    have hempty : IsEmpty (Fin (0 * b)) := by rw [Nat.zero_mul]; infer_instance
    simp [Finset.univ_eq_empty]
  | succ g' ih =>
    rw [Fin.sum_univ_castSucc]
    have hsplit : (∑ idx : Fin ((g' + 1) * b), f idx) =
        (∑ idx : Fin (g' * b), f ⟨idx.val, by
          have : g' * b ≤ (g' + 1) * b := Nat.mul_le_mul_right b (Nat.le_succ g')
          omega⟩) +
        (∑ lk : Fin b, f ⟨g' * b + lk.val, by
          rw [Nat.add_mul, Nat.one_mul]; omega⟩) := by
      have hmul : (g' + 1) * b = g' * b + b := by rw [Nat.add_mul, Nat.one_mul]
      rw [← Equiv.sum_comp (finCongr hmul.symm)]
      rw [Fin.sum_univ_add]
      congr 1
    rw [hsplit]
    congr 1
    exact ih (fun idx => f ⟨idx.val, by
      have : g' * b ≤ (g' + 1) * b := Nat.mul_le_mul_right b (Nat.le_succ g')
      omega⟩)

theorem foldl_sum_some (init : ℝ) (ls : List ℝ) :
    (ls.map (β := WithBot ℝ) (fun x : ℝ => some x)).foldl
      (fun acc y => lift₂ (· + ·) acc (WithBot.map id y)) (some init) =
      some (init + ls.sum) := by
  induction ls generalizing init with
  | nil =>
    rw [List.sum_nil, add_zero]
    rfl
  | cons a as ih =>
    have hstep : lift₂ (· + ·) (some init) (WithBot.map id (some a : WithBot ℝ)) = some (init + a) := rfl
    change (as.map (β := WithBot ℝ) (fun x : ℝ => some x)).foldl
      (fun acc y => lift₂ (· + ·) acc (WithBot.map id y))
      (lift₂ (· + ·) (some init) (WithBot.map id (some a : WithBot ℝ))) =
      some (init + (a + as.sum))
    rw [hstep, ih (init + a), add_assoc]

theorem reduceKind_sum_fold_some {n : Nat} (hn : 0 < n) (f : Nat → ℝ) :
    ReduceKind.sum.fold ((List.range n).map (β := WithBot ℝ) (fun j => some (f j))) =
      some (∑ j : Fin n, f j.val) := by
  cases n with
  | zero => omega
  | succ k =>
    have hne : (List.range (k + 1)).map f = f 0 :: ((List.range k).map fun j => f (j + 1)) := by
      rw [List.range_succ_eq_map, List.map_cons, List.map_map]
      rfl
    have hlst : ((List.range (k + 1)).map (β := WithBot ℝ) (fun j => some (f j))) =
        (some (f 0) : WithBot ℝ) ::
          (((List.range k).map fun j => f (j + 1)).map (β := WithBot ℝ) fun x => some x) := by
      rw [List.range_succ_eq_map, List.map_cons, List.map_map, List.map_map]
      rfl
    rw [hlst]
    simp only [ReduceKind.fold, ReduceKind.pre, ReduceKind.op]
    have h0 : WithBot.map id (some (f 0) : WithBot ℝ) = some (f 0) := rfl
    rw [h0, foldl_sum_some]
    congr 1
    rw [← List.sum_cons, ← hne, list_range_sum_eq_fin_sum]

/-! ## 3. Unified generic parametric theorem for pipelined `ss` `GemmTileConfig` -/

private theorem gemmTileConfig_clear_runs (cfg : GemmTileConfig) (hacc : cfg.accumDType = .fp32)
    (σ : DistState) :
    ∃ σ₁, (clearContract (.cta cfg.cta) cfg.accumC).run σ = some σ₁ ∧
      (∀ (lm : Fin cfg.blockM) (ln : Fin cfg.blockN),
        σ₁.cell (cfg.accumC.addrAt [lm.val, ln.val]) = ⟨.fp32, some 0⟩) ∧
      (∀ p, p ∉ cfg.accumC.cells → σ₁.cell p = σ.cell p) := by
  have hpre : FillOk (.cta cfg.cta) cfg.accumC
      (MemCell.of cfg.accumC.dtype (BlockState.defaultCarrier cfg.accumC.dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [GemmTileConfig.accumC, Accessible, Agent.within, Agent.cta?]
  have hrun : (clearContract (.cta cfg.cta) cfg.accumC).run σ =
      some (overlay σ cfg.accumC.cells
        (fun _ => MemCell.of cfg.accumC.dtype (BlockState.defaultCarrier cfg.accumC.dtype))) := by
    simp only [clearContract, fillContract, writeContract, Contract.run, hpre, ↓reduceIte]
  refine ⟨_, hrun, fun lm ln => ?_, fun p hp => ?_⟩
  · have hmem : cfg.accumC.addrAt [lm.val, ln.val] ∈ cfg.accumC.cells :=
      mem_cells.2 (List.mem_map.2 ⟨[lm.val, ln.val],
        mem_indices.2 (by simp [GemmTileConfig.accumC, Region.extents, denseAxes, inBounds,
          lm.isLt, ln.isLt]), rfl⟩)
    have hread := clearContract_read (.cta cfg.cta) hrun hmem
    have hdt : cfg.accumC.dtype = .fp32 := hacc
    rw [hread]
    generalize cfg.accumC.dtype = dt at hdt ⊢
    subst hdt
    rfl
  · exact (clearContract_sound (.cta cfg.cta) cfg.accumC).frame hrun (by
      simpa [clearContract, fillContract, writeContract] using hp)

/-- Single serial iteration `kt` of a `GemmTileConfig` (`ss` operands, arbitrary `transA`, `transB`):
copies `tileA kt` to `sharedA 0`, `tileB kt` to `sharedB 0`, and runs `gemmContract supportConservative`
accumulating `∑ lk, aVal lm lk * bVal lk ln` into `accumC[lm, ln]` while preserving all global cells. -/
theorem gemmTileConfig_serial_step
    (cfg : GemmTileConfig) (R : RoundingModel) (d : LinearDType)
    (hRank : cfg.cta.rank = 0)
    (hInDt : cfg.inputDType = d.toTileDType)
    (hAccDt : cfg.accumDType = .fp32)
    (kt : Nat)
    (hAext : (cfg.tileA kt).extents =
      (if cfg.transA then [cfg.blockK, cfg.blockM] else [cfg.blockM, cfg.blockK]))
    (hBext : (cfg.tileB kt).extents =
      (if cfg.transB then [cfg.blockN, cfg.blockK] else [cfg.blockK, cfg.blockN]))
    (hAdt : (cfg.tileA kt).dtype = d.toTileDType)
    (hBdt : (cfg.tileB kt).dtype = d.toTileDType)
    (hAi64 : (cfg.tileA kt).int64 = false)
    (hBi64 : (cfg.tileB kt).int64 = false)
    (acc : Fin cfg.blockM → Fin cfg.blockN → ℝ)
    (aVal : Fin cfg.blockM → Fin cfg.blockK → ℝ)
    (bVal : Fin cfg.blockK → Fin cfg.blockN → ℝ)
    (σ : DistState)
    (hC : ∀ (lm : Fin cfg.blockM) (ln : Fin cfg.blockN),
      σ.cell (cfg.accumC.addrAt [lm.val, ln.val]) = ⟨.fp32, some (acc lm ln)⟩)
    (hA : ∀ (lm : Fin cfg.blockM) (lk : Fin cfg.blockK),
      σ.cell (if cfg.transA then (cfg.tileA kt).addrAt [lk.val, lm.val]
              else (cfg.tileA kt).addrAt [lm.val, lk.val]) = cellOf d (aVal lm lk))
    (hB : ∀ (lk : Fin cfg.blockK) (ln : Fin cfg.blockN),
      σ.cell (if cfg.transB then (cfg.tileB kt).addrAt [ln.val, lk.val]
              else (cfg.tileB kt).addrAt [lk.val, ln.val]) = cellOf d (bVal lk ln))
    (hRoundA : ∀ lm lk, R.round d.toFloatDType (aVal lm lk) = aVal lm lk)
    (hRoundB : ∀ lk ln, R.round d.toFloatDType (bVal lk ln) = bVal lk ln) :
    ∃ σ' : DistState,
      Erase.runSteps (cfg.loopStep R supportConservative 0) [(kt, 0), (kt, 1), (kt, 2)] (some σ) =
        some σ' ∧
      (∀ (lm : Fin cfg.blockM) (ln : Fin cfg.blockN),
        σ'.cell (cfg.accumC.addrAt [lm.val, ln.val]) =
          ⟨.fp32, some (acc lm ln + ∑ lk : Fin cfg.blockK, aVal lm lk * bVal lk ln)⟩) ∧
      (∀ p, p.space = .global 0 → σ'.cell p = σ.cell p) := by
  have hslot : slot 0 kt = 0 := rfl
  -- Step 1: copy tileA kt -> sharedA 0
  have hcopyA_adm : copyAdmits (.cta cfg.cta) (cfg.tileA kt) (cfg.sharedA 0) = true := by
    refine copyAdmits_diff_space_of_nodup
      (by simp [cfg.tileA_global, copySpace])
      (by simp [GemmTileConfig.sharedA, copySpace])
      (by simp [cfg.tileA_global, GemmTileConfig.sharedA])
      (linearDType_copyDTypes_self d _ _ hAdt (by simp [GemmTileConfig.sharedA, hInDt]) hAi64 rfl)
      (by rw [hAext]; cases hta : cfg.transA <;> simp [GemmTileConfig.sharedA, hta, Region.extents, denseAxes])
      ?_
    cases hta : cfg.transA
    · exact rank2_copyIndices_nodup (rows := cfg.blockM) (cols := cfg.blockK) (stride := cfg.blockK)
        (by simp [GemmTileConfig.sharedA, hta, denseAxes]) (Nat.le_refl _)
    · exact rank2_copyIndices_nodup (rows := cfg.blockK) (cols := cfg.blockM) (stride := cfg.blockM)
        (by simp [GemmTileConfig.sharedA, hta, denseAxes]) (Nat.le_refl _)
  obtain ⟨σ₁, hrunA⟩ := Option.isSome_iff_exists.1 <|
    (copyContract_run_isSome R (.cta cfg.cta) (cfg.tileA kt) (cfg.sharedA 0) σ).trans hcopyA_adm
  have hA_frame : ∀ p, p ∉ (cfg.sharedA 0).cells → σ₁.cell p = σ.cell p := fun p hp =>
    (copyContract_sound R (.cta cfg.cta) (cfg.tileA kt) (cfg.sharedA 0)).frame hrunA
      (fun hw => hp (copyContract_writes_subset R (.cta cfg.cta) _ _ σ hw))
  -- Step 2: copy tileB kt -> sharedB 0
  have hcopyB_adm : copyAdmits (.cta cfg.cta) (cfg.tileB kt) (cfg.sharedB 0) = true := by
    refine copyAdmits_diff_space_of_nodup
      (by simp [cfg.tileB_global, copySpace])
      (by simp [GemmTileConfig.sharedB, copySpace])
      (by simp [cfg.tileB_global, GemmTileConfig.sharedB])
      (linearDType_copyDTypes_self d _ _ hBdt (by simp [GemmTileConfig.sharedB, hInDt]) hBi64 rfl)
      (by rw [hBext]; cases htb : cfg.transB <;> simp [GemmTileConfig.sharedB, htb, Region.extents, denseAxes])
      ?_
    cases htb : cfg.transB
    · exact rank2_copyIndices_nodup (rows := cfg.blockK) (cols := cfg.blockN) (stride := cfg.blockN)
        (by simp [GemmTileConfig.sharedB, htb, denseAxes]) (Nat.le_refl _)
    · exact rank2_copyIndices_nodup (rows := cfg.blockN) (cols := cfg.blockK) (stride := cfg.blockK)
        (by simp [GemmTileConfig.sharedB, htb, denseAxes]) (Nat.le_refl _)
  obtain ⟨σ₂, hrunB⟩ := Option.isSome_iff_exists.1 <|
    (copyContract_run_isSome R (.cta cfg.cta) (cfg.tileB kt) (cfg.sharedB 0) σ₁).trans hcopyB_adm
  have hB_frame : ∀ p, p ∉ (cfg.sharedB 0).cells → σ₂.cell p = σ₁.cell p := fun p hp =>
    (copyContract_sound R (.cta cfg.cta) (cfg.tileB kt) (cfg.sharedB 0)).frame hrunB
      (fun hw => hp (copyContract_writes_subset R (.cta cfg.cta) _ _ σ₁ hw))
  have hunbot : ∀ x : ℝ, WithBot.unbotD 0 (some x) = x := fun _ => rfl
  -- Readbacks in σ₂ for sharedA 0 and sharedB 0
  have hA_in_σ₂ : ∀ (lm : Fin cfg.blockM) (lk : Fin cfg.blockK),
      σ₂.cell (gemmA (cfg.sharedA 0) cfg.transA lm.val lk.val) = cellOf d (aVal lm lk) := by
    intro lm lk
    have hnotB : gemmA (cfg.sharedA 0) cfg.transA lm.val lk.val ∉ (cfg.sharedB 0).cells := by
      intro hmem
      have hr := region_of_mem_cells hmem
      unfold gemmA at hr
      cases hta : cfg.transA <;> simp [hta, GemmTileConfig.sharedA, GemmTileConfig.sharedB,
        Region.addrAt] at hr
      all_goals exact sharedAName_ne_sharedBName 0 0 hr
    rw [hB_frame _ hnotB]
    have hselA : ∀ idx, inBounds idx (cfg.tileA kt).extents = true →
        (cfg.tileA kt).select (idx.map fun i => .point (Int.ofNat i)) =
          .ok { cfg.tileA kt with base := (cfg.tileA kt).addrAt idx, axes := [] } := fun idx hi =>
      (select_points (v := cfg.tileA kt) (idx := idx)).2 ⟨hi, rfl⟩
    have hselShA : ∀ idx, inBounds idx (cfg.sharedA 0).extents = true →
        (cfg.sharedA 0).select (idx.map fun i => .point (Int.ofNat i)) =
          .ok { cfg.sharedA 0 with base := (cfg.sharedA 0).addrAt idx, axes := [] } := fun idx hi =>
      (select_points (v := cfg.sharedA 0) (idx := idx)).2 ⟨hi, rfl⟩
    unfold gemmA
    cases hta : cfg.transA with
    | false =>
      have hiT : inBounds [lm.val, lk.val] (cfg.tileA kt).extents = true := by
        simp [hAext, hta, inBounds, lm.isLt, lk.isLt]
      have hiS : inBounds [lm.val, lk.val] (cfg.sharedA 0).extents = true := by
        simp [GemmTileConfig.sharedA, hta, Region.extents, denseAxes, inBounds, lm.isLt, lk.isLt]
      have hrd := copyContract_read_store R (.cta cfg.cta)
        (sf := d.toFloatDType) (df := d.toFloatDType)
        (by rw [hAdt]; exact linearDType_floatDType? d)
        (by simp [GemmTileConfig.sharedA, hInDt, linearDType_floatDType?])
        (by simp [GemmTileConfig.sharedA, isFragment])
        hrunA (hselA [lm.val, lk.val] hiT) (hselShA [lm.val, lk.val] hiS)
      simp only [Bool.false_eq_true, ↓reduceIte] at hrd ⊢
      have hcell := hA lm lk; simp only [hta, Bool.false_eq_true, ↓reduceIte] at hcell
      rw [hrd, hcell, cellOf_readFloat, hunbot, hRoundA lm lk]
      cases d <;> rfl
    | true =>
      have hiT : inBounds [lk.val, lm.val] (cfg.tileA kt).extents = true := by
        simp [hAext, hta, inBounds, lm.isLt, lk.isLt]
      have hiS : inBounds [lk.val, lm.val] (cfg.sharedA 0).extents = true := by
        simp [GemmTileConfig.sharedA, hta, Region.extents, denseAxes, inBounds, lm.isLt, lk.isLt]
      have hrd := copyContract_read_store R (.cta cfg.cta)
        (sf := d.toFloatDType) (df := d.toFloatDType)
        (by rw [hAdt]; exact linearDType_floatDType? d)
        (by simp [GemmTileConfig.sharedA, hInDt, linearDType_floatDType?])
        (by simp [GemmTileConfig.sharedA, isFragment])
        hrunA (hselA [lk.val, lm.val] hiT) (hselShA [lk.val, lm.val] hiS)
      simp only [↓reduceIte] at hrd ⊢
      have hcell := hA lm lk; simp only [hta, ↓reduceIte] at hcell
      rw [hrd, hcell, cellOf_readFloat, hunbot, hRoundA lm lk]
      cases d <;> rfl
  have hB_in_σ₂ : ∀ (lk : Fin cfg.blockK) (ln : Fin cfg.blockN),
      σ₂.cell (gemmB (cfg.sharedB 0) cfg.transB lk.val ln.val) = cellOf d (bVal lk ln) := by
    intro lk ln
    have hselB : ∀ idx, inBounds idx (cfg.tileB kt).extents = true →
        (cfg.tileB kt).select (idx.map fun i => .point (Int.ofNat i)) =
          .ok { cfg.tileB kt with base := (cfg.tileB kt).addrAt idx, axes := [] } := fun idx hi =>
      (select_points (v := cfg.tileB kt) (idx := idx)).2 ⟨hi, rfl⟩
    have hselShB : ∀ idx, inBounds idx (cfg.sharedB 0).extents = true →
        (cfg.sharedB 0).select (idx.map fun i => .point (Int.ofNat i)) =
          .ok { cfg.sharedB 0 with base := (cfg.sharedB 0).addrAt idx, axes := [] } := fun idx hi =>
      (select_points (v := cfg.sharedB 0) (idx := idx)).2 ⟨hi, rfl⟩
    have htileB_notA : ∀ p, p.space = .global 0 → p ∉ (cfg.sharedA 0).cells := by
      intro p hp hm
      have hs := Region.space_of_mem_cells hm
      simp [GemmTileConfig.sharedA, hp] at hs
    unfold gemmB
    cases htb : cfg.transB with
    | false =>
      have hiT : inBounds [lk.val, ln.val] (cfg.tileB kt).extents = true := by
        simp [hBext, htb, inBounds, lk.isLt, ln.isLt]
      have hiS : inBounds [lk.val, ln.val] (cfg.sharedB 0).extents = true := by
        simp [GemmTileConfig.sharedB, htb, Region.extents, denseAxes, inBounds, lk.isLt, ln.isLt]
      have hrd := copyContract_read_store R (.cta cfg.cta)
        (sf := d.toFloatDType) (df := d.toFloatDType)
        (by rw [hBdt]; exact linearDType_floatDType? d)
        (by simp [GemmTileConfig.sharedB, hInDt, linearDType_floatDType?])
        (by simp [GemmTileConfig.sharedB, isFragment])
        hrunB (hselB [lk.val, ln.val] hiT) (hselShB [lk.val, ln.val] hiS)
      simp only [Bool.false_eq_true, ↓reduceIte] at hrd ⊢
      have hspT : ((cfg.tileB kt).addrAt [lk.val, ln.val]).space = .global 0 := by
        simp [Region.addrAt, cfg.tileB_global, hRank]
      have hcell := hB lk ln; simp only [htb, Bool.false_eq_true, ↓reduceIte] at hcell
      rw [hrd, hA_frame _ (htileB_notA _ hspT), hcell, cellOf_readFloat, hunbot,
        hRoundB lk ln]
      cases d <;> rfl
    | true =>
      have hiT : inBounds [ln.val, lk.val] (cfg.tileB kt).extents = true := by
        simp [hBext, htb, inBounds, lk.isLt, ln.isLt]
      have hiS : inBounds [ln.val, lk.val] (cfg.sharedB 0).extents = true := by
        simp [GemmTileConfig.sharedB, htb, Region.extents, denseAxes, inBounds, lk.isLt, ln.isLt]
      have hrd := copyContract_read_store R (.cta cfg.cta)
        (sf := d.toFloatDType) (df := d.toFloatDType)
        (by rw [hBdt]; exact linearDType_floatDType? d)
        (by simp [GemmTileConfig.sharedB, hInDt, linearDType_floatDType?])
        (by simp [GemmTileConfig.sharedB, isFragment])
        hrunB (hselB [ln.val, lk.val] hiT) (hselShB [ln.val, lk.val] hiS)
      simp only [↓reduceIte] at hrd ⊢
      have hspT : ((cfg.tileB kt).addrAt [ln.val, lk.val]).space = .global 0 := by
        simp [Region.addrAt, cfg.tileB_global, hRank]
      have hcell := hB lk ln; simp only [htb, ↓reduceIte] at hcell
      rw [hrd, hA_frame _ (htileB_notA _ hspT), hcell, cellOf_readFloat, hunbot,
        hRoundB lk ln]
      cases d <;> rfl
  -- Step 3: gemmContract
  have hdims : gemmDims? (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC cfg.transA cfg.transB =
      some (cfg.blockM, cfg.blockN, cfg.blockK) := by
    rw [gemmDims?_eq_some]
    refine ⟨by simp [GemmTileConfig.accumC, Region.extents, denseAxes], ?_, ?_⟩
    · cases hta : cfg.transA <;> simp [GemmTileConfig.sharedA, hta, Region.extents, denseAxes]
    · cases htb : cfg.transB <;> simp [GemmTileConfig.sharedB, htb, Region.extents, denseAxes]
  have hgemm_adm : gemmAdmits supportConservative (.cta cfg.cta)
      (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
      (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
      cfg.transA cfg.transB = true :=
    gemmAdmits_ss_parametric (d := d) rfl rfl rfl hInDt hInDt hAccDt hdims rfl rfl
  obtain ⟨σ₃, hrunG⟩ := Option.isSome_iff_exists.1 <|
    (gemmContract_run_isSome supportConservative (.cta cfg.cta)
      (cfg.sharedA 0) (cfg.sharedB 0) cfg.accumC
      (cfg.sharedA 0).extents (cfg.sharedB 0).extents cfg.accumC.extents
      cfg.transA cfg.transB false σ₂).trans hgemm_adm
  have hG_frame : ∀ p, p ∉ cfg.accumC.cells → σ₃.cell p = σ₂.cell p := fun p hp =>
    (gemmContract_sound supportConservative (.cta cfg.cta) _ _ _ _ _ _ _ _ _).frame hrunG
      (fun hw => hp (gemmContract_writes_subset supportConservative (.cta cfg.cta) _ _ _ _ _ _ _ _ _ σ₂ hw))
  refine ⟨σ₃, ?_, fun lm ln => ?_, fun p hp => ?_⟩
  · simp only [Erase.runSteps, List.foldl_cons, List.foldl_nil, loopStep, runContractOpt,
      loopContract, hslot, Option.bind_some, hrunA, hrunB, hrunG]
  · have hrd := gemmContract_read hrunG hdims lm.isLt ln.isLt
    have hC_in_σ₂ : σ₂.cell (cfg.accumC.addrAt [lm.val, ln.val]) = ⟨.fp32, some (acc lm ln)⟩ := by
      have hnotB : cfg.accumC.addrAt [lm.val, ln.val] ∉ (cfg.sharedB 0).cells := by
        intro hm; have hs := Region.space_of_mem_cells hm
        simp [GemmTileConfig.accumC, GemmTileConfig.sharedB, Region.addrAt] at hs
      have hnotA : cfg.accumC.addrAt [lm.val, ln.val] ∉ (cfg.sharedA 0).cells := by
        intro hm; have hs := Region.space_of_mem_cells hm
        simp [GemmTileConfig.accumC, GemmTileConfig.sharedA, Region.addrAt] at hs
      rw [hB_frame _ hnotB, hA_frame _ hnotA, hC lm ln]
    have hdot : gemmDot (cfg.sharedA 0) (cfg.sharedB 0) cfg.transA cfg.transB cfg.blockK lm.val ln.val σ₂ =
        some (∑ lk : Fin cfg.blockK, aVal lm lk * bVal lk ln) := by
      unfold gemmDot
      have hmap : ((List.range cfg.blockK).map fun k =>
          wmul (realValue (σ₂.cell (gemmA (cfg.sharedA 0) cfg.transA lm.val k)))
               (realValue (σ₂.cell (gemmB (cfg.sharedB 0) cfg.transB k ln.val)))) =
          ((List.range cfg.blockK).map fun k =>
            if hk : k < cfg.blockK then aVal lm ⟨k, hk⟩ * bVal ⟨k, hk⟩ ln else 0).map
              (fun x : ℝ => (x : WithBot ℝ)) := by
        rw [List.map_map]
        apply List.map_congr_left
        intro k hk
        have hk' : k < cfg.blockK := List.mem_range.1 hk
        simp only [Function.comp_apply, hk', ↓reduceDIte]
        rw [hA_in_σ₂ lm ⟨k, hk'⟩, hB_in_σ₂ ⟨k, hk'⟩ ln, cellOf_realValue, cellOf_realValue]
        rfl
      rw [hmap, list_sum_withBot_some, list_range_sum_eq_fin_sum]
      change some _ = some _
      congr 1
      apply Finset.sum_congr rfl
      intro lk _
      simp [lk.isLt]
    rw [hrd, hC_in_σ₂, hdot]
    simp only [GemmTileConfig.accumC, hAccDt, Bool.false_eq_true, ↓reduceIte, realValue, accumCell]
    rfl
  · have hnotC : p ∉ cfg.accumC.cells := fun hm => by
      have hs := Region.space_of_mem_cells hm; simp [GemmTileConfig.accumC, hp] at hs
    have hnotB : p ∉ (cfg.sharedB 0).cells := fun hm => by
      have hs := Region.space_of_mem_cells hm; simp [GemmTileConfig.sharedB, hp] at hs
    have hnotA : p ∉ (cfg.sharedA 0).cells := fun hm => by
      have hs := Region.space_of_mem_cells hm; simp [GemmTileConfig.sharedA, hp] at hs
    rw [hG_frame p hnotC, hB_frame p hnotB, hA_frame p hnotA]

/-- Unified parametric theorem for ANY `numStages`-pipelined `GemmTileConfig` (`ss` operands,
arbitrary `transA`, `transB`, arbitrary `numKTiles`, arbitrary `numStages`, arbitrary
`RoundingModel R`): succeeds, writes the exact tiled matrix product to `cfg.tileC`, and
preserves every global cell outside `cfg.tileC.cells`. -/
theorem gemmTileConfig_pipelined_correct
    (cfg : GemmTileConfig) (R : RoundingModel) (d : LinearDType)
    (numKTiles numStages outStride : Nat)
    (hRank : cfg.cta.rank = 0)
    (hInDt : cfg.inputDType = d.toTileDType)
    (hAccDt : cfg.accumDType = .fp32)
    (hCax : cfg.tileC.axes = [⟨cfg.blockM, outStride⟩, ⟨cfg.blockN, 1⟩])
    (hCstride : cfg.blockN ≤ outStride)
    (hCdt : cfg.tileC.dtype = d.toTileDType)
    (hCi64 : cfg.tileC.int64 = false)
    (hAext : ∀ kt : Fin numKTiles, (cfg.tileA kt.val).extents =
      (if cfg.transA then [cfg.blockK, cfg.blockM] else [cfg.blockM, cfg.blockK]))
    (hBext : ∀ kt : Fin numKTiles, (cfg.tileB kt.val).extents =
      (if cfg.transB then [cfg.blockN, cfg.blockK] else [cfg.blockK, cfg.blockN]))
    (hAdt : ∀ kt : Fin numKTiles, (cfg.tileA kt.val).dtype = d.toTileDType)
    (hBdt : ∀ kt : Fin numKTiles, (cfg.tileB kt.val).dtype = d.toTileDType)
    (hAi64 : ∀ kt : Fin numKTiles, (cfg.tileA kt.val).int64 = false)
    (hBi64 : ∀ kt : Fin numKTiles, (cfg.tileB kt.val).int64 = false)
    (aVal : Fin numKTiles → Fin cfg.blockM → Fin cfg.blockK → ℝ)
    (bVal : Fin numKTiles → Fin cfg.blockK → Fin cfg.blockN → ℝ)
    (σ : DistState)
    (hA : ∀ (kt : Fin numKTiles) (lm : Fin cfg.blockM) (lk : Fin cfg.blockK),
      σ.cell (if cfg.transA then (cfg.tileA kt.val).addrAt [lk.val, lm.val]
              else (cfg.tileA kt.val).addrAt [lm.val, lk.val]) = cellOf d (aVal kt lm lk))
    (hB : ∀ (kt : Fin numKTiles) (lk : Fin cfg.blockK) (ln : Fin cfg.blockN),
      σ.cell (if cfg.transB then (cfg.tileB kt.val).addrAt [ln.val, lk.val]
              else (cfg.tileB kt.val).addrAt [lk.val, ln.val]) = cellOf d (bVal kt lk ln))
    (hRoundA : ∀ kt lm lk, R.round d.toFloatDType (aVal kt lm lk) = aVal kt lm lk)
    (hRoundB : ∀ kt lk ln, R.round d.toFloatDType (bVal kt lk ln) = bVal kt lk ln) :
    ∃ σ',
      cfg.runPipelinedKernel R supportConservative numKTiles numStages σ = some σ' ∧
      (∀ (lm : Fin cfg.blockM) (ln : Fin cfg.blockN),
        σ'.cell (cfg.tileC.addrAt [lm.val, ln.val]) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32
            (some (∑ kt : Fin numKTiles, ∑ lk : Fin cfg.blockK,
              aVal kt lm lk * bVal kt lk ln))) ∧
      (∀ p, p.space = .global 0 → p ∉ cfg.tileC.cells → σ'.cell p = σ.cell p) := by
  -- 1. Prove the serial kernel first
  obtain ⟨σ₁, hclr, hC0, hfrClr⟩ := gemmTileConfig_clear_runs cfg hAccDt σ
  have hloop : ∀ (t : Nat) (ht : t ≤ numKTiles),
      ∃ σt,
        cfg.runSerialLoop R supportConservative t (some σ₁) = some σt ∧
        (∀ (lm : Fin cfg.blockM) (ln : Fin cfg.blockN),
          σt.cell (cfg.accumC.addrAt [lm.val, ln.val]) =
            ⟨.fp32, some (∑ kt : Fin t, ∑ lk : Fin cfg.blockK,
              aVal ⟨kt.val, by omega⟩ lm lk * bVal ⟨kt.val, by omega⟩ lk ln)⟩) ∧
        (∀ p, p.space = .global 0 → σt.cell p = σ.cell p) := by
    intro t
    induction t with
    | zero =>
      intro _
      refine ⟨σ₁, rfl, fun lm ln => by simp [hC0 lm ln], fun p hp => hfrClr p (fun hm => by
        have hs := Region.space_of_mem_cells hm; simp [GemmTileConfig.accumC, hp] at hs)⟩
    | succ k ih =>
      intro hk
      obtain ⟨σk, hrunK, hCk, hfrK⟩ := ih (by omega)
      let kFin : Fin numKTiles := ⟨k, hk⟩
      have hA_k : ∀ (lm : Fin cfg.blockM) (lk : Fin cfg.blockK),
          σk.cell (if cfg.transA then (cfg.tileA k).addrAt [lk.val, lm.val]
                   else (cfg.tileA k).addrAt [lm.val, lk.val]) = cellOf d (aVal kFin lm lk) := by
        intro lm lk
        have hsp : (if cfg.transA then (cfg.tileA k).addrAt [lk.val, lm.val]
                    else (cfg.tileA k).addrAt [lm.val, lk.val]).space = .global 0 := by
          cases cfg.transA <;> simp [Region.addrAt, cfg.tileA_global, hRank]
        rw [hfrK _ hsp]
        exact hA kFin lm lk
      have hB_k : ∀ (lk : Fin cfg.blockK) (ln : Fin cfg.blockN),
          σk.cell (if cfg.transB then (cfg.tileB k).addrAt [ln.val, lk.val]
                   else (cfg.tileB k).addrAt [lk.val, ln.val]) = cellOf d (bVal kFin lk ln) := by
        intro lk ln
        have hsp : (if cfg.transB then (cfg.tileB k).addrAt [ln.val, lk.val]
                    else (cfg.tileB k).addrAt [lk.val, ln.val]).space = .global 0 := by
          cases cfg.transB <;> simp [Region.addrAt, cfg.tileB_global, hRank]
        rw [hfrK _ hsp]
        exact hB kFin lk ln
      obtain ⟨σk1, hstep, hCk1, hfrStep⟩ := gemmTileConfig_serial_step cfg R d hRank hInDt hAccDt
        k (hAext kFin) (hBext kFin) (hAdt kFin) (hBdt kFin) (hAi64 kFin) (hBi64 kFin)
        (fun lm ln => ∑ kt : Fin k, ∑ lk : Fin cfg.blockK,
          aVal ⟨kt.val, by omega⟩ lm lk * bVal ⟨kt.val, by omega⟩ lk ln)
        (aVal kFin) (bVal kFin) σk hCk hA_k hB_k (hRoundA kFin) (hRoundB kFin)
      refine ⟨σk1, ?_, fun lm ln => ?_, fun p hp => (hfrStep p hp).trans (hfrK p hp)⟩
      · unfold runSerialLoop at hrunK ⊢
        have hser : Erase.serialSteps (k + 1) 3 = Erase.serialSteps k 3 ++ [(k, 0), (k, 1), (k, 2)] := by
          simp [Erase.serialSteps, List.range_succ, List.flatMap_append]
        rw [hser]
        unfold Erase.runSteps at hrunK ⊢
        rw [List.foldl_append, hrunK]
        exact hstep
      · rw [hCk1 lm ln, Fin.sum_univ_castSucc]
        rfl
  obtain ⟨σ₂, hloopRun, hCfinal, hfrLoop⟩ := hloop numKTiles (Nat.le_refl numKTiles)
  -- 2. Epilogue copy accumC -> tileC
  have hepi_adm : copyAdmits (.cta cfg.cta) cfg.accumC cfg.tileC = true :=
    copyAdmits_diff_space_of_nodup
      (by simp [GemmTileConfig.accumC, copySpace])
      (by simp [cfg.tileC_global, copySpace])
      (by simp [GemmTileConfig.accumC, cfg.tileC_global])
      (linearDType_copyDTypes_fp32_to d _ _ (by simp [GemmTileConfig.accumC, hAccDt]) hCdt rfl hCi64)
      (by simp [GemmTileConfig.accumC, Region.extents, denseAxes, hCax])
      (rank2_copyIndices_nodup hCax hCstride)
  obtain ⟨σSer, hrunEpi⟩ := Option.isSome_iff_exists.1 <|
    (copyContract_run_isSome R (.cta cfg.cta) cfg.accumC cfg.tileC σ₂).trans hepi_adm
  have hSerRun : cfg.runSerialKernel R supportConservative numKTiles σ = some σSer := by
    simp only [runSerialKernel, hclr, hloopRun, runContractOpt, Option.bind_some, hrunEpi]
  -- 3. Lift from serial to arbitrary `numStages`-pipelined via A5.8 `pipelinedGemmKernel_eq_serialGemmKernel`
  have hpipe := cfg.pipelinedGemmKernel_eq_serialGemmKernel R supportConservative
    supportConservative_versionInvariant numKTiles numStages σ
  rw [hSerRun] at hpipe
  cases hPR : cfg.runPipelinedKernel R supportConservative numKTiles numStages σ with
  | none => rw [hPR] at hpipe; exact False.elim hpipe
  | some σPipe =>
    rw [hPR] at hpipe
    refine ⟨σPipe, rfl, fun lm ln => ?_, fun p hp hnotC => ?_⟩
    · have hpg : (cfg.tileC.addrAt [lm.val, ln.val]).space ≠ .shared cfg.cta := by
        simp [Region.addrAt, cfg.tileC_global]
      rw [hpipe.2.2 _ hpg]
      have hselT : cfg.tileC.select ([lm.val, ln.val].map fun i => .point (Int.ofNat i)) =
          .ok { cfg.tileC with base := cfg.tileC.addrAt [lm.val, ln.val], axes := [] } :=
        (select_points (v := cfg.tileC) (idx := [lm.val, ln.val])).2
          ⟨by simp [Region.extents, hCax, inBounds, lm.isLt, ln.isLt], rfl⟩
      have hselC' : cfg.accumC.select ([lm.val, ln.val].map fun i => .point (Int.ofNat i)) =
          .ok { cfg.accumC with base := cfg.accumC.addrAt [lm.val, ln.val], axes := [] } :=
        (select_points (v := cfg.accumC) (idx := [lm.val, ln.val])).2
          ⟨by simp [GemmTileConfig.accumC, Region.extents, denseAxes, inBounds, lm.isLt, ln.isLt], rfl⟩
      have hrd := copyContract_read_store R (.cta cfg.cta) (sf := .fp32) (df := d.toFloatDType)
        (by simp [GemmTileConfig.accumC, hAccDt, floatDType?])
        (by rw [hCdt]; exact linearDType_floatDType? d)
        (by simp [cfg.tileC_global, isFragment])
        hrunEpi hselC' hselT
      rw [hrd, hCfinal lm ln]
      have hunbot : ∀ x : ℝ, WithBot.unbotD 0 (some x) = x := fun _ => rfl
      cases d <;> simp [LinearDType.toFloatDType, FloatDType.toTileDType, floatCell, readFloat,
        MemCell.readAs, FloatDType.toWithBot, FloatDType.ofWithBot, hunbot, Expr.storeCell,
        RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, MemCell.of]
    · have hpg : p.space ≠ .shared cfg.cta := by simp [hp]
      rw [hpipe.2.2 p hpg]
      have hfrEpi := (copyContract_sound R (.cta cfg.cta) cfg.accumC cfg.tileC).frame
        hrunEpi (fun hw => hnotC (copyContract_writes_subset R (.cta cfg.cta) _ _ σ₂ hw))
      rw [hfrEpi, hfrLoop p hp]

/-! ## 4. Input loading predicates and grid-schedule helpers -/

/-- Linear index `(bi * b + li : Fin (g * b))` from tile coordinate `bi : Fin g` and local index `li : Fin b`. -/
def tileIdx {g b : Nat} (bi : Fin g) (li : Fin b) : Fin (g * b) :=
  ⟨bi.val * b + li.val, by
    have h1 : (bi.val + 1) * b ≤ g * b := Nat.mul_le_mul_right b bi.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩

/-- Row-major loaded global 2D matrix `mat : Matrix rows cols` in buffer `buf` at dtype `d`. -/
def LoadedMat {rows cols : Nat} (buf : Name) (d : LinearDType) (mat : Matrix rows cols)
    (σ : DistState) : Prop :=
  ∀ (r : Fin rows) (c : Fin cols), σ.cell (addr buf (r.val * cols + c.val)) = cellOf d (mat r c)

/-- Canonical row-major 2D CTA grid schedule over `Fin gridX × Fin gridY`. -/
def canonicalGrid2D (gridX gridY : Nat) : List (Nat × Nat) :=
  (List.range gridX).flatMap fun bx => (List.range gridY).map fun by_ => (bx, by_)

theorem canonicalGrid2D_nodup (gridX gridY : Nat) : (canonicalGrid2D gridX gridY).Nodup := by
  unfold canonicalGrid2D
  rw [List.nodup_flatMap]
  refine ⟨fun bx _ => (List.nodup_range).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
  exact (List.nodup_range).imp fun {a b} hne => by
    dsimp [Function.onFun]
    rw [List.disjoint_left]
    intro p hp hq
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hp
    obtain ⟨_, _, heq⟩ := List.mem_map.1 hq
    exact hne (Prod.mk.inj heq).1.symm

theorem canonicalGrid2D_mem_iff (gridX gridY bx by_ : Nat) :
    (bx, by_) ∈ canonicalGrid2D gridX gridY ↔ bx < gridX ∧ by_ < gridY := by
  simp [canonicalGrid2D, List.mem_flatMap, List.mem_map, List.mem_range]

private theorem tile2D_cells_subset_buf {s : SliceSpec2D} {ri ci : Nat} {p : Addr}
    (hp : p ∈ (s.tileAt ri ci).cells) : p.region = ⟨s.buf.toString⟩ := by
  exact region_of_mem_cells hp

private theorem tile2D_addr_offset_range {bR bC cols ri ci : Nat} {buf : Name} {dt : TileDType}
    {p : Addr}
    (hp : p ∈ ({ base := addr buf (ri * bR * cols + ci * bC),
                 axes := [⟨bR, cols⟩, ⟨bC, 1⟩], dtype := dt } : Expr.Region).cells) :
    ∃ lm < bR, ∃ lc < bC, p = addr buf ((ri * bR + lm) * cols + (ci * bC + lc)) := by
  obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 (mem_cells.1 hp)
  have hb := mem_indices.1 hidx
  rcases idx with _ | ⟨lm, _ | ⟨lc, _ | ⟨_, _⟩⟩⟩ <;> simp [Region.extents, inBounds] at hb
  refine ⟨lm, hb.1, lc, hb.2, ?_⟩
  simp only [Region.addrAt, offsetOf, addr, Nat.mul_one, Nat.add_zero]
  congr 1
  rw [Nat.add_mul]
  omega

private theorem tile2D_disjoint_of_ne {bR gC bC : Nat} {buf : Name} {dt : TileDType}
    (hposR : 0 < bR) (hposC : 0 < bC)
    {ri₁ ri₂ ci₁ ci₂ : Nat} (hc₁ : ci₁ < gC) (hc₂ : ci₂ < gC)
    (hne : (ci₁, ri₁) ≠ (ci₂, ri₂))
    {lm : Fin bR} {lc : Fin bC} :
    addr buf ((ri₁ * bR + lm.val) * (gC * bC) + (ci₁ * bC + lc.val)) ∉
      ({ base := addr buf (ri₂ * bR * (gC * bC) + ci₂ * bC),
         axes := [⟨bR, gC * bC⟩, ⟨bC, 1⟩], dtype := dt } : Expr.Region).cells := by
  intro hm
  obtain ⟨lm', hlm', lc', hlc', heq⟩ := tile2D_addr_offset_range hm
  have hoff := congrArg Addr.offset heq
  dsimp only [addr] at hoff
  have hcol1 : ci₁ * bC + lc.val < gC * bC := by
    have h1 : (ci₁ + 1) * bC ≤ gC * bC := Nat.mul_le_mul_right bC hc₁
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  have hcol2 : ci₂ * bC + lc' < gC * bC := by
    have h1 : (ci₂ + 1) * bC ≤ gC * bC := Nat.mul_le_mul_right bC hc₂
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  have hstrPos : 0 < gC * bC := Nat.mul_pos (by omega) hposC
  have hrow : ri₁ * bR + lm.val = ri₂ * bR + lm' := by
    have hdiv := congrArg (· / (gC * bC)) hoff
    simpa [Nat.mul_comm _ (gC * bC), Nat.mul_add_div hstrPos,
      Nat.div_eq_of_lt hcol1, Nat.div_eq_of_lt hcol2] using hdiv
  have hcol : ci₁ * bC + lc.val = ci₂ * bC + lc' := by
    have hmod := congrArg (· % (gC * bC)) hoff
    simpa [Nat.mul_comm _ (gC * bC), Nat.mul_add_mod,
      Nat.mod_eq_of_lt hcol1, Nat.mod_eq_of_lt hcol2] using hmod
  have hri : ri₁ = ri₂ := by
    have hdiv := congrArg (· / bR) hrow
    simpa [Nat.mul_comm _ bR, Nat.mul_add_div hposR,
      Nat.div_eq_of_lt lm.isLt, Nat.div_eq_of_lt hlm'] using hdiv
  have hci : ci₁ = ci₂ := by
    have hdiv := congrArg (· / bC) hcol
    simpa [Nat.mul_comm _ bC, Nat.mul_add_div hposC,
      Nat.div_eq_of_lt lc.isLt, Nat.div_eq_of_lt hlc'] using hdiv
  exact hne (Prod.ext hci hri)

/-! ## 5. Kernel 1: `linear_bwd_dx` (`dX = dY @ W`) — CTA & Whole-Grid Correctness -/

/-- `GemmTileConfig` extracted from `expectedDxPlan` for CTA `(bx, by_)` (`transB = false`). -/
def dxGemmCfg (gridM gridN gridK blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ : Nat) : GemmTileConfig where
  cta := ⟨0, [bx, by_]⟩
  blockM := blockM
  blockN := blockK
  blockK := blockN
  inputDType := d.toTileDType
  accumDType := .fp32
  transA := false
  transB := false
  tileA := fun kt =>
    (SliceSpec2D.mk `dY (gridM * blockM) (gridN * blockN) d.toTileDType `by blockM `ko blockN).tileAt by_ kt
  tileB := fun kt =>
    (SliceSpec2D.mk `W (gridN * blockN) (gridK * blockK) d.toTileDType `ko blockN `bx blockK).tileAt kt bx
  accumName := ⟨(`C_local).toString⟩
  tileC :=
    (SliceSpec2D.mk `dX (gridM * blockM) (gridK * blockK) d.toTileDType `by blockM `bx blockK).tileAt by_ bx
  tileA_global := fun _ => rfl
  tileB_global := fun _ => rfl
  tileC_global := rfl

private theorem expectedDxPlan_toGemmTileConfig (gridM gridN gridK blockM blockN blockK numStages : Nat)
    (d : LinearDType) (bx by_ : Nat) :
    (expectedDxPlan (gridM * blockM) (gridN * blockN) (gridK * blockK)
      blockM blockN blockK numStages d false).toGemmTileConfig? bx by_ =
      some (dxGemmCfg gridM gridN gridK blockM blockN blockK d bx by_) := by
  simp only [CompiledGemmKernel.toGemmTileConfig?, expectedDxPlan, dxGemmCfg,
    CompiledGemmKernel.evalCoord, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte,
    show (`by == `bx) = false by decide, show (`ko == `bx) = false by decide,
    show (`ko == `by) = false by decide, Bool.and_self]

/-- AST-driven A5.8 pipelining erasure for `dxKernel`: for EVERY `numStages : Nat`,
`runGemmProgramCta R (dxKernel ...)` agrees outside CTA shared memory with the unpipelined
serial GEMM kernel. -/
theorem dx_cta_pipelined_eq_serial (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hbN : 0 < blockN) (bx by_ : Nat) (σ : DistState) :
    OptAgreesOutsideShared ⟨0, [bx, by_]⟩
      (runGemmProgramCta R
        (dxKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
          blockM blockN blockK numStages d) bx by_ σ)
      ((dxGemmCfg gridM gridN gridK blockM blockN blockK d bx by_).runSerialKernel
        R supportConservative gridN σ) := by
  unfold runGemmProgramCta
  rw [compile_dxKernel_eq]
  dsimp only [runCompiledGemmCta]
  rw [expectedDxPlan_toGemmTileConfig]
  simp only [expectedDxPlan, ceildiv_mul_eq gridN blockN hbN]
  exact (dxGemmCfg gridM gridN gridK blockM blockN blockK d bx by_).pipelinedGemmKernel_eq_serialGemmKernel
    R supportConservative supportConservative_versionInvariant gridN numStages σ

/-- Per-CTA AST-driven correctness of `linear_bwd_dx` (`dxKernel`) against `Spec.gradX` for
EVERY `numStages`, positive tile sizes, grid counts, storage dtype `d`, and `RoundingModel R`. -/
theorem linear_bwd_dx_cta_correct (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hgridK : 0 < gridK) (hbN : 0 < blockN)
    (bx : Fin gridK) (by_ : Fin gridM)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (w : Matrix (gridN * blockN) (gridK * blockK))
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ) (hW : LoadedMat `W d w σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o)
    (hRoundW : ∀ o i, R.round d.toFloatDType (w o i) = w o i) :
    ∃ σ',
      runGemmProgramCta R
        (dxKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
          blockM blockN blockK numStages d) bx.val by_.val σ = some σ' ∧
      (∀ (lm : Fin blockM) (lk : Fin blockK),
        let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
          have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        let i : Fin (gridK * blockK) := ⟨bx.val * blockK + lk.val, by
          have h1 : (bx.val + 1) * blockK ≤ gridK * blockK := Nat.mul_le_mul_right blockK bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        σ'.cell (addr `dX (r.val * (gridK * blockK) + i.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradX dy w r i))) ∧
      (∀ p, p.space = .global 0 →
        p ∉ (dxGemmCfg gridM gridN gridK blockM blockN blockK d bx.val by_.val).tileC.cells →
        σ'.cell p = σ.cell p) := by
  let cfg := dxGemmCfg gridM gridN gridK blockM blockN blockK d bx.val by_.val
  have hrunEq : runGemmProgramCta R
      (dxKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
        blockM blockN blockK numStages d) bx.val by_.val σ =
      cfg.runPipelinedKernel R supportConservative gridN numStages σ := by
    unfold runGemmProgramCta
    rw [compile_dxKernel_eq]
    dsimp only [runCompiledGemmCta]
    rw [expectedDxPlan_toGemmTileConfig]
    simp only [expectedDxPlan, ceildiv_mul_eq gridN blockN hbN, cfg]
  rw [hrunEq]
  let aVal : Fin gridN → Fin blockM → Fin blockN → ℝ := fun kt lm ln =>
    dy ⟨by_.val * blockM + lm.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
       ⟨kt.val * blockN + ln.val, by
        have h1 : (kt.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
  let bVal : Fin gridN → Fin blockN → Fin blockK → ℝ := fun kt ln lk =>
    w ⟨kt.val * blockN + ln.val, by
        have h1 : (kt.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      ⟨bx.val * blockK + lk.val, by
        have h1 : (bx.val + 1) * blockK ≤ gridK * blockK := Nat.mul_le_mul_right blockK bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
  obtain ⟨σ', hrun, hread, hfr⟩ := gemmTileConfig_pipelined_correct cfg R d gridN numStages
    (gridK * blockK) rfl rfl rfl rfl (Nat.le_mul_of_pos_left blockK hgridK) rfl rfl
    (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
    aVal bVal σ
    (fun kt lm ln => by
      have h := hDY (tileIdx by_ lm) (tileIdx kt ln)
      have hoff : (by_.val * blockM + lm.val) * (gridN * blockN) + (kt.val * blockN + ln.val) =
          by_.val * blockM * (gridN * blockN) + kt.val * blockN +
            (lm.val * (gridN * blockN) + ln.val) := by rw [Nat.add_mul]; omega
      simpa [cfg, dxGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr, hoff,
        aVal, tileIdx] using h)
    (fun kt ln lk => by
      have h := hW (tileIdx kt ln) (tileIdx bx lk)
      have hoff : (kt.val * blockN + ln.val) * (gridK * blockK) + (bx.val * blockK + lk.val) =
          kt.val * blockN * (gridK * blockK) + bx.val * blockK +
            (ln.val * (gridK * blockK) + lk.val) := by rw [Nat.add_mul]; omega
      simpa [cfg, dxGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr, hoff,
        bVal, tileIdx] using h)
    (fun kt lm ln => hRoundDY _ _) (fun kt ln lk => hRoundW _ _)
  refine ⟨σ', hrun, fun lm lk => ?_, hfr⟩
  dsimp only
  have haddr : cfg.tileC.addrAt [lm.val, lk.val] =
      addr `dX ((by_.val * blockM + lm.val) * (gridK * blockK) + (bx.val * blockK + lk.val)) := by
    simp only [cfg, dxGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr, Nat.mul_one,
      Nat.add_zero]
    congr 1; rw [Nat.add_mul]; omega
  rw [← haddr, hread lm lk]
  congr 2
  unfold gradX
  exact tiled_sum_eq_fin_sum (fun o => dy (tileIdx by_ lm) o * w o (tileIdx bx lk))

/-- Whole-grid AST-driven correctness of `linear_bwd_dx` (`dxKernel`) over ANY duplicate-free
covering CTA schedule `sched`, with full global frame preservation outside `"dX"`. -/
theorem linear_bwd_dx_grid (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hgridK : 0 < gridK) (hbM : 0 < blockM) (hbN : 0 < blockN) (hbK : 0 < blockK)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (w : Matrix (gridN * blockN) (gridK * blockK))
    (sched : List (Nat × Nat))
    (hnd : sched.Nodup)
    (hbound : ∀ p ∈ sched, p.1 < gridK ∧ p.2 < gridM)
    (hcov : ∀ (bx : Fin gridK) (by_ : Fin gridM), (bx.val, by_.val) ∈ sched)
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ) (hW : LoadedMat `W d w σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o)
    (hRoundW : ∀ o i, R.round d.toFloatDType (w o i) = w o i) :
    ∃ σFinal,
      runGemmProgramGrid R
        (dxKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
          blockM blockN blockK numStages d) sched σ = some σFinal ∧
      (∀ (r : Fin (gridM * blockM)) (i : Fin (gridK * blockK)),
        σFinal.cell (addr `dX (r.val * (gridK * blockK) + i.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradX dy w r i))) ∧
      (∀ (nm : Name) (off : Nat), nm.toString ≠ (`dX).toString →
        σFinal.cell (addr nm off) = σ.cell (addr nm off)) := by
  let p := dxKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
    blockM blockN blockK numStages d
  have haux : ∀ (ls : List (Nat × Nat)) (s : DistState),
      ls.Nodup →
      (∀ q ∈ ls, q.1 < gridK ∧ q.2 < gridM) →
      LoadedMat `dY d dy s → LoadedMat `W d w s →
      ∃ s', ls.foldl (fun acc (bx, by_) => acc.bind (runGemmProgramCta R p bx by_)) (some s) =
          some s' ∧
        (∀ (bx : Fin gridK) (by_ : Fin gridM) (lm : Fin blockM) (lk : Fin blockK),
          (bx.val, by_.val) ∈ ls →
          let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
            have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          let i : Fin (gridK * blockK) := ⟨bx.val * blockK + lk.val, by
            have h1 : (bx.val + 1) * blockK ≤ gridK * blockK := Nat.mul_le_mul_right blockK bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          s'.cell (addr `dX (r.val * (gridK * blockK) + i.val)) =
            Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradX dy w r i))) ∧
        (∀ q, q.space = .global 0 →
          (∀ c ∈ ls, q ∉ (dxGemmCfg gridM gridN gridK blockM blockN blockK d c.1 c.2).tileC.cells) →
          s'.cell q = s.cell q) := by
    intro ls
    induction ls with
    | nil =>
      intro s _ _ _ _
      exact ⟨s, rfl, fun _ _ _ _ h => False.elim (List.not_mem_nil h), fun _ _ _ => rfl⟩
    | cons hd rest ih =>
      intro s hndL hbdL hDYs hWs
      obtain ⟨hhd_not, hrest_nd⟩ := List.nodup_cons.1 hndL
      have hhd_bd := hbdL hd (List.mem_cons_self ..)
      let bx0 : Fin gridK := ⟨hd.1, hhd_bd.1⟩
      let by0 : Fin gridM := ⟨hd.2, hhd_bd.2⟩
      obtain ⟨s₁, hcta, hwrite, hfr1⟩ := linear_bwd_dx_cta_correct R gridM gridN gridK
        blockM blockN blockK numStages d hgridK hbN bx0 by0 dy w s hDYs hWs hRoundDY hRoundW
      have hDY1 : LoadedMat `dY d dy s₁ := fun r o => by
        rw [hfr1 _ rfl (fun hm => by
          have hr := region_of_mem_cells hm
          exact (VeriTile.TileLang.DSL.atomicName_toString_ne : (`dY).toString ≠ (`dX).toString)
            (congrArg VeriTile.Triton.Region.name hr))]
        exact hDYs r o
      have hW1 : LoadedMat `W d w s₁ := fun o i => by
        rw [hfr1 _ rfl (fun hm => by
          have hr := region_of_mem_cells hm
          exact (VeriTile.TileLang.DSL.atomicName_toString_ne : (`W).toString ≠ (`dX).toString)
            (congrArg VeriTile.Triton.Region.name hr))]
        exact hWs o i
      obtain ⟨s', hrest, hreadR, hfrR⟩ := ih s₁ hrest_nd
        (fun q hq => hbdL q (List.mem_cons_of_mem _ hq)) hDY1 hW1
      refine ⟨s', ?_, ?_, fun q hqg hnot => ?_⟩
      · simp only [List.foldl_cons, Option.bind_some]
        rw [hcta]
        exact hrest
      · intro bx by_ lm lk hmem
        rcases List.mem_cons.1 hmem with heq | hmemR
        · have hbx : bx = bx0 := Fin.ext (Prod.mk.inj heq).1
          have hby : by_ = by0 := Fin.ext (Prod.mk.inj heq).2
          subst hbx hby
          dsimp only
          rw [hfrR _ rfl (fun c hc => ?_)]
          · exact hwrite lm lk
          · have hne : (bx0.val, by0.val) ≠ (c.1, c.2) := fun h =>
              hhd_not ((Prod.ext (Prod.mk.inj h).1 (Prod.mk.inj h).2) ▸ hc)
            exact tile2D_disjoint_of_ne hbM hbK bx0.isLt (hbdL c (List.mem_cons_of_mem _ hc)).1 hne
        · exact hreadR bx by_ lm lk hmemR
      · rw [hfrR q hqg (fun c hc => hnot c (List.mem_cons_of_mem _ hc)),
            hfr1 q hqg (hnot hd (List.mem_cons_self ..))]
  obtain ⟨σFinal, hrun, hread, hfr⟩ := haux sched σ hnd hbound hDY hW
  refine ⟨σFinal, hrun, fun r i => ?_, fun nm off hne => ?_⟩
  · let bx : Fin gridK := ⟨i.val / blockK, Nat.div_lt_of_lt_mul (Nat.mul_comm gridK blockK ▸ i.isLt)⟩
    let by_ : Fin gridM := ⟨r.val / blockM, Nat.div_lt_of_lt_mul (Nat.mul_comm gridM blockM ▸ r.isLt)⟩
    let lm : Fin blockM := ⟨r.val % blockM, Nat.mod_lt _ hbM⟩
    let lk : Fin blockK := ⟨i.val % blockK, Nat.mod_lt _ hbK⟩
    have hr : by_.val * blockM + lm.val = r.val := by
      simpa [by_, lm, Nat.mul_comm] using Nat.div_add_mod r.val blockM
    have hi : bx.val * blockK + lk.val = i.val := by
      simpa [bx, lk, Nat.mul_comm] using Nat.div_add_mod i.val blockK
    have hcell := hread bx by_ lm lk (hcov bx by_)
    simpa [hr, hi] using hcell
  · exact hfr (addr nm off) rfl (fun c _ hm => hne (congrArg VeriTile.Triton.Region.name (region_of_mem_cells hm)))

/-- Canonical row-major grid corollary for `linear_bwd_dx`. -/
theorem linear_bwd_dx_grid_canonical (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hgridK : 0 < gridK) (hbM : 0 < blockM) (hbN : 0 < blockN) (hbK : 0 < blockK)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (w : Matrix (gridN * blockN) (gridK * blockK))
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ) (hW : LoadedMat `W d w σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o)
    (hRoundW : ∀ o i, R.round d.toFloatDType (w o i) = w o i) :
    ∃ σFinal,
      runGemmProgramGrid R
        (dxKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
          blockM blockN blockK numStages d) (canonicalGrid2D gridK gridM) σ = some σFinal ∧
      (∀ (r : Fin (gridM * blockM)) (i : Fin (gridK * blockK)),
        σFinal.cell (addr `dX (r.val * (gridK * blockK) + i.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradX dy w r i))) ∧
      (∀ (nm : Name) (off : Nat), nm.toString ≠ (`dX).toString →
        σFinal.cell (addr nm off) = σ.cell (addr nm off)) :=
  linear_bwd_dx_grid R gridM gridN gridK blockM blockN blockK numStages d hgridK hbM hbN hbK
    dy w (canonicalGrid2D gridK gridM) (canonicalGrid2D_nodup gridK gridM)
    (fun p hp => (canonicalGrid2D_mem_iff gridK gridM p.1 p.2).1 hp)
    (fun bx by_ => (canonicalGrid2D_mem_iff gridK gridM bx.val by_.val).2 ⟨bx.isLt, by_.isLt⟩)
    σ hDY hW hRoundDY hRoundW

/-! ## 6. Kernel 2: `linear_bwd_dw` (`dW = dY^T @ X`) — CTA & Whole-Grid Correctness -/

/-- `GemmTileConfig` extracted from `expectedDwPlan` for CTA `(bx, by_)` (`transA = true`). -/
def dwGemmCfg (gridM gridN gridK blockM blockN blockK : Nat) (d : LinearDType)
    (bx by_ : Nat) : GemmTileConfig where
  cta := ⟨0, [bx, by_]⟩
  blockM := blockN
  blockN := blockK
  blockK := blockM
  inputDType := d.toTileDType
  accumDType := .fp32
  transA := true
  transB := false
  tileA := fun kt =>
    (SliceSpec2D.mk `dY (gridM * blockM) (gridN * blockN) d.toTileDType `km blockM `by blockN).tileAt kt by_
  tileB := fun kt =>
    (SliceSpec2D.mk `X (gridM * blockM) (gridK * blockK) d.toTileDType `km blockM `bx blockK).tileAt kt bx
  accumName := ⟨(`C_local).toString⟩
  tileC :=
    (SliceSpec2D.mk `dW (gridN * blockN) (gridK * blockK) d.toTileDType `by blockN `bx blockK).tileAt by_ bx
  tileA_global := fun _ => rfl
  tileB_global := fun _ => rfl
  tileC_global := rfl

private theorem expectedDwPlan_toGemmTileConfig (gridM gridN gridK blockM blockN blockK numStages : Nat)
    (d : LinearDType) (bx by_ : Nat) :
    (expectedDwPlan (gridM * blockM) (gridN * blockN) (gridK * blockK)
      blockM blockN blockK numStages d true).toGemmTileConfig? bx by_ =
      some (dwGemmCfg gridM gridN gridK blockM blockN blockK d bx by_) := by
  simp only [CompiledGemmKernel.toGemmTileConfig?, expectedDwPlan, dwGemmCfg,
    CompiledGemmKernel.evalCoord, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte,
    show (`by == `bx) = false by decide, show (`km == `bx) = false by decide,
    show (`km == `by) = false by decide, Bool.and_self]

/-- AST-driven A5.8 pipelining erasure for `dwKernel`: for EVERY `numStages : Nat`,
`runGemmProgramCta R (dwKernel ...)` agrees outside CTA shared memory with the unpipelined
serial GEMM kernel. -/
theorem dw_cta_pipelined_eq_serial (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hbM : 0 < blockM) (bx by_ : Nat) (σ : DistState) :
    OptAgreesOutsideShared ⟨0, [bx, by_]⟩
      (runGemmProgramCta R
        (dwKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
          blockM blockN blockK numStages d) bx by_ σ)
      ((dwGemmCfg gridM gridN gridK blockM blockN blockK d bx by_).runSerialKernel
        R supportConservative gridM σ) := by
  unfold runGemmProgramCta
  rw [compile_dwKernel_eq]
  dsimp only [runCompiledGemmCta]
  rw [expectedDwPlan_toGemmTileConfig]
  simp only [expectedDwPlan, ceildiv_mul_eq gridM blockM hbM]
  exact (dwGemmCfg gridM gridN gridK blockM blockN blockK d bx by_).pipelinedGemmKernel_eq_serialGemmKernel
    R supportConservative supportConservative_versionInvariant gridM numStages σ

/-- Per-CTA AST-driven correctness of `linear_bwd_dw` (`dwKernel`) against `Spec.gradW`. -/
theorem linear_bwd_dw_cta_correct (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hgridK : 0 < gridK) (hbM : 0 < blockM)
    (bx : Fin gridK) (by_ : Fin gridN)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (x : Matrix (gridM * blockM) (gridK * blockK))
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ) (hX : LoadedMat `X d x σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o)
    (hRoundX : ∀ r i, R.round d.toFloatDType (x r i) = x r i) :
    ∃ σ',
      runGemmProgramCta R
        (dwKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
          blockM blockN blockK numStages d) bx.val by_.val σ = some σ' ∧
      (∀ (ln : Fin blockN) (lk : Fin blockK),
        let o : Fin (gridN * blockN) := ⟨by_.val * blockN + ln.val, by
          have h1 : (by_.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN by_.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        let i : Fin (gridK * blockK) := ⟨bx.val * blockK + lk.val, by
          have h1 : (bx.val + 1) * blockK ≤ gridK * blockK := Nat.mul_le_mul_right blockK bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        σ'.cell (addr `dW (o.val * (gridK * blockK) + i.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradW dy x o i))) ∧
      (∀ p, p.space = .global 0 →
        p ∉ (dwGemmCfg gridM gridN gridK blockM blockN blockK d bx.val by_.val).tileC.cells →
        σ'.cell p = σ.cell p) := by
  let cfg := dwGemmCfg gridM gridN gridK blockM blockN blockK d bx.val by_.val
  have hrunEq : runGemmProgramCta R
      (dwKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
        blockM blockN blockK numStages d) bx.val by_.val σ =
      cfg.runPipelinedKernel R supportConservative gridM numStages σ := by
    unfold runGemmProgramCta
    rw [compile_dwKernel_eq]
    dsimp only [runCompiledGemmCta]
    rw [expectedDwPlan_toGemmTileConfig]
    simp only [expectedDwPlan, ceildiv_mul_eq gridM blockM hbM, cfg]
  rw [hrunEq]
  let aVal : Fin gridM → Fin blockN → Fin blockM → ℝ := fun kt ln lm =>
    dy ⟨kt.val * blockM + lm.val, by
        have h1 : (kt.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
       ⟨by_.val * blockN + ln.val, by
        have h1 : (by_.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
  let bVal : Fin gridM → Fin blockM → Fin blockK → ℝ := fun kt lm lk =>
    x ⟨kt.val * blockM + lm.val, by
        have h1 : (kt.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      ⟨bx.val * blockK + lk.val, by
        have h1 : (bx.val + 1) * blockK ≤ gridK * blockK := Nat.mul_le_mul_right blockK bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
  obtain ⟨σ', hrun, hread, hfr⟩ := gemmTileConfig_pipelined_correct cfg R d gridM numStages
    (gridK * blockK) rfl rfl rfl rfl (Nat.le_mul_of_pos_left blockK hgridK) rfl rfl
    (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
    aVal bVal σ
    (fun kt ln lm => by
      have h := hDY (tileIdx kt lm) (tileIdx by_ ln)
      have hoff : (kt.val * blockM + lm.val) * (gridN * blockN) + (by_.val * blockN + ln.val) =
          kt.val * blockM * (gridN * blockN) + by_.val * blockN +
            (lm.val * (gridN * blockN) + ln.val) := by rw [Nat.add_mul]; omega
      simpa [cfg, dwGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr, hoff,
        aVal, tileIdx] using h)
    (fun kt lm lk => by
      have h := hX (tileIdx kt lm) (tileIdx bx lk)
      have hoff : (kt.val * blockM + lm.val) * (gridK * blockK) + (bx.val * blockK + lk.val) =
          kt.val * blockM * (gridK * blockK) + bx.val * blockK +
            (lm.val * (gridK * blockK) + lk.val) := by rw [Nat.add_mul]; omega
      simpa [cfg, dwGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr, hoff,
        bVal, tileIdx] using h)
    (fun kt ln lm => hRoundDY _ _) (fun kt lm lk => hRoundX _ _)
  refine ⟨σ', hrun, fun ln lk => ?_, hfr⟩
  dsimp only
  have haddr : cfg.tileC.addrAt [ln.val, lk.val] =
      addr `dW ((by_.val * blockN + ln.val) * (gridK * blockK) + (bx.val * blockK + lk.val)) := by
    simp only [cfg, dwGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr, Nat.mul_one,
      Nat.add_zero]
    congr 1; rw [Nat.add_mul]; omega
  rw [← haddr, hread ln lk]
  congr 2
  unfold gradW
  exact tiled_sum_eq_fin_sum (fun r => dy r (tileIdx by_ ln) * x r (tileIdx bx lk))

/-- Whole-grid AST-driven correctness of `linear_bwd_dw` (`dwKernel`) over ANY duplicate-free
covering CTA schedule `sched`, with full global frame preservation outside `"dW"`. -/
theorem linear_bwd_dw_grid (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hgridK : 0 < gridK) (hbM : 0 < blockM) (hbN : 0 < blockN) (hbK : 0 < blockK)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (x : Matrix (gridM * blockM) (gridK * blockK))
    (sched : List (Nat × Nat))
    (hnd : sched.Nodup)
    (hbound : ∀ p ∈ sched, p.1 < gridK ∧ p.2 < gridN)
    (hcov : ∀ (bx : Fin gridK) (by_ : Fin gridN), (bx.val, by_.val) ∈ sched)
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ) (hX : LoadedMat `X d x σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o)
    (hRoundX : ∀ r i, R.round d.toFloatDType (x r i) = x r i) :
    ∃ σFinal,
      runGemmProgramGrid R
        (dwKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
          blockM blockN blockK numStages d) sched σ = some σFinal ∧
      (∀ (o : Fin (gridN * blockN)) (i : Fin (gridK * blockK)),
        σFinal.cell (addr `dW (o.val * (gridK * blockK) + i.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradW dy x o i))) ∧
      (∀ (nm : Name) (off : Nat), nm.toString ≠ (`dW).toString →
        σFinal.cell (addr nm off) = σ.cell (addr nm off)) := by
  let p := dwKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
    blockM blockN blockK numStages d
  have haux : ∀ (ls : List (Nat × Nat)) (s : DistState),
      ls.Nodup →
      (∀ q ∈ ls, q.1 < gridK ∧ q.2 < gridN) →
      LoadedMat `dY d dy s → LoadedMat `X d x s →
      ∃ s', ls.foldl (fun acc (bx, by_) => acc.bind (runGemmProgramCta R p bx by_)) (some s) =
          some s' ∧
        (∀ (bx : Fin gridK) (by_ : Fin gridN) (ln : Fin blockN) (lk : Fin blockK),
          (bx.val, by_.val) ∈ ls →
          let o : Fin (gridN * blockN) := ⟨by_.val * blockN + ln.val, by
            have h1 : (by_.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN by_.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          let i : Fin (gridK * blockK) := ⟨bx.val * blockK + lk.val, by
            have h1 : (bx.val + 1) * blockK ≤ gridK * blockK := Nat.mul_le_mul_right blockK bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          s'.cell (addr `dW (o.val * (gridK * blockK) + i.val)) =
            Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradW dy x o i))) ∧
        (∀ q, q.space = .global 0 →
          (∀ c ∈ ls, q ∉ (dwGemmCfg gridM gridN gridK blockM blockN blockK d c.1 c.2).tileC.cells) →
          s'.cell q = s.cell q) := by
    intro ls
    induction ls with
    | nil =>
      intro s _ _ _ _
      exact ⟨s, rfl, fun _ _ _ _ h => False.elim (List.not_mem_nil h), fun _ _ _ => rfl⟩
    | cons hd rest ih =>
      intro s hndL hbdL hDYs hXs
      obtain ⟨hhd_not, hrest_nd⟩ := List.nodup_cons.1 hndL
      have hhd_bd := hbdL hd (List.mem_cons_self ..)
      let bx0 : Fin gridK := ⟨hd.1, hhd_bd.1⟩
      let by0 : Fin gridN := ⟨hd.2, hhd_bd.2⟩
      obtain ⟨s₁, hcta, hwrite, hfr1⟩ := linear_bwd_dw_cta_correct R gridM gridN gridK
        blockM blockN blockK numStages d hgridK hbM bx0 by0 dy x s hDYs hXs hRoundDY hRoundX
      have hDY1 : LoadedMat `dY d dy s₁ := fun r o => by
        rw [hfr1 _ rfl (fun hm => by
          have hr := region_of_mem_cells hm
          exact (VeriTile.TileLang.DSL.atomicName_toString_ne : (`dY).toString ≠ (`dW).toString)
            (congrArg VeriTile.Triton.Region.name hr))]
        exact hDYs r o
      have hX1 : LoadedMat `X d x s₁ := fun r i => by
        rw [hfr1 _ rfl (fun hm => by
          have hr := region_of_mem_cells hm
          exact (VeriTile.TileLang.DSL.atomicName_toString_ne : (`X).toString ≠ (`dW).toString)
            (congrArg VeriTile.Triton.Region.name hr))]
        exact hXs r i
      obtain ⟨s', hrest, hreadR, hfrR⟩ := ih s₁ hrest_nd
        (fun q hq => hbdL q (List.mem_cons_of_mem _ hq)) hDY1 hX1
      refine ⟨s', ?_, ?_, fun q hqg hnot => ?_⟩
      · simp only [List.foldl_cons, Option.bind_some]
        rw [hcta]
        exact hrest
      · intro bx by_ ln lk hmem
        rcases List.mem_cons.1 hmem with heq | hmemR
        · have hbx : bx = bx0 := Fin.ext (Prod.mk.inj heq).1
          have hby : by_ = by0 := Fin.ext (Prod.mk.inj heq).2
          subst hbx hby
          dsimp only
          rw [hfrR _ rfl (fun c hc => ?_)]
          · exact hwrite ln lk
          · have hne : (bx0.val, by0.val) ≠ (c.1, c.2) := fun h =>
              hhd_not ((Prod.ext (Prod.mk.inj h).1 (Prod.mk.inj h).2) ▸ hc)
            exact tile2D_disjoint_of_ne hbN hbK bx0.isLt (hbdL c (List.mem_cons_of_mem _ hc)).1 hne
        · exact hreadR bx by_ ln lk hmemR
      · rw [hfrR q hqg (fun c hc => hnot c (List.mem_cons_of_mem _ hc)),
            hfr1 q hqg (hnot hd (List.mem_cons_self ..))]
  obtain ⟨σFinal, hrun, hread, hfr⟩ := haux sched σ hnd hbound hDY hX
  refine ⟨σFinal, hrun, fun o i => ?_, fun nm off hne => ?_⟩
  · let bx : Fin gridK := ⟨i.val / blockK, Nat.div_lt_of_lt_mul (Nat.mul_comm gridK blockK ▸ i.isLt)⟩
    let by_ : Fin gridN := ⟨o.val / blockN, Nat.div_lt_of_lt_mul (Nat.mul_comm gridN blockN ▸ o.isLt)⟩
    let ln : Fin blockN := ⟨o.val % blockN, Nat.mod_lt _ hbN⟩
    let lk : Fin blockK := ⟨i.val % blockK, Nat.mod_lt _ hbK⟩
    have ho : by_.val * blockN + ln.val = o.val := by
      simpa [by_, ln, Nat.mul_comm] using Nat.div_add_mod o.val blockN
    have hi : bx.val * blockK + lk.val = i.val := by
      simpa [bx, lk, Nat.mul_comm] using Nat.div_add_mod i.val blockK
    have hcell := hread bx by_ ln lk (hcov bx by_)
    simpa [ho, hi] using hcell
  · exact hfr (addr nm off) rfl (fun c _ hm => hne (congrArg VeriTile.Triton.Region.name (region_of_mem_cells hm)))

/-- Canonical row-major grid corollary for `linear_bwd_dw`. -/
theorem linear_bwd_dw_grid_canonical (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hgridK : 0 < gridK) (hbM : 0 < blockM) (hbN : 0 < blockN) (hbK : 0 < blockK)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (x : Matrix (gridM * blockM) (gridK * blockK))
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ) (hX : LoadedMat `X d x σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o)
    (hRoundX : ∀ r i, R.round d.toFloatDType (x r i) = x r i) :
    ∃ σFinal,
      runGemmProgramGrid R
        (dwKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
          blockM blockN blockK numStages d) (canonicalGrid2D gridK gridN) σ = some σFinal ∧
      (∀ (o : Fin (gridN * blockN)) (i : Fin (gridK * blockK)),
        σFinal.cell (addr `dW (o.val * (gridK * blockK) + i.val)) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradW dy x o i))) ∧
      (∀ (nm : Name) (off : Nat), nm.toString ≠ (`dW).toString →
        σFinal.cell (addr nm off) = σ.cell (addr nm off)) :=
  linear_bwd_dw_grid R gridM gridN gridK blockM blockN blockK numStages d hgridK hbM hbN hbK
    dy x (canonicalGrid2D gridK gridN) (canonicalGrid2D_nodup gridK gridN)
    (fun p hp => (canonicalGrid2D_mem_iff gridK gridN p.1 p.2).1 hp)
    (fun bx by_ => (canonicalGrid2D_mem_iff gridK gridN bx.val by_.val).2 ⟨bx.isLt, by_.isLt⟩)
    σ hDY hX hRoundDY hRoundX

/-! ## 7. Kernel 3: `linear_bwd_db` (`dB[o] = ∑_r dY[r, o]`) — CTA & Whole-Grid Correctness -/

/-- Helper: one reduction step of `expectedDbPlan` (`T.copy` to `dY_shared` followed by
signed A5.5 `T.reduce_sum(dY_shared, db_local, dim=0, clear=clearFlag)`). -/
private theorem db_serial_step (R : RoundingModel)
    (gridM gridN blockM blockN : Nat) (d : LinearDType) (clearFlag : Bool)
    (hbM : 0 < blockM) (bx : Fin gridN) (kt : Fin gridM)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (acc : Fin blockN → ℝ) (σ : DistState)
    (hDY : LoadedMat `dY d dy σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o)
    (hAcc : ∀ ln : Fin blockN,
      σ.cell (({ base := fragAddr ⟨0, [bx.val]⟩ `db_local 0, axes := denseAxes [blockN], dtype := .fp32 } : Expr.Region).addrAt [ln.val]) =
        ⟨.fp32, some (acc ln)⟩) :
    let cta : Cta := ⟨0, [bx.val]⟩
    let sh : Expr.Region := { base := sharedAddr cta `dY_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType }
    let fr : Expr.Region := { base := fragAddr cta `db_local 0, axes := denseAxes [blockN], dtype := .fp32 }
    let tIn := (SliceSpec2D.mk `dY (gridM * blockM) (gridN * blockN) d.toTileDType `km blockM `bx blockN).tileAt kt.val bx.val
    ∃ σ',
      runContractOpt (reduceContract .sum (.cta cta) sh fr 0 clearFlag)
        (runContractOpt (copyContract R (.cta cta) tIn sh) (some σ)) = some σ' ∧
      (∀ ln : Fin blockN,
        let tileSum := ∑ lm : Fin blockM,
          dy ⟨kt.val * blockM + lm.val, by
              have h1 : (kt.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM kt.isLt
              rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
             ⟨bx.val * blockN + ln.val, by
              have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
              rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        σ'.cell (fr.addrAt [ln.val]) =
          ⟨.fp32, some (if clearFlag then tileSum else acc ln + tileSum)⟩) ∧
      (∀ p, p.space = .global 0 → σ'.cell p = σ.cell p) := by
  intro cta sh fr tIn
  have hcopy_adm : copyAdmits (.cta cta) tIn sh = true :=
    copyAdmits_diff_space_of_nodup
      (by simp [tIn, SliceSpec2D.tileAt, addr, copySpace, cta])
      (by simp [sh, sharedAddr, copySpace])
      (by simp [tIn, SliceSpec2D.tileAt, addr, sh, sharedAddr])
      (linearDType_copyDTypes_self d _ _ rfl rfl rfl rfl)
      (by simp [tIn, SliceSpec2D.tileAt, sh, Region.extents, denseAxes])
      (rank2_copyIndices_nodup (rows := blockM) (cols := blockN) (stride := blockN)
        (by simp [sh, denseAxes]) (Nat.le_refl blockN))
  obtain ⟨σ₁, hrunC⟩ := Option.isSome_iff_exists.1 <|
    (copyContract_run_isSome R (.cta cta) tIn sh σ).trans hcopy_adm
  have hC_frame : ∀ p, p ∉ sh.cells → σ₁.cell p = σ.cell p := fun p hp =>
    (copyContract_sound R (.cta cta) tIn sh).frame hrunC
      (fun hw => hp (copyContract_writes_subset R (.cta cta) _ _ σ hw))
  have hSh_read : ∀ (lm : Fin blockM) (ln : Fin blockN),
      σ₁.cell (sh.addrAt [lm.val, ln.val]) =
        cellOf d (dy ⟨kt.val * blockM + lm.val, by
            have h1 : (kt.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM kt.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          ⟨bx.val * blockN + ln.val, by
            have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩) := by
    intro lm ln
    have hselT : tIn.select ([lm.val, ln.val].map fun i => .point (Int.ofNat i)) =
        .ok { tIn with base := tIn.addrAt [lm.val, ln.val], axes := [] } :=
      (select_points (v := tIn) (idx := [lm.val, ln.val])).2
        ⟨by simp [tIn, SliceSpec2D.tileAt, Region.extents, inBounds, lm.isLt, ln.isLt], rfl⟩
    have hselS : sh.select ([lm.val, ln.val].map fun i => .point (Int.ofNat i)) =
        .ok { sh with base := sh.addrAt [lm.val, ln.val], axes := [] } :=
      (select_points (v := sh) (idx := [lm.val, ln.val])).2
        ⟨by simp [sh, Region.extents, denseAxes, inBounds, lm.isLt, ln.isLt], rfl⟩
    have hrd := copyContract_read_store R (.cta cta) (sf := d.toFloatDType) (df := d.toFloatDType)
      (linearDType_floatDType? d) (linearDType_floatDType? d) (by simp [sh, sharedAddr, isFragment])
      hrunC hselT hselS
    have hcell : σ.cell (tIn.addrAt [lm.val, ln.val]) = cellOf d (dy (tileIdx kt lm) (tileIdx bx ln)) := by
      have h := hDY (tileIdx kt lm) (tileIdx bx ln)
      have hoff : (kt.val * blockM + lm.val) * (gridN * blockN) + (bx.val * blockN + ln.val) =
          kt.val * blockM * (gridN * blockN) + bx.val * blockN +
            (lm.val * (gridN * blockN) + ln.val) := by rw [Nat.add_mul]; omega
      simpa [tIn, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr, hoff, tileIdx] using h
    have hunbot : ∀ x : ℝ, WithBot.unbotD 0 (some x) = x := fun _ => rfl
    rw [hrd, hcell, cellOf_readFloat, hunbot, hRoundDY]
    cases d <;> rfl
  have hRedOk : ReduceOk (.cta cta) sh fr 0 := by
    refine ⟨by simp [sh, denseAxes], Or.inl (by simp [sh, fr, denseAxes]),
      by simp [sh, Region.extents, denseAxes, hbM],
      by simp [sh, linearDType_floatDType?], by simp [fr, floatDType?],
      by simp [sh, fr, sharedAddr, fragAddr, reduceSpaces], rfl, ?_, ?_, ?_⟩
    · rw [ViewName.visible_iff_accessible]
      simp [sh, sharedAddr, Accessible, Agent.within, Agent.cta?]
    · rw [ViewName.visible_iff_accessible]
      simp [fr, fragAddr, Accessible, Agent.within, Agent.cta?]
    · exact rank1_pointAddr_nodup (len := blockN) (by simp [fr, denseAxes])
  obtain ⟨σ₂, hrunR⟩ := Option.isSome_iff_exists.1 <|
    (reduceContract_run_isSome .sum (.cta cta) sh fr 0 clearFlag σ₁).2 hRedOk
  have hR_frame : ∀ p, p ∉ regionCells fr → σ₂.cell p = σ₁.cell p := fun p hp =>
    (reduceContract_sound .sum (.cta cta) sh fr 0 clearFlag).frame hrunR
      (by simpa [reduceContract, writeContract] using hp)
  refine ⟨σ₂, by simp only [runContractOpt, Option.bind_some, hrunC, hrunR], fun ln => ?_, fun p hp => ?_⟩
  · have ho : [ln.val] ∈ indices fr.extents :=
      mem_indices.2 (by simp [fr, Region.extents, denseAxes, inBounds, ln.isLt])
    have hrd := reduceContract_read .sum (.cta cta) hrunR ho
    have hpt : fr.pointAddr [ln.val] = fr.addrAt [ln.val] := rfl
    rw [← hpt, hrd]
    unfold reduceValue
    let g : Nat → ℝ := fun j =>
      if hj : j < blockM then
        dy ⟨kt.val * blockM + j, by
            have h1 : (kt.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM kt.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
           ⟨bx.val * blockN + ln.val, by
            have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      else 0
    have hin : reduceInputs sh fr 0 σ₁.cell [ln.val] =
        (List.range blockM).map (β := WithBot ℝ) (fun j => some (g j)) := by
      unfold reduceInputs
      have hext0 : sh.extents.getD 0 0 = blockM := by simp [sh, Region.extents, denseAxes]
      rw [hext0]
      apply List.map_congr_left
      intro j hj
      have hj' : j < blockM := List.mem_range.1 hj
      have hidx : reduceSrcIdx sh fr 0 [ln.val] j = [j, ln.val] := by
        simp [reduceSrcIdx, sh, fr, denseAxes]
      have hfd : (floatDType? sh.dtype).getD .real = d.toFloatDType := by
        simp [sh, linearDType_floatDType?]
      rw [hidx, hfd]
      change readFloat d.toFloatDType (σ₁.cell (sh.addrAt [j, ln.val])) = _
      rw [hSh_read ⟨j, hj'⟩ ln, cellOf_readFloat]
      simp [g, hj']
    rw [hin, reduceKind_sum_fold_some hbM g]
    have hsumEq : (∑ j : Fin blockM, g j.val) =
        ∑ lm : Fin blockM, dy
          ⟨kt.val * blockM + lm.val, by
            have h1 : (kt.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM kt.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          ⟨bx.val * blockN + ln.val, by
            have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ := by
      apply Finset.sum_congr rfl; intro lm _; simp [g, lm.isLt]
    rw [hsumEq]
    have hfrNotSh : fr.pointAddr [ln.val] ∉ sh.cells := fun hm => by
      have hs := Region.space_of_mem_cells hm
      simp [fr, sh, fragAddr, sharedAddr, Region.pointAddr] at hs
    have hfrOld : σ₁.cell (fr.pointAddr [ln.val]) = ⟨.fp32, some (acc ln)⟩ := by
      rw [hC_frame _ hfrNotSh]; exact hAcc ln
    rw [hfrOld]
    cases clearFlag <;>
      simp [fr, floatDType?, readFloat, MemCell.readAs,
        lift₂, ReduceKind.op, floatCell, FloatDType.ofWithBot, MemCell.of]
  · have hnotR : p ∉ regionCells fr := fun ⟨o, _, heq⟩ => by
      have hs := congrArg Addr.space heq
      simp [fr, fragAddr, Region.pointAddr, hp] at hs
    have hnotS : p ∉ sh.cells := fun hm => by
      have hs := Region.space_of_mem_cells hm; simp [sh, sharedAddr, hp] at hs
    rw [hR_frame p hnotR, hC_frame p hnotS]

/-- Per-CTA AST-driven correctness of `linear_bwd_db` (`dbKernel`) against `Spec.gradB`. -/
theorem linear_bwd_db_cta_correct (R : RoundingModel)
    (gridM gridN blockM blockN : Nat) (d : LinearDType)
    (hbM : 0 < blockM) (bx : Fin gridN)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o) :
    ∃ σ',
      runReduceProgramCta R
        (dbKernel (gridM * blockM) (gridN * blockN) blockM blockN d) bx.val σ = some σ' ∧
      (∀ ln : Fin blockN,
        let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
          have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
          rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
        σ'.cell (addr `dB o.val) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradB dy o))) ∧
      (∀ p, p.space = .global 0 →
        p ∉ ((SliceSpec1D.mk `dB (gridN * blockN) d.toTileDType `bx blockN).tileAt bx.val).cells →
        σ'.cell p = σ.cell p) := by
  let cta : Cta := ⟨0, [bx.val]⟩
  let sh : Expr.Region := { base := sharedAddr cta `dY_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType }
  let fr : Expr.Region := { base := fragAddr cta `db_local 0, axes := denseAxes [blockN], dtype := .fp32 }
  let tOut := (SliceSpec1D.mk `dB (gridN * blockN) d.toTileDType `bx blockN).tileAt bx.val
  unfold runReduceProgramCta
  rw [compile_dbKernel_eq]
  dsimp only [runCompiledReduceCta]
  simp only [expectedDbPlan, ceildiv_mul_eq gridM blockM hbM,
    show (`km == `bx) = false by decide, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte]
  -- 1. T.clear(db_local)
  have hpreClr : FillOk (.cta cta) fr (MemCell.of fr.dtype (BlockState.defaultCarrier fr.dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [fr, fragAddr, Accessible, Agent.within, Agent.cta?]
  have hclrRun : (clearContract (.cta cta) fr).run σ =
      some (overlay σ fr.cells (fun _ => MemCell.of fr.dtype (BlockState.defaultCarrier fr.dtype))) := by
    simp only [clearContract, fillContract, writeContract, Contract.run, hpreClr, ↓reduceIte]
  set σ₁ := overlay σ fr.cells (fun _ => MemCell.of fr.dtype (BlockState.defaultCarrier fr.dtype))
  have hC0 : ∀ ln : Fin blockN, σ₁.cell (fr.addrAt [ln.val]) = ⟨.fp32, some 0⟩ := fun ln => by
    have hm : fr.addrAt [ln.val] ∈ fr.cells :=
      mem_cells.2 (List.mem_map.2 ⟨[ln.val],
        mem_indices.2 (by simp [fr, Region.extents, denseAxes, inBounds, ln.isLt]), rfl⟩)
    rw [clearContract_read (.cta cta) hclrRun hm]
    rfl
  have hfrClr : ∀ p, p.space = .global 0 → σ₁.cell p = σ.cell p := fun p hp =>
    (clearContract_sound (.cta cta) fr).frame hclrRun (fun hm => by
      have hs := Region.space_of_mem_cells (by simpa [clearContract, fillContract, writeContract] using hm)
      simp [fr, fragAddr, hp] at hs)
  -- 2. T.Serial loop over gridM tiles
  let stepFn : Option DistState → Nat → Option DistState := fun acc kt =>
    let tIn := (SliceSpec2D.mk `dY (gridM * blockM) (gridN * blockN) d.toTileDType `km blockM `bx blockN).tileAt kt bx.val
    runContractOpt (reduceContract .sum (.cta cta) sh fr 0 false)
      (runContractOpt (copyContract R (.cta cta) tIn sh) acc)
  have hloop : ∀ (t : Nat) (ht : t ≤ gridM),
      ∃ σt,
        (List.range t).foldl stepFn (some σ₁) = some σt ∧
        (∀ ln : Fin blockN,
          σt.cell (fr.addrAt [ln.val]) =
            ⟨.fp32, some (∑ kt : Fin t, ∑ lm : Fin blockM,
              dy ⟨kt.val * blockM + lm.val, by
                  have h1 : (kt.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM (by omega)
                  rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
                 ⟨bx.val * blockN + ln.val, by
                  have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
                  rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩)⟩) ∧
        (∀ p, p.space = .global 0 → σt.cell p = σ.cell p) := by
    intro t
    induction t with
    | zero =>
      intro _
      exact ⟨σ₁, rfl, fun ln => by simp [hC0 ln], hfrClr⟩
    | succ k ih =>
      intro hk
      obtain ⟨σk, hrunK, hCk, hfrK⟩ := ih (by omega)
      have hDYk : LoadedMat `dY d dy σk := fun r o => by rw [hfrK _ rfl]; exact hDY r o
      obtain ⟨σk1, hstep, hCk1, hfrS⟩ := db_serial_step R gridM gridN blockM blockN d false hbM
        bx ⟨k, hk⟩ dy
        (fun ln => ∑ kt : Fin k, ∑ lm : Fin blockM,
          dy ⟨kt.val * blockM + lm.val, _⟩ ⟨bx.val * blockN + ln.val, _⟩)
        σk hDYk hRoundDY hCk
      refine ⟨σk1, ?_, fun ln => ?_, fun p hp => (hfrS p hp).trans (hfrK p hp)⟩
      · rw [List.range_succ, List.foldl_append, hrunK]
        exact hstep
      · simpa [Fin.sum_univ_castSucc] using hCk1 ln
  obtain ⟨σ₂, hloopRun, hAccFinal, hfrLoop⟩ := hloop gridM (Nat.le_refl gridM)
  -- 3. Epilogue T.copy(db_local, dB[...])
  have hepi_adm : copyAdmits (.cta cta) fr tOut = true :=
    copyAdmits_diff_space_of_nodup
      (by simp [fr, fragAddr, copySpace])
      (by simp [tOut, SliceSpec1D.tileAt, addr, copySpace, cta])
      (by simp [fr, fragAddr, tOut, SliceSpec1D.tileAt, addr])
      (linearDType_copyDTypes_fp32_to d _ _ rfl rfl rfl rfl)
      (by simp [fr, tOut, SliceSpec1D.tileAt, Region.extents, denseAxes])
      (rank1_copyIndices_nodup rfl)
  obtain ⟨σ₃, hrunEpi⟩ := Option.isSome_iff_exists.1 <|
    (copyContract_run_isSome R (.cta cta) fr tOut σ₂).trans hepi_adm
  refine ⟨σ₃, ?_, fun ln => ?_, fun p hp hnot => ?_⟩
  · change runContractOpt (copyContract R (.cta cta) fr tOut)
      ((List.range gridM).foldl stepFn ((clearContract (.cta cta) fr).run σ)) = some σ₃
    rw [hclrRun, hloopRun]
    exact hrunEpi
  · have hselF : fr.select ([ln.val].map fun i => .point (Int.ofNat i)) =
        .ok { fr with base := fr.addrAt [ln.val], axes := [] } :=
      (select_points (v := fr) (idx := [ln.val])).2
        ⟨by simp [fr, Region.extents, denseAxes, inBounds, ln.isLt], rfl⟩
    have hselT : tOut.select ([ln.val].map fun i => .point (Int.ofNat i)) =
        .ok { tOut with base := tOut.addrAt [ln.val], axes := [] } :=
      (select_points (v := tOut) (idx := [ln.val])).2
        ⟨by simp [tOut, SliceSpec1D.tileAt, Region.extents, inBounds, ln.isLt], rfl⟩
    have hrd := copyContract_read_store R (.cta cta) (sf := .fp32) (df := d.toFloatDType)
      (by simp [fr, floatDType?]) (linearDType_floatDType? d)
      (by simp [tOut, SliceSpec1D.tileAt, addr, isFragment])
      hrunEpi hselF hselT
    have haddr : tOut.addrAt [ln.val] = addr `dB (bx.val * blockN + ln.val) := by
      simp [tOut, SliceSpec1D.tileAt, Region.addrAt, offsetOf, addr]
    rw [← haddr, hrd, hAccFinal ln]
    have hsum : (∑ kt : Fin gridM, ∑ lm : Fin blockM,
        dy (tileIdx kt lm) (tileIdx bx ln)) =
        gradB dy (tileIdx bx ln) := by
      unfold gradB
      exact tiled_sum_eq_fin_sum (fun r => dy r (tileIdx bx ln))
    change floatCell d.toFloatDType (some (R.round d.toFloatDType
      (WithBot.unbotD 0 (readFloat .fp32 ⟨.fp32, some (∑ kt : Fin gridM, ∑ lm : Fin blockM,
        dy (tileIdx kt lm) (tileIdx bx ln))⟩)))) = _
    have hunbot : ∀ x : ℝ, WithBot.unbotD 0 (some x) = x := fun _ => rfl
    rw [hsum]
    cases d <;> simp [LinearDType.toFloatDType, FloatDType.toTileDType, floatCell, readFloat,
      MemCell.readAs, FloatDType.toWithBot, FloatDType.ofWithBot, hunbot, Expr.storeCell,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, MemCell.of, tileIdx]
  · have hfrEpi := (copyContract_sound R (.cta cta) fr tOut).frame hrunEpi
      (fun hw => hnot (copyContract_writes_subset R (.cta cta) _ _ σ₂ hw))
    rw [hfrEpi, hfrLoop p hp]

private theorem tile1D_disjoint_of_ne {len bN : Nat} {buf : Name} {dt : TileDType}
    (hbN : 0 < bN) {bx₁ bx₂ : Nat} (hne : bx₁ ≠ bx₂) {ln : Fin bN} :
    addr buf (bx₁ * bN + ln.val) ∉
      (SliceSpec1D.mk buf len dt `bx bN |>.tileAt bx₂).cells := by
  intro hm
  obtain ⟨idx, hidx, heq⟩ := List.mem_map.1 (mem_cells.1 hm)
  have hb := mem_indices.1 hidx
  rcases idx with _ | ⟨ln', _ | ⟨_, _⟩⟩ <;> simp [SliceSpec1D.tileAt, Region.extents, inBounds] at hb
  have hoff := congrArg Addr.offset heq
  simp only [SliceSpec1D.tileAt, Region.addrAt, offsetOf, addr, Nat.mul_one, Nat.add_zero] at hoff
  have hdiv := congrArg (· / bN) hoff
  have heqBx : bx₂ = bx₁ := by
    simpa [Nat.mul_comm _ bN, Nat.mul_add_div hbN,
      Nat.div_eq_of_lt hb, Nat.div_eq_of_lt ln.isLt] using hdiv
  exact hne heqBx.symm

/-- Whole-grid AST-driven correctness of `linear_bwd_db` (`dbKernel`) over ANY duplicate-free
covering 1D CTA schedule `sched`, with full global frame preservation outside `"dB"`. -/
theorem linear_bwd_db_grid (R : RoundingModel)
    (gridM gridN blockM blockN : Nat) (d : LinearDType)
    (hbM : 0 < blockM) (hbN : 0 < blockN)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (sched : List Nat)
    (hnd : sched.Nodup)
    (hbound : ∀ bx ∈ sched, bx < gridN)
    (hcov : ∀ bx : Fin gridN, bx.val ∈ sched)
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o) :
    ∃ σFinal,
      runReduceProgramGrid R
        (dbKernel (gridM * blockM) (gridN * blockN) blockM blockN d) sched σ = some σFinal ∧
      (∀ o : Fin (gridN * blockN),
        σFinal.cell (addr `dB o.val) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradB dy o))) ∧
      (∀ (nm : Name) (off : Nat), nm.toString ≠ (`dB).toString →
        σFinal.cell (addr nm off) = σ.cell (addr nm off)) := by
  let p := dbKernel (gridM * blockM) (gridN * blockN) blockM blockN d
  have haux : ∀ (ls : List Nat) (s : DistState),
      ls.Nodup →
      (∀ bx ∈ ls, bx < gridN) →
      LoadedMat `dY d dy s →
      ∃ s', ls.foldl (fun acc bx => acc.bind (runReduceProgramCta R p bx)) (some s) = some s' ∧
        (∀ (bx : Fin gridN) (ln : Fin blockN), bx.val ∈ ls →
          let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
            have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
          s'.cell (addr `dB o.val) =
            Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradB dy o))) ∧
        (∀ q, q.space = .global 0 →
          (∀ c ∈ ls, q ∉ (SliceSpec1D.mk `dB (gridN * blockN) d.toTileDType `bx blockN |>.tileAt c).cells) →
          s'.cell q = s.cell q) := by
    intro ls
    induction ls with
    | nil =>
      intro s _ _ _
      exact ⟨s, rfl, fun _ _ h => False.elim (List.not_mem_nil h), fun _ _ _ => rfl⟩
    | cons hd rest ih =>
      intro s hndL hbdL hDYs
      obtain ⟨hhd_not, hrest_nd⟩ := List.nodup_cons.1 hndL
      let bx0 : Fin gridN := ⟨hd, hbdL hd (List.mem_cons_self ..)⟩
      obtain ⟨s₁, hcta, hwrite, hfr1⟩ := linear_bwd_db_cta_correct R gridM gridN blockM blockN
        d hbM bx0 dy s hDYs hRoundDY
      have hDY1 : LoadedMat `dY d dy s₁ := fun r o => by
        rw [hfr1 _ rfl (fun hm => by
          have hr := region_of_mem_cells hm
          exact (VeriTile.TileLang.DSL.atomicName_toString_ne : (`dY).toString ≠ (`dB).toString)
            (congrArg VeriTile.Triton.Region.name hr))]
        exact hDYs r o
      obtain ⟨s', hrest, hreadR, hfrR⟩ := ih s₁ hrest_nd
        (fun q hq => hbdL q (List.mem_cons_of_mem _ hq)) hDY1
      refine ⟨s', ?_, ?_, fun q hqg hnot => ?_⟩
      · simp only [List.foldl_cons, Option.bind_some]
        rw [hcta]
        exact hrest
      · intro bx ln hmem
        rcases List.mem_cons.1 hmem with heq | hmemR
        · have hbx : bx = bx0 := Fin.ext heq
          subst hbx
          dsimp only
          have hnotR : ∀ c ∈ rest, addr `dB (bx0.val * blockN + ln.val) ∉
              ({ buf := `dB, len := gridN * blockN, dtype := d.toTileDType,
                 idxVar := `bx, idxBlk := blockN : SliceSpec1D }.tileAt c).cells := fun c hc =>
            tile1D_disjoint_of_ne hbN (fun (h : bx0.val = c) =>
              have hhd : hd = c := h
              hhd_not (hhd ▸ hc))
          rw [hfrR _ rfl hnotR]
          exact hwrite ln
        · exact hreadR bx ln hmemR
      · rw [hfrR q hqg (fun c hc => hnot c (List.mem_cons_of_mem _ hc)),
            hfr1 q hqg (hnot hd (List.mem_cons_self ..))]
  obtain ⟨σFinal, hrun, hread, hfr⟩ := haux sched σ hnd hbound hDY
  refine ⟨σFinal, hrun, fun o => ?_, fun nm off hne => ?_⟩
  · let bx : Fin gridN := ⟨o.val / blockN, Nat.div_lt_of_lt_mul (Nat.mul_comm gridN blockN ▸ o.isLt)⟩
    let ln : Fin blockN := ⟨o.val % blockN, Nat.mod_lt _ hbN⟩
    have ho : bx.val * blockN + ln.val = o.val := by
      simpa [bx, ln, Nat.mul_comm] using Nat.div_add_mod o.val blockN
    have hcell := hread bx ln (hcov bx)
    simpa [ho] using hcell
  · exact hfr (addr nm off) rfl (fun c _ hm => hne (congrArg VeriTile.Triton.Region.name (region_of_mem_cells hm)))

/-- Canonical 1D grid corollary for `linear_bwd_db`. -/
theorem linear_bwd_db_grid_canonical (R : RoundingModel)
    (gridM gridN blockM blockN : Nat) (d : LinearDType)
    (hbM : 0 < blockM) (hbN : 0 < blockN)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ)
    (hRoundDY : ∀ r o, R.round d.toFloatDType (dy r o) = dy r o) :
    ∃ σFinal,
      runReduceProgramGrid R
        (dbKernel (gridM * blockM) (gridN * blockN) blockM blockN d) (List.range gridN) σ =
          some σFinal ∧
      (∀ o : Fin (gridN * blockN),
        σFinal.cell (addr `dB o.val) =
          Expr.storeCell R (.global 0) d.toFloatDType .fp32 (some (gradB dy o))) ∧
      (∀ (nm : Name) (off : Nat), nm.toString ≠ (`dB).toString →
        σFinal.cell (addr nm off) = σ.cell (addr nm off)) :=
  linear_bwd_db_grid R gridM gridN blockM blockN d hbM hbN dy (List.range gridN)
    List.nodup_range (fun _ h => List.mem_range.1 h) (fun bx => List.mem_range.2 bx.isLt)
    σ hDY hRoundDY

/-! ## 8. Exact Adjoint and `HasDerivAt` Identities against `Spec.forward` -/

/-- Exact adjoint identity for `gradX`: the directional derivative of the scalar loss
`L(x) = ∑ r, ∑ o, dy r o * forward x w bias r o` along `δx` equals `∑ r, ∑ i, gradX dy w r i * δx r i`. -/
theorem gradX_adjoint {rows inputs outputs : Nat}
    (x δx : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (dy : Matrix rows outputs) (t : ℝ) :
    (∑ r, ∑ o, dy r o * forward (fun r i => x r i + t * δx r i) w bias r o) =
      (∑ r, ∑ o, dy r o * forward x w bias r o) +
        t * (∑ r, ∑ i, gradX dy w r i * δx r i) := by
  have hrow : ∀ r : Fin rows,
      (∑ o, dy r o * forward (fun r i => x r i + t * δx r i) w bias r o) =
        (∑ o, dy r o * forward x w bias r o) + t * (∑ i, gradX dy w r i * δx r i) := by
    intro r
    have hfwd : ∀ o : Fin outputs,
        dy r o * forward (fun r i => x r i + t * δx r i) w bias r o =
          dy r o * forward x w bias r o + t * (∑ k, dy r o * w o k * δx r k) := by
      intro o
      unfold forward
      have hsum : (∑ k, (x r k + t * δx r k) * w o k) =
          (∑ k, x r k * w o k) + t * (∑ k, w o k * δx r k) := by
        simp_rw [add_mul, Finset.sum_add_distrib, Finset.mul_sum]
        congr 1; apply Finset.sum_congr rfl; intro k _; ring
      rw [hsum, mul_add, mul_add, mul_add]
      have hterm : dy r o * (t * ∑ k, w o k * δx r k) = t * ∑ k, dy r o * w o k * δx r k := by
        rw [mul_left_comm, Finset.mul_sum]
        congr 1; apply Finset.sum_congr rfl; intro k _; ring
      rw [hterm]; ring
    simp_rw [hfwd, Finset.sum_add_distrib, ← Finset.mul_sum]
    congr 2
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    simp only [gradX, Finset.sum_mul]
  simp_rw [hrow, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- Exact `HasDerivAt` certificate for `gradX` with respect to `Spec.forward`. -/
theorem forward_hasDerivAt_x {rows inputs outputs : Nat}
    (x δx : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (dy : Matrix rows outputs) :
    HasDerivAt (fun t : ℝ => ∑ r, ∑ o, dy r o * forward (fun r i => x r i + t * δx r i) w bias r o)
      (∑ r, ∑ i, gradX dy w r i * δx r i) 0 := by
  have hfun : (fun t : ℝ => ∑ r, ∑ o, dy r o * forward (fun r i => x r i + t * δx r i) w bias r o) =
      fun t : ℝ => (∑ r, ∑ o, dy r o * forward x w bias r o) +
        t * (∑ r, ∑ i, gradX dy w r i * δx r i) := funext (gradX_adjoint x δx w bias dy)
  rw [hfun]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (∑ r, ∑ i, gradX dy w r i * δx r i)).const_add
    (∑ r, ∑ o, dy r o * forward x w bias r o)

/-- Exact adjoint identity for `gradW`. -/
theorem gradW_adjoint {rows inputs outputs : Nat}
    (x : Matrix rows inputs) (w δw : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (dy : Matrix rows outputs) (t : ℝ) :
    (∑ r, ∑ o, dy r o * forward x (fun o i => w o i + t * δw o i) bias r o) =
      (∑ r, ∑ o, dy r o * forward x w bias r o) +
        t * (∑ o, ∑ i, gradW dy x o i * δw o i) := by
  have hterm : ∀ r o,
      dy r o * forward x (fun o i => w o i + t * δw o i) bias r o =
        dy r o * forward x w bias r o + t * (∑ i, dy r o * x r i * δw o i) := by
    intro r o
    unfold forward
    have hsum : (∑ k, x r k * (w o k + t * δw o k)) =
        (∑ k, x r k * w o k) + t * (∑ k, x r k * δw o k) := by
      simp_rw [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
      congr 1; apply Finset.sum_congr rfl; intro k _; ring
    rw [hsum, mul_add, mul_add, mul_add]
    have hmul : dy r o * (t * ∑ k, x r k * δw o k) = t * ∑ k, dy r o * x r k * δw o k := by
      rw [mul_left_comm, Finset.mul_sum]
      congr 1; apply Finset.sum_congr rfl; intro k _; ring
    rw [hmul]; ring
  simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum]
  congr 2
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro o _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  simp only [gradW, Finset.sum_mul]

/-- Exact `HasDerivAt` certificate for `gradW` with respect to `Spec.forward`. -/
theorem forward_hasDerivAt_w {rows inputs outputs : Nat}
    (x : Matrix rows inputs) (w δw : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (dy : Matrix rows outputs) :
    HasDerivAt (fun t : ℝ => ∑ r, ∑ o, dy r o * forward x (fun o i => w o i + t * δw o i) bias r o)
      (∑ o, ∑ i, gradW dy x o i * δw o i) 0 := by
  have hfun : (fun t : ℝ => ∑ r, ∑ o, dy r o * forward x (fun o i => w o i + t * δw o i) bias r o) =
      fun t : ℝ => (∑ r, ∑ o, dy r o * forward x w bias r o) +
        t * (∑ o, ∑ i, gradW dy x o i * δw o i) := funext (gradW_adjoint x w δw bias dy)
  rw [hfun]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (∑ o, ∑ i, gradW dy x o i * δw o i)).const_add
    (∑ r, ∑ o, dy r o * forward x w bias r o)

/-- Exact adjoint identity for `gradB`. -/
theorem gradB_adjoint {rows inputs outputs : Nat}
    (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (b δb : Fin outputs → ℝ) (dy : Matrix rows outputs) (t : ℝ) :
    (∑ r, ∑ o, dy r o * forward x w (some (fun o => b o + t * δb o)) r o) =
      (∑ r, ∑ o, dy r o * forward x w (some b) r o) +
        t * (∑ o, gradB dy o * δb o) := by
  have hterm : ∀ r o,
      dy r o * forward x w (some (fun o => b o + t * δb o)) r o =
        dy r o * forward x w (some b) r o + t * (dy r o * δb o) := by
    intro r o
    unfold forward
    simp only [Option.map_some, Option.getD_some]
    ring
  simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum]
  congr 2
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro o _
  simp only [gradB, Finset.sum_mul]

/-- Exact `HasDerivAt` certificate for `gradB` with respect to `Spec.forward`. -/
theorem forward_hasDerivAt_bias {rows inputs outputs : Nat}
    (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (b δb : Fin outputs → ℝ) (dy : Matrix rows outputs) :
    HasDerivAt (fun t : ℝ => ∑ r, ∑ o, dy r o * forward x w (some (fun o => b o + t * δb o)) r o)
      (∑ o, gradB dy o * δb o) 0 := by
  have hfun : (fun t : ℝ => ∑ r, ∑ o, dy r o * forward x w (some (fun o => b o + t * δb o)) r o) =
      fun t : ℝ => (∑ r, ∑ o, dy r o * forward x w (some b) r o) +
        t * (∑ o, gradB dy o * δb o) := funext (gradB_adjoint x w b δb dy)
  rw [hfun]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (∑ o, gradB dy o * δb o)).const_add
    (∑ r, ∑ o, dy r o * forward x w (some b) r o)

/-! ## 9. Required Negative Controls (Wrong Transpose Flag + Live AST Mutations + Support) -/

/-- `GemmTileConfig` extracted from `expectedDxPlan ... true` when `blockN = blockK` (square tiles). -/
def dxWrongTransGemmCfg (gridM gridN gridK blockM blockS : Nat) (d : LinearDType)
    (bx by_ : Nat) : GemmTileConfig where
  cta := ⟨0, [bx, by_]⟩
  blockM := blockM
  blockN := blockS
  blockK := blockS
  inputDType := d.toTileDType
  accumDType := .fp32
  transA := false
  transB := true
  tileA := fun kt =>
    (SliceSpec2D.mk `dY (gridM * blockM) (gridN * blockS) d.toTileDType `by blockM `ko blockS).tileAt by_ kt
  tileB := fun kt =>
    (SliceSpec2D.mk `W (gridN * blockS) (gridK * blockS) d.toTileDType `ko blockS `bx blockS).tileAt kt bx
  accumName := ⟨(`C_local).toString⟩
  tileC :=
    (SliceSpec2D.mk `dX (gridM * blockM) (gridK * blockS) d.toTileDType `by blockM `bx blockS).tileAt by_ bx
  tileA_global := fun _ => rfl
  tileB_global := fun _ => rfl
  tileC_global := rfl

private theorem expectedDxWrongTransPlan_toGemmTileConfig
    (gridM gridN gridK blockM blockS numStages : Nat) (d : LinearDType) (bx by_ : Nat) :
    (expectedDxPlan (gridM * blockM) (gridN * blockS) (gridK * blockS)
      blockM blockS blockS numStages d true).toGemmTileConfig? bx by_ =
      some (dxWrongTransGemmCfg gridM gridN gridK blockM blockS d bx by_) := by
  simp only [CompiledGemmKernel.toGemmTileConfig?, expectedDxPlan, dxWrongTransGemmCfg,
    CompiledGemmKernel.evalCoord, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte,
    show (`by == `bx) = false by decide, show (`ko == `bx) = false by decide,
    show (`ko == `by) = false by decide, Bool.and_self]

/-- Tile-transposed value computed by `linear_bwd_dx_wrong_trans` (`transpose_B = True`) on
square `blockS × blockS` tiles: every `blockS × blockS` block of `W` is transposed! -/
def dxWrongTransValue {gridM gridN gridK blockM blockS : Nat}
    (dy : Matrix (gridM * blockM) (gridN * blockS))
    (w : Matrix (gridN * blockS) (gridK * blockS))
    (bx : Fin gridK) (by_ : Fin gridM) (lm : Fin blockM) (lk : Fin blockS) : ℝ :=
  ∑ kt : Fin gridN, ∑ ln : Fin blockS,
    dy ⟨by_.val * blockM + lm.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
       ⟨kt.val * blockS + ln.val, by
        have h1 : (kt.val + 1) * blockS ≤ gridN * blockS := Nat.mul_le_mul_right blockS kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩ *
    w ⟨kt.val * blockS + lk.val, by
        have h1 : (kt.val + 1) * blockS ≤ gridN * blockS := Nat.mul_le_mul_right blockS kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      ⟨bx.val * blockS + ln.val, by
        have h1 : (bx.val + 1) * blockS ≤ gridK * blockS := Nat.mul_le_mul_right blockS bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩

/-- Required Negative Control 1a (square tiles `blockN = blockK = blockS`): executing the
quoted `dxWrongTransKernel` (`transpose_B = True`) through the exact same AST-driven executor
succeeds and writes `dxWrongTransValue`, which strictly disagrees with `Spec.gradX` whenever
`dxWrongTransValue ≠ gradX`. -/
theorem negative_dx_wrong_trans_cta_disagrees
    (gridM gridN gridK blockM blockS numStages : Nat) (d : LinearDType)
    (hgridK : 0 < gridK) (hbS : 0 < blockS)
    (bx : Fin gridK) (by_ : Fin gridM) (lm : Fin blockM) (lk : Fin blockS)
    (dy : Matrix (gridM * blockM) (gridN * blockS))
    (w : Matrix (gridN * blockS) (gridK * blockS))
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ) (hW : LoadedMat `W d w σ)
    (hne :
      let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      let i : Fin (gridK * blockS) := ⟨bx.val * blockS + lk.val, by
        have h1 : (bx.val + 1) * blockS ≤ gridK * blockS := Nat.mul_le_mul_right blockS bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      dxWrongTransValue dy w bx by_ lm lk ≠ gradX dy w r i) :
    let r : Fin (gridM * blockM) := ⟨by_.val * blockM + lm.val, by
      have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    let i : Fin (gridK * blockS) := ⟨bx.val * blockS + lk.val, by
      have h1 : (bx.val + 1) * blockS ≤ gridK * blockS := Nat.mul_le_mul_right blockS bx.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    ∃ σ',
      runGemmProgramCta .triv
        (dxWrongTransKernel (gridM * blockM) (gridN * blockS) (gridK * blockS)
          blockM blockS blockS numStages d) bx.val by_.val σ = some σ' ∧
      σ'.cell (addr `dX (r.val * (gridK * blockS) + i.val)) =
        cellOf d (dxWrongTransValue dy w bx by_ lm lk) ∧
      σ'.cell (addr `dX (r.val * (gridK * blockS) + i.val)) ≠ cellOf d (gradX dy w r i) := by
  let cfg := dxWrongTransGemmCfg gridM gridN gridK blockM blockS d bx.val by_.val
  have hrunEq : runGemmProgramCta .triv
      (dxWrongTransKernel (gridM * blockM) (gridN * blockS) (gridK * blockS)
        blockM blockS blockS numStages d) bx.val by_.val σ =
      cfg.runPipelinedKernel .triv supportConservative gridN numStages σ := by
    unfold runGemmProgramCta
    rw [compile_dxWrongTransKernel_eq]
    dsimp only [runCompiledGemmCta]
    rw [expectedDxWrongTransPlan_toGemmTileConfig]
    simp only [expectedDxPlan, ceildiv_mul_eq gridN blockS hbS, cfg]
  let aVal : Fin gridN → Fin blockM → Fin blockS → ℝ := fun kt lm' ln' =>
    dy ⟨by_.val * blockM + lm'.val, by
        have h1 : (by_.val + 1) * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
       ⟨kt.val * blockS + ln'.val, by
        have h1 : (kt.val + 1) * blockS ≤ gridN * blockS := Nat.mul_le_mul_right blockS kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
  let bVal : Fin gridN → Fin blockS → Fin blockS → ℝ := fun kt ln' lk' =>
    w ⟨kt.val * blockS + lk'.val, by
        have h1 : (kt.val + 1) * blockS ≤ gridN * blockS := Nat.mul_le_mul_right blockS kt.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      ⟨bx.val * blockS + ln'.val, by
        have h1 : (bx.val + 1) * blockS ≤ gridK * blockS := Nat.mul_le_mul_right blockS bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
  obtain ⟨σ', hrun, hread, _⟩ := gemmTileConfig_pipelined_correct cfg .triv d gridN numStages
    (gridK * blockS) rfl rfl rfl rfl (Nat.le_mul_of_pos_left blockS hgridK) rfl rfl
    (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
    aVal bVal σ
    (fun kt lm' ln' => by
      have h := hDY (tileIdx by_ lm') (tileIdx kt ln')
      have hoff : (by_.val * blockM + lm'.val) * (gridN * blockS) + (kt.val * blockS + ln'.val) =
          by_.val * blockM * (gridN * blockS) + kt.val * blockS +
            (lm'.val * (gridN * blockS) + ln'.val) := by rw [Nat.add_mul]; omega
      simpa [cfg, dxWrongTransGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr,
        hoff, aVal, tileIdx] using h)
    (fun kt ln' lk' => by
      have h := hW (tileIdx kt lk') (tileIdx bx ln')
      have hoff : (kt.val * blockS + lk'.val) * (gridK * blockS) + (bx.val * blockS + ln'.val) =
          kt.val * blockS * (gridK * blockS) + bx.val * blockS +
            (lk'.val * (gridK * blockS) + ln'.val) := by rw [Nat.add_mul]; omega
      simpa [cfg, dxWrongTransGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr,
        hoff, bVal, tileIdx] using h)
    (fun _ _ _ => rfl) (fun _ _ _ => rfl)
  have haddr : cfg.tileC.addrAt [lm.val, lk.val] =
      addr `dX ((by_.val * blockM + lm.val) * (gridK * blockS) + (bx.val * blockS + lk.val)) := by
    simp only [cfg, dxWrongTransGemmCfg, SliceSpec2D.tileAt, Region.addrAt, offsetOf, addr,
      Nat.mul_one, Nat.add_zero]
    congr 1; rw [Nat.add_mul]; omega
  have hval : σ'.cell (addr `dX ((by_.val * blockM + lm.val) * (gridK * blockS) +
      (bx.val * blockS + lk.val))) = cellOf d (dxWrongTransValue dy w bx by_ lm lk) := by
    rw [← haddr, hread lm lk, storeCell_triv_eq_cellOf]
    rfl
  refine ⟨σ', by rw [hrunEq]; exact hrun, hval, ?_⟩
  rw [hval]
  intro heq
  apply hne
  have hrv := congrArg realValue heq
  simp only [cellOf_realValue] at hrv
  exact Option.some.inj hrv

private theorem foldl_none_preserved (ls : List Nat) (f : Option DistState → Nat → Option DistState)
    (hf : ∀ k, f none k = none) : ls.foldl f none = none := by
  induction ls with
  | nil => rfl
  | cons a as ih => simp [List.foldl_cons, hf a, ih]

/-- Required Negative Control 1b (non-square tiles `blockN ≠ blockK`): executing the quoted
`dxWrongTransKernel` (`transpose_B = True`) fails `gemmDims? = none` (`runGemmProgramCta = none`)
for every `0 < gridN`. -/
theorem negative_dx_wrong_trans_nonsquare_fails (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hgridN : 0 < gridN) (hbN : 0 < blockN) (hne : blockN ≠ blockK)
    (bx by_ : Nat) (σ : DistState) :
    runGemmProgramCta R
      (dxWrongTransKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
        blockM blockN blockK numStages d) bx by_ σ = none := by
  unfold runGemmProgramCta
  rw [compile_dxWrongTransKernel_eq]
  dsimp only [runCompiledGemmCta]
  have hnone : (expectedDxPlan (gridM * blockM) (gridN * blockN) (gridK * blockK)
      blockM blockN blockK numStages d true).toGemmTileConfig? bx by_ = none := by
    simp only [CompiledGemmKernel.toGemmTileConfig?, expectedDxPlan, Bool.false_eq_true, ↓reduceIte]
    have hneq : ([blockN, blockK] == [blockK, blockN]) = false := by
      cases h : ([blockN, blockK] == [blockK, blockN]) with
      | false => rfl
      | true =>
        have hlist := beq_iff_eq.1 h
        exact absurd (List.cons.inj hlist).1 hne
    simp [hneq]
  rw [hnone]
  simp only [expectedDxPlan, ceildiv_mul_eq gridN blockN hbN]
  cases gridN with
  | zero => omega
  | succ gn =>
    have hgemm_none : ∀ (acc : Option DistState),
        runContractOpt (gemmContract supportConservative (.cta ⟨0, [bx, by_]⟩)
          { base := sharedAddr ⟨0, [bx, by_]⟩ `A_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType }
          { base := sharedAddr ⟨0, [bx, by_]⟩ `B_shared 0, axes := denseAxes [blockN, blockK], dtype := d.toTileDType }
          { base := fragAddr ⟨0, [bx, by_]⟩ `C_local 0, axes := denseAxes [blockM, blockK], dtype := .fp32 }
          ({ base := sharedAddr ⟨0, [bx, by_]⟩ `A_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType } : Expr.Region).extents
          ({ base := sharedAddr ⟨0, [bx, by_]⟩ `B_shared 0, axes := denseAxes [blockN, blockK], dtype := d.toTileDType } : Expr.Region).extents
          ({ base := fragAddr ⟨0, [bx, by_]⟩ `C_local 0, axes := denseAxes [blockM, blockK], dtype := .fp32 } : Expr.Region).extents
          false true false) acc = none := by
      intro acc
      cases acc with
      | none => rfl
      | some s =>
        simp only [runContractOpt, Option.bind_some]
        apply Contract.run_eq_none_of_not_pre
        intro hpre
        have hdim : (gemmDims?
          { base := sharedAddr ⟨0, [bx, by_]⟩ `A_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType }
          { base := sharedAddr ⟨0, [bx, by_]⟩ `B_shared 0, axes := denseAxes [blockN, blockK], dtype := d.toTileDType }
          { base := fragAddr ⟨0, [bx, by_]⟩ `C_local 0, axes := denseAxes [blockM, blockK], dtype := .fp32 }
          false true).isSome = false := by
          simp [gemmDims?, Region.extents, denseAxes, hne]
        simp [gemmContract, Contract.update, gemmAdmits, hdim] at hpre
    rw [List.range_succ_eq_map, List.foldl_cons, hgemm_none]
    rw [foldl_none_preserved ((List.range gn).map Nat.succ) _ (fun _ => rfl)]
    rfl

/-- Negative Control 2: live AST mutation `dwNoTransKernel` (dropping `transpose_A = True` from
`dwKernel`) fails `gemmDims? = none` whenever `blockM ≠ blockN`. -/
theorem negative_dw_no_trans_nonsquare_fails (R : RoundingModel)
    (gridM gridN gridK blockM blockN blockK numStages : Nat) (d : LinearDType)
    (hgridM : 0 < gridM) (hbM : 0 < blockM) (hne : blockM ≠ blockN)
    (bx by_ : Nat) (σ : DistState) :
    runGemmProgramCta R
      (dwNoTransKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
        blockM blockN blockK numStages d) bx by_ σ = none := by
  unfold runGemmProgramCta
  rw [compile_dwNoTransKernel_eq]
  dsimp only [runCompiledGemmCta]
  have hnone : (expectedDwPlan (gridM * blockM) (gridN * blockN) (gridK * blockK)
      blockM blockN blockK numStages d false).toGemmTileConfig? bx by_ = none := by
    simp only [CompiledGemmKernel.toGemmTileConfig?, expectedDwPlan, Bool.false_eq_true, ↓reduceIte]
    have hneq : ([blockM, blockN] == [blockN, blockM]) = false := by
      cases h : ([blockM, blockN] == [blockN, blockM]) with
      | false => rfl
      | true => exact absurd (List.cons.inj (beq_iff_eq.1 h)).1 hne
    simp [hneq]
  rw [hnone]
  simp only [expectedDwPlan, ceildiv_mul_eq gridM blockM hbM]
  cases gridM with
  | zero => omega
  | succ gm =>
    have hgemm_none : ∀ (acc : Option DistState),
        runContractOpt (gemmContract supportConservative (.cta ⟨0, [bx, by_]⟩)
          { base := sharedAddr ⟨0, [bx, by_]⟩ `A_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType }
          { base := sharedAddr ⟨0, [bx, by_]⟩ `B_shared 0, axes := denseAxes [blockM, blockK], dtype := d.toTileDType }
          { base := fragAddr ⟨0, [bx, by_]⟩ `C_local 0, axes := denseAxes [blockN, blockK], dtype := .fp32 }
          ({ base := sharedAddr ⟨0, [bx, by_]⟩ `A_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType } : Expr.Region).extents
          ({ base := sharedAddr ⟨0, [bx, by_]⟩ `B_shared 0, axes := denseAxes [blockM, blockK], dtype := d.toTileDType } : Expr.Region).extents
          ({ base := fragAddr ⟨0, [bx, by_]⟩ `C_local 0, axes := denseAxes [blockN, blockK], dtype := .fp32 } : Expr.Region).extents
          false false false) acc = none := by
      intro acc
      cases acc with
      | none => rfl
      | some s =>
        simp only [runContractOpt, Option.bind_some]
        apply Contract.run_eq_none_of_not_pre
        intro hpre
        have hdim : (gemmDims?
          { base := sharedAddr ⟨0, [bx, by_]⟩ `A_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType }
          { base := sharedAddr ⟨0, [bx, by_]⟩ `B_shared 0, axes := denseAxes [blockM, blockK], dtype := d.toTileDType }
          { base := fragAddr ⟨0, [bx, by_]⟩ `C_local 0, axes := denseAxes [blockN, blockK], dtype := .fp32 }
          false false).isSome = false := by
          simp [gemmDims?, Region.extents, denseAxes, hne]
        simp [gemmContract, Contract.update, gemmAdmits, hdim] at hpre
    rw [List.range_succ_eq_map, List.foldl_cons, hgemm_none]
    rw [foldl_none_preserved ((List.range gm).map Nat.succ) _ (fun _ => rfl)]
    rfl

/-- Negative Control 3: live AST mutation `dbClearTrueKernel` (`clear = True` on `T.reduce_sum`)
overwrites `db_local` on each `M`-tile and retains only the LAST tile `km = gridM - 1`,
disagreeing with `Spec.gradB` whenever earlier tiles have a nonzero sum. -/
theorem negative_db_clear_true_disagrees
    (gridM gridN blockM blockN : Nat) (d : LinearDType)
    (hgridM : 0 < gridM) (hbM : 0 < blockM)
    (bx : Fin gridN) (ln : Fin blockN)
    (dy : Matrix (gridM * blockM) (gridN * blockN))
    (σ : DistState)
    (hDY : LoadedMat `dY d dy σ)
    (hne :
      let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
        have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
      (∑ lm : Fin blockM,
        dy ⟨(gridM - 1) * blockM + lm.val, by
            have h1 : gridM * blockM = (gridM - 1) * blockM + blockM := by
              cases gridM with | zero => omega | succ g => rw [Nat.add_mul, Nat.one_mul]; rfl
            omega⟩ o) ≠ gradB dy o) :
    let o : Fin (gridN * blockN) := ⟨bx.val * blockN + ln.val, by
      have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩
    ∃ σ',
      runReduceProgramCta .triv
        (dbClearTrueKernel (gridM * blockM) (gridN * blockN) blockM blockN d) bx.val σ =
          some σ' ∧
      σ'.cell (addr `dB o.val) ≠ cellOf d (gradB dy o) := by
  let cta : Cta := ⟨0, [bx.val]⟩
  let sh : Expr.Region := { base := sharedAddr cta `dY_shared 0, axes := denseAxes [blockM, blockN], dtype := d.toTileDType }
  let fr : Expr.Region := { base := fragAddr cta `db_local 0, axes := denseAxes [blockN], dtype := .fp32 }
  let tOut := (SliceSpec1D.mk `dB (gridN * blockN) d.toTileDType `bx blockN).tileAt bx.val
  unfold runReduceProgramCta
  rw [compile_dbClearTrueKernel_eq]
  dsimp only [runCompiledReduceCta]
  simp only [expectedDbPlan, ceildiv_mul_eq gridM blockM hbM,
    show (`km == `bx) = false by decide, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte]
  have hpreClr : FillOk (.cta cta) fr (MemCell.of fr.dtype (BlockState.defaultCarrier fr.dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [fr, fragAddr, Accessible, Agent.within, Agent.cta?]
  have hclrRun : (clearContract (.cta cta) fr).run σ =
      some (overlay σ fr.cells (fun _ => MemCell.of fr.dtype (BlockState.defaultCarrier fr.dtype))) := by
    simp only [clearContract, fillContract, writeContract, Contract.run, hpreClr, ↓reduceIte]
  set σ₁ := overlay σ fr.cells (fun _ => MemCell.of fr.dtype (BlockState.defaultCarrier fr.dtype))
  have hC0 : ∀ ln' : Fin blockN, σ₁.cell (fr.addrAt [ln'.val]) = ⟨.fp32, some 0⟩ := fun ln' => by
    have hm : fr.addrAt [ln'.val] ∈ fr.cells :=
      mem_cells.2 (List.mem_map.2 ⟨[ln'.val],
        mem_indices.2 (by simp [fr, Region.extents, denseAxes, inBounds, ln'.isLt]), rfl⟩)
    rw [clearContract_read (.cta cta) hclrRun hm]
    rfl
  have hfrClr : ∀ p, p.space = .global 0 → σ₁.cell p = σ.cell p := fun p hp =>
    (clearContract_sound (.cta cta) fr).frame hclrRun (fun hm => by
      have hs := Region.space_of_mem_cells (by simpa [clearContract, fillContract, writeContract] using hm)
      simp [fr, fragAddr, hp] at hs)
  let stepFn : Option DistState → Nat → Option DistState := fun acc kt =>
    let tIn := (SliceSpec2D.mk `dY (gridM * blockM) (gridN * blockN) d.toTileDType `km blockM `bx blockN).tileAt kt bx.val
    runContractOpt (reduceContract .sum (.cta cta) sh fr 0 true)
      (runContractOpt (copyContract .triv (.cta cta) tIn sh) acc)
  have hloop : ∀ (t : Nat) (ht : t ≤ gridM),
      ∃ σt, ∃ acc : Fin blockN → ℝ,
        (List.range t).foldl stepFn (some σ₁) = some σt ∧
        (∀ ln' : Fin blockN, σt.cell (fr.addrAt [ln'.val]) = ⟨.fp32, some (acc ln')⟩) ∧
        (∀ (htp : 0 < t) (ln' : Fin blockN),
          acc ln' = ∑ lm : Fin blockM,
            dy ⟨(t - 1) * blockM + lm.val, by
                have h1 : t * blockM = (t - 1) * blockM + blockM := by
                  cases t with | zero => omega | succ g => rw [Nat.add_mul, Nat.one_mul]; rfl
                have h2 : t * blockM ≤ gridM * blockM := Nat.mul_le_mul_right blockM ht
                omega⟩
               ⟨bx.val * blockN + ln'.val, by
                have h1 : (bx.val + 1) * blockN ≤ gridN * blockN := Nat.mul_le_mul_right blockN bx.isLt
                rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩) ∧
        (∀ p, p.space = .global 0 → σt.cell p = σ.cell p) := by
    intro t
    induction t with
    | zero =>
      intro _
      exact ⟨σ₁, fun _ => 0, rfl, hC0, fun h => by omega, hfrClr⟩
    | succ k ih =>
      intro hk
      obtain ⟨σk, accK, hrunK, hCk, _, hfrK⟩ := ih (by omega)
      have hDYk : LoadedMat `dY d dy σk := fun r o => by rw [hfrK _ rfl]; exact hDY r o
      obtain ⟨σk1, hstep, hCk1, hfrS⟩ := db_serial_step .triv gridM gridN blockM blockN d true hbM
        bx ⟨k, hk⟩ dy accK σk hDYk (fun _ _ => rfl) hCk
      refine ⟨σk1, fun ln' => ∑ lm : Fin blockM,
          dy (tileIdx ⟨k, hk⟩ lm) (tileIdx bx ln'), ?_, fun ln' => ?_,
          fun _ ln' => by apply Finset.sum_congr rfl; intro lm _; rfl,
          fun p hp => (hfrS p hp).trans (hfrK p hp)⟩
      · rw [List.range_succ, List.foldl_append, hrunK]; exact hstep
      · simpa [tileIdx] using hCk1 ln'
  obtain ⟨σ₂, accFinal, hloopRun, hAccFinal, hLast, _⟩ := hloop gridM (Nat.le_refl gridM)
  have hepi_adm : copyAdmits (.cta cta) fr tOut = true :=
    copyAdmits_diff_space_of_nodup
      (by simp [fr, fragAddr, copySpace])
      (by simp [tOut, SliceSpec1D.tileAt, addr, copySpace, cta])
      (by simp [fr, fragAddr, tOut, SliceSpec1D.tileAt, addr])
      (linearDType_copyDTypes_fp32_to d _ _ rfl rfl rfl rfl)
      (by simp [fr, tOut, SliceSpec1D.tileAt, Region.extents, denseAxes])
      (rank1_copyIndices_nodup rfl)
  obtain ⟨σ₃, hrunEpi⟩ := Option.isSome_iff_exists.1 <|
    (copyContract_run_isSome .triv (.cta cta) fr tOut σ₂).trans hepi_adm
  refine ⟨σ₃, ?_, ?_⟩
  · change runContractOpt (copyContract .triv (.cta cta) fr tOut)
      ((List.range gridM).foldl stepFn ((clearContract (.cta cta) fr).run σ)) = some σ₃
    rw [hclrRun, hloopRun]
    exact hrunEpi
  · have hselF : fr.select ([ln.val].map fun i => .point (Int.ofNat i)) =
        .ok { fr with base := fr.addrAt [ln.val], axes := [] } :=
      (select_points (v := fr) (idx := [ln.val])).2
        ⟨by simp [fr, Region.extents, denseAxes, inBounds, ln.isLt], rfl⟩
    have hselT : tOut.select ([ln.val].map fun i => .point (Int.ofNat i)) =
        .ok { tOut with base := tOut.addrAt [ln.val], axes := [] } :=
      (select_points (v := tOut) (idx := [ln.val])).2
        ⟨by simp [tOut, SliceSpec1D.tileAt, Region.extents, inBounds, ln.isLt], rfl⟩
    have hrd := copyContract_read_store .triv (.cta cta) (sf := .fp32) (df := d.toFloatDType)
      (by simp [fr, floatDType?]) (linearDType_floatDType? d)
      (by simp [tOut, SliceSpec1D.tileAt, addr, isFragment])
      hrunEpi hselF hselT
    have haddr : tOut.addrAt [ln.val] = addr `dB (bx.val * blockN + ln.val) := by
      simp [tOut, SliceSpec1D.tileAt, Region.addrAt, offsetOf, addr]
    rw [← haddr, hrd, hAccFinal ln, hLast hgridM ln]
    intro heq
    apply hne
    have hrv := congrArg realValue heq
    cases d <;> (
      simp only [floatCell, readFloat, MemCell.readAs, FloatDType.ofWithBot,
        LinearDType.toFloatDType, FloatDType.toTileDType,
        cellOf, realValue, MemCell.of] at hrv
      exact Option.some.inj hrv)

/-- Negative Control 4: `supportConservative` rejects `rs` (`A` in fragment, `B` in shared) with
`transpose_A = true` (`gemmContract.run = none`), proving why `linear_bwd_dw` (`dW = dY^T @ X`)
must use `ss` (`A_shared`, `B_shared`). -/
theorem negative_dw_rs_transA_rejected (cta : Cta) (A B C : Expr.Region)
    (allocA allocB allocC : List Nat) (transB clearAccum : Bool)
    (hA : A.base.space = .fragment cta) (hB : B.base.space = .shared cta) (σ : DistState) :
    supportConservative A B C true transB = false ∧
    (gemmContract supportConservative (.cta cta) A B C allocA allocB allocC
      true transB clearAccum).run σ = none := by
  have hs : supportConservative A B C true transB = false := by
    simp [supportConservative, hA, hB, sharedSpace, fragmentSpace]
  exact ⟨hs, gemmContract_unsupported_fails (.cta cta) allocA allocB allocC clearAccum hs σ⟩

/-- Negative Control 5: enabling `TL_ENABLE_FAST_MATH: True` causes both `runGemmProgramCta`
and `runReduceProgramCta` to reject immediately (`none`). -/
theorem negative_fastMath_gemm_fails (R : RoundingModel) (p : Program)
    (h : p.fastMath ≠ some false) (bx by_ : Nat) (σ : DistState) :
    runGemmProgramCta R p bx by_ σ = none := by
  unfold runGemmProgramCta
  have hrej := compileGemmProgram_rejects_fastMath p h
  cases hc : compileGemmProgram p with
  | error _ => rfl
  | ok _ => simp [hc, Except.isOk, Except.toBool] at hrej

theorem negative_fastMath_reduce_fails (R : RoundingModel) (p : Program)
    (h : p.fastMath ≠ some false) (bx : Nat) (σ : DistState) :
    runReduceProgramCta R p bx σ = none := by
  unfold runReduceProgramCta
  have hrej := compileReduceProgram_rejects_fastMath p h
  cases hc : compileReduceProgram p with
  | error _ => rfl
  | ok _ => simp [hc, Except.isOk, Except.toBool] at hrej

/-! ## 10. Axiom and trust-assumption audits -/

#axiomsClean dx_cta_pipelined_eq_serial
#axiomsClean linear_bwd_dx_cta_correct
#axiomsClean linear_bwd_dx_grid
#axiomsClean linear_bwd_dx_grid_canonical
#axiomsClean dw_cta_pipelined_eq_serial
#axiomsClean linear_bwd_dw_cta_correct
#axiomsClean linear_bwd_dw_grid
#axiomsClean linear_bwd_dw_grid_canonical
#axiomsClean linear_bwd_db_cta_correct
#axiomsClean linear_bwd_db_grid
#axiomsClean linear_bwd_db_grid_canonical
#axiomsClean gradX_adjoint
#axiomsClean forward_hasDerivAt_x
#axiomsClean gradW_adjoint
#axiomsClean forward_hasDerivAt_w
#axiomsClean gradB_adjoint
#axiomsClean forward_hasDerivAt_bias
#axiomsClean negative_dx_wrong_trans_cta_disagrees
#axiomsClean negative_dx_wrong_trans_nonsquare_fails
#axiomsClean negative_dw_no_trans_nonsquare_fails
#axiomsClean negative_db_clear_true_disagrees
#axiomsClean negative_dw_rs_transA_rejected
#axiomsClean negative_fastMath_gemm_fails
#axiomsClean negative_fastMath_reduce_fails

#print_trust_assumptions linear_bwd_dx_grid
#print_trust_assumptions linear_bwd_dw_grid
#print_trust_assumptions linear_bwd_db_grid
#print_trust_assumptions negative_dx_wrong_trans_cta_disagrees
#print_trust_assumptions negative_dx_wrong_trans_nonsquare_fails
#print_trust_assumptions negative_dw_no_trans_nonsquare_fails
#print_trust_assumptions negative_db_clear_true_disagrees

end
end VeriTile.Bench.NanoGPT.Linear.TileLang.Backward
