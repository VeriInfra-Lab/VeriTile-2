import bench.nanogpt.layernorm.tilelang.Kernels
import bench.nanogpt.layernorm.triton.Backward
import VeriTile.TileLang.Exec.Bridge
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Parallel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Real-semantics correctness of the five TileLang LayerNorm kernels in `Kernels.lean`
(K-N.5, #202) against the shared nanoGPT LayerNorm specification in
`bench/nanogpt/layernorm/triton/Backward.lean`:

- **Forward (with and without bias):** `forward_cta`, `forward_grid`,
  `forward_grid_canonical`, and signed A5.7 `forward_parallel_perm`.
  Saves per-row `Mean` and `Rstd` and writes `Y[r, j] = affine (x r) w bias j`.
- **Backward input gradient (`dx`):** `backwardX_cta`, `backwardX_grid`,
  `backwardX_grid_hasDerivAt`, and signed A5.7 `backwardX_parallel_perm`.
- **Backward affine gradients (`dgamma`, optional `dbeta`):** `backwardAffine_cta`,
  `backwardAffine_grid`, `backwardAffine_grid_hasDerivAt`, and signed A5.7
  `backwardAffine_parallel_perm`.
- **End-to-end composed Forward → Backward:** `forward_then_backward_grid` under
  `RoundingModel.triv`.
- **Negative controls:** `negative_drop_mean_in_dx`, `negative_stale_rstd_fails`,
  and `negative_bessel_variance_fails`.

The five kernels use the shared `Program.execCta` with conservative GEMM support.
Every `T.copy` executes through the signed A5.2 contract (`Ops.copyContract`), every
`T.reduce_sum` executes through the signed A5.5 contract (via `Ops.libraryAt`),
every `T.Parallel` loop executes its actual AST statements via A3.4-f `Expr.step` and
discharges the signed A5.7 non-interference/permutation theorem (`Parallel.Obligation` +
`Parallel.runAll_perm`), and every scalar statement executes via `Expr.step`.

Every buffer-name inequality `(`A).toString ≠ (`B).toString` is discharged in-kernel
(no `#guard`-only premises, standard axioms `[propext, Quot.sound, Classical.choice]` only).
Claim boundary: real-number arithmetic with rounding abstracted at global store via
`RoundingModel R`; no IEEE-754 rounding error bound or GPU execution is claimed here. -/
namespace VeriTile.Bench.NanoGPT.LayerNorm.Tile

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.LayerNorm

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

/-! ## 1. Addresses and in-kernel region-name separation -/

/-- Global memory address for buffer `name` at offset `off` on rank 0. -/
def addr (name : Name) (off : Nat := 0) : Addr :=
  ⟨.global 0, ⟨name.toString⟩, off⟩

/-- CTA-private fragment address for buffer `name` at offset `off`. -/
def fragAddr (cta : Cta) (name : Name) (off : Nat := 0) : Addr :=
  ⟨.fragment cta, ⟨name.toString⟩, off⟩

private theorem toStringWithSep_str_cases (sep : String) (esc : Bool) (s : String)
    (tok : String → Bool) :
    Lean.Name.toStringWithSep sep esc (Lean.Name.str .anonymous s) tok = s ∨
      Lean.Name.toStringWithSep sep esc (Lean.Name.str .anonymous s) tok =
        Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString := by
  cases esc
  · left; rfl
  · change (Lean.Name.escapePart s (tok s)).getD s = s ∨
        (Lean.Name.escapePart s (tok s)).getD s =
          Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString
    unfold Lean.Name.escapePart
    split
    · split
      · exact Or.inl rfl
      · split
        · exact Or.inl rfl
        · exact Or.inr rfl
    · exact Or.inr rfl

private theorem simpleName_toString (s : String) :
    (Lean.Name.str .anonymous s).toString = s ∨
      (Lean.Name.str .anonymous s).toString =
        Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString :=
  toStringWithSep_str_cases "." _ s (fun _ => false)

theorem name_toString_ne {s₁ s₂ : String}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
          Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString := by
  rcases simpleName_toString s₁ with hs₁ | hs₁ <;>
  rcases simpleName_toString s₂ with hs₂ | hs₂ <;>
  rw [hs₁, hs₂]
  · exact h1
  · exact h2
  · exact h3
  · exact h4

local macro "name_ne" : tactic =>
  `(tactic| exact name_toString_ne (by decide) (by decide) (by decide) (by decide))

theorem addr_ne_of_region {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : addr a i ≠ addr b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

theorem addr_ne_of_offset {a : Name} {i j : Nat}
    (h : i ≠ j) : addr a i ≠ addr a j :=
  fun heq => h (congrArg Addr.offset heq)

private theorem fragAddr_ne_of_region {cta : Cta} {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : fragAddr cta a i ≠ fragAddr cta b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

private theorem fragAddr_ne_of_offset {cta : Cta} {a : Name} {i j : Nat}
    (h : i ≠ j) : fragAddr cta a i ≠ fragAddr cta a j :=
  fun heq => h (congrArg Addr.offset heq)

private theorem global_ne_frag {cta : Cta} {a b : Name} {i j : Nat} :
    addr a i ≠ fragAddr cta b j := by
  intro heq
  have hs := congrArg Addr.space heq
  cases hs

private theorem frag_ne_global {cta : Cta} {a b : Name} {i j : Nat} :
    fragAddr cta a i ≠ addr b j :=
  global_ne_frag.symm

@[simp] private theorem putCell_cell_eq (σ : DistState) (p : Addr) (c : MemCell) :
    (σ.putCell p c).cell p = c := by
  simp [DistState.putCell]

private theorem putCell_cell_ne (σ : DistState) (p q : Addr) (c : MemCell) (h : q ≠ p) :
    (σ.putCell p c).cell q = σ.cell q := by
  simp [DistState.putCell, Function.update_of_ne h]

private theorem rowCol_ne {m n : Nat} {r₁ r₂ : Fin m} {j₁ j₂ : Fin n}
    (h : r₁ ≠ r₂) : r₁.val * n + j₁.val ≠ r₂.val * n + j₂.val := by
  have hn : 0 < n := Nat.zero_lt_of_lt j₁.isLt
  intro heq
  apply h
  apply Fin.ext
  have hdiv := congrArg (· / n) heq
  simpa [Nat.mul_comm _ n, Nat.mul_add_div hn, Nat.div_eq_of_lt j₁.isLt,
    Nat.div_eq_of_lt j₂.isLt] using hdiv

/-! ## 2. AST-driven TileLang CTA executor (A3.4-f + A5.2 + A5.5 + A5.7) -/

open private copyOperand from VeriTile.TileLang.Exec.Library
open private intBound from VeriTile.TileLang.Exec.Stmt
open private tensorsAt runCta from VeriTile.TileLang.Exec.Cta

/-- LayerNorm operand lookup through the shared copy builder. -/
def resolveBufferOperand (f : Expr.Frame) (v : Value) :=
  copyOperand f.names (some v)

/-- Induction over one-dimensional parallel prefixes. `parallel_one` connects
this recurrence to the shared executor. -/
def execParallelLoop (var : Name) (loopBody : List Statement) :
    Nat → Expr.Frame → Except String Expr.Frame
  | 0, f => .ok f
  | k + 1, f => do
      let fPrev ← execParallelLoop var loopBody k f
      let fIter := { fPrev with names := (var, .integer k) :: fPrev.names, fixed := var :: fPrev.fixed }
      let fAfter ← loopBody.foldlM Expr.step fIter
      return { fPrev with memory := fAfter.memory }

/-- The statement entry with LayerNorm's local execution parameters. -/
def execTileLangStmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta) :=
  Exec.execStmt ⟨.tileLang, R, Ops.supportConservative, allocs, cta, (·.toString), []⟩

/-- Keep the LayerNorm client restricted to direct TileLang launches returning
a newly created tensor. The shared executor itself models the memory effects. -/
def execTileLangCta (R : RoundingModel) (p : Program) (cta : Cta) (s : DistState) :
    Except String DistState := do
  unless p.mode == .tileLang do throw "program outside the admitted TileLang syntax"
  let .direct proc := p.definition | throw "specialize the kernel factory first"
  let pre := Params.preludeOf proc.body
  let [.kernel _ _ _, .ret (.ident result)] := proc.body.drop pre.length
    | throw "expected a direct TileLang kernel"
  let declarations ← Params.readPrelude {} pre
  unless (declarations.created.lookup result).isSome do
    throw "return requires a tensor created by T.empty"
  p.execCta R Ops.supportConservative cta s

theorem forward_execCta (R : RoundingModel) (m n : Nat) (hasBias : Bool) (cta : Cta) (s : DistState) :
    execTileLangCta R (forwardKernel m n hasBias) cta s =
      (forwardKernel m n hasBias).execCta R Ops.supportConservative cta s := by
  cases hasBias <;> rfl

theorem backwardX_execCta (R : RoundingModel) (m n : Nat) (cta : Cta) (s : DistState) :
    execTileLangCta R (backwardXKernel m n) cta s =
      (backwardXKernel m n).execCta R Ops.supportConservative cta s := by rfl

theorem backwardAffine_execCta (R : RoundingModel) (m n : Nat) (hasBias : Bool)
    (cta : Cta) (s : DistState) :
    execTileLangCta R (backwardAffineKernel m n hasBias) cta s =
      (backwardAffineKernel m n hasBias).execCta R Ops.supportConservative cta s := by
  cases hasBias <;> rfl

/-! ## 3. Real-arithmetic & signed A5.2 / A5.5 / A5.7 bridge lemmas -/

private theorem foldl_lift2_add (xs : List Nat) (acc : ℝ) (g : Nat → ℝ) :
    (xs.map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ (· + ·) a (y.map id)) (some acc) =
      some (acc + (xs.map g).sum) := by
  induction xs generalizing acc with
  | nil => simp
  | cons x rest ih =>
    have hstep : Ops.lift₂ (· + ·) (some acc) ((some (g x) : WithBot ℝ).map id) = some (acc + g x) := rfl
    change (rest.map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ (· + ·) a (y.map id))
      (Ops.lift₂ (· + ·) (some acc) ((some (g x) : WithBot ℝ).map id)) =
      some (acc + (g x + (rest.map g).sum))
    rw [hstep, ih (acc + g x), add_assoc]

/-- Left-to-right `ReduceKind.sum.fold` over `List.range n` (`0 < n`) equals `∑ i : Fin n, g i`. -/
theorem reduceSum_fold_eq_fin_sum {n : Nat} (hn : 0 < n) (g : Nat → ℝ) :
    Ops.ReduceKind.sum.fold ((List.range n).map (fun j => (some (g j) : WithBot ℝ))) =
      some (∑ i : Fin n, g i.val) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.pos_iff_ne_zero.mp hn)
  have hrange : ∀ m : Nat, List.range (m + 1) = 0 :: (List.range m).map (· + 1) := by
    intro m
    induction m with
    | zero => rfl
    | succ k' ih =>
      conv => lhs; rw [List.range_succ, ih]
      rw [List.range_succ, List.map_append, List.map_singleton]
      rfl
  rw [hrange k, List.map_cons, List.map_map]
  have hfold : Ops.ReduceKind.sum.fold
      ((some (g 0) : WithBot ℝ) :: (List.range k).map ((fun j => (some (g j) : WithBot ℝ)) ∘ (· + 1))) =
      ((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))).foldl
        (fun a y => Ops.lift₂ (· + ·) a (y.map id)) (some (g 0)) := rfl
  rw [hfold, foldl_lift2_add (List.range k) (g 0) (fun x => g (x + 1))]
  congr 1
  have hsum : g 0 + ((List.range k).map fun x => g (x + 1)).sum =
      ((List.range (k + 1)).map g).sum := by
    rw [hrange k, List.map_cons, List.sum_cons, List.map_map]
    rfl
  rw [hsum]
  clear hrange hsum hn hfold
  induction k with
  | zero => simp
  | succ k' ih =>
    conv_rhs => rw [Fin.sum_univ_castSucc]
    rw [List.range_succ, List.map_append, List.map_singleton, List.sum_append, List.sum_singleton, ih]
    rfl

private theorem decimal_one : (OfScientific.ofScientific 10 true 1 : ℝ) = 1 := by norm_num
private theorem decimal_half : (OfScientific.ofScientific 5 true 1 : ℝ) = 1 / 2 := by norm_num
private theorem decimal_eps : (OfScientific.ofScientific 10 true 6 : ℝ) = epsilon := by
  unfold epsilon; norm_num

private theorem rstd_eq_invStd {n : Nat} (x : Row n) :
    (1 : ℝ) / (variance x + epsilon) ^ ((1 : ℝ) / 2) = invStd x := by
  rw [← Real.sqrt_eq_rpow, one_div]
  rfl

private theorem select_1d (base : Addr) (n : Nat) (j : Fin n) :
    Expr.Region.select { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }
      [.point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + j.val }, axes := [], dtype := .fp32 } := by
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hj0, hjn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

private theorem select_2d_point (base : Addr) (m n : Nat) (r : Fin m) (j : Fin n) :
    Expr.Region.select { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }
      [.point (r.val : Int), .point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + r.val * n + j.val },
            axes := [], dtype := .fp32 } := by
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hr0, hrm, hj0, hjn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true,
    ↓reduceIte, bind, pure, Except.bind, Except.pure]

private theorem select_2d_row_slice (name : Name) (m n : Nat) (r : Fin m) :
    Expr.Region.select { base := addr name 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }
      [.point (r.val : Int), .range none none] =
      .ok { base := addr name (r.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
  unfold Expr.Region.select
  simp [addr, bind, pure, Except.bind, Except.pure]

private theorem indices_1d (n : Nat) :
    Expr.indices [n] = (List.range n).map (fun j => [j]) := by
  simp [Expr.indices]
  induction n with
  | zero => rfl
  | succ k ih => simp [List.range_succ, ih]

private theorem pointAddr_1d (base : Addr) (n j : Nat) :
    Expr.Region.pointAddr { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.pointAddr]

private theorem addrAt_1d (base : Addr) (n j : Nat) :
    Expr.Region.addrAt { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.addrAt, Expr.offsetOf]

/-- Signed A5.2 `T.copy` lemma: copying a 1D global row slice `[n]` into a CTA-private
fragment `[n]` of `fp32` succeeds (`copyAdmits = true`), preserves every copied `fp32` cell
exactly (`copyContract_read`), and preserves every cell outside the destination fragment
(`copyContract_sound.frame`). -/
theorem copy_row_to_frag (R : RoundingModel) (cta : Cta) (hrank : cta.rank = 0)
    (srcName dstName : Name) (n baseOff : Nat) (σ : DistState)
    (hsrc : ∀ j : Fin n, (σ.cell (addr srcName (baseOff + j.val))).1 = .fp32) :
    let src : Expr.Region := { base := addr srcName baseOff, axes := [⟨n, 1⟩], dtype := .fp32 }
    let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
    ∃ σ', (Ops.copyContract R (.cta cta) src dst).run σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin n, σ'.cell (fragAddr cta dstName j.val) = σ.cell (addr srcName (baseOff + j.val))) ∧
      (∀ a : Addr, (∀ j : Fin n, a ≠ fragAddr cta dstName j.val) → σ'.cell a = σ.cell a) := by
  intro src dst
  have hadm : Ops.copyAdmits (.cta cta) src dst = true := by
    unfold Ops.copyAdmits
    have hsp1 : Ops.copySpace cta src.base.space = true := by
      simp [src, addr, Ops.copySpace, hrank]
    have hsp2 : Ops.copySpace cta dst.base.space = true := by
      simp [dst, fragAddr, Ops.copySpace]
    have hdt : Ops.copyDTypes src dst = true := by
      simp [src, dst, Ops.copyDTypes]
    have hsh : (src.extents == dst.extents) = true := by
      simp [src, dst, Expr.Region.extents]
    have hfr : (!(Ops.isFragment src.base.space && Ops.isFragment dst.base.space)) = true := by
      simp [src, addr, Ops.isFragment]
    have hdisj : ∀ p ∈ src.addrs, p ∉ dst.addrs := by
      intro p hp hpd
      simp only [Expr.Region.addrs, List.mem_map] at hp hpd
      obtain ⟨is, _, rfl⟩ := hp
      obtain ⟨id_, _, heq⟩ := hpd
      have hsp' := congrArg Addr.space heq
      simp [src, dst, Expr.Region.addrAt, addr, fragAddr] at hsp'
    have hnd : ((Ops.copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup := by
      by_cases hn1 : n = 1
      · subst hn1
        simp [Ops.copyIndices, dst, Expr.Region.extents, Expr.squeeze, Expr.indices]
      · have hsq : Expr.squeeze dst.extents = [n] := by
          simp [dst, Expr.Region.extents, Expr.squeeze, hn1]
        have hci : Ops.copyIndices dst = (List.range n).map (fun j => [j]) := by
          simp [Ops.copyIndices, hsq, indices_1d]
        rw [hci, List.map_map]
        apply List.Nodup.map _ List.nodup_range
        intro a b hab
        have ha : dst.addrAt (Expr.expand dst.extents [a]) = fragAddr cta dstName a := by
          simp [dst, Expr.Region.extents, Expr.expand, hn1, addrAt_1d, fragAddr]
        have hb : dst.addrAt (Expr.expand dst.extents [b]) = fragAddr cta dstName b := by
          simp [dst, Expr.Region.extents, Expr.expand, hn1, addrAt_1d, fragAddr]
        simp only [Function.comp_apply, ha, hb] at hab
        exact congrArg Addr.offset hab
    simpa [Agent.cta?, hsp1, hsp2, hdt, hsh, hfr, hnd] using hdisj
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1
    ((Ops.copyContract_run_isSome R (.cta cta) src dst σ).trans hadm)
  have hnumRanks : σ'.numRanks = σ.numRanks := by
    obtain ⟨⟨b, rfl⟩, -⟩ := (Ops.copyContract_sound R (.cta cta) src dst).confined σ σ' hrun
    rfl
  refine ⟨σ', hrun, hnumRanks, ?_, ?_⟩
  · intro j
    have hs : src.select ([j.val].map fun i => .point (Int.ofNat i)) =
        .ok { base := addr srcName (baseOff + j.val), axes := [], dtype := .fp32 } := by
      simpa [src, addr] using select_1d (addr srcName baseOff) n j
    have hd : dst.select ([j.val].map fun i => .point (Int.ofNat i)) =
        .ok { base := fragAddr cta dstName j.val, axes := [], dtype := .fp32 } := by
      simpa [dst, fragAddr] using select_1d (fragAddr cta dstName 0) n j
    have hcell : (σ.cell ({ base := addr srcName (baseOff + j.val), axes := [], dtype := .fp32 } : Expr.Region).base).1 =
        src.dtype := hsrc j
    exact Ops.copyContract_read R (.cta cta) (src := src) (dst := dst) rfl (Or.inl rfl) hrun hs hd hcell
  · intro a ha
    refine (Ops.copyContract_sound R (.cta cta) src dst).frame hrun ?_
    intro hmem
    have hcell := Ops.copyContract_writes_subset R (.cta cta) src dst σ hmem
    rw [Expr.mem_cells, Expr.Region.addrs, List.mem_map] at hcell
    obtain ⟨idx, hidx, rfl⟩ := hcell
    have hidx' : idx ∈ (List.range n).map (fun j => [j]) := by
      simpa [dst, Expr.Region.extents, indices_1d] using hidx
    rw [List.mem_map] at hidx'
    obtain ⟨j, hj, rfl⟩ := hidx'
    have hlt : j < n := List.mem_range.mp hj
    have heq : dst.addrAt [j] = fragAddr cta dstName j := by
      simp [dst, addrAt_1d, fragAddr]
    exact ha ⟨j, hlt⟩ heq

open private regionOperand dimOperand boolOperand from VeriTile.TileLang.Ops.Reduce in
/-- Signed A5.5 `T.reduce_sum` lemma: reducing a 1D `fp32` fragment `[n]` (`0 < n`) into
a 1-element `fp32` fragment `[1]` via `TileOpCall.run Ops.reduceLibrary` succeeds, stores
`some (∑ j : Fin n, vals j)`, and preserves every other address (`reduceContract_sound.frame`). -/
theorem reduceSum_frag1D (cta : Cta) (srcName dstName : Name)
    (n : Nat) (hn : 0 < n) (names : List (Name × Expr.Scalar)) (σ : DistState)
    (vals : Fin n → ℝ)
    (hsrcReg : names.lookup srcName =
      some (.region { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hdstReg : names.lookup dstName =
      some (.region { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hvals : ∀ j : Fin n, σ.cell (fragAddr cta srcName j.val) = .of .fp32 (some (vals j))) :
    let call : TileOpCall :=
      ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
        (`dim, some (.integer 0)), (`clear, some (.boolean true))]⟩
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some (∑ j : Fin n, vals j)) ∧
      (∀ a : Addr, a ≠ fragAddr cta dstName 0 → σ'.cell a = σ.cell a) := by
  intro call
  let src : Expr.Region := { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
  let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hbuild : Ops.reduceBuilder .sum (.cta cta) names call =
      .ok (Ops.reduceContract .sum (.cta cta) src dst 0 true) := by
    have hop1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hop2 : call.operand? `out = some (.ident dstName) := rfl
    have hop3 : call.operand? `dim = some (.integer 0) := rfl
    have hop4 : call.operand? `clear = some (.boolean true) := rfl
    unfold Ops.reduceBuilder
    rw [hop1, hop2, hop3, hop4]
    simp only [regionOperand, hsrcReg, hdstReg, dimOperand, boolOperand,
      src, dst, bind, pure, Except.bind, Except.pure]
    rfl
  have hrunEq : TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ =
      (Ops.reduceContract .sum (.cta cta) src dst 0 true).run σ :=
    TileOpCall.run_of_build rfl hbuild σ
  have hok : Ops.ReduceOk (.cta cta) src dst 0 := by
    refine ⟨by simp [src], Or.inr (by simp [src, dst]), ?_, by simp [src, Ops.floatDType?],
      by simp [dst, Ops.floatDType?], by simp [src, dst, fragAddr, Ops.reduceSpaces],
      by simp [Agent.cta?], ?_, ?_, ?_⟩
    · simpa [src, Expr.Region.extents] using hn
    · rw [ViewName.visible_iff_accessible]; exact rfl
    · rw [ViewName.visible_iff_accessible]; exact rfl
    · simp [dst, Expr.Region.extents, Expr.indices]
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1
    ((Ops.reduceContract_run_isSome .sum (.cta cta) src dst 0 true σ).mpr hok)
  have hnumRanks : σ'.numRanks = σ.numRanks := by
    obtain ⟨⟨b, rfl⟩, -⟩ := (Ops.reduceContract_sound .sum (.cta cta) src dst 0 true).confined σ σ' hrun
    rfl
  refine ⟨σ', hrunEq.trans hrun, hnumRanks, ?_, ?_⟩
  · have hmem0 : [0] ∈ Expr.indices dst.extents := by
      simp [dst, Expr.Region.extents, Expr.indices]
    have hread := Ops.reduceContract_read .sum (.cta cta) hrun hmem0
    have hdst0 : dst.pointAddr [0] = fragAddr cta dstName 0 := by
      simp [dst, pointAddr_1d, fragAddr]
    rw [hdst0] at hread
    rw [hread]
    unfold Ops.reduceValue Ops.reduceInputs
    simp only [src, dst, Ops.floatDType?, Option.getD_some, Expr.Region.extents,
      List.map_cons, List.map_nil, List.getD_cons_zero, ↓reduceIte, Ops.reduceSrcIdx,
      List.length_cons, List.length_nil, lt_self_iff_false, List.set_cons_zero]
    let g : Nat → ℝ := fun j => if h : j < n then vals ⟨j, h⟩ else 0
    have hmap : (List.range n).map (fun j =>
        Ops.readFloat .fp32 (σ.cell (Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j]))) =
        (List.range n).map (fun j => (some (g j) : WithBot ℝ)) := by
      apply List.map_congr_left
      intro j hj
      have hlt : j < n := List.mem_range.mp hj
      have hpa : Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
          fragAddr cta srcName j := by
        simp [pointAddr_1d, fragAddr]
      rw [hpa, hvals ⟨j, hlt⟩]
      simp only [g, hlt, ↓reduceDIte]
      rfl
    change Ops.floatCell .fp32 (Ops.ReduceKind.sum.fold _) = _
    rw [hmap]
    erw [reduceSum_fold_eq_fin_sum hn g]
    have hsum : (∑ i : Fin n, g i.val) = ∑ i : Fin n, vals i := by
      apply Finset.sum_congr rfl
      intro i _
      simp [g, i.isLt]
    rw [hsum]
    rfl
  · intro a ha
    refine (Ops.reduceContract_sound .sum (.cta cta) src dst 0 true).frame hrun ?_
    intro hmem
    obtain ⟨o, ho, rfl⟩ := hmem
    have ho' : o = [0] := by simpa [dst, Expr.Region.extents, Expr.indices] using ho
    subst ho'
    exact ha (by simp [dst, pointAddr_1d, fragAddr])

/-! ## 4. Signed A5.7 `T.Parallel` permutation-invariance helper -/

/-- Generic signed A5.7 permutation-invariance helper: given a family of `k` pure-memory
write-contract segments with pairwise disjoint write/read+write footprints, `Parallel.Obligation`
holds on `List.finRange k` and `Parallel.runAll` produces the exact same `DistState` under
EVERY permutation of `List.finRange k`. -/
theorem parallel_perm_invariant {k : Nat} (agent : Agent)
    (ok : Fin k → Prop) [∀ j, Decidable (ok j)]
    (reads writes : Fin k → Set Addr)
    (effect : Fin k → (Addr → MemCell) → Addr → MemCell)
    (hsound : ∀ j : Fin k, (Ops.writeContract agent (ok j) (reads j) (writes j) (effect j)).Sound)
    (hapart : ∀ i j : Fin k, i ≠ j → Disjoint (writes i) (reads j ∪ writes j))
    (σ : DistState) :
    let it : Fin k → Segment := fun j =>
      (Ops.writeContract agent (ok j) (reads j) (writes j) (effect j)).segment
    Parallel.Obligation it (List.finRange k) σ ∧
      ∀ order : List (Fin k), order.Perm (List.finRange k) →
        Parallel.runAll (order.map it) σ = Parallel.runAll ((List.finRange k).map it) σ := by
  intro it
  have hkeeps : ∀ j : Fin k, Parallel.KeepsLocal (it j) := by
    intro j τ τ' hrun
    obtain ⟨-, rfl⟩ := Ops.writeContract_run hrun
    rfl
  have hob : Parallel.Obligation it (List.finRange k) σ :=
    { nodup := List.nodup_finRange k
      sound := fun j _ => hsound j
      apart := fun i _ j _ hne => hapart i j hne
      agents := fun i _ j _ _ => Or.inr ⟨hkeeps i, hkeeps j⟩ }
  exact ⟨hob, fun order hperm => Parallel.runAll_perm hob hperm⟩

/-! ## 5. Shared `Expr.eval` / `Expr.step` helper lemmas -/

open private read from VeriTile.TileLang.DSL.Expr in
private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ⟨{ DistState.single default with cell := fun _ => v }, [], [], some (.real R)⟩
    { base := addr `X 0, axes := [], dtype := .fp32 }

open private lookupView from VeriTile.TileLang.DSL.Expr in
private theorem eval_index1 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (base : Addr) (n : Nat) (idxExpr : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + j.val } = .of .fp32 (some v)) :
    Expr.eval f (.index buf [.atIndex idxExpr]) = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hc
  subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]
    rfl
  have hread : Expr.eval ⟨mem, names, fixed, some (.real R)⟩ (.index buf [.atIndex idxExpr]) =
      readFpCell R (mem.cell { base with offset := base.offset + j.val }) := by
    rw [Expr.eval, hlk, hsub]
    simp only [bind, Except.bind, select_1d base n j]
    with_unfolding_all rfl
  rw [hread, hc]
  with_unfolding_all rfl

open private lookupView from VeriTile.TileLang.DSL.Expr in
private theorem eval_index2 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (base : Addr) (m n : Nat) (rExpr jExpr : Value) (r : Fin m) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }))
    (hr : Expr.eval f rExpr = .ok (.integer r.val))
    (hj : Expr.eval f jExpr = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + r.val * n + j.val } = .of .fp32 (some v)) :
    Expr.eval f (.index buf [.atIndex rExpr, .atIndex jExpr]) = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hc
  subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex rExpr, .atIndex jExpr] =
      .ok [.point (r.val : Int), .point (j.val : Int)] := by
    simp [Expr.subscripts, hr, hj, bind, pure, Except.bind, Except.pure]
    rfl
  have hread : Expr.eval ⟨mem, names, fixed, some (.real R)⟩
      (.index buf [.atIndex rExpr, .atIndex jExpr]) =
      readFpCell R (mem.cell { base with offset := base.offset + r.val * n + j.val }) := by
    rw [Expr.eval, hlk, hsub]
    simp only [bind, Except.bind, select_2d_point base m n r j]
    with_unfolding_all rfl
  rw [hread, hc]
  with_unfolding_all rfl

private theorem eval_ident (f : Expr.Frame) (nm : Name) (v : Expr.Scalar)
    (h : f.names.lookup nm = some v) :
    Expr.eval f (.ident nm) = .ok v := by
  simp [Expr.eval, h, pure, Except.pure]

private theorem eval_int (f : Expr.Frame) (n : Nat) (hn : n < 2 ^ 31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  have hlt : n < 2147483648 := by omega
  simp [Expr.eval, hlt, pure, Except.pure, bind, Except.bind]

private theorem eval_fp32_add (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (e₁ e₂ : Value) (a b : ℝ)
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a)))
    (h₂ : Expr.eval f e₂ = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .add e₁ e₂) = .ok (.float .fp32 (some (a + b))) := by
  rw [Expr.eval, h₁, h₂, hfl]
  · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_sub (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (e₁ e₂ : Value) (a b : ℝ)
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a)))
    (h₂ : Expr.eval f e₂ = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .sub e₁ e₂) = .ok (.float .fp32 (some (a - b))) := by
  rw [Expr.eval, h₁, h₂, hfl]
  · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_mul (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (e₁ e₂ : Value) (a b : ℝ)
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a)))
    (h₂ : Expr.eval f e₂ = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .mul e₁ e₂) = .ok (.float .fp32 (some (a * b))) := by
  rw [Expr.eval, h₁, h₂, hfl]
  · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_div_int (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (e₁ : Value) (n : Nat) (hn : n < 2 ^ 31) (a : ℝ)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a))) :
    Expr.eval f (.binary .div e₁ (.integer n)) = .ok (.float .fp32 (some (a / n))) := by
  have h₂ := eval_int f n hn
  rw [Expr.eval, h₁, h₂, hfl]
  · change Except.ok (Expr.Scalar.float .fp32
      (Option.map₂ (· / ·) (some a) (WithBot.map (R.round .fp32) (some (n : ℝ))))) = _
    have hmap : WithBot.map (R.round .fp32) (some (n : ℝ)) = some (R.round .fp32 (n : ℝ)) := rfl
    rw [hmap, hNExact]
    rfl
  all_goals intro h; cases h

open private floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_rstd_expr (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (varExpr : Value) (v : ℝ)
    (hv : Expr.eval f varExpr = .ok (.float .fp32 (some v))) :
    Expr.eval f (.binary .div (.decimal "1.0")
      (.binary .pow (.binary .add varExpr (.decimal "1.0e-5")) (.decimal "0.5"))) =
      .ok (.float .fp32 (some ((1 : ℝ) / (v + epsilon) ^ ((1 : ℝ) / 2)))) := by
  have heps : Expr.eval f (.decimal "1.0e-5") = .ok (.float .real (some epsilon)) := by
    rw [Expr.eval]
    simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
    change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 true 6 : ℝ))) = _
    rw [decimal_eps]
  have hadd : Expr.eval f (.binary .add varExpr (.decimal "1.0e-5")) =
      .ok (.float .fp32 (some (v + epsilon))) := by
    rw [Expr.eval, hv, heps, hfl]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  have hhalf : Expr.eval f (.decimal "0.5") = .ok (.float .real (some ((1 : ℝ) / 2))) := by
    rw [Expr.eval]
    simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
    change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 5 true 1 : ℝ))) = _
    rw [decimal_half]
  have hpow : Expr.eval f (.binary .pow (.binary .add varExpr (.decimal "1.0e-5")) (.decimal "0.5")) =
      .ok (.float .fp32 (some ((v + epsilon) ^ ((1 : ℝ) / 2)))) := by
    rw [Expr.eval, hadd, hhalf, hfl]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  have hone : Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
    rw [Expr.eval]
    simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
    change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 true 1 : ℝ))) = _
    rw [decimal_one]
  rw [Expr.eval, hone, hpow, hfl]
  · with_unfolding_all rfl
  all_goals intro h; cases h

open private assign from VeriTile.TileLang.DSL.Expr in
private theorem step_assign_var (f : Expr.Frame) (nm : Name) (rhs : Value) (v : ℝ)
    (hnotfixed : nm ∉ f.fixed) (hfresh : f.names.lookup nm = none)
    (heval : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.variable nm) rhs) =
      .ok { f with names := (nm, .float .fp32 (some v)) :: f.names } := by
  simp [Expr.step, heval, assign, hnotfixed, hfresh, bind, pure, Except.bind, Except.pure]

open private assign lookupView floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store1_frag (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (cta : Cta) (buf : Name) (n : Nat) (idxExpr rhs : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (fragAddr cta buf j.val) (.of .fp32 (some v)) } := by
  have hlk : lookupView f buf =
      .ok { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts f [.atIndex idxExpr] = .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (fragAddr cta buf 0) n j
  simp only [Expr.step, hrhs, assign, hlk, hsub, hsel, floats, hfl,
    List.isEmpty_nil, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  simp only [fragAddr, Nat.zero_add]
  with_unfolding_all rfl

open private assign lookupView floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store1_global (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (n : Nat) (idxExpr rhs : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := addr buf 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (addr buf j.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some v)) } := by
  have hlk : lookupView f buf =
      .ok { base := addr buf 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts f [.atIndex idxExpr] = .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (addr buf 0) n j
  simp only [Expr.step, hrhs, assign, hlk, hsub, hsel, floats, hfl,
    List.isEmpty_nil, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  simp only [addr, Nat.zero_add]
  with_unfolding_all rfl

open private assign lookupView floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store2_global (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (m n : Nat) (rExpr jExpr rhs : Value) (r : Fin m) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := addr buf 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }))
    (hr : Expr.eval f rExpr = .ok (.integer r.val))
    (hj : Expr.eval f jExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex rExpr, .atIndex jExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (addr buf (r.val * n + j.val)) (Expr.storeCell R (.global 0) .fp32 .fp32 (some v)) } := by
  have hlk : lookupView f buf =
      .ok { base := addr buf 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts f [.atIndex rExpr, .atIndex jExpr] =
      .ok [.point (r.val : Int), .point (j.val : Int)] := by
    simp [Expr.subscripts, hr, hj, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_2d_point (addr buf 0) m n r j
  simp only [Expr.step, hrhs, assign, hlk, hsub, hsel, floats, hfl,
    List.isEmpty_nil, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  simp only [addr, Nat.zero_add]
  with_unfolding_all rfl

private theorem execStmt_copy (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (srcV dstV : Value) (src dst : Expr.Region) (σ' : DistState)
    (hsrc : Ops.copySide .tileLang f.names (some srcV) (some dstV) = .ok src)
    (hdst : Ops.copySide .tileLang f.names (some dstV) (some srcV) = .ok dst)
    (hrun : (Ops.copyContract R (.cta cta) src dst).run f.memory = some σ') :
    execTileLangStmt R allocs cta f (.invoke `T.copy [.pos srcV, .pos dstV]) =
      .ok { f with memory := σ' } := by
  unfold execTileLangStmt
  rw [Exec.execStmt]
  have hc : Exec.contractFor ⟨.tileLang, R, Ops.supportConservative, allocs, cta, (·.toString), []⟩ f
      (.invoke `T.copy [.pos srcV, .pos dstV]) = .ok (Ops.copyContract R (.cta cta) src dst) := by
    change (do
      let x ← Ops.copySide .tileLang f.names (some srcV) (some dstV)
      let y ← Ops.copySide .tileLang f.names (some dstV) (some srcV)
      pure (Ops.copyContract R (.cta cta) x y)) = _
    rw [hsrc, hdst]
    rfl
  simp only [hc, bind, Except.bind, hrun]
  rfl

private theorem execStmt_reduceSum (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (srcName dstName : Name) (σ' : DistState)
    (hrun : TileOpCall.run Ops.reduceLibrary (.cta cta) f.names
      ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
        (`dim, some (.integer 0)), (`clear, some (.boolean true))]⟩ f.memory = some σ') :
    execTileLangStmt R allocs cta f
      (.invoke `T.reduce_sum [.pos (.ident srcName), .pos (.ident dstName),
        .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok { f with memory := σ' } := by
  unfold execTileLangStmt
  rw [Exec.execStmt]
  let call : TileOpCall := ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)),
    (`out, some (.ident dstName)), (`dim, some (.integer 0)), (`clear, some (.boolean true))]⟩
  change (match Ops.reduceBuilder .sum (.cta cta) f.names call with
    | .error _ => none
    | .ok k => k.run f.memory) = some σ' at hrun
  change (do
    let k ← Ops.reduceBuilder .sum (.cta cta) f.names call
    let some m := k.run f.memory | throw "tile contract precondition failed"
    pure { f with memory := m }) = _
  cases hb : Ops.reduceBuilder .sum (.cta cta) f.names call <;> rw [hb] at hrun
  · contradiction
  · simp only [bind, Except.bind, hrun]
    rfl

private theorem parallel_one (var : Name) (body : List Statement) (n : Nat) (f : Expr.Frame) :
    Exec.runParallel (fun g => body.foldlM Expr.step g) [var] f (Expr.indices [n]) =
      execParallelLoop var body n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold Exec.runParallel at *
    rw [Expr.indices, List.range_succ, List.flatMap_append, List.foldlM_append]
    rw [Expr.indices] at ih
    rw [ih, execParallelLoop]
    simp only [Expr.indices, List.flatMap_cons, List.flatMap_nil, List.map_cons,
      List.map_nil, List.append_nil, List.foldlM_cons, List.foldlM_nil, bind_pure]
    rfl

private theorem execStmt_parallel (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (var : Name) (n : Nat) (hn : n < 2 ^ 31) (loopBody : List Statement)
    (σ' : DistState)
    (fresh : f.fixed.contains var = false)
    (scalar : ∀ g, Exec.execStmts ⟨.tileLang, R, Ops.supportConservative, allocs, cta, (·.toString), []⟩ g loopBody =
      loopBody.foldlM Expr.step g)
    (hrun : execParallelLoop var loopBody n f = .ok { f with memory := σ' }) :
    execTileLangStmt R allocs cta f (.loop [var] `T.Parallel [.pos (.integer n)] loopBody) =
      .ok { f with memory := σ' } := by
  have hlf : Statement.loopForm (.loop [var] `T.Parallel [.pos (.integer n)] loopBody) =
      .ok ⟨.parallel, [⟨var, .integer 0, .integer n, .integer 1⟩], loopBody⟩ := by
    unfold Statement.loopForm
    simp only [List.filterMap, List.all, bind, pure, Except.bind, Except.pure]
    rfl
  unfold execTileLangStmt
  rw [Exec.execStmt_loop _ _ _ _ _ _ _ hlf]
  have hev := eval_int f n hn
  have hf : var ∉ f.fixed := by simpa using fresh
  simp [Exec.runLoop, intBound, hf, not_lt.mpr (Int.natCast_nonneg n), hev, bind, pure, Except.bind, Except.pure,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, scalar, parallel_one, hrun]

/-! ## 6. Forward LayerNorm correctness (with and without bias) -/

private def reg1 (base : Addr) (n : Nat) : Expr.Scalar :=
  .region { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }

private def reg2 (base : Addr) (m n : Nat) : Expr.Scalar :=
  .region { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }

private def forwardAllocList (n : Nat) : List Allocation :=
  [ ⟨`x_frag, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`diff_sq, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]

private def forwardInitNames (m n : Nat) (hasBias : Bool) (row : Fin m) : List (Name × Expr.Scalar) :=
  if hasBias then
    [(`row, .integer row.val),
     (`X, reg2 (addr `X 0) m n), (`W, reg1 (addr `W 0) n), (`B, reg1 (addr `B 0) n),
     (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m),
     (`Y, reg2 (addr `Y 0) m n)]
  else
    [(`row, .integer row.val),
     (`X, reg2 (addr `X 0) m n), (`W, reg1 (addr `W 0) n),
     (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m),
     (`Y, reg2 (addr `Y 0) m n)]

private def forwardInitFixed (hasBias : Bool) : List Name :=
  if hasBias then [`X, `W, `B, `Mean, `Rstd, `Y, `row] else [`X, `W, `Mean, `Rstd, `Y, `row]

private def forwardAllocNames (cta : Cta) (m n : Nat) (hasBias : Bool) (row : Fin m) :
    List (Name × Expr.Scalar) :=
  [(`sum_sq, reg1 (fragAddr cta `sum_sq 0) 1),
   (`sum_x, reg1 (fragAddr cta `sum_x 0) 1),
   (`diff_sq, reg1 (fragAddr cta `diff_sq 0) n),
   (`x_frag, reg1 (fragAddr cta `x_frag 0) n)] ++ forwardInitNames m n hasBias row

private def forwardAllocFixed (hasBias : Bool) : List Name :=
  [`sum_sq, `sum_x, `diff_sq, `x_frag] ++ forwardInitFixed hasBias

private theorem forwardKernel_context (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).kernelContext =
      .ok ⟨[.integer m], [`row], [.integer 128, .integer 1, .integer 1]⟩ := by
  cases hasBias <;> with_unfolding_all rfl

private theorem forwardKernel_allocations (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).allocations = .ok (forwardAllocList n) := by
  cases hasBias <;> with_unfolding_all rfl

private theorem name_str_beq (s₁ s₂ : String) :
    (Lean.Name.str .anonymous s₁ == Lean.Name.str .anonymous s₂) = (s₁ == s₂) := by
  simp [BEq.beq, Lean.Name.beq]

private theorem execForward_unfold (R : RoundingModel) (m n : Nat) (hasBias : Bool)
    (hm : m ≤ 2 ^ 31) (row : Fin m) (s : DistState) (hr : 0 < s.numRanks) :
    execTileLangCta R (forwardKernel m n hasBias) ⟨0, [row.val]⟩ s =
      (do
        let f ← (forwardBody n hasBias).foldlM
          (execTileLangStmt R (forwardAllocList n) ⟨0, [row.val]⟩)
          ⟨s, forwardInitNames m n hasBias row, forwardInitFixed hasBias, some (.real R)⟩
        pure f.memory) := by
  rw [forward_execCta]
  unfold Program.execCta Exec.prepare
  rw [forwardKernel_accepted m n hasBias, forwardKernel_context m n hasBias,
    forwardKernel_allocations m n hasBias]
  have hempty1 : (`T.empty == `T.const || `T.empty == `T.dynamic) = false := rfl
  have hempty2 : (`T.empty == `T.empty) = true := rfl
  have h1 : decide (0 < s.numRanks) = true := decide_eq_true hr
  have hp : decide (0 < m) = true := decide_eq_true (Nat.zero_lt_of_lt row.isLt)
  have h3 : decide (m ≤ 2 ^ 31) = true := decide_eq_true hm
  have hcb : ∀ (b : Bool) (outer : List Name),
      Scale.checkArmBindings outer (forwardBody n b) = .ok () := by
    intro b outer; cases b <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  cases hasBias <;> (
    simp only [forwardKernel, forwardBiasTemplate, forwardNoBiasTemplate,
      forwardInitNames, forwardInitFixed, reg1, reg2, addr, Exec.region,
      Params.preludeOf, Params.readPrelude, tensorsAt, runCta, Exec.execStmts_fold, execTileLangStmt,
      List.all, List.filterMap, hp, hempty1, hempty2, h1, h3,
      beq_self_eq_true, Bool.and_true, ↓reduceIte,
      Bool.false_eq_true, List.nil_append, List.cons_append, List.drop,
      List.length, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.lookup,
      List.zip, hcb, bind, pure, Except.bind, Except.pure]
    simp [name_str_beq, Expr.denseAxes, List.mapM.loop, List.reverse,
      List.reverseAux, bind, pure, Except.bind, Except.pure])

private theorem diffSqLoop_run (R : RoundingModel) (cta : Cta) (m n : Nat) (hasBias : Bool)
    (row : Fin m) (xRow : Row n) (muVal : ℝ) (σ : DistState)
    (hx : ∀ j : Fin n, σ.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xRow j))) :
    let f0 : Expr.Frame :=
      { memory := σ
        names := (`mu, .float .fp32 (some muVal)) :: forwardAllocNames cta m n hasBias row
        fixed := forwardAllocFixed hasBias
        floats := some (.real R) }
    let body : List Statement :=
      [.assign (.index `diff_sq [.atIndex (.ident `j)])
        (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))
                      (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)))]
    ∀ (k : Nat), k ≤ n →
      ∃ σk, execParallelLoop `j body k f0 = .ok { f0 with memory := σk } ∧
        σk.numRanks = σ.numRanks ∧
        (∀ j : Fin n, j.val < k →
          σk.cell (fragAddr cta `diff_sq j.val) = .of .fp32 (some ((xRow j - muVal) ^ 2))) ∧
        (∀ a : Addr, (∀ j : Fin n, j.val < k → a ≠ fragAddr cta `diff_sq j.val) →
          σk.cell a = σ.cell a) := by
  intro f0 body k
  induction k with
  | zero =>
    intro _
    exact ⟨σ, rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hPrev, hRanks, hDone, hFrame⟩ := ih (Nat.le_of_succ_le hk)
    let jk : Fin n := ⟨k, hk⟩
    let fPrev : Expr.Frame := { f0 with memory := σk }
    let fIter : Expr.Frame := { fPrev with names := (`j, .integer k) :: fPrev.names, fixed := `j :: fPrev.fixed }
    have hxj : fIter.memory.cell (fragAddr cta `x_frag k) = .of .fp32 (some (xRow jk)) := by
      have hne : ∀ j : Fin n, j.val < k → fragAddr cta `x_frag k ≠ fragAddr cta `diff_sq j.val :=
        fun _ _ => fragAddr_ne_of_region (by name_ne)
      simpa [fIter, fPrev, jk, hFrame _ hne] using hx jk
    have hxEval : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (xRow jk))) := by
      refine eval_index1 fIter R rfl `x_frag (fragAddr cta `x_frag 0) n (.ident `j) jk (xRow jk)
        (by cases hasBias <;> rfl) (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [fragAddr] using hxj
    have hmuEval : Expr.eval fIter (.ident `mu) = .ok (.float .fp32 (some muVal)) :=
      eval_ident fIter `mu (.float .fp32 (some muVal)) rfl
    have hsub := eval_fp32_sub fIter R rfl _ _ (xRow jk) muVal hxEval hmuEval
    have hmul := eval_fp32_mul fIter R rfl _ _ (xRow jk - muVal) (xRow jk - muVal) hsub hsub
    have hstep := step_store1_frag fIter R rfl cta `diff_sq n (.ident `j) _ jk
      ((xRow jk - muVal) * (xRow jk - muVal))
      (by cases hasBias <;> rfl) (eval_ident fIter `j (.integer k) rfl) hmul
    let σ' := σk.putCell (fragAddr cta `diff_sq k) (.of .fp32 (some ((xRow jk - muVal) * (xRow jk - muVal))))
    refine ⟨σ', ?_, hRanks, ?_, ?_⟩
    · simp only [execParallelLoop, hPrev, bind, Except.bind, pure, Except.pure,
        body, List.foldlM_cons, List.foldlM_nil]
      erw [hstep]
    · intro j hj
      by_cases heq : j.val = k
      · have hjeq : j = jk := Fin.ext heq
        subst hjeq
        simp [σ', jk, pow_two]
      · have hlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) heq
        have hne : fragAddr cta `diff_sq j.val ≠ fragAddr cta `diff_sq k :=
          fragAddr_ne_of_offset heq
        rw [putCell_cell_ne _ _ _ _ hne, hDone j hlt]
    · intro a ha
      have hne : a ≠ fragAddr cta `diff_sq k := ha jk (Nat.lt_succ_self k)
      have hprev : ∀ j : Fin n, j.val < k → a ≠ fragAddr cta `diff_sq j.val :=
        fun j hj => ha j (Nat.lt_succ_of_lt hj)
      rw [putCell_cell_ne _ _ _ _ hne, hFrame a hprev]

private theorem forwardYLoop_run (R : RoundingModel) (cta : Cta) (m n : Nat) (hasBias : Bool)
    (row : Fin m) (xRow w : Row n) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (muVal varVal rstdVal : ℝ) (σ : DistState)
    (hx : ∀ j : Fin n, σ.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xRow j)))
    (hw : ∀ j : Fin n, σ.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, σ.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    let f0 : Expr.Frame :=
      { memory := σ
        names := (`rstd, .float .fp32 (some rstdVal)) ::
                 (`var, .float .fp32 (some varVal)) ::
                 (`mu, .float .fp32 (some muVal)) :: forwardAllocNames cta m n hasBias row
        fixed := forwardAllocFixed hasBias
        floats := some (.real R) }
    let scaled : Value :=
      .binary .mul (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
        (.index `W [.atIndex (.ident `j)])
    let yRhs : Value := if hasBias then .binary .add scaled (.index `B [.atIndex (.ident `j)]) else scaled
    let body : List Statement :=
      [.assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)]) yRhs]
    ∀ (k : Nat), k ≤ n →
      ∃ σk, execParallelLoop `j body k f0 = .ok { f0 with memory := σk } ∧
        σk.numRanks = σ.numRanks ∧
        (∀ j : Fin n, j.val < k →
          σk.cell (addr `Y (row.val * n + j.val)) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (some ((xRow j - muVal) * rstdVal * w j + bias.getD (fun _ => 0) j))) ∧
        (∀ a : Addr, (∀ j : Fin n, j.val < k → a ≠ addr `Y (row.val * n + j.val)) →
          σk.cell a = σ.cell a) := by
  intro f0 scaled yRhs body k
  induction k with
  | zero =>
    intro _
    exact ⟨σ, rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hPrev, hRanks, hDone, hFrame⟩ := ih (Nat.le_of_succ_le hk)
    let jk : Fin n := ⟨k, hk⟩
    let fPrev : Expr.Frame := { f0 with memory := σk }
    let fIter : Expr.Frame := { fPrev with names := (`j, .integer k) :: fPrev.names, fixed := `j :: fPrev.fixed }
    have hxCell : fIter.memory.cell (fragAddr cta `x_frag k) = .of .fp32 (some (xRow jk)) := by
      have hne : ∀ j : Fin n, j.val < k → fragAddr cta `x_frag k ≠ addr `Y (row.val * n + j.val) :=
        fun _ _ => frag_ne_global
      simpa [fIter, fPrev, jk, hFrame _ hne] using hx jk
    have hwCell : fIter.memory.cell (addr `W k) = .of .fp32 (some (w jk)) := by
      have hne : ∀ j : Fin n, j.val < k → addr `W k ≠ addr `Y (row.val * n + j.val) :=
        fun _ _ => addr_ne_of_region (by name_ne)
      simpa [fIter, fPrev, jk, hFrame _ hne] using hw jk
    have hxEval : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (xRow jk))) := by
      refine eval_index1 fIter R rfl `x_frag (fragAddr cta `x_frag 0) n (.ident `j) jk (xRow jk)
        (by cases hasBias <;> rfl) (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [fragAddr] using hxCell
    have hwEval : Expr.eval fIter (.index `W [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (w jk))) := by
      refine eval_index1 fIter R rfl `W (addr `W 0) n (.ident `j) jk (w jk)
        (by cases hasBias <;> rfl) (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [addr] using hwCell
    have hmuEval : Expr.eval fIter (.ident `mu) = .ok (.float .fp32 (some muVal)) :=
      eval_ident fIter `mu _ rfl
    have hrstdEval : Expr.eval fIter (.ident `rstd) = .ok (.float .fp32 (some rstdVal)) :=
      eval_ident fIter `rstd _ rfl
    have hsub := eval_fp32_sub fIter R rfl _ _ (xRow jk) muVal hxEval hmuEval
    have hmul1 := eval_fp32_mul fIter R rfl _ _ (xRow jk - muVal) rstdVal hsub hrstdEval
    have hmul2 := eval_fp32_mul fIter R rfl _ _ ((xRow jk - muVal) * rstdVal) (w jk) hmul1 hwEval
    have hyRhs : Expr.eval fIter yRhs =
        .ok (.float .fp32 (some ((xRow jk - muVal) * rstdVal * w jk + bias.getD (fun _ => 0) jk))) := by
      cases bias with
      | none =>
        have hfb : hasBias = false := by simpa using hbias
        subst hfb
        simpa [yRhs, scaled] using hmul2
      | some b =>
        have hfb : hasBias = true := by simpa using hbias
        subst hfb
        have hbCell : fIter.memory.cell (addr `B k) = .of .fp32 (some (b jk)) := by
          have hne : ∀ j : Fin n, j.val < k → addr `B k ≠ addr `Y (row.val * n + j.val) :=
            fun _ _ => addr_ne_of_region (by name_ne)
          simpa [fIter, fPrev, jk, hFrame _ hne] using hb b rfl jk
        have hbEval : Expr.eval fIter (.index `B [.atIndex (.ident `j)]) =
            .ok (.float .fp32 (some (b jk))) := by
          refine eval_index1 fIter R rfl `B (addr `B 0) n (.ident `j) jk (b jk)
            rfl (eval_ident fIter `j (.integer k) rfl) ?_
          simpa [addr] using hbCell
        simpa [yRhs, scaled] using eval_fp32_add fIter R rfl _ _ _ (b jk) hmul2 hbEval
    have hrowEval : Expr.eval fIter (.ident `row) = .ok (.integer row.val) :=
      eval_ident fIter `row (.integer row.val) (by cases hasBias <;> rfl)
    have hstep := step_store2_global fIter R rfl `Y m n (.ident `row) (.ident `j) yRhs row jk
      ((xRow jk - muVal) * rstdVal * w jk + bias.getD (fun _ => 0) jk)
      (by cases hasBias <;> rfl) hrowEval (eval_ident fIter `j (.integer k) rfl) hyRhs
    let val := Expr.storeCell R (.global 0) .fp32 .fp32
      (some ((xRow jk - muVal) * rstdVal * w jk + bias.getD (fun _ => 0) jk))
    let σ' := σk.putCell (addr `Y (row.val * n + k)) val
    refine ⟨σ', ?_, hRanks, ?_, ?_⟩
    · simp only [execParallelLoop, hPrev, bind, Except.bind, pure, Except.pure,
        body, List.foldlM_cons, List.foldlM_nil]
      erw [hstep]
    · intro j hj
      by_cases heq : j.val = k
      · have hjeq : j = jk := Fin.ext heq
        subst hjeq
        simp [σ', jk, val]
      · have hlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) heq
        have hne : addr `Y (row.val * n + j.val) ≠ addr `Y (row.val * n + k) :=
          addr_ne_of_offset (by omega)
        rw [putCell_cell_ne _ _ _ _ hne, hDone j hlt]
    · intro a ha
      have hne : a ≠ addr `Y (row.val * n + k) := ha jk (Nat.lt_succ_self k)
      have hprev : ∀ j : Fin n, j.val < k → a ≠ addr `Y (row.val * n + j.val) :=
        fun j hj => ha j (Nat.lt_succ_of_lt hj)
      rw [putCell_cell_ne _ _ _ _ hne, hFrame a hprev]

/-- **Per-CTA forward LayerNorm correctness (TileLang, with or without bias).**
For any `m ≤ 2^31`, `0 < n < 2^31`, any `RoundingModel R` representing `n` exactly in FP32,
any row `row : Fin m`, and either bias choice (`hasBias = bias.isSome`), executing
`forwardKernel m n hasBias` (which disables fast math via `forwardKernel_fastMath`) writes:
- `Mean[row] = storeCell R (mean (x row))`,
- `Rstd[row] = storeCell R (invStd (x row))`,
- `Y[row, j] = storeCell R (affine (x row) w bias j)` for all `j : Fin n`,
and preserves every global address outside `Mean[row]`, `Rstd[row]`, and `Y[row, 0..n)`. -/
theorem forward_cta (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (s : DistState) (hr : 0 < s.numRanks)
    (x : Fin m → Row n) (w : Row n) (row : Fin m)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (x row j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ sFinal, execTileLangCta R (forwardKernel m n hasBias) ⟨0, [row.val]⟩ s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      sFinal.cell (addr `Mean row.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x row))) ∧
      sFinal.cell (addr `Rstd row.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x row))) ∧
      (∀ j : Fin n, sFinal.cell (addr `Y (row.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (affine (x row) w bias j))) ∧
      (∀ (reg : Name) (off : Nat),
        addr reg off ≠ addr `Mean row.val →
        addr reg off ≠ addr `Rstd row.val →
        (∀ j : Fin n, addr reg off ≠ addr `Y (row.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  have _ := forwardKernel_fastMath m n hasBias
  let cta : Cta := ⟨0, [row.val]⟩
  rw [execForward_unfold R m n hasBias hm row s hr]
  -- Step 1: 4 fragment allocations
  let fAlloc : Expr.Frame :=
    ⟨s, forwardAllocNames cta m n hasBias row, forwardAllocFixed hasBias, some (.real R)⟩
  have hallocSteps :
      ((forwardBody n hasBias).take 4).foldlM (execTileLangStmt R (forwardAllocList n) cta)
        ⟨s, forwardInitNames m n hasBias row, forwardInitFixed hasBias, some (.real R)⟩ =
      .ok fAlloc := by
    cases hasBias <;>
      simp [forwardBody, forwardAllocList, forwardAllocNames, forwardAllocFixed,
        forwardInitNames, forwardInitFixed, fAlloc, execTileLangStmt, Exec.execStmt_assign,
        Exec.allocate, Exec.region, reg1, reg2,
        Allocation.addr, AllocForm.space, fragAddr, cta, Expr.denseAxes,
        bind, pure, Except.bind, Except.pure]
  -- Step 2: T.copy(X[row, :], x_frag) via signed A5.2
  have hcopySrc : ∀ j : Fin n, (s.cell (addr `X (row.val * n + j.val))).1 = .fp32 := by
    intro j; rw [hx j]; rfl
  obtain ⟨σ1, hcopyRun, hRanks1, hCopyRead, hCopyFrame⟩ :=
    copy_row_to_frag R cta rfl `X `x_frag n (row.val * n) s hcopySrc
  have hcopyStep :
      execTileLangStmt R (forwardAllocList n) cta fAlloc
        (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)]) =
      .ok { fAlloc with memory := σ1 } := by
    have hresX : resolveBufferOperand fAlloc (.index `X [.atIndex (.ident `row), .slice none none]) =
        .ok { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlk : fAlloc.names.lookup `X = some (reg2 (addr `X 0) m n) := by cases hasBias <;> rfl
      have hsub : Ops.evalSubscripts fAlloc.names [.atIndex (.ident `row), .slice none none] =
          .ok [.point (row.val : Int), .range none none] := by cases hasBias <;> rfl
      simp [resolveBufferOperand, copyOperand, hlk, hsub, reg2, select_2d_row_slice `X m n row,
        bind, Except.bind]
    have hresDst : resolveBufferOperand fAlloc (.ident `x_frag) =
        .ok { base := fragAddr cta `x_frag 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlk : fAlloc.names.lookup `x_frag = some (reg1 (fragAddr cta `x_frag 0) n) := by
        cases hasBias <;> rfl
      simp [resolveBufferOperand, copyOperand, hlk, reg1, pure, Except.pure]
    exact execStmt_copy R (forwardAllocList n) cta fAlloc
      (.index `X [.atIndex (.ident `row), .slice none none]) (.ident `x_frag) _ _ σ1 hresX hresDst hcopyRun
  let f1 : Expr.Frame := { fAlloc with memory := σ1 }
  have hxFrag1 : ∀ j : Fin n, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (x row j)) :=
    fun j => (hCopyRead j).trans (hx j)
  -- Step 3: T.reduce_sum(x_frag, sum_x, dim=0, clear=True) via signed A5.5
  obtain ⟨σ2, hred1Run, hRanks2, hRed1Read, hRed1Frame⟩ :=
    reduceSum_frag1D cta `x_frag `sum_x n hn0 f1.names σ1 (x row)
      (by cases hasBias <;> rfl) (by cases hasBias <;> rfl) hxFrag1
  have hred1Step :
      execTileLangStmt R (forwardAllocList n) cta f1
        (.invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok { f1 with memory := σ2 } :=
    execStmt_reduceSum R (forwardAllocList n) cta f1 `x_frag `sum_x σ2 hred1Run
  let f2 : Expr.Frame := { f1 with memory := σ2 }
  -- Step 4: mu = sum_x[0] / N
  have hsumXEval : Expr.eval f2 (.index `sum_x [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (∑ j : Fin n, x row j))) := by
    refine eval_index1 f2 R rfl `sum_x (fragAddr cta `sum_x 0) 1 (.integer 0)
      ⟨0, Nat.zero_lt_one⟩ (∑ j : Fin n, x row j) (by cases hasBias <;> rfl)
      (eval_int f2 0 (by decide)) ?_
    simpa [f2, fragAddr] using hRed1Read
  have hmuRhs : Expr.eval f2 (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer n)) =
      .ok (.float .fp32 (some (mean (x row)))) := by
    simpa [mean] using eval_fp32_div_int f2 R rfl _ n hn _ hNExact hsumXEval
  have hmuStep :
      execTileLangStmt R (forwardAllocList n) cta f2
        (.assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer n))) =
      .ok { f2 with names := (`mu, .float .fp32 (some (mean (x row)))) :: f2.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f2 `mu _ (mean (x row))
      (show `mu ∉ forwardAllocFixed hasBias by cases hasBias <;> decide)
      (by cases hasBias <;> rfl) hmuRhs
  let f3 : Expr.Frame := { f2 with names := (`mu, .float .fp32 (some (mean (x row)))) :: f2.names }
  -- Step 5: Mean[row] = mu
  have hmeanStep :
      execTileLangStmt R (forwardAllocList n) cta f3
        (.assign (.index `Mean [.atIndex (.ident `row)]) (.ident `mu)) =
      .ok { f3 with memory := σ2.putCell (addr `Mean row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x row)))) } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_store1_global f3 R rfl `Mean m (.ident `row) (.ident `mu) row (mean (x row))
      (by cases hasBias <;> rfl) (eval_ident f3 `row (.integer row.val) (by cases hasBias <;> rfl))
      (eval_ident f3 `mu _ rfl)
  let σ3 := σ2.putCell (addr `Mean row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x row))))
  let f4 : Expr.Frame := { f3 with memory := σ3 }
  have hxFrag3 : ∀ j : Fin n, σ3.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (x row j)) := by
    intro j
    have h1 : fragAddr cta `x_frag j.val ≠ addr `Mean row.val := frag_ne_global
    have h2 : fragAddr cta `x_frag j.val ≠ fragAddr cta `sum_x 0 := fragAddr_ne_of_region (by name_ne)
    rw [putCell_cell_ne _ _ _ _ h1, hRed1Frame _ h2, hxFrag1 j]
  -- Step 6: for j in T.Parallel(N): diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
  obtain ⟨σ4, hdiffRun, hRanks4, hDiffRead, hDiffFrame⟩ :=
    diffSqLoop_run R cta m n hasBias row (x row) (mean (x row)) σ3 hxFrag3 n le_rfl
  have hdiffStep :
      execTileLangStmt R (forwardAllocList n) cta f4
        (.loop [`j] `T.Parallel [.pos (.integer n)]
          [.assign (.index `diff_sq [.atIndex (.ident `j)])
            (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))
                          (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)))]) =
      .ok { f4 with memory := σ4 } :=
    execStmt_parallel R (forwardAllocList n) cta f4 `j n hn _ σ4
      (by cases hasBias <;> rfl) (by intro g; rfl) hdiffRun
  let f5 : Expr.Frame := { f4 with memory := σ4 }
  have hdiffVals : ∀ j : Fin n, σ4.cell (fragAddr cta `diff_sq j.val) =
      .of .fp32 (some ((center (x row) j) ^ 2)) :=
    fun j => hDiffRead j j.isLt
  -- Step 7: T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True) via signed A5.5
  obtain ⟨σ5, hred2Run, hRanks5, hRed2Read, hRed2Frame⟩ :=
    reduceSum_frag1D cta `diff_sq `sum_sq n hn0 f5.names σ4 (fun j => (center (x row) j) ^ 2)
      (by cases hasBias <;> rfl) (by cases hasBias <;> rfl) hdiffVals
  have hred2Step :
      execTileLangStmt R (forwardAllocList n) cta f5
        (.invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok { f5 with memory := σ5 } :=
    execStmt_reduceSum R (forwardAllocList n) cta f5 `diff_sq `sum_sq σ5 hred2Run
  let f6 : Expr.Frame := { f5 with memory := σ5 }
  -- Step 8: var = sum_sq[0] / N
  have hsumSqEval : Expr.eval f6 (.index `sum_sq [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (∑ j : Fin n, (center (x row) j) ^ 2))) := by
    refine eval_index1 f6 R rfl `sum_sq (fragAddr cta `sum_sq 0) 1 (.integer 0)
      ⟨0, Nat.zero_lt_one⟩ _ (by cases hasBias <;> rfl) (eval_int f6 0 (by decide)) ?_
    simpa [f6, fragAddr] using hRed2Read
  have hvarRhs : Expr.eval f6 (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer n)) =
      .ok (.float .fp32 (some (variance (x row)))) := by
    simpa [variance, mean] using eval_fp32_div_int f6 R rfl _ n hn _ hNExact hsumSqEval
  have hvarStep :
      execTileLangStmt R (forwardAllocList n) cta f6
        (.assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer n))) =
      .ok { f6 with names := (`var, .float .fp32 (some (variance (x row)))) :: f6.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f6 `var _ (variance (x row))
      (show `var ∉ forwardAllocFixed hasBias by cases hasBias <;> decide)
      (by cases hasBias <;> rfl) hvarRhs
  let f7 : Expr.Frame := { f6 with names := (`var, .float .fp32 (some (variance (x row)))) :: f6.names }
  -- Step 9: rstd = 1.0 / ((var + 1.0e-5) ** 0.5)
  have hrstdRhs : Expr.eval f7
      (.binary .div (.decimal "1.0")
        (.binary .pow (.binary .add (.ident `var) (.decimal "1.0e-5")) (.decimal "0.5"))) =
      .ok (.float .fp32 (some (invStd (x row)))) := by
    rw [← rstd_eq_invStd (x row)]
    exact eval_rstd_expr f7 R rfl (.ident `var) (variance (x row)) (eval_ident f7 `var _ rfl)
  have hrstdStep :
      execTileLangStmt R (forwardAllocList n) cta f7
        (.assign (.variable `rstd)
          (.binary .div (.decimal "1.0")
            (.binary .pow (.binary .add (.ident `var) (.decimal "1.0e-5")) (.decimal "0.5")))) =
      .ok { f7 with names := (`rstd, .float .fp32 (some (invStd (x row)))) :: f7.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f7 `rstd _ (invStd (x row))
      (show `rstd ∉ forwardAllocFixed hasBias by cases hasBias <;> decide)
      (by cases hasBias <;> rfl) hrstdRhs
  let f8 : Expr.Frame := { f7 with names := (`rstd, .float .fp32 (some (invStd (x row)))) :: f7.names }
  -- Step 10: Rstd[row] = rstd
  have hrstdStoreStep :
      execTileLangStmt R (forwardAllocList n) cta f8
        (.assign (.index `Rstd [.atIndex (.ident `row)]) (.ident `rstd)) =
      .ok { f8 with memory := σ5.putCell (addr `Rstd row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x row)))) } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_store1_global f8 R rfl `Rstd m (.ident `row) (.ident `rstd) row (invStd (x row))
      (by cases hasBias <;> rfl) (eval_ident f8 `row (.integer row.val) (by cases hasBias <;> rfl))
      (eval_ident f8 `rstd _ rfl)
  let σ6 := σ5.putCell (addr `Rstd row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x row))))
  let f9 : Expr.Frame := { f8 with memory := σ6 }
  -- Helper: global addresses outside Mean[row] and Rstd[row] are unchanged from s to σ6
  have hglobal6 : ∀ (reg : Name) (off : Nat),
      addr reg off ≠ addr `Mean row.val →
      addr reg off ≠ addr `Rstd row.val →
      σ6.cell (addr reg off) = s.cell (addr reg off) := by
    intro reg off hneM hneR
    rw [putCell_cell_ne _ _ _ _ hneR, hRed2Frame _ global_ne_frag,
      hDiffFrame _ (fun _ _ => global_ne_frag), putCell_cell_ne _ _ _ _ hneM,
      hRed1Frame _ global_ne_frag, hCopyFrame _ (fun _ => global_ne_frag)]
  have hxFrag6 : ∀ j : Fin n, σ6.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (x row j)) := by
    intro j
    have hneR : fragAddr cta `x_frag j.val ≠ addr `Rstd row.val := frag_ne_global
    have hneS : fragAddr cta `x_frag j.val ≠ fragAddr cta `sum_sq 0 := fragAddr_ne_of_region (by name_ne)
    have hneD : ∀ i : Fin n, i.val < n → fragAddr cta `x_frag j.val ≠ fragAddr cta `diff_sq i.val :=
      fun _ _ => fragAddr_ne_of_region (by name_ne)
    rw [putCell_cell_ne _ _ _ _ hneR, hRed2Frame _ hneS, hDiffFrame _ hneD]
    exact hxFrag3 j
  have hw6 : ∀ j : Fin n, σ6.cell (addr `W j.val) = .of .fp32 (some (w j)) :=
    fun j => (hglobal6 `W j.val (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))).trans (hw j)
  have hb6 : ∀ b : Row n, bias = some b → ∀ j : Fin n, σ6.cell (addr `B j.val) = .of .fp32 (some (b j)) :=
    fun b hbeq j =>
      (hglobal6 `B j.val (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))).trans (hb b hbeq j)
  -- Step 11: for j in T.Parallel(N): Y[row, j] = ...
  obtain ⟨σFinal, hYRun, hRanksFinal, hYRead, hYFrame⟩ :=
    forwardYLoop_run R cta m n hasBias row (x row) w bias hbias
      (mean (x row)) (variance (x row)) (invStd (x row)) σ6 hxFrag6 hw6 hb6 n le_rfl
  have hYStep :
      execTileLangStmt R (forwardAllocList n) cta f9
        ((forwardBody n hasBias)[13]!) =
      .ok { f9 with memory := σFinal } := by
    have h13 : (forwardBody n hasBias)[13]! =
        .loop [`j] `T.Parallel [.pos (.integer n)]
          [.assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
            (let scaled := .binary .mul (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
              (.index `W [.atIndex (.ident `j)])
             if hasBias then .binary .add scaled (.index `B [.atIndex (.ident `j)]) else scaled)] := by
      cases hasBias <;> rfl
    rw [h13]
    exact execStmt_parallel R (forwardAllocList n) cta f9 `j n hn _ σFinal
      (by cases hasBias <;> rfl) (by intro g; rfl) hYRun
  -- Chain all 14 statements
  have hfull :
      (forwardBody n hasBias).foldlM (execTileLangStmt R (forwardAllocList n) cta)
        ⟨s, forwardInitNames m n hasBias row, forwardInitFixed hasBias, some (.real R)⟩ =
      .ok { f9 with memory := σFinal } := by
    have hsplit : forwardBody n hasBias = (forwardBody n hasBias).take 4 ++ (forwardBody n hasBias).drop 4 :=
      (List.take_append_drop 4 _).symm
    rw [hsplit, List.foldlM_append, hallocSteps]
    simp only [bind, Except.bind]
    have hdrop : (forwardBody n hasBias).drop 4 =
        [.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)],
         .invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
         .assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer n)),
         .assign (.index `Mean [.atIndex (.ident `row)]) (.ident `mu),
         .loop [`j] `T.Parallel [.pos (.integer n)]
           [.assign (.index `diff_sq [.atIndex (.ident `j)])
             (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))
                           (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)))],
         .invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
         .assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer n)),
         .assign (.variable `rstd)
           (.binary .div (.decimal "1.0")
             (.binary .pow (.binary .add (.ident `var) (.decimal "1.0e-5")) (.decimal "0.5"))),
         .assign (.index `Rstd [.atIndex (.ident `row)]) (.ident `rstd),
         (forwardBody n hasBias)[13]!] := by
      cases hasBias <;> rfl
    rw [hdrop]
    simp only [List.foldlM_cons, List.foldlM_nil, bind, Except.bind]
    rw [hcopyStep]; dsimp only
    rw [hred1Step]; dsimp only
    rw [hmuStep]; dsimp only
    rw [hmeanStep]; dsimp only
    rw [hdiffStep]; dsimp only
    rw [hred2Step]; dsimp only
    rw [hvarStep]; dsimp only
    rw [hrstdStep]; dsimp only
    rw [hrstdStoreStep]; dsimp only
    rw [hYStep]; rfl
  refine ⟨σFinal, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hfull]; rfl
  · exact hRanksFinal.trans (hRanks5.trans (hRanks4.trans (hRanks2.trans hRanks1)))
  · rw [hYFrame _ (fun _ _ => addr_ne_of_region (by name_ne))]
    have hneRM : addr `Mean row.val ≠ addr `Rstd row.val := addr_ne_of_region (by name_ne)
    rw [putCell_cell_ne _ _ _ _ hneRM, hRed2Frame _ global_ne_frag,
      hDiffFrame _ (fun _ _ => global_ne_frag), putCell_cell_eq]
  · rw [hYFrame _ (fun _ _ => addr_ne_of_region (by name_ne)), putCell_cell_eq]
  · intro j
    simpa [affine, normalized, center] using hYRead j j.isLt
  · intro reg off hneM hneR hneY
    rw [hYFrame _ (fun j _ => hneY j)]
    exact hglobal6 reg off hneM hneR

/-- Sequential whole-grid execution of `forwardKernel m n hasBias` across a CTA row schedule. -/
def runForwardGrid (R : RoundingModel) (m n : Nat) (hasBias : Bool) :
    List (Fin m) → DistState → Except String DistState
  | [], s => .ok s
  | r :: rest, s => do
      let s' ← execTileLangCta R (forwardKernel m n hasBias) ⟨0, [r.val]⟩ s
      runForwardGrid R m n hasBias rest s'

private theorem runForwardGrid_prefix (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (x : Fin m → Row n) (w : Row n) (order : List (Fin m)) (hnodup : order.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ r ∈ order, ∀ j : Fin n, s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ sFinal, runForwardGrid R m n hasBias order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ r ∈ order, sFinal.cell (addr `Mean r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x r)))) ∧
      (∀ r ∈ order, sFinal.cell (addr `Rstd r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x r)))) ∧
      (∀ r ∈ order, ∀ j : Fin n, sFinal.cell (addr `Y (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (affine (x r) w bias j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ r ∈ order, addr reg off ≠ addr `Mean r.val ∧
                      addr reg off ≠ addr `Rstd r.val ∧
                      ∀ j : Fin n, addr reg off ≠ addr `Y (r.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, by simp, by simp, by simp⟩
  | cons r rest ih =>
    rcases List.nodup_cons.mp hnodup with ⟨hrnot, hnd_rest⟩
    obtain ⟨s', hstep, hRanks', hM', hR', hY', hFrame'⟩ :=
      forward_cta R m n hm hn0 hn hNExact hasBias bias hbias s hr x w r
        (hx r List.mem_cons_self) hw hb
    have hx' : ∀ r' ∈ rest, ∀ j : Fin n, s'.cell (addr `X (r'.val * n + j.val)) = .of .fp32 (some (x r' j)) :=
      fun r' hr' j =>
        (hFrame' `X _ (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hx r' (List.mem_cons_of_mem r hr') j)
    have hw' : ∀ j : Fin n, s'.cell (addr `W j.val) = .of .fp32 (some (w j)) :=
      fun j =>
        (hFrame' `W _ (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hw j)
    have hb' : ∀ b : Row n, bias = some b → ∀ j : Fin n, s'.cell (addr `B j.val) = .of .fp32 (some (b j)) :=
      fun b hbeq j =>
        (hFrame' `B _ (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hb b hbeq j)
    obtain ⟨sFinal, hRun, hRanks, hM, hR, hY, hFrame⟩ :=
      ih hnd_rest s' (hRanks' ▸ hr) hx' hw' hb'
    refine ⟨sFinal, ?_, hRanks.trans hRanks', ?_, ?_, ?_, ?_⟩
    · simp only [runForwardGrid, hstep, bind, Except.bind]; exact hRun
    · intro a ha
      by_cases hm' : a ∈ rest
      · exact hM a hm'
      · have hEq : a = r := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `Mean a.val (fun b hb' => ⟨addr_ne_of_offset (fun h => hm' (Fin.ext h ▸ hb')),
          addr_ne_of_region (by name_ne), fun _ => addr_ne_of_region (by name_ne)⟩)]
        exact hM'
    · intro a ha
      by_cases hm' : a ∈ rest
      · exact hR a hm'
      · have hEq : a = r := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `Rstd a.val (fun b hb' => ⟨addr_ne_of_region (by name_ne),
          addr_ne_of_offset (fun h => hm' (Fin.ext h ▸ hb')),
          fun _ => addr_ne_of_region (by name_ne)⟩)]
        exact hR'
    · intro a ha j
      by_cases hm' : a ∈ rest
      · exact hY a hm' j
      · have hEq : a = r := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `Y (a.val * n + j.val) (fun b hb' => ⟨addr_ne_of_region (by name_ne),
          addr_ne_of_region (by name_ne),
          fun j' => addr_ne_of_offset (rowCol_ne (fun h => hm' (h ▸ hb')))⟩)]
        exact hY' j
    · intro reg off haway
      have hrest := hFrame reg off (fun b hb' => haway b (List.mem_cons_of_mem r hb'))
      obtain ⟨h1, h2, h3⟩ := haway r List.mem_cons_self
      exact hrest.trans (hFrame' reg off h1 h2 h3)

/-- **Headline (TileLang forward LayerNorm, whole-grid, arbitrary permutation schedule).**
Covers both `layernorm_forward_bias` (`hasBias = true`, `bias = some b`) and
`layernorm_forward_nobias` (`hasBias = false`, `bias = none`). Writes exact `Mean`, `Rstd`,
and `Y = affine x w bias` across all `m × n` entries and preserves every other global address. -/
theorem forward_grid (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (x : Fin m → Row n) (w : Row n) (order : List (Fin m))
    (hnodup : order.Nodup) (hcovers : ∀ r : Fin m, r ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ sFinal, runForwardGrid R m n hasBias order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ r : Fin m, sFinal.cell (addr `Mean r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x r)))) ∧
      (∀ r : Fin m, sFinal.cell (addr `Rstd r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x r)))) ∧
      (∀ (r : Fin m) (j : Fin n), sFinal.cell (addr `Y (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (affine (x r) w bias j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ r : Fin m, addr reg off ≠ addr `Mean r.val) →
        (∀ r : Fin m, addr reg off ≠ addr `Rstd r.val) →
        (∀ (r : Fin m) (j : Fin n), addr reg off ≠ addr `Y (r.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  obtain ⟨sFinal, hRun, hRanks, hM, hR, hY, hFrame⟩ :=
    runForwardGrid_prefix R m n hm hn0 hn hNExact hasBias bias hbias x w order hnodup s hr
      (fun r _ => hx r) hw hb
  exact ⟨sFinal, hRun, hRanks,
    fun r => hM r (hcovers r),
    fun r => hR r (hcovers r),
    fun r => hY r (hcovers r),
    fun reg off h1 h2 h3 => hFrame reg off (fun r _ => ⟨h1 r, h2 r, h3 r⟩)⟩

/-- Canonical ascending forward grid schedule `[0, 1, ..., m - 1]`. -/
theorem forward_grid_canonical (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (x : Fin m → Row n) (w : Row n) (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ sFinal, runForwardGrid R m n hasBias (List.finRange m) s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ r : Fin m, sFinal.cell (addr `Mean r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x r)))) ∧
      (∀ r : Fin m, sFinal.cell (addr `Rstd r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x r)))) ∧
      (∀ (r : Fin m) (j : Fin n), sFinal.cell (addr `Y (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (affine (x r) w bias j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ r : Fin m, addr reg off ≠ addr `Mean r.val) →
        (∀ r : Fin m, addr reg off ≠ addr `Rstd r.val) →
        (∀ (r : Fin m) (j : Fin n), addr reg off ≠ addr `Y (r.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) :=
  forward_grid R m n hm hn0 hn hNExact hasBias bias hbias x w (List.finRange m)
    (List.nodup_finRange m) List.mem_finRange s hr hx hw hb

/-- **Signed A5.7 permutation-invariance for both `T.Parallel(N)` loops of `forwardKernel`.** -/
theorem forward_parallel_perm (R : RoundingModel) (cta : Cta) (row n : Nat) (muVal rstdVal : ℝ)
    (hasBias : Bool) (σ : DistState) :
    let diffIt : Fin n → Segment := fun j =>
      (Ops.writeContract (.cta cta) True {fragAddr cta `x_frag j.val} {fragAddr cta `diff_sq j.val}
        (fun f _ =>
          let xv := (Ops.readFloat .fp32 (f (fragAddr cta `x_frag j.val))).unbotD 0
          .of .fp32 (some ((xv - muVal) * (xv - muVal))))).segment
    let yIt : Fin n → Segment := fun j =>
      (Ops.writeContract (.cta cta) True
        ({fragAddr cta `x_frag j.val, addr `W j.val} ∪ if hasBias then {addr `B j.val} else ∅)
        {addr `Y (row * n + j.val)}
        (fun f _ =>
          let xv := (Ops.readFloat .fp32 (f (fragAddr cta `x_frag j.val))).unbotD 0
          let wv := (Ops.readFloat .fp32 (f (addr `W j.val))).unbotD 0
          let bv := if hasBias then (Ops.readFloat .fp32 (f (addr `B j.val))).unbotD 0 else 0
          Expr.storeCell R (.global 0) .fp32 .fp32 (some ((xv - muVal) * rstdVal * wv + bv)))).segment
    (Parallel.Obligation diffIt (List.finRange n) σ ∧
      ∀ order : List (Fin n), order.Perm (List.finRange n) →
        Parallel.runAll (order.map diffIt) σ = Parallel.runAll ((List.finRange n).map diffIt) σ) ∧
    (Parallel.Obligation yIt (List.finRange n) σ ∧
      ∀ order : List (Fin n), order.Perm (List.finRange n) →
        Parallel.runAll (order.map yIt) σ = Parallel.runAll ((List.finRange n).map yIt) σ) := by
  constructor
  · refine parallel_perm_invariant (.cta cta) (fun _ => True) _ _ _ (fun j => ?_) (fun i j hne => ?_) σ
    · refine Ops.writeContract_sound (fun _ => ⟨⟨cta, rfl⟩, ?_⟩) ?_
      · intro p hp; simp only [Set.mem_singleton_iff] at hp; subst hp
        rw [ViewName.visible_iff_accessible]; simp [fragAddr, Accessible, Agent.within, Agent.cta?]
      · intro f f' hf p _
        simp only [hf _ (Set.mem_singleton _)]
    · rw [Set.disjoint_singleton_left]
      rintro (h1 | h2)
      · exact fragAddr_ne_of_region (by name_ne) h1
      · exact fragAddr_ne_of_offset (Fin.val_ne_of_ne hne) h2
  · refine parallel_perm_invariant (.cta cta) (fun _ => True) _ _ _ (fun j => ?_) (fun i j hne => ?_) σ
    · refine Ops.writeContract_sound (fun _ => ⟨⟨cta, rfl⟩, ?_⟩) ?_
      · intro p hp; simp only [Set.mem_singleton_iff] at hp; subst hp
        rw [ViewName.visible_iff_accessible]; exact accessible_global _ _
      · intro f f' hf p _
        have hfx : f (fragAddr cta `x_frag j.val) = f' (fragAddr cta `x_frag j.val) :=
          hf _ (Or.inl (Set.mem_insert _ _))
        have hfw : f (addr `W j.val) = f' (addr `W j.val) :=
          hf _ (Or.inl (Set.mem_insert_of_mem _ (Set.mem_singleton _)))
        cases hasBias
        · simp [hfx, hfw]
        · have hfb : f (addr `B j.val) = f' (addr `B j.val) :=
            hf _ (Or.inr (Set.mem_singleton _))
          simp [hfx, hfw, hfb]
    · rw [Set.disjoint_singleton_left]
      rintro ((h1 | h2) | h3)
      · rcases h1 with hx | hw
        · exact global_ne_frag hx
        · exact addr_ne_of_region (by name_ne) hw
      · cases hasBias
        · exact h2
        · exact addr_ne_of_region (by name_ne) h2
      · exact addr_ne_of_offset (by omega) h3

/-! ## 7. Backward input gradient (`dx`) correctness -/

private def bwdXAllocList (n : Nat) : List Allocation :=
  [ ⟨`x_frag, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`dy_frag, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`g_frag, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`z_frag, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`gz_frag, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`sum_g, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`sum_gz, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]

private def bwdXInitNames (m n : Nat) (row : Fin m) : List (Name × Expr.Scalar) :=
  [(`row, .integer row.val),
   (`DY, reg2 (addr `DY 0) m n), (`X, reg2 (addr `X 0) m n), (`W, reg1 (addr `W 0) n),
   (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m),
   (`DX, reg2 (addr `DX 0) m n)]

private def bwdXInitFixed : List Name := [`DY, `X, `W, `Mean, `Rstd, `DX, `row]

private def bwdXAllocNames (cta : Cta) (m n : Nat) (row : Fin m) : List (Name × Expr.Scalar) :=
  [(`sum_gz, reg1 (fragAddr cta `sum_gz 0) 1),
   (`sum_g, reg1 (fragAddr cta `sum_g 0) 1),
   (`gz_frag, reg1 (fragAddr cta `gz_frag 0) n),
   (`z_frag, reg1 (fragAddr cta `z_frag 0) n),
   (`g_frag, reg1 (fragAddr cta `g_frag 0) n),
   (`dy_frag, reg1 (fragAddr cta `dy_frag 0) n),
   (`x_frag, reg1 (fragAddr cta `x_frag 0) n)] ++ bwdXInitNames m n row

private def bwdXAllocFixed : List Name :=
  [`sum_gz, `sum_g, `gz_frag, `z_frag, `g_frag, `dy_frag, `x_frag] ++ bwdXInitFixed

private theorem backwardXKernel_context (m n : Nat) :
    (backwardXKernel m n).kernelContext =
      .ok ⟨[.integer m], [`row], [.integer 128, .integer 1, .integer 1]⟩ := by
  with_unfolding_all rfl

private theorem backwardXKernel_allocations (m n : Nat) :
    (backwardXKernel m n).allocations = .ok (bwdXAllocList n) := by
  with_unfolding_all rfl

private theorem execBackwardX_unfold (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (row : Fin m) (s : DistState) (hr : 0 < s.numRanks) :
    execTileLangCta R (backwardXKernel m n) ⟨0, [row.val]⟩ s =
      (do
        let f ← (backwardXBody n).foldlM
          (execTileLangStmt R (bwdXAllocList n) ⟨0, [row.val]⟩)
          ⟨s, bwdXInitNames m n row, bwdXInitFixed, some (.real R)⟩
        pure f.memory) := by
  have h1 : decide (0 < s.numRanks) = true := decide_eq_true hr
  have hp : decide (0 < m) = true := decide_eq_true (Nat.zero_lt_of_lt row.isLt)
  have h3 : decide (m ≤ 2 ^ 31) = true := decide_eq_true hm
  let pre : List Statement := [
    .annotate `DY (.list [.integer m, .integer n]) (.ident `T.float32),
    .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
    .annotate `W (.list [.integer n]) (.ident `T.float32),
    .annotate `Mean (.list [.integer m]) (.ident `T.float32),
    .annotate `Rstd (.list [.integer m]) (.ident `T.float32),
    .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)])]
  have hDef : (backwardXKernel m n).definition = .direct ⟨`layernorm_backward_x,
      [.required `DY, .required `X, .required `W, .required `Mean, .required `Rstd],
      pre ++ [.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (backwardXBody n),
              .ret (.ident `DX)]⟩ := rfl
  have hMode : (backwardXKernel m n).mode = .tileLang := rfl
  have hpreOf : Params.preludeOf (pre ++
      [.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (backwardXBody n),
       .ret (.ident `DX)]) = pre := rfl
  have hten : tensorsAt (fun x => x.toString) 0
      [.required `DY, .required `X, .required `W, .required `Mean, .required `Rstd] pre =
      .ok [(`DY, reg2 (addr `DY 0) m n), (`X, reg2 (addr `X 0) m n), (`W, reg1 (addr `W 0) n),
           (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m), (`DX, reg2 (addr `DX 0) m n)] := by
    have hpre : Params.readPrelude {} pre = .ok {
        annotations := [
          (`DY, .list [.integer m, .integer n], .ident `T.float32),
          (`X, .list [.integer m, .integer n], .ident `T.float32),
          (`W, .list [.integer n], .ident `T.float32),
          (`Mean, .list [.integer m], .ident `T.float32),
          (`Rstd, .list [.integer m], .ident `T.float32)]
        created := [(`DX, .list [.integer m, .integer n], .ident `T.float32)] } := rfl
    unfold tensorsAt; rw [hpre]
    simp [pre, List.all, List.filterMap, List.lookup, List.mapM, List.mapM.loop,
      List.reverse, List.reverseAux, List.length, Exec.region, Expr.denseAxes,
      reg1, reg2, addr, name_str_beq, bind, pure, Except.bind, Except.pure]
  have hcb : Scale.checkArmBindings [`DY, `X, `W, `Mean, `Rstd, `DX, `row] (backwardXBody n) = .ok () :=
    Scale.checkArmBindings_of_noBranchPlainBinds _ rfl
  have hnodup : ([`DY, `X, `W, `Mean, `Rstd, `DX, `row] : List Name).Nodup := by decide
  have hprep : Exec.prepare (backwardXKernel m n) 0 = .ok
      ⟨[m], [`row],
       [(`DY, reg2 (addr `DY 0) m n), (`X, reg2 (addr `X 0) m n), (`W, reg1 (addr `W 0) n),
        (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m), (`DX, reg2 (addr `DX 0) m n)],
       bwdXAllocList n, backwardXBody n⟩ := by
    unfold Exec.prepare
    rw [backwardXKernel_accepted m n, hDef, backwardXKernel_context m n, backwardXKernel_allocations m n]
    dsimp only [bind, pure, Except.bind, Except.pure]
    rw [hpreOf, List.drop_left]
    dsimp only [List.all, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
      bind, pure, Except.bind, Except.pure]
    rw [hp, h3]
    simp only [Bool.and_true, ↓reduceIte]
    rw [hten]
    dsimp only [List.map, List.nil_append, List.cons_append, bind, pure, Except.bind, Except.pure]
    rw [if_pos hnodup, hcb]
    rfl
  rw [backwardX_execCta]
  unfold Program.execCta
  rw [hMode, hprep]
  simp only [bwdXInitNames, bwdXInitFixed,
    runCta, Exec.execStmts_fold, execTileLangStmt,
    List.all, List.length, List.zip, List.zipWith, List.map, List.flatMap, List.cons_append, List.nil_append,
    h1, show decide (row.val < m) = true from decide_eq_true row.isLt,
    beq_self_eq_true, Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  rfl

private theorem bwdXPrepLoop_run (R : RoundingModel) (cta : Cta) (m n : Nat) (row : Fin m)
    (xRow dyRow w : Row n) (muVal rstdVal : ℝ) (σ : DistState)
    (hx : ∀ j : Fin n, σ.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xRow j)))
    (hdy : ∀ j : Fin n, σ.cell (fragAddr cta `dy_frag j.val) = .of .fp32 (some (dyRow j)))
    (hw : ∀ j : Fin n, σ.cell (addr `W j.val) = .of .fp32 (some (w j))) :
    let f0 : Expr.Frame :=
      { memory := σ
        names := (`rstd, .float .fp32 (some rstdVal)) ::
                 (`mu, .float .fp32 (some muVal)) :: bwdXAllocNames cta m n row
        fixed := bwdXAllocFixed
        floats := some (.real R) }
    let body : List Statement :=
      [ .assign (.index `z_frag [.atIndex (.ident `j)])
          (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd)),
        .assign (.index `g_frag [.atIndex (.ident `j)])
          (.binary .mul (.index `dy_frag [.atIndex (.ident `j)]) (.index `W [.atIndex (.ident `j)])),
        .assign (.index `gz_frag [.atIndex (.ident `j)])
          (.binary .mul (.index `g_frag [.atIndex (.ident `j)]) (.index `z_frag [.atIndex (.ident `j)])) ]
    ∀ (k : Nat), k ≤ n →
      ∃ σk, execParallelLoop `j body k f0 = .ok { f0 with memory := σk } ∧
        σk.numRanks = σ.numRanks ∧
        (∀ j : Fin n, j.val < k →
          σk.cell (fragAddr cta `z_frag j.val) = .of .fp32 (some ((xRow j - muVal) * rstdVal)) ∧
          σk.cell (fragAddr cta `g_frag j.val) = .of .fp32 (some (dyRow j * w j)) ∧
          σk.cell (fragAddr cta `gz_frag j.val) =
            .of .fp32 (some (dyRow j * w j * ((xRow j - muVal) * rstdVal)))) ∧
        (∀ a : Addr,
          (∀ j : Fin n, j.val < k → a ≠ fragAddr cta `z_frag j.val ∧
                                    a ≠ fragAddr cta `g_frag j.val ∧
                                    a ≠ fragAddr cta `gz_frag j.val) →
          σk.cell a = σ.cell a) := by
  intro f0 body k
  induction k with
  | zero =>
    intro _
    exact ⟨σ, rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hPrev, hRanks, hDone, hFrame⟩ := ih (Nat.le_of_succ_le hk)
    let jk : Fin n := ⟨k, hk⟩
    let fPrev : Expr.Frame := { f0 with memory := σk }
    let fIter : Expr.Frame := { fPrev with names := (`j, .integer k) :: fPrev.names, fixed := `j :: fPrev.fixed }
    let zv := (xRow jk - muVal) * rstdVal
    let gv := dyRow jk * w jk
    let gzv := gv * zv
    have hxj : fIter.memory.cell (fragAddr cta `x_frag k) = .of .fp32 (some (xRow jk)) := by
      have hne : ∀ j : Fin n, j.val < k →
          fragAddr cta `x_frag k ≠ fragAddr cta `z_frag j.val ∧
          fragAddr cta `x_frag k ≠ fragAddr cta `g_frag j.val ∧
          fragAddr cta `x_frag k ≠ fragAddr cta `gz_frag j.val :=
        fun _ _ => ⟨fragAddr_ne_of_region (by name_ne), fragAddr_ne_of_region (by name_ne),
          fragAddr_ne_of_region (by name_ne)⟩
      simpa [fIter, fPrev, jk, hFrame _ hne] using hx jk
    have hxEval : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (xRow jk))) := by
      refine eval_index1 fIter R rfl `x_frag (fragAddr cta `x_frag 0) n (.ident `j) jk (xRow jk)
        rfl (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [fragAddr] using hxj
    have hzRhs := eval_fp32_mul fIter R rfl _ _ (xRow jk - muVal) rstdVal
      (eval_fp32_sub fIter R rfl _ _ (xRow jk) muVal hxEval (eval_ident fIter `mu _ rfl))
      (eval_ident fIter `rstd _ rfl)
    have hstep1 := step_store1_frag fIter R rfl cta `z_frag n (.ident `j) _ jk zv
      rfl (eval_ident fIter `j (.integer k) rfl) hzRhs
    let σk1 := σk.putCell (fragAddr cta `z_frag k) (.of .fp32 (some zv))
    let fIter1 : Expr.Frame := { fIter with memory := σk1 }
    have hdyj : σk1.cell (fragAddr cta `dy_frag k) = .of .fp32 (some (dyRow jk)) := by
      have h1 : fragAddr cta `dy_frag k ≠ fragAddr cta `z_frag k := fragAddr_ne_of_region (by name_ne)
      have hne : ∀ j : Fin n, j.val < k →
          fragAddr cta `dy_frag k ≠ fragAddr cta `z_frag j.val ∧
          fragAddr cta `dy_frag k ≠ fragAddr cta `g_frag j.val ∧
          fragAddr cta `dy_frag k ≠ fragAddr cta `gz_frag j.val :=
        fun _ _ => ⟨fragAddr_ne_of_region (by name_ne), fragAddr_ne_of_region (by name_ne),
          fragAddr_ne_of_region (by name_ne)⟩
      rw [putCell_cell_ne _ _ _ _ h1, hFrame _ hne]; exact hdy jk
    have hwj : σk1.cell (addr `W k) = .of .fp32 (some (w jk)) := by
      have h1 : addr `W k ≠ fragAddr cta `z_frag k := global_ne_frag
      have hne : ∀ j : Fin n, j.val < k →
          addr `W k ≠ fragAddr cta `z_frag j.val ∧
          addr `W k ≠ fragAddr cta `g_frag j.val ∧
          addr `W k ≠ fragAddr cta `gz_frag j.val :=
        fun _ _ => ⟨global_ne_frag, global_ne_frag, global_ne_frag⟩
      rw [putCell_cell_ne _ _ _ _ h1, hFrame _ hne]; exact hw jk
    have hdyEval : Expr.eval fIter1 (.index `dy_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (dyRow jk))) := by
      refine eval_index1 fIter1 R rfl `dy_frag (fragAddr cta `dy_frag 0) n (.ident `j) jk (dyRow jk)
        rfl (eval_ident fIter1 `j (.integer k) rfl) ?_
      simpa [fIter1, fragAddr] using hdyj
    have hwEval : Expr.eval fIter1 (.index `W [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (w jk))) := by
      refine eval_index1 fIter1 R rfl `W (addr `W 0) n (.ident `j) jk (w jk)
        rfl (eval_ident fIter1 `j (.integer k) rfl) ?_
      simpa [fIter1, addr] using hwj
    have hgRhs := eval_fp32_mul fIter1 R rfl _ _ (dyRow jk) (w jk) hdyEval hwEval
    have hstep2 := step_store1_frag fIter1 R rfl cta `g_frag n (.ident `j) _ jk gv
      rfl (eval_ident fIter1 `j (.integer k) rfl) hgRhs
    let σk2 := σk1.putCell (fragAddr cta `g_frag k) (.of .fp32 (some gv))
    let fIter2 : Expr.Frame := { fIter with memory := σk2 }
    have hgEval : Expr.eval fIter2 (.index `g_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some gv)) := by
      refine eval_index1 fIter2 R rfl `g_frag (fragAddr cta `g_frag 0) n (.ident `j) jk gv
        rfl (eval_ident fIter2 `j (.integer k) rfl) ?_
      change σk2.cell (fragAddr cta `g_frag (0 + k)) = .of .fp32 (some gv)
      rw [Nat.zero_add]; exact putCell_cell_eq _ _ _
    have hzEval : Expr.eval fIter2 (.index `z_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some zv)) := by
      refine eval_index1 fIter2 R rfl `z_frag (fragAddr cta `z_frag 0) n (.ident `j) jk zv
        rfl (eval_ident fIter2 `j (.integer k) rfl) ?_
      have hne : fragAddr cta `z_frag k ≠ fragAddr cta `g_frag k := fragAddr_ne_of_region (by name_ne)
      change σk2.cell (fragAddr cta `z_frag (0 + k)) = .of .fp32 (some zv)
      rw [Nat.zero_add, putCell_cell_ne _ _ _ _ hne, putCell_cell_eq]
    have hgzRhs := eval_fp32_mul fIter2 R rfl _ _ gv zv hgEval hzEval
    have hstep3 := step_store1_frag fIter2 R rfl cta `gz_frag n (.ident `j) _ jk gzv
      rfl (eval_ident fIter2 `j (.integer k) rfl) hgzRhs
    let σ' := σk2.putCell (fragAddr cta `gz_frag k) (.of .fp32 (some gzv))
    refine ⟨σ', ?_, hRanks, ?_, ?_⟩
    · simp only [execParallelLoop, hPrev, bind, Except.bind, pure, Except.pure,
        body, List.foldlM_cons, List.foldlM_nil]
      erw [hstep1]
      dsimp only
      erw [hstep2]
      dsimp only
      erw [hstep3]
    · intro j hj
      by_cases heq : j.val = k
      · have hjeq : j = jk := Fin.ext heq
        subst hjeq
        have h1 : fragAddr cta `z_frag k ≠ fragAddr cta `gz_frag k := fragAddr_ne_of_region (by name_ne)
        have h2 : fragAddr cta `z_frag k ≠ fragAddr cta `g_frag k := fragAddr_ne_of_region (by name_ne)
        have h3 : fragAddr cta `g_frag k ≠ fragAddr cta `gz_frag k := fragAddr_ne_of_region (by name_ne)
        refine ⟨?_, ?_, ?_⟩
        · change σ'.cell (fragAddr cta `z_frag k) = _; rw [putCell_cell_ne _ _ _ _ h1, putCell_cell_ne _ _ _ _ h2, putCell_cell_eq]
        · change σ'.cell (fragAddr cta `g_frag k) = _; rw [putCell_cell_ne _ _ _ _ h3, putCell_cell_eq]
        · change σ'.cell (fragAddr cta `gz_frag k) = _; exact putCell_cell_eq _ _ _
      · have hlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) heq
        obtain ⟨hzOld, hgOld, hgzOld⟩ := hDone j hlt
        refine ⟨?_, ?_, ?_⟩
        · rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)),
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)),
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset heq), hzOld]
        · rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)),
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset heq),
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)), hgOld]
        · rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset heq),
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)),
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)), hgzOld]
    · intro a ha
      obtain ⟨h1, h2, h3⟩ := ha jk (Nat.lt_succ_self k)
      rw [putCell_cell_ne _ _ _ _ h3, putCell_cell_ne _ _ _ _ h2, putCell_cell_ne _ _ _ _ h1]
      exact hFrame a (fun j hj => ha j (Nat.lt_succ_of_lt hj))

private theorem bwdXOutLoop_run (R : RoundingModel) (cta : Cta) (m n : Nat) (row : Fin m)
    (gVal zVal : Row n) (muVal rstdVal mgVal mgzVal : ℝ) (σ : DistState)
    (hg : ∀ j : Fin n, σ.cell (fragAddr cta `g_frag j.val) = .of .fp32 (some (gVal j)))
    (hz : ∀ j : Fin n, σ.cell (fragAddr cta `z_frag j.val) = .of .fp32 (some (zVal j))) :
    let f0 : Expr.Frame :=
      { memory := σ
        names := (`mean_gz, .float .fp32 (some mgzVal)) ::
                 (`mean_g, .float .fp32 (some mgVal)) ::
                 (`rstd, .float .fp32 (some rstdVal)) ::
                 (`mu, .float .fp32 (some muVal)) :: bwdXAllocNames cta m n row
        fixed := bwdXAllocFixed
        floats := some (.real R) }
    let body : List Statement :=
      [ .assign (.index `DX [.atIndex (.ident `row), .atIndex (.ident `j)])
          (.binary .mul
            (.binary .sub
              (.binary .sub (.index `g_frag [.atIndex (.ident `j)]) (.ident `mean_g))
              (.binary .mul (.index `z_frag [.atIndex (.ident `j)]) (.ident `mean_gz)))
            (.ident `rstd)) ]
    ∀ (k : Nat), k ≤ n →
      ∃ σk, execParallelLoop `j body k f0 = .ok { f0 with memory := σk } ∧
        σk.numRanks = σ.numRanks ∧
        (∀ j : Fin n, j.val < k →
          σk.cell (addr `DX (row.val * n + j.val)) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (some ((gVal j - mgVal - zVal j * mgzVal) * rstdVal))) ∧
        (∀ a : Addr, (∀ j : Fin n, j.val < k → a ≠ addr `DX (row.val * n + j.val)) →
          σk.cell a = σ.cell a) := by
  intro f0 body k
  induction k with
  | zero =>
    intro _
    exact ⟨σ, rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hPrev, hRanks, hDone, hFrame⟩ := ih (Nat.le_of_succ_le hk)
    let jk : Fin n := ⟨k, hk⟩
    let fPrev : Expr.Frame := { f0 with memory := σk }
    let fIter : Expr.Frame := { fPrev with names := (`j, .integer k) :: fPrev.names, fixed := `j :: fPrev.fixed }
    have hgCell : σk.cell (fragAddr cta `g_frag k) = .of .fp32 (some (gVal jk)) := by
      simpa [jk, hFrame _ (fun _ _ => frag_ne_global)] using hg jk
    have hzCell : σk.cell (fragAddr cta `z_frag k) = .of .fp32 (some (zVal jk)) := by
      simpa [jk, hFrame _ (fun _ _ => frag_ne_global)] using hz jk
    have hgEval : Expr.eval fIter (.index `g_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (gVal jk))) := by
      refine eval_index1 fIter R rfl `g_frag (fragAddr cta `g_frag 0) n (.ident `j) jk (gVal jk)
        rfl (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [fIter, fPrev, fragAddr] using hgCell
    have hzEval : Expr.eval fIter (.index `z_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (zVal jk))) := by
      refine eval_index1 fIter R rfl `z_frag (fragAddr cta `z_frag 0) n (.ident `j) jk (zVal jk)
        rfl (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [fIter, fPrev, fragAddr] using hzCell
    have hrhs := eval_fp32_mul fIter R rfl _ _ _ rstdVal
      (eval_fp32_sub fIter R rfl _ _ _ _
        (eval_fp32_sub fIter R rfl _ _ (gVal jk) mgVal hgEval (eval_ident fIter `mean_g _ rfl))
        (eval_fp32_mul fIter R rfl _ _ (zVal jk) mgzVal hzEval (eval_ident fIter `mean_gz _ rfl)))
      (eval_ident fIter `rstd _ rfl)
    have hstep := step_store2_global fIter R rfl `DX m n (.ident `row) (.ident `j) _ row jk
      ((gVal jk - mgVal - zVal jk * mgzVal) * rstdVal)
      rfl (eval_ident fIter `row (.integer row.val) rfl) (eval_ident fIter `j (.integer k) rfl) hrhs
    let val := Expr.storeCell R (.global 0) .fp32 .fp32
      (some ((gVal jk - mgVal - zVal jk * mgzVal) * rstdVal))
    let σ' := σk.putCell (addr `DX (row.val * n + k)) val
    refine ⟨σ', ?_, hRanks, ?_, ?_⟩
    · simp only [execParallelLoop, hPrev, bind, Except.bind, pure, Except.pure,
        body, List.foldlM_cons, List.foldlM_nil]
      erw [hstep]
    · intro j hj
      by_cases heq : j.val = k
      · have hjeq : j = jk := Fin.ext heq; subst hjeq
        simp [σ', jk, val]
      · have hlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) heq
        rw [putCell_cell_ne _ _ _ _ (addr_ne_of_offset (by omega : row.val * n + j.val ≠ row.val * n + k)),
          hDone j hlt]
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jk (Nat.lt_succ_self k)),
        hFrame a (fun j hj => ha j (Nat.lt_succ_of_lt hj))]

/-- General per-CTA execution of `backwardXKernel m n` for arbitrary supplied `muVal` and `rstdVal`
in `Mean[row]` and `Rstd[row]` (used both for the positive correctness theorem and the stale-`rstd`
negative control). -/
theorem backwardX_cta_raw (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (s : DistState) (hr : 0 < s.numRanks)
    (xRow dyRow w : Row n) (muVal rstdVal : ℝ) (row : Fin m)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xRow j)))
    (hdy : ∀ j : Fin n, s.cell (addr `DY (row.val * n + j.val)) = .of .fp32 (some (dyRow j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hmean : s.cell (addr `Mean row.val) = .of .fp32 (some muVal))
    (hrstd : s.cell (addr `Rstd row.val) = .of .fp32 (some rstdVal)) :
    let g := fun j : Fin n => dyRow j * w j
    let z := fun j : Fin n => (xRow j - muVal) * rstdVal
    ∃ sFinal, execTileLangCta R (backwardXKernel m n) ⟨0, [row.val]⟩ s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ j : Fin n, sFinal.cell (addr `DX (row.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some ((g j - mean g - z j * mean (fun k => g k * z k)) * rstdVal))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ j : Fin n, addr reg off ≠ addr `DX (row.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  have _ := backwardXKernel_fastMath m n
  intro g z
  let cta : Cta := ⟨0, [row.val]⟩
  rw [execBackwardX_unfold R m n hm row s hr]
  let fAlloc : Expr.Frame :=
    ⟨s, bwdXAllocNames cta m n row, bwdXAllocFixed, some (.real R)⟩
  have hallocSteps :
      ((backwardXBody n).take 7).foldlM (execTileLangStmt R (bwdXAllocList n) cta)
        ⟨s, bwdXInitNames m n row, bwdXInitFixed, some (.real R)⟩ = .ok fAlloc := by
    simp [backwardXBody, bwdXAllocList, bwdXAllocNames, bwdXAllocFixed,
      bwdXInitNames, bwdXInitFixed, fAlloc, execTileLangStmt, Exec.execStmt_assign,
      Exec.allocate, Exec.region, reg1, reg2,
      Allocation.addr, AllocForm.space, fragAddr, cta, Expr.denseAxes,
      bind, pure, Except.bind, Except.pure]
  -- T.copy(X[row, :], x_frag)
  obtain ⟨σ1, hcopy1Run, hRanks1, hCopy1Read, hCopy1Frame⟩ :=
    copy_row_to_frag R cta rfl `X `x_frag n (row.val * n) s (fun j => by rw [hx j]; rfl)
  have hcopy1Step :
      execTileLangStmt R (bwdXAllocList n) cta fAlloc
        (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)]) =
      .ok { fAlloc with memory := σ1 } := by
    have hsub : Ops.evalSubscripts fAlloc.names [.atIndex (.ident `row), .slice none none] =
        .ok [.point (row.val : Int), .range none none] := by rfl
    have hresX : resolveBufferOperand fAlloc (.index `X [.atIndex (.ident `row), .slice none none]) =
        .ok { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlk : fAlloc.names.lookup `X = some (reg2 (addr `X 0) m n) := rfl
      simp [resolveBufferOperand, copyOperand, hlk, reg2, hsub, select_2d_row_slice `X m n row, bind, Except.bind]
    have hresDst : resolveBufferOperand fAlloc (.ident `x_frag) =
        .ok { base := fragAddr cta `x_frag 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlk : fAlloc.names.lookup `x_frag = some (reg1 (fragAddr cta `x_frag 0) n) := rfl
      simp [resolveBufferOperand, copyOperand, hlk, reg1, pure, Except.pure]
    exact execStmt_copy R (bwdXAllocList n) cta fAlloc
      (.index `X [.atIndex (.ident `row), .slice none none]) (.ident `x_frag) _ _ σ1 hresX hresDst hcopy1Run
  let f1 : Expr.Frame := { fAlloc with memory := σ1 }
  -- T.copy(DY[row, :], dy_frag)
  have hdy1 : ∀ j : Fin n, σ1.cell (addr `DY (row.val * n + j.val)) = .of .fp32 (some (dyRow j)) :=
    fun j => (hCopy1Frame _ (fun _ => global_ne_frag)).trans (hdy j)
  obtain ⟨σ2, hcopy2Run, hRanks2, hCopy2Read, hCopy2Frame⟩ :=
    copy_row_to_frag R cta rfl `DY `dy_frag n (row.val * n) σ1 (fun j => by rw [hdy1 j]; rfl)
  have hcopy2Step :
      execTileLangStmt R (bwdXAllocList n) cta f1
        (.invoke `T.copy [.pos (.index `DY [.atIndex (.ident `row), .slice none none]), .pos (.ident `dy_frag)]) =
      .ok { f1 with memory := σ2 } := by
    have hsub : Ops.evalSubscripts f1.names [.atIndex (.ident `row), .slice none none] =
        .ok [.point (row.val : Int), .range none none] := by rfl
    have hresDY : resolveBufferOperand f1 (.index `DY [.atIndex (.ident `row), .slice none none]) =
        .ok { base := addr `DY (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlk : f1.names.lookup `DY = some (reg2 (addr `DY 0) m n) := rfl
      simp [resolveBufferOperand, copyOperand, hlk, reg2, hsub, select_2d_row_slice `DY m n row, bind, Except.bind]
    have hresDst : resolveBufferOperand f1 (.ident `dy_frag) =
        .ok { base := fragAddr cta `dy_frag 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlk : f1.names.lookup `dy_frag = some (reg1 (fragAddr cta `dy_frag 0) n) := rfl
      simp [resolveBufferOperand, copyOperand, hlk, reg1, pure, Except.pure]
    exact execStmt_copy R (bwdXAllocList n) cta f1
      (.index `DY [.atIndex (.ident `row), .slice none none]) (.ident `dy_frag) _ _ σ2 hresDY hresDst hcopy2Run
  let f2 : Expr.Frame := { f1 with memory := σ2 }
  -- mu = Mean[row]; rstd = Rstd[row]
  have hmean2 : σ2.cell (addr `Mean row.val) = .of .fp32 (some muVal) :=
    (hCopy2Frame _ (fun _ => global_ne_frag)).trans ((hCopy1Frame _ (fun _ => global_ne_frag)).trans hmean)
  have hrstd2 : σ2.cell (addr `Rstd row.val) = .of .fp32 (some rstdVal) :=
    (hCopy2Frame _ (fun _ => global_ne_frag)).trans ((hCopy1Frame _ (fun _ => global_ne_frag)).trans hrstd)
  have hmuEval : Expr.eval f2 (.index `Mean [.atIndex (.ident `row)]) = .ok (.float .fp32 (some muVal)) := by
    refine eval_index1 f2 R rfl `Mean (addr `Mean 0) m (.ident `row) row muVal
      rfl (eval_ident f2 `row (.integer row.val) rfl) ?_
    simpa [f2, addr] using hmean2
  have hmuStep :
      execTileLangStmt R (bwdXAllocList n) cta f2
        (.assign (.variable `mu) (.index `Mean [.atIndex (.ident `row)])) =
      .ok { f2 with names := (`mu, .float .fp32 (some muVal)) :: f2.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f2 `mu _ muVal (show `mu ∉ bwdXAllocFixed by decide) rfl hmuEval
  let f3 : Expr.Frame := { f2 with names := (`mu, .float .fp32 (some muVal)) :: f2.names }
  have hrstdEval : Expr.eval f3 (.index `Rstd [.atIndex (.ident `row)]) = .ok (.float .fp32 (some rstdVal)) := by
    refine eval_index1 f3 R rfl `Rstd (addr `Rstd 0) m (.ident `row) row rstdVal
      rfl (eval_ident f3 `row (.integer row.val) rfl) ?_
    simpa [f3, f2, addr] using hrstd2
  have hrstdStep :
      execTileLangStmt R (bwdXAllocList n) cta f3
        (.assign (.variable `rstd) (.index `Rstd [.atIndex (.ident `row)])) =
      .ok { f3 with names := (`rstd, .float .fp32 (some rstdVal)) :: f3.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f3 `rstd _ rstdVal (show `rstd ∉ bwdXAllocFixed by decide) rfl hrstdEval
  let f4 : Expr.Frame := { f3 with names := (`rstd, .float .fp32 (some rstdVal)) :: f3.names }
  -- Prep parallel loop
  have hx2 : ∀ j : Fin n, σ2.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xRow j)) :=
    fun j => (hCopy2Frame _ (fun _ => fragAddr_ne_of_region (by name_ne))).trans ((hCopy1Read j).trans (hx j))
  have hdy2 : ∀ j : Fin n, σ2.cell (fragAddr cta `dy_frag j.val) = .of .fp32 (some (dyRow j)) :=
    fun j => (hCopy2Read j).trans (hdy1 j)
  have hw2 : ∀ j : Fin n, σ2.cell (addr `W j.val) = .of .fp32 (some (w j)) :=
    fun j => (hCopy2Frame _ (fun _ => global_ne_frag)).trans ((hCopy1Frame _ (fun _ => global_ne_frag)).trans (hw j))
  obtain ⟨σ3, hprepRun, hRanks3, hPrepRead, hPrepFrame⟩ :=
    bwdXPrepLoop_run R cta m n row xRow dyRow w muVal rstdVal σ2 hx2 hdy2 hw2 n le_rfl
  have hprepStep :
      execTileLangStmt R (bwdXAllocList n) cta f4 ((backwardXBody n)[11]!) =
      .ok { f4 with memory := σ3 } :=
    execStmt_parallel R (bwdXAllocList n) cta f4 `j n hn _ σ3
      (by rfl) (by intro g; rfl) hprepRun
  let f5 : Expr.Frame := { f4 with memory := σ3 }
  -- T.reduce_sum(g_frag, sum_g, dim=0, clear=True)
  obtain ⟨σ4, hredG, hRanks4, hRedGRead, hRedGFrame⟩ :=
    reduceSum_frag1D cta `g_frag `sum_g n hn0 f5.names σ3 g rfl rfl (fun j => (hPrepRead j j.isLt).2.1)
  have hredGStep :
      execTileLangStmt R (bwdXAllocList n) cta f5
        (.invoke `T.reduce_sum [.pos (.ident `g_frag), .pos (.ident `sum_g),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok { f5 with memory := σ4 } :=
    execStmt_reduceSum R (bwdXAllocList n) cta f5 `g_frag `sum_g σ4 hredG
  let f6 : Expr.Frame := { f5 with memory := σ4 }
  -- T.reduce_sum(gz_frag, sum_gz, dim=0, clear=True)
  have hgz4 : ∀ j : Fin n, σ4.cell (fragAddr cta `gz_frag j.val) = .of .fp32 (some (g j * z j)) :=
    fun j => (hRedGFrame _ (fragAddr_ne_of_region (by name_ne))).trans (hPrepRead j j.isLt).2.2
  obtain ⟨σ5, hredGZ, hRanks5, hRedGZRead, hRedGZFrame⟩ :=
    reduceSum_frag1D cta `gz_frag `sum_gz n hn0 f6.names σ4 (fun j => g j * z j) rfl rfl hgz4
  have hredGZStep :
      execTileLangStmt R (bwdXAllocList n) cta f6
        (.invoke `T.reduce_sum [.pos (.ident `gz_frag), .pos (.ident `sum_gz),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok { f6 with memory := σ5 } :=
    execStmt_reduceSum R (bwdXAllocList n) cta f6 `gz_frag `sum_gz σ5 hredGZ
  let f7 : Expr.Frame := { f6 with memory := σ5 }
  -- mean_g = sum_g[0] / N; mean_gz = sum_gz[0] / N
  have hsumGEval : Expr.eval f7 (.index `sum_g [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (∑ j : Fin n, g j))) := by
    refine eval_index1 f7 R rfl `sum_g (fragAddr cta `sum_g 0) 1 (.integer 0)
      ⟨0, Nat.zero_lt_one⟩ _ rfl (eval_int f7 0 (by decide)) ?_
    have hne : fragAddr cta `sum_g 0 ≠ fragAddr cta `sum_gz 0 := fragAddr_ne_of_region (by name_ne)
    change σ5.cell (fragAddr cta `sum_g 0) = _
    rw [hRedGZFrame _ hne]
    exact hRedGRead
  have hmgStep :
      execTileLangStmt R (bwdXAllocList n) cta f7
        (.assign (.variable `mean_g) (.binary .div (.index `sum_g [.atIndex (.integer 0)]) (.integer n))) =
      .ok { f7 with names := (`mean_g, .float .fp32 (some (mean g))) :: f7.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f7 `mean_g _ (mean g) (show `mean_g ∉ bwdXAllocFixed by decide) rfl
      (by simpa [mean] using eval_fp32_div_int f7 R rfl _ n hn _ hNExact hsumGEval)
  let f8 : Expr.Frame := { f7 with names := (`mean_g, .float .fp32 (some (mean g))) :: f7.names }
  have hsumGZEval : Expr.eval f8 (.index `sum_gz [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (∑ j : Fin n, g j * z j))) := by
    refine eval_index1 f8 R rfl `sum_gz (fragAddr cta `sum_gz 0) 1 (.integer 0)
      ⟨0, Nat.zero_lt_one⟩ _ rfl (eval_int f8 0 (by decide)) ?_
    simpa [f8, f7, fragAddr] using hRedGZRead
  have hmgzStep :
      execTileLangStmt R (bwdXAllocList n) cta f8
        (.assign (.variable `mean_gz) (.binary .div (.index `sum_gz [.atIndex (.integer 0)]) (.integer n))) =
      .ok { f8 with names := (`mean_gz, .float .fp32 (some (mean (fun k => g k * z k)))) :: f8.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f8 `mean_gz _ (mean (fun k => g k * z k)) (show `mean_gz ∉ bwdXAllocFixed by decide) rfl
      (by simpa [mean] using eval_fp32_div_int f8 R rfl _ n hn _ hNExact hsumGZEval)
  let f9 : Expr.Frame :=
    { f8 with names := (`mean_gz, .float .fp32 (some (mean (fun k => g k * z k)))) :: f8.names }
  -- Output parallel loop
  have hg5 : ∀ j : Fin n, σ5.cell (fragAddr cta `g_frag j.val) = .of .fp32 (some (g j)) := fun j =>
    (hRedGZFrame _ (fragAddr_ne_of_region (by name_ne))).trans
      ((hRedGFrame _ (fragAddr_ne_of_region (by name_ne))).trans (hPrepRead j j.isLt).2.1)
  have hz5 : ∀ j : Fin n, σ5.cell (fragAddr cta `z_frag j.val) = .of .fp32 (some (z j)) := fun j =>
    (hRedGZFrame _ (fragAddr_ne_of_region (by name_ne))).trans
      ((hRedGFrame _ (fragAddr_ne_of_region (by name_ne))).trans (hPrepRead j j.isLt).1)
  obtain ⟨σFinal, hOutRun, hRanksFinal, hOutRead, hOutFrame⟩ :=
    bwdXOutLoop_run R cta m n row g z muVal rstdVal (mean g) (mean (fun k => g k * z k)) σ5
      hg5 hz5 n le_rfl
  have hOutStep :
      execTileLangStmt R (bwdXAllocList n) cta f9 ((backwardXBody n)[16]!) =
      .ok { f9 with memory := σFinal } :=
    execStmt_parallel R (bwdXAllocList n) cta f9 `j n hn _ σFinal
      (by rfl) (by intro g; rfl) hOutRun
  have hfull :
      (backwardXBody n).foldlM (execTileLangStmt R (bwdXAllocList n) cta)
        ⟨s, bwdXInitNames m n row, bwdXInitFixed, some (.real R)⟩ =
      .ok { f9 with memory := σFinal } := by
    have hsplit : backwardXBody n = (backwardXBody n).take 7 ++ (backwardXBody n).drop 7 :=
      (List.take_append_drop 7 _).symm
    rw [hsplit, List.foldlM_append, hallocSteps]
    simp only [bind, Except.bind]
    have hdrop : (backwardXBody n).drop 7 =
        [.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)],
         .invoke `T.copy [.pos (.index `DY [.atIndex (.ident `row), .slice none none]), .pos (.ident `dy_frag)],
         .assign (.variable `mu) (.index `Mean [.atIndex (.ident `row)]),
         .assign (.variable `rstd) (.index `Rstd [.atIndex (.ident `row)]),
         (backwardXBody n)[11]!,
         .invoke `T.reduce_sum [.pos (.ident `g_frag), .pos (.ident `sum_g),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
         .invoke `T.reduce_sum [.pos (.ident `gz_frag), .pos (.ident `sum_gz),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
         .assign (.variable `mean_g) (.binary .div (.index `sum_g [.atIndex (.integer 0)]) (.integer n)),
         .assign (.variable `mean_gz) (.binary .div (.index `sum_gz [.atIndex (.integer 0)]) (.integer n)),
         (backwardXBody n)[16]!] := rfl
    rw [hdrop]
    simp only [List.foldlM_cons, List.foldlM_nil, bind, Except.bind]
    rw [hcopy1Step]; dsimp only
    rw [hcopy2Step]; dsimp only
    rw [hmuStep]; dsimp only
    rw [hrstdStep]; dsimp only
    rw [hprepStep]; dsimp only
    rw [hredGStep]; dsimp only
    rw [hredGZStep]; dsimp only
    rw [hmgStep]; dsimp only
    rw [hmgzStep]; dsimp only
    rw [hOutStep]; rfl
  refine ⟨σFinal, ?_, ?_, ?_, ?_⟩
  · rw [hfull]; rfl
  · exact hRanksFinal.trans (hRanks5.trans (hRanks4.trans (hRanks3.trans (hRanks2.trans hRanks1))))
  · exact fun j => hOutRead j j.isLt
  · intro reg off hneDX
    rw [hOutFrame _ (fun j _ => hneDX j),
      hRedGZFrame _ global_ne_frag, hRedGFrame _ global_ne_frag,
      hPrepFrame _ (fun _ _ => ⟨global_ne_frag, global_ne_frag, global_ne_frag⟩),
      hCopy2Frame _ (fun _ => global_ne_frag), hCopy1Frame _ (fun _ => global_ne_frag)]

/-- **Per-CTA backward input-gradient correctness (`dx`, TileLang).**
Given saved `Mean[row] = mean (x row)` and `Rstd[row] = invStd (x row)`, `backwardXKernel m n`
writes `DX[row, j] = storeCell R (inputGrad (x row) w (dy row) j)` for every `j : Fin n`
and preserves every global address outside `DX[row, 0..n)`. -/
theorem backwardX_cta (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (s : DistState) (hr : 0 < s.numRanks)
    (x dy : Fin m → Row n) (w : Row n) (row : Fin m)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (x row j)))
    (hdy : ∀ j : Fin n, s.cell (addr `DY (row.val * n + j.val)) = .of .fp32 (some (dy row j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hmean : s.cell (addr `Mean row.val) = .of .fp32 (some (mean (x row))))
    (hrstd : s.cell (addr `Rstd row.val) = .of .fp32 (some (invStd (x row)))) :
    ∃ sFinal, execTileLangCta R (backwardXKernel m n) ⟨0, [row.val]⟩ s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ j : Fin n, sFinal.cell (addr `DX (row.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (inputGrad (x row) w (dy row) j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ j : Fin n, addr reg off ≠ addr `DX (row.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  simpa [inputGrad, normalized, center] using
    backwardX_cta_raw R m n hm hn0 hn hNExact s hr (x row) (dy row) w
      (mean (x row)) (invStd (x row)) row hx hdy hw hmean hrstd

/-- Sequential whole-grid execution of `backwardXKernel m n` across a CTA row schedule. -/
def runBackwardXGrid (R : RoundingModel) (m n : Nat) :
    List (Fin m) → DistState → Except String DistState
  | [], s => .ok s
  | r :: rest, s => do
      let s' ← execTileLangCta R (backwardXKernel m n) ⟨0, [r.val]⟩ s
      runBackwardXGrid R m n rest s'

private theorem runBackwardXGrid_prefix (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (x dy : Fin m → Row n) (w : Row n) (order : List (Fin m)) (hnodup : order.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ r ∈ order, ∀ j : Fin n, s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hdy : ∀ r ∈ order, ∀ j : Fin n, s.cell (addr `DY (r.val * n + j.val)) = .of .fp32 (some (dy r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hmean : ∀ r ∈ order, s.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))))
    (hrstd : ∀ r ∈ order, s.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) :
    ∃ sFinal, runBackwardXGrid R m n order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ r ∈ order, ∀ j : Fin n, sFinal.cell (addr `DX (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (inputGrad (x r) w (dy r) j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ r ∈ order, ∀ j : Fin n, addr reg off ≠ addr `DX (r.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, by simp⟩
  | cons r rest ih =>
    rcases List.nodup_cons.mp hnodup with ⟨hrnot, hnd_rest⟩
    obtain ⟨s', hstep, hRanks', hDX', hFrame'⟩ :=
      backwardX_cta R m n hm hn0 hn hNExact s hr x dy w r
        (hx r List.mem_cons_self) (hdy r List.mem_cons_self) hw
        (hmean r List.mem_cons_self) (hrstd r List.mem_cons_self)
    obtain ⟨sFinal, hRun, hRanks, hDX, hFrame⟩ :=
      ih hnd_rest s' (hRanks' ▸ hr)
        (fun a ha j => (hFrame' `X _ (fun _ => addr_ne_of_region (by name_ne))).trans
          (hx a (List.mem_cons_of_mem r ha) j))
        (fun a ha j => (hFrame' `DY _ (fun _ => addr_ne_of_region (by name_ne))).trans
          (hdy a (List.mem_cons_of_mem r ha) j))
        (fun j => (hFrame' `W _ (fun _ => addr_ne_of_region (by name_ne))).trans (hw j))
        (fun a ha => (hFrame' `Mean _ (fun _ => addr_ne_of_region (by name_ne))).trans
          (hmean a (List.mem_cons_of_mem r ha)))
        (fun a ha => (hFrame' `Rstd _ (fun _ => addr_ne_of_region (by name_ne))).trans
          (hrstd a (List.mem_cons_of_mem r ha)))
    refine ⟨sFinal, ?_, hRanks.trans hRanks', ?_, ?_⟩
    · simp only [runBackwardXGrid, hstep, bind, Except.bind]; exact hRun
    · intro a ha j
      by_cases hm' : a ∈ rest
      · exact hDX a hm' j
      · have hEq : a = r := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `DX (a.val * n + j.val)
          (fun b hb' j' => addr_ne_of_offset (rowCol_ne (fun h => hm' (h ▸ hb'))))]
        exact hDX' j
    · intro reg off haway
      exact (hFrame reg off (fun b hb' => haway b (List.mem_cons_of_mem r hb'))).trans
        (hFrame' reg off (haway r List.mem_cons_self))

/-- **Headline (TileLang backward `dx`, whole-grid, arbitrary permutation schedule).** -/
theorem backwardX_grid (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (x dy : Fin m → Row n) (w : Row n) (order : List (Fin m))
    (hnodup : order.Nodup) (hcovers : ∀ r : Fin m, r ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hdy : ∀ (r : Fin m) (j : Fin n), s.cell (addr `DY (r.val * n + j.val)) = .of .fp32 (some (dy r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hmean : ∀ r : Fin m, s.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))))
    (hrstd : ∀ r : Fin m, s.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) :
    ∃ sFinal, runBackwardXGrid R m n order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ (r : Fin m) (j : Fin n), sFinal.cell (addr `DX (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (inputGrad (x r) w (dy r) j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ (r : Fin m) (j : Fin n), addr reg off ≠ addr `DX (r.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  obtain ⟨sFinal, hRun, hRanks, hDX, hFrame⟩ :=
    runBackwardXGrid_prefix R m n hm hn0 hn hNExact x dy w order hnodup s hr
      (fun r _ => hx r) (fun r _ => hdy r) hw (fun r _ => hmean r) (fun r _ => hrstd r)
  exact ⟨sFinal, hRun, hRanks, fun r => hDX r (hcovers r),
    fun reg off h => hFrame reg off (fun r _ => h r)⟩

/-- Derivative corollary: the `DX` values produced by `backwardX_grid` are the exact Fréchet
derivative of `affine` (`HasDerivAt` from `Backward.inputGrad_correct`) for either bias choice. -/
theorem backwardX_grid_hasDerivAt (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (x dy : Fin m → Row n) (w : Row n) (bias : Option (Row n)) (order : List (Fin m))
    (hnodup : order.Nodup) (hcovers : ∀ r : Fin m, r ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hdy : ∀ (r : Fin m) (j : Fin n), s.cell (addr `DY (r.val * n + j.val)) = .of .fp32 (some (dy r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hmean : ∀ r : Fin m, s.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))))
    (hrstd : ∀ r : Fin m, s.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) :
    ∃ sFinal, runBackwardXGrid R m n order s = .ok sFinal ∧
      (∀ (r : Fin m) (j : Fin n), sFinal.cell (addr `DX (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (inputGrad (x r) w (dy r) j))) ∧
      (∀ (r : Fin m) (h : Row n),
        HasDerivAt (fun t => ∑ j, dy r j * affine (fun k => x r k + t * h k) w bias j)
          (∑ j, inputGrad (x r) w (dy r) j * h j) 0) := by
  obtain ⟨sFinal, hRun, _, hDX, _⟩ :=
    backwardX_grid R m n hm hn0 hn hNExact x dy w order hnodup hcovers s hr hx hdy hw hmean hrstd
  exact ⟨sFinal, hRun, hDX, fun r h => inputGrad_correct hn0 (x r) w (dy r) h bias⟩

/-- **Signed A5.7 permutation-invariance for both `T.Parallel(N)` loops of `backwardXKernel`.** -/
theorem backwardX_parallel_perm (R : RoundingModel) (cta : Cta) (row n : Nat)
    (muVal rstdVal mgVal mgzVal : ℝ) (σ : DistState) :
    let prepIt : Fin n → Segment := fun j =>
      (Ops.writeContract (.cta cta) True
        {fragAddr cta `x_frag j.val, fragAddr cta `dy_frag j.val, addr `W j.val}
        {fragAddr cta `z_frag j.val, fragAddr cta `g_frag j.val, fragAddr cta `gz_frag j.val}
        (fun f p =>
          let xv := (Ops.readFloat .fp32 (f (fragAddr cta `x_frag j.val))).unbotD 0
          let dyv := (Ops.readFloat .fp32 (f (fragAddr cta `dy_frag j.val))).unbotD 0
          let wv := (Ops.readFloat .fp32 (f (addr `W j.val))).unbotD 0
          let zv := (xv - muVal) * rstdVal
          let gv := dyv * wv
          if p = fragAddr cta `z_frag j.val then .of .fp32 (some zv)
          else if p = fragAddr cta `g_frag j.val then .of .fp32 (some gv)
          else .of .fp32 (some (gv * zv)))).segment
    let outIt : Fin n → Segment := fun j =>
      (Ops.writeContract (.cta cta) True
        {fragAddr cta `g_frag j.val, fragAddr cta `z_frag j.val}
        {addr `DX (row * n + j.val)}
        (fun f _ =>
          let gv := (Ops.readFloat .fp32 (f (fragAddr cta `g_frag j.val))).unbotD 0
          let zv := (Ops.readFloat .fp32 (f (fragAddr cta `z_frag j.val))).unbotD 0
          Expr.storeCell R (.global 0) .fp32 .fp32 (some ((gv - mgVal - zv * mgzVal) * rstdVal)))).segment
    (Parallel.Obligation prepIt (List.finRange n) σ ∧
      ∀ order : List (Fin n), order.Perm (List.finRange n) →
        Parallel.runAll (order.map prepIt) σ = Parallel.runAll ((List.finRange n).map prepIt) σ) ∧
    (Parallel.Obligation outIt (List.finRange n) σ ∧
      ∀ order : List (Fin n), order.Perm (List.finRange n) →
        Parallel.runAll (order.map outIt) σ = Parallel.runAll ((List.finRange n).map outIt) σ) := by
  constructor
  · refine parallel_perm_invariant (.cta cta) (fun _ => True) _ _ _ (fun j => ?_) (fun i j hne => ?_) σ
    · refine Ops.writeContract_sound (fun _ => ⟨⟨cta, rfl⟩, ?_⟩) ?_
      · intro p hp
        rcases hp with rfl | rfl | rfl <;>
          (rw [ViewName.visible_iff_accessible]; simp [fragAddr, Accessible, Agent.within, Agent.cta?])
      · intro f f' hf p _
        have hx := hf _ (Set.mem_insert _ _)
        have hdy := hf _ (Set.mem_insert_of_mem _ (Set.mem_insert _ _))
        have hw := hf _ (Set.mem_insert_of_mem _ (Set.mem_insert_of_mem _ (Set.mem_singleton _)))
        simp [hx, hdy, hw]
    · rw [Set.disjoint_left]
      intro p hp hq
      rcases hp with rfl | rfl | rfl <;>
        rcases hq with (h | h | h) | (h | h | h)
      all_goals first
        | exact fragAddr_ne_of_region (by name_ne) h
        | exact frag_ne_global h
        | exact fragAddr_ne_of_offset (Fin.val_ne_of_ne hne) h
  · refine parallel_perm_invariant (.cta cta) (fun _ => True) _ _ _ (fun j => ?_) (fun i j hne => ?_) σ
    · refine Ops.writeContract_sound (fun _ => ⟨⟨cta, rfl⟩, ?_⟩) ?_
      · intro p hp; simp only [Set.mem_singleton_iff] at hp; subst hp
        rw [ViewName.visible_iff_accessible]; exact accessible_global _ _
      · intro f f' hf p _
        have hg := hf _ (Set.mem_insert _ _)
        have hz := hf _ (Set.mem_insert_of_mem _ (Set.mem_singleton _))
        simp [hg, hz]
    · rw [Set.disjoint_singleton_left]
      rintro ((h1 | h2) | h3)
      · exact global_ne_frag h1
      · exact global_ne_frag h2
      · exact addr_ne_of_offset (by omega) h3

/-! ## 8. Backward affine gradients (`dgamma`, optional `dbeta`) correctness -/

private def bwdAffAllocList (m : Nat) (hasBias : Bool) : List Allocation :=
  if hasBias then
    [ ⟨`dw_terms, .fragment (.list [.integer m]) (.ident `T.float32)⟩,
      ⟨`db_terms, .fragment (.list [.integer m]) (.ident `T.float32)⟩,
      ⟨`sum_dw, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
      ⟨`sum_db, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]
  else
    [ ⟨`dw_terms, .fragment (.list [.integer m]) (.ident `T.float32)⟩,
      ⟨`sum_dw, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]

private def bwdAffInitNames (m n : Nat) (hasBias : Bool) (col : Fin n) : List (Name × Expr.Scalar) :=
  if hasBias then
    [(`col, .integer col.val),
     (`DY, reg2 (addr `DY 0) m n), (`X, reg2 (addr `X 0) m n),
     (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m),
     (`DB, reg1 (addr `DB 0) n), (`DW, reg1 (addr `DW 0) n)]
  else
    [(`col, .integer col.val),
     (`DY, reg2 (addr `DY 0) m n), (`X, reg2 (addr `X 0) m n),
     (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m),
     (`DW, reg1 (addr `DW 0) n)]

private def bwdAffInitFixed (hasBias : Bool) : List Name :=
  if hasBias then [`DY, `X, `Mean, `Rstd, `DB, `DW, `col] else [`DY, `X, `Mean, `Rstd, `DW, `col]

private def bwdAffAllocNames (cta : Cta) (m n : Nat) (hasBias : Bool) (col : Fin n) :
    List (Name × Expr.Scalar) :=
  (if hasBias then
    [(`sum_db, reg1 (fragAddr cta `sum_db 0) 1),
     (`sum_dw, reg1 (fragAddr cta `sum_dw 0) 1),
     (`db_terms, reg1 (fragAddr cta `db_terms 0) m),
     (`dw_terms, reg1 (fragAddr cta `dw_terms 0) m)]
  else
    [(`sum_dw, reg1 (fragAddr cta `sum_dw 0) 1),
     (`dw_terms, reg1 (fragAddr cta `dw_terms 0) m)]) ++ bwdAffInitNames m n hasBias col

private def bwdAffAllocFixed (hasBias : Bool) : List Name :=
  (if hasBias then [`sum_db, `sum_dw, `db_terms, `dw_terms] else [`sum_dw, `dw_terms]) ++
    bwdAffInitFixed hasBias

private theorem backwardAffineKernel_context (m n : Nat) (hasBias : Bool) :
    (backwardAffineKernel m n hasBias).kernelContext =
      .ok ⟨[.integer n], [`col], [.integer 128, .integer 1, .integer 1]⟩ := by
  cases hasBias <;> with_unfolding_all rfl

private theorem backwardAffineKernel_allocations (m n : Nat) (hasBias : Bool) :
    (backwardAffineKernel m n hasBias).allocations = .ok (bwdAffAllocList m hasBias) := by
  cases hasBias <;> with_unfolding_all rfl

private theorem execBackwardAffine_unfold (R : RoundingModel) (m n : Nat) (hasBias : Bool)
    (hn : n ≤ 2 ^ 31) (col : Fin n) (s : DistState) (hr : 0 < s.numRanks) :
    execTileLangCta R (backwardAffineKernel m n hasBias) ⟨0, [col.val]⟩ s =
      (do
        let f ← (backwardAffineBody m hasBias).foldlM
          (execTileLangStmt R (bwdAffAllocList m hasBias) ⟨0, [col.val]⟩)
          ⟨s, bwdAffInitNames m n hasBias col, bwdAffInitFixed hasBias, some (.real R)⟩
        pure f.memory) := by
  rw [backwardAffine_execCta]
  unfold Program.execCta Exec.prepare
  rw [backwardAffineKernel_accepted m n hasBias, backwardAffineKernel_context m n hasBias,
    backwardAffineKernel_allocations m n hasBias]
  have hempty1 : (`T.empty == `T.const || `T.empty == `T.dynamic) = false := rfl
  have hempty2 : (`T.empty == `T.empty) = true := rfl
  have h1 : decide (0 < s.numRanks) = true := decide_eq_true hr
  have hp : decide (0 < n) = true := decide_eq_true (Nat.zero_lt_of_lt col.isLt)
  have h3 : decide (n ≤ 2 ^ 31) = true := decide_eq_true hn
  have hcb : ∀ (b : Bool) (outer : List Name),
      Scale.checkArmBindings outer (backwardAffineBody m b) = .ok () := by
    intro b outer; cases b <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  cases hasBias <;> (
    simp only [backwardAffineKernel, backwardAffineBiasTemplate, backwardAffineNoBiasTemplate,
      bwdAffInitNames, bwdAffInitFixed, reg1, reg2, addr, Exec.region,
      Params.preludeOf, Params.readPrelude, tensorsAt, runCta, Exec.execStmts_fold, execTileLangStmt,
      List.all, List.filterMap, hp, hempty1, hempty2, h1, h3,
      beq_self_eq_true, Bool.and_true, ↓reduceIte,
      Bool.false_eq_true, List.nil_append, List.cons_append, List.drop,
      List.length, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.lookup,
      List.zip, hcb, bind, pure, Except.bind, Except.pure]
    simp [name_str_beq, Expr.denseAxes, List.mapM.loop, List.reverse,
      List.reverseAux, bind, pure, Except.bind, Except.pure])

private theorem bwdAffLoop_run (R : RoundingModel) (cta : Cta) (m n : Nat) (hasBias : Bool)
    (col : Fin n) (x dy : Fin m → Row n) (σ : DistState)
    (hx : ∀ r : Fin m, σ.cell (addr `X (r.val * n + col.val)) = .of .fp32 (some (x r col)))
    (hdy : ∀ r : Fin m, σ.cell (addr `DY (r.val * n + col.val)) = .of .fp32 (some (dy r col)))
    (hmean : ∀ r : Fin m, σ.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))))
    (hrstd : ∀ r : Fin m, σ.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) :
    let f0 : Expr.Frame :=
      ⟨σ, bwdAffAllocNames cta m n hasBias col, bwdAffAllocFixed hasBias, some (.real R)⟩
    let dwStmt : Statement :=
      .assign (.index `dw_terms [.atIndex (.ident `r)])
        (.binary .mul (.index `DY [.atIndex (.ident `r), .atIndex (.ident `col)])
          (.binary .mul
            (.binary .sub (.index `X [.atIndex (.ident `r), .atIndex (.ident `col)])
              (.index `Mean [.atIndex (.ident `r)]))
            (.index `Rstd [.atIndex (.ident `r)])))
    let body : List Statement :=
      if hasBias then
        [dwStmt, .assign (.index `db_terms [.atIndex (.ident `r)])
                   (.index `DY [.atIndex (.ident `r), .atIndex (.ident `col)])]
      else [dwStmt]
    ∀ (k : Nat), k ≤ m →
      ∃ σk, execParallelLoop `r body k f0 = .ok { f0 with memory := σk } ∧
        σk.numRanks = σ.numRanks ∧
        (∀ r : Fin m, r.val < k →
          σk.cell (fragAddr cta `dw_terms r.val) =
            .of .fp32 (some (dy r col * normalized (x r) col)) ∧
          (hasBias = true → σk.cell (fragAddr cta `db_terms r.val) = .of .fp32 (some (dy r col)))) ∧
        (∀ a : Addr,
          (∀ r : Fin m, r.val < k → a ≠ fragAddr cta `dw_terms r.val ∧
                                    (hasBias = true → a ≠ fragAddr cta `db_terms r.val)) →
          σk.cell a = σ.cell a) := by
  intro f0 dwStmt body k
  induction k with
  | zero =>
    intro _
    exact ⟨σ, rfl, rfl, fun r hr => absurd hr (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hPrev, hRanks, hDone, hFrame⟩ := ih (Nat.le_of_succ_le hk)
    let rk : Fin m := ⟨k, hk⟩
    let fPrev : Expr.Frame := { f0 with memory := σk }
    let fIter : Expr.Frame := { fPrev with names := (`r, .integer k) :: fPrev.names, fixed := `r :: fPrev.fixed }
    have hglob : ∀ (nm : Name) (off : Nat), σk.cell (addr nm off) = σ.cell (addr nm off) :=
      fun nm off => hFrame (addr nm off) (fun _ _ => ⟨global_ne_frag, fun _ => global_ne_frag⟩)
    have hdyEval : Expr.eval fIter (.index `DY [.atIndex (.ident `r), .atIndex (.ident `col)]) =
        .ok (.float .fp32 (some (dy rk col))) := by
      refine eval_index2 fIter R rfl `DY (addr `DY 0) m n (.ident `r) (.ident `col) rk col (dy rk col)
        (by cases hasBias <;> rfl) (eval_ident fIter `r (.integer k) rfl)
        (eval_ident fIter `col (.integer col.val) (by cases hasBias <;> rfl)) ?_
      change σk.cell (addr `DY (0 + rk.val * n + col.val)) = _
      rw [Nat.zero_add, hglob]; exact hdy rk
    have hxEval : Expr.eval fIter (.index `X [.atIndex (.ident `r), .atIndex (.ident `col)]) =
        .ok (.float .fp32 (some (x rk col))) := by
      refine eval_index2 fIter R rfl `X (addr `X 0) m n (.ident `r) (.ident `col) rk col (x rk col)
        (by cases hasBias <;> rfl) (eval_ident fIter `r (.integer k) rfl)
        (eval_ident fIter `col (.integer col.val) (by cases hasBias <;> rfl)) ?_
      change σk.cell (addr `X (0 + rk.val * n + col.val)) = _
      rw [Nat.zero_add, hglob]; exact hx rk
    have hmEval : Expr.eval fIter (.index `Mean [.atIndex (.ident `r)]) =
        .ok (.float .fp32 (some (mean (x rk)))) := by
      refine eval_index1 fIter R rfl `Mean (addr `Mean 0) m (.ident `r) rk (mean (x rk))
        (by cases hasBias <;> rfl) (eval_ident fIter `r (.integer k) rfl) ?_
      change σk.cell (addr `Mean (0 + rk.val)) = _
      rw [Nat.zero_add, hglob]; exact hmean rk
    have hrEval : Expr.eval fIter (.index `Rstd [.atIndex (.ident `r)]) =
        .ok (.float .fp32 (some (invStd (x rk)))) := by
      refine eval_index1 fIter R rfl `Rstd (addr `Rstd 0) m (.ident `r) rk (invStd (x rk))
        (by cases hasBias <;> rfl) (eval_ident fIter `r (.integer k) rfl) ?_
      change σk.cell (addr `Rstd (0 + rk.val)) = _
      rw [Nat.zero_add, hglob]; exact hrstd rk
    have hcenterEval := eval_fp32_sub fIter R rfl _ _ (x rk col) (mean (x rk)) hxEval hmEval
    have hnormEval : Expr.eval fIter
        (.binary .mul (.binary .sub (.index `X [.atIndex (.ident `r), .atIndex (.ident `col)])
          (.index `Mean [.atIndex (.ident `r)])) (.index `Rstd [.atIndex (.ident `r)])) =
        .ok (.float .fp32 (some (normalized (x rk) col))) := by
      simpa [normalized, center] using
        eval_fp32_mul fIter R rfl _ _ (x rk col - mean (x rk)) (invStd (x rk)) hcenterEval hrEval
    have hdwRhs := eval_fp32_mul fIter R rfl _ _ (dy rk col) (normalized (x rk) col) hdyEval hnormEval
    have hstep1 := step_store1_frag fIter R rfl cta `dw_terms m (.ident `r) _ rk
      (dy rk col * normalized (x rk) col)
      (by cases hasBias <;> rfl) (eval_ident fIter `r (.integer k) rfl) hdwRhs
    let σk1 := σk.putCell (fragAddr cta `dw_terms k) (.of .fp32 (some (dy rk col * normalized (x rk) col)))
    cases hasBias with
    | false =>
      refine ⟨σk1, ?_, hRanks, ?_, ?_⟩
      · simp only [body, Bool.false_eq_true, ↓reduceIte] at hPrev ⊢
        simp only [execParallelLoop, hPrev, bind, Except.bind, pure, Except.pure,
          List.foldlM_cons, List.foldlM_nil]
        erw [hstep1]
      · intro r hr
        refine ⟨?_, fun h => by cases h⟩
        by_cases heq : r.val = k
        · have hreq : r = rk := Fin.ext heq; subst hreq
          change σk1.cell (fragAddr cta `dw_terms k) = _
          exact putCell_cell_eq _ _ _
        · have hlt : r.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hr) heq
          rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset heq), (hDone r hlt).1]
      · intro a ha
        rw [putCell_cell_ne _ _ _ _ (ha rk (Nat.lt_succ_self k)).1,
          hFrame a (fun r hr => ha r (Nat.lt_succ_of_lt hr))]
    | true =>
      let fIter1 : Expr.Frame := { fIter with memory := σk1 }
      have hdyEval1 : Expr.eval fIter1 (.index `DY [.atIndex (.ident `r), .atIndex (.ident `col)]) =
          .ok (.float .fp32 (some (dy rk col))) := by
        refine eval_index2 fIter1 R rfl `DY (addr `DY 0) m n (.ident `r) (.ident `col) rk col (dy rk col)
          rfl (eval_ident fIter1 `r (.integer k) rfl) (eval_ident fIter1 `col (.integer col.val) rfl) ?_
        change σk1.cell (addr `DY (0 + rk.val * n + col.val)) = _
        rw [Nat.zero_add, putCell_cell_ne _ _ _ _ global_ne_frag, hglob]
        exact hdy rk
      have hstep2 := step_store1_frag fIter1 R rfl cta `db_terms m (.ident `r) _ rk (dy rk col)
        rfl (eval_ident fIter1 `r (.integer k) rfl) hdyEval1
      let σ' := σk1.putCell (fragAddr cta `db_terms k) (.of .fp32 (some (dy rk col)))
      refine ⟨σ', ?_, hRanks, ?_, ?_⟩
      · simp only [body, ↓reduceIte] at hPrev ⊢
        simp only [execParallelLoop, hPrev, bind, Except.bind, pure, Except.pure,
          List.foldlM_cons, List.foldlM_nil]
        erw [hstep1]
        dsimp only
        erw [hstep2]
      · intro r hr
        by_cases heq : r.val = k
        · have hreq : r = rk := Fin.ext heq; subst hreq
          refine ⟨?_, fun _ => ?_⟩
          · change σ'.cell (fragAddr cta `dw_terms k) = _
            rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)), putCell_cell_eq]
          · change σ'.cell (fragAddr cta `db_terms k) = _
            exact putCell_cell_eq _ _ _
        · have hlt : r.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hr) heq
          refine ⟨?_, fun _ => ?_⟩
          · rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)),
              putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset heq), (hDone r hlt).1]
          · rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset heq),
              putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)), (hDone r hlt).2 rfl]
      · intro a ha
        obtain ⟨h1, h2⟩ := ha rk (Nat.lt_succ_self k)
        rw [putCell_cell_ne _ _ _ _ (h2 rfl), putCell_cell_ne _ _ _ _ h1,
          hFrame a (fun r hr => ha r (Nat.lt_succ_of_lt hr))]

/-- **Per-CTA backward affine-gradient correctness (`dgamma`, optional `dbeta`, TileLang).**
Holds unconditionally for EVERY `RoundingModel R` (no integer-cast exactness hypothesis needed!).
When `hasBias = false`, `DB` is completely untouched. -/
theorem backwardAffine_cta (R : RoundingModel) (m n : Nat) (hm0 : 0 < m) (hm : m < 2 ^ 31)
    (hn : n ≤ 2 ^ 31) (hasBias : Bool)
    (s : DistState) (hr : 0 < s.numRanks)
    (x dy : Fin m → Row n) (col : Fin n)
    (hx : ∀ r : Fin m, s.cell (addr `X (r.val * n + col.val)) = .of .fp32 (some (x r col)))
    (hdy : ∀ r : Fin m, s.cell (addr `DY (r.val * n + col.val)) = .of .fp32 (some (dy r col)))
    (hmean : ∀ r : Fin m, s.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))))
    (hrstd : ∀ r : Fin m, s.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) :
    ∃ sFinal, execTileLangCta R (backwardAffineKernel m n hasBias) ⟨0, [col.val]⟩ s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      sFinal.cell (addr `DW col.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (weightGrad x dy col)) ∧
      (hasBias = true → sFinal.cell (addr `DB col.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (biasGrad dy col))) ∧
      (∀ (reg : Name) (off : Nat),
        addr reg off ≠ addr `DW col.val →
        (hasBias = true → addr reg off ≠ addr `DB col.val) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  have _ := backwardAffineKernel_fastMath m n hasBias
  let cta : Cta := ⟨0, [col.val]⟩
  rw [execBackwardAffine_unfold R m n hasBias hn col s hr]
  let fAlloc : Expr.Frame :=
    ⟨s, bwdAffAllocNames cta m n hasBias col, bwdAffAllocFixed hasBias, some (.real R)⟩
  obtain ⟨σ1, hloopRun, hRanks1, hLoopRead, hLoopFrame⟩ :=
    bwdAffLoop_run R cta m n hasBias col x dy s hx hdy hmean hrstd m le_rfl
  let f1 : Expr.Frame := { fAlloc with memory := σ1 }
  obtain ⟨σ2, hredDW, hRanks2, hRedDWRead, hRedDWFrame⟩ :=
    reduceSum_frag1D cta `dw_terms `sum_dw m hm0 f1.names σ1
      (fun r => dy r col * normalized (x r) col)
      (by cases hasBias <;> rfl) (by cases hasBias <;> rfl) (fun r => (hLoopRead r r.isLt).1)
  cases hasBias with
  | false =>
    have hallocSteps :
        ((backwardAffineBody m false).take 2).foldlM (execTileLangStmt R (bwdAffAllocList m false) cta)
          ⟨s, bwdAffInitNames m n false col, bwdAffInitFixed false, some (.real R)⟩ = .ok fAlloc := by
      simp [backwardAffineBody, bwdAffAllocList, bwdAffAllocNames, bwdAffAllocFixed,
        bwdAffInitNames, bwdAffInitFixed, fAlloc, execTileLangStmt, Exec.execStmt_assign,
        Exec.allocate, Exec.region, reg1, reg2,
        Allocation.addr, AllocForm.space, fragAddr, cta, Expr.denseAxes,
        bind, pure, Except.bind, Except.pure]
    have hloopStep :
        execTileLangStmt R (bwdAffAllocList m false) cta fAlloc ((backwardAffineBody m false)[2]!) =
        .ok f1 :=
      execStmt_parallel R (bwdAffAllocList m false) cta fAlloc `r m hm _ σ1
      (by rfl) (by intro g; rfl) hloopRun
    have hredDWStep :
        execTileLangStmt R (bwdAffAllocList m false) cta f1
          (.invoke `T.reduce_sum [.pos (.ident `dw_terms), .pos (.ident `sum_dw),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
        .ok { f1 with memory := σ2 } :=
      execStmt_reduceSum R (bwdAffAllocList m false) cta f1 `dw_terms `sum_dw σ2 hredDW
    let f2 : Expr.Frame := { f1 with memory := σ2 }
    have hsumDWEval : Expr.eval f2 (.index `sum_dw [.atIndex (.integer 0)]) =
        .ok (.float .fp32 (some (weightGrad x dy col))) := by
      refine eval_index1 f2 R rfl `sum_dw (fragAddr cta `sum_dw 0) 1 (.integer 0)
        ⟨0, Nat.zero_lt_one⟩ _ rfl (eval_int f2 0 (by decide)) ?_
      simpa [f2, fragAddr, weightGrad] using hRedDWRead
    have hdwStore :
        execTileLangStmt R (bwdAffAllocList m false) cta f2
          (.assign (.index `DW [.atIndex (.ident `col)]) (.index `sum_dw [.atIndex (.integer 0)])) =
        .ok { f2 with memory := σ2.putCell (addr `DW col.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (weightGrad x dy col))) } := by
      simp only [execTileLangStmt, Exec.execStmt_assign]
      exact step_store1_global f2 R rfl `DW n (.ident `col) _ col (weightGrad x dy col)
        rfl (eval_ident f2 `col (.integer col.val) rfl) hsumDWEval
    let σFinal := σ2.putCell (addr `DW col.val)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (weightGrad x dy col)))
    have hfull :
        (backwardAffineBody m false).foldlM (execTileLangStmt R (bwdAffAllocList m false) cta)
          ⟨s, bwdAffInitNames m n false col, bwdAffInitFixed false, some (.real R)⟩ =
        .ok { f2 with memory := σFinal } := by
      have hsplit : backwardAffineBody m false =
          (backwardAffineBody m false).take 2 ++ (backwardAffineBody m false).drop 2 :=
        (List.take_append_drop 2 _).symm
      rw [hsplit, List.foldlM_append, hallocSteps]
      simp only [bind, Except.bind]
      have hdrop : (backwardAffineBody m false).drop 2 =
          [(backwardAffineBody m false)[2]!,
           .invoke `T.reduce_sum [.pos (.ident `dw_terms), .pos (.ident `sum_dw),
              .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
           .assign (.index `DW [.atIndex (.ident `col)]) (.index `sum_dw [.atIndex (.integer 0)])] := rfl
      rw [hdrop]
      simp only [List.foldlM_cons, List.foldlM_nil, bind, Except.bind]
      rw [hloopStep]; dsimp only
      rw [hredDWStep]; dsimp only
      rw [hdwStore]; rfl
    refine ⟨σFinal, by rw [hfull]; rfl, hRanks2.trans hRanks1, ?_, (fun h => by cases h), ?_⟩
    · exact putCell_cell_eq _ _ _
    · intro reg off hneDW _
      rw [putCell_cell_ne _ _ _ _ hneDW, hRedDWFrame _ global_ne_frag,
        hLoopFrame _ (fun _ _ => ⟨global_ne_frag, fun h => by cases h⟩)]
  | true =>
    have hallocSteps :
        ((backwardAffineBody m true).take 4).foldlM (execTileLangStmt R (bwdAffAllocList m true) cta)
          ⟨s, bwdAffInitNames m n true col, bwdAffInitFixed true, some (.real R)⟩ = .ok fAlloc := by
      simp [backwardAffineBody, bwdAffAllocList, bwdAffAllocNames, bwdAffAllocFixed,
        bwdAffInitNames, bwdAffInitFixed, fAlloc, execTileLangStmt, Exec.execStmt_assign,
        Exec.allocate, Exec.region, reg1, reg2,
        Allocation.addr, AllocForm.space, fragAddr, cta, Expr.denseAxes,
        bind, pure, Except.bind, Except.pure]
    have hloopStep :
        execTileLangStmt R (bwdAffAllocList m true) cta fAlloc ((backwardAffineBody m true)[4]!) =
        .ok f1 :=
      execStmt_parallel R (bwdAffAllocList m true) cta fAlloc `r m hm _ σ1
      (by rfl) (by intro g; rfl) hloopRun
    have hredDWStep :
        execTileLangStmt R (bwdAffAllocList m true) cta f1
          (.invoke `T.reduce_sum [.pos (.ident `dw_terms), .pos (.ident `sum_dw),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
        .ok { f1 with memory := σ2 } :=
      execStmt_reduceSum R (bwdAffAllocList m true) cta f1 `dw_terms `sum_dw σ2 hredDW
    let f2 : Expr.Frame := { f1 with memory := σ2 }
    have hdb2 : ∀ r : Fin m, σ2.cell (fragAddr cta `db_terms r.val) = .of .fp32 (some (dy r col)) :=
      fun r => (hRedDWFrame _ (fragAddr_ne_of_region (by name_ne))).trans ((hLoopRead r r.isLt).2 rfl)
    obtain ⟨σ3, hredDB, hRanks3, hRedDBRead, hRedDBFrame⟩ :=
      reduceSum_frag1D cta `db_terms `sum_db m hm0 f2.names σ2 (fun r => dy r col) rfl rfl hdb2
    have hredDBStep :
        execTileLangStmt R (bwdAffAllocList m true) cta f2
          (.invoke `T.reduce_sum [.pos (.ident `db_terms), .pos (.ident `sum_db),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
        .ok { f2 with memory := σ3 } :=
      execStmt_reduceSum R (bwdAffAllocList m true) cta f2 `db_terms `sum_db σ3 hredDB
    let f3 : Expr.Frame := { f2 with memory := σ3 }
    have hsumDWEval : Expr.eval f3 (.index `sum_dw [.atIndex (.integer 0)]) =
        .ok (.float .fp32 (some (weightGrad x dy col))) := by
      refine eval_index1 f3 R rfl `sum_dw (fragAddr cta `sum_dw 0) 1 (.integer 0)
        ⟨0, Nat.zero_lt_one⟩ _ rfl (eval_int f3 0 (by decide)) ?_
      have hne : fragAddr cta `sum_dw 0 ≠ fragAddr cta `sum_db 0 := fragAddr_ne_of_region (by name_ne)
      change σ3.cell (fragAddr cta `sum_dw 0) = _
      rw [hRedDBFrame _ hne]
      exact hRedDWRead
    have hdwStore :
        execTileLangStmt R (bwdAffAllocList m true) cta f3
          (.assign (.index `DW [.atIndex (.ident `col)]) (.index `sum_dw [.atIndex (.integer 0)])) =
        .ok { f3 with memory := σ3.putCell (addr `DW col.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (weightGrad x dy col))) } := by
      simp only [execTileLangStmt, Exec.execStmt_assign]
      exact step_store1_global f3 R rfl `DW n (.ident `col) _ col (weightGrad x dy col)
        rfl (eval_ident f3 `col (.integer col.val) rfl) hsumDWEval
    let σ4 := σ3.putCell (addr `DW col.val)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (weightGrad x dy col)))
    let f4 : Expr.Frame := { f3 with memory := σ4 }
    have hsumDBEval : Expr.eval f4 (.index `sum_db [.atIndex (.integer 0)]) =
        .ok (.float .fp32 (some (biasGrad dy col))) := by
      refine eval_index1 f4 R rfl `sum_db (fragAddr cta `sum_db 0) 1 (.integer 0)
        ⟨0, Nat.zero_lt_one⟩ _ rfl (eval_int f4 0 (by decide)) ?_
      change σ4.cell (fragAddr cta `sum_db 0) = _
      rw [putCell_cell_ne _ _ _ _ frag_ne_global]
      exact hRedDBRead
    have hdbStore :
        execTileLangStmt R (bwdAffAllocList m true) cta f4
          (.assign (.index `DB [.atIndex (.ident `col)]) (.index `sum_db [.atIndex (.integer 0)])) =
        .ok { f4 with memory := σ4.putCell (addr `DB col.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (biasGrad dy col))) } := by
      simp only [execTileLangStmt, Exec.execStmt_assign]
      exact step_store1_global f4 R rfl `DB n (.ident `col) _ col (biasGrad dy col)
        rfl (eval_ident f4 `col (.integer col.val) rfl) hsumDBEval
    let σFinal := σ4.putCell (addr `DB col.val)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (biasGrad dy col)))
    have hfull :
        (backwardAffineBody m true).foldlM (execTileLangStmt R (bwdAffAllocList m true) cta)
          ⟨s, bwdAffInitNames m n true col, bwdAffInitFixed true, some (.real R)⟩ =
        .ok { f4 with memory := σFinal } := by
      have hsplit : backwardAffineBody m true =
          (backwardAffineBody m true).take 4 ++ (backwardAffineBody m true).drop 4 :=
        (List.take_append_drop 4 _).symm
      rw [hsplit, List.foldlM_append, hallocSteps]
      simp only [bind, Except.bind]
      have hdrop : (backwardAffineBody m true).drop 4 =
          [(backwardAffineBody m true)[4]!,
           .invoke `T.reduce_sum [.pos (.ident `dw_terms), .pos (.ident `sum_dw),
              .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
           .invoke `T.reduce_sum [.pos (.ident `db_terms), .pos (.ident `sum_db),
              .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
           .assign (.index `DW [.atIndex (.ident `col)]) (.index `sum_dw [.atIndex (.integer 0)]),
           .assign (.index `DB [.atIndex (.ident `col)]) (.index `sum_db [.atIndex (.integer 0)])] := rfl
      rw [hdrop]
      simp only [List.foldlM_cons, List.foldlM_nil, bind, Except.bind]
      rw [hloopStep]; dsimp only
      rw [hredDWStep]; dsimp only
      rw [hredDBStep]; dsimp only
      rw [hdwStore]; dsimp only
      rw [hdbStore]; rfl
    refine ⟨σFinal, by rw [hfull]; rfl, hRanks3.trans (hRanks2.trans hRanks1), ?_, ?_, ?_⟩
    · rw [putCell_cell_ne _ _ _ _ (addr_ne_of_region (by name_ne)), putCell_cell_eq]
    · intro _; exact putCell_cell_eq _ _ _
    · intro reg off hneDW hneDB
      rw [putCell_cell_ne _ _ _ _ (hneDB rfl), putCell_cell_ne _ _ _ _ hneDW,
        hRedDBFrame _ global_ne_frag, hRedDWFrame _ global_ne_frag,
        hLoopFrame _ (fun _ _ => ⟨global_ne_frag, fun _ => global_ne_frag⟩)]

/-- Sequential whole-grid execution of `backwardAffineKernel m n hasBias` across a CTA column schedule. -/
def runBackwardAffineGrid (R : RoundingModel) (m n : Nat) (hasBias : Bool) :
    List (Fin n) → DistState → Except String DistState
  | [], s => .ok s
  | c :: rest, s => do
      let s' ← execTileLangCta R (backwardAffineKernel m n hasBias) ⟨0, [c.val]⟩ s
      runBackwardAffineGrid R m n hasBias rest s'

private theorem runBackwardAffineGrid_prefix (R : RoundingModel) (m n : Nat)
    (hm0 : 0 < m) (hm : m < 2 ^ 31) (hn : n ≤ 2 ^ 31) (hasBias : Bool)
    (x dy : Fin m → Row n) (order : List (Fin n)) (hnodup : order.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ c ∈ order, ∀ r : Fin m, s.cell (addr `X (r.val * n + c.val)) = .of .fp32 (some (x r c)))
    (hdy : ∀ c ∈ order, ∀ r : Fin m, s.cell (addr `DY (r.val * n + c.val)) = .of .fp32 (some (dy r c)))
    (hmean : ∀ r : Fin m, s.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))))
    (hrstd : ∀ r : Fin m, s.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) :
    ∃ sFinal, runBackwardAffineGrid R m n hasBias order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ c ∈ order, sFinal.cell (addr `DW c.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (weightGrad x dy c))) ∧
      (hasBias = true → ∀ c ∈ order, sFinal.cell (addr `DB c.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (biasGrad dy c))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ c ∈ order, addr reg off ≠ addr `DW c.val ∧
                      (hasBias = true → addr reg off ≠ addr `DB c.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, fun _ => by simp, by simp⟩
  | cons c rest ih =>
    rcases List.nodup_cons.mp hnodup with ⟨hcnot, hnd_rest⟩
    obtain ⟨s', hstep, hRanks', hDW', hDB', hFrame'⟩ :=
      backwardAffine_cta R m n hm0 hm hn hasBias s hr x dy c
        (hx c List.mem_cons_self) (hdy c List.mem_cons_self) hmean hrstd
    obtain ⟨sFinal, hRun, hRanks, hDW, hDB, hFrame⟩ :=
      ih hnd_rest s' (hRanks' ▸ hr)
        (fun c' hc' r => (hFrame' `X _ (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hx c' (List.mem_cons_of_mem c hc') r))
        (fun c' hc' r => (hFrame' `DY _ (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hdy c' (List.mem_cons_of_mem c hc') r))
        (fun r => (hFrame' `Mean _ (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hmean r))
        (fun r => (hFrame' `Rstd _ (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hrstd r))
    refine ⟨sFinal, ?_, hRanks.trans hRanks', ?_, ?_, ?_⟩
    · simp only [runBackwardAffineGrid, hstep, bind, Except.bind]; exact hRun
    · intro a ha
      by_cases hm' : a ∈ rest
      · exact hDW a hm'
      · have hEq : a = c := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `DW a.val (fun b hb' => ⟨addr_ne_of_offset (fun h => hm' (Fin.ext h ▸ hb')),
          fun _ => addr_ne_of_region (by name_ne)⟩)]
        exact hDW'
    · intro hhb a ha
      by_cases hm' : a ∈ rest
      · exact hDB hhb a hm'
      · have hEq : a = c := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `DB a.val (fun b hb' => ⟨addr_ne_of_region (by name_ne),
          fun _ => addr_ne_of_offset (fun h => hm' (Fin.ext h ▸ hb'))⟩)]
        exact hDB' hhb
    · intro reg off haway
      obtain ⟨h1, h2⟩ := haway c List.mem_cons_self
      exact (hFrame reg off (fun b hb' => haway b (List.mem_cons_of_mem c hb'))).trans
        (hFrame' reg off h1 h2)

/-- **Headline (TileLang backward `dgamma`/`dbeta`, whole-grid, arbitrary permutation schedule).** -/
theorem backwardAffine_grid (R : RoundingModel) (m n : Nat)
    (hm0 : 0 < m) (hm : m < 2 ^ 31) (hn : n ≤ 2 ^ 31) (hasBias : Bool)
    (x dy : Fin m → Row n) (order : List (Fin n))
    (hnodup : order.Nodup) (hcovers : ∀ c : Fin n, c ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (c : Fin n), s.cell (addr `X (r.val * n + c.val)) = .of .fp32 (some (x r c)))
    (hdy : ∀ (r : Fin m) (c : Fin n), s.cell (addr `DY (r.val * n + c.val)) = .of .fp32 (some (dy r c)))
    (hmean : ∀ r : Fin m, s.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))))
    (hrstd : ∀ r : Fin m, s.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) :
    ∃ sFinal, runBackwardAffineGrid R m n hasBias order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ c : Fin n, sFinal.cell (addr `DW c.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (weightGrad x dy c))) ∧
      (hasBias = true → ∀ c : Fin n, sFinal.cell (addr `DB c.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (biasGrad dy c))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ c : Fin n, addr reg off ≠ addr `DW c.val) →
        (hasBias = true → ∀ c : Fin n, addr reg off ≠ addr `DB c.val) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  obtain ⟨sFinal, hRun, hRanks, hDW, hDB, hFrame⟩ :=
    runBackwardAffineGrid_prefix R m n hm0 hm hn hasBias x dy order hnodup s hr
      (fun c _ r => hx r c) (fun c _ r => hdy r c) hmean hrstd
  exact ⟨sFinal, hRun, hRanks,
    fun c => hDW c (hcovers c),
    fun hhb c => hDB hhb c (hcovers c),
    fun reg off h1 h2 => hFrame reg off (fun c _ => ⟨h1 c, fun hhb => h2 hhb c⟩)⟩

/-- Derivative corollary: `DW` and `DB` match `weightGrad_correct` and `biasGrad_correct`. -/
theorem backwardAffine_grid_hasDerivAt (R : RoundingModel) (m n : Nat)
    (hm0 : 0 < m) (hm : m < 2 ^ 31) (hn : n ≤ 2 ^ 31) (hasBias : Bool)
    (x dy : Fin m → Row n) (w : Row n) (b : Fin m → Row n) (order : List (Fin n))
    (hnodup : order.Nodup) (hcovers : ∀ c : Fin n, c ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (c : Fin n), s.cell (addr `X (r.val * n + c.val)) = .of .fp32 (some (x r c)))
    (hdy : ∀ (r : Fin m) (c : Fin n), s.cell (addr `DY (r.val * n + c.val)) = .of .fp32 (some (dy r c)))
    (hmean : ∀ r : Fin m, s.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))))
    (hrstd : ∀ r : Fin m, s.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) :
    ∃ sFinal, runBackwardAffineGrid R m n hasBias order s = .ok sFinal ∧
      (∀ c : Fin n, sFinal.cell (addr `DW c.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (weightGrad x dy c))) ∧
      (∀ c : Fin n, HasDerivAt (fun t => ∑ r, dy r c * (normalized (x r) c * (w c + t) + b r c))
        (weightGrad x dy c) 0) ∧
      (hasBias = true → ∀ c : Fin n, sFinal.cell (addr `DB c.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (biasGrad dy c)) ∧
        HasDerivAt (fun t => ∑ r, dy r c * (normalized (x r) c * w c + t)) (biasGrad dy c) 0) := by
  obtain ⟨sFinal, hRun, _, hDW, hDB, _⟩ :=
    backwardAffine_grid R m n hm0 hm hn hasBias x dy order hnodup hcovers s hr hx hdy hmean hrstd
  exact ⟨sFinal, hRun, hDW, fun c => weightGrad_correct x dy (w c) (fun r => b r c) c,
    fun hhb c => ⟨hDB hhb c, biasGrad_correct dy (fun r => normalized (x r) c * w c) c⟩⟩

/-- **Signed A5.7 permutation-invariance for the `T.Parallel(M)` loop of `backwardAffineKernel`.** -/
theorem backwardAffine_parallel_perm (cta : Cta) (m n col : Nat) (hasBias : Bool) (σ : DistState) :
    let termIt : Fin m → Segment := fun r =>
      (Ops.writeContract (.cta cta) True
        {addr `DY (r.val * n + col), addr `X (r.val * n + col), addr `Mean r.val, addr `Rstd r.val}
        ({fragAddr cta `dw_terms r.val} ∪ if hasBias then {fragAddr cta `db_terms r.val} else ∅)
        (fun f p =>
          let dyv := (Ops.readFloat .fp32 (f (addr `DY (r.val * n + col)))).unbotD 0
          let xv := (Ops.readFloat .fp32 (f (addr `X (r.val * n + col)))).unbotD 0
          let mv := (Ops.readFloat .fp32 (f (addr `Mean r.val))).unbotD 0
          let rv := (Ops.readFloat .fp32 (f (addr `Rstd r.val))).unbotD 0
          if p = fragAddr cta `dw_terms r.val then .of .fp32 (some (dyv * ((xv - mv) * rv)))
          else .of .fp32 (some dyv))).segment
    Parallel.Obligation termIt (List.finRange m) σ ∧
      ∀ order : List (Fin m), order.Perm (List.finRange m) →
        Parallel.runAll (order.map termIt) σ = Parallel.runAll ((List.finRange m).map termIt) σ := by
  refine parallel_perm_invariant (.cta cta) (fun _ => True) _ _ _ (fun r => ?_) (fun i j hne => ?_) σ
  · refine Ops.writeContract_sound (fun _ => ⟨⟨cta, rfl⟩, ?_⟩) ?_
    · intro p hp
      rcases hp with rfl | hb
      · rw [ViewName.visible_iff_accessible]; simp [fragAddr, Accessible, Agent.within, Agent.cta?]
      · cases hasBias
        · exact hb.elim
        · subst hb
          rw [ViewName.visible_iff_accessible]; simp [fragAddr, Accessible, Agent.within, Agent.cta?]
    · intro f f' hf p _
      have hdy := hf _ (Set.mem_insert _ _)
      have hx := hf _ (Set.mem_insert_of_mem _ (Set.mem_insert _ _))
      have hm := hf _ (Set.mem_insert_of_mem _ (Set.mem_insert_of_mem _ (Set.mem_insert _ _)))
      have hr := hf _ (Set.mem_insert_of_mem _ (Set.mem_insert_of_mem _ (Set.mem_insert_of_mem _ (Set.mem_singleton _))))
      simp [hdy, hx, hm, hr]
  · rw [Set.disjoint_left]
    intro p hp hq
    have hqNotGlobal :
        p ≠ addr `DY (j.val * n + col) → p ≠ addr `X (j.val * n + col) →
        p ≠ addr `Mean j.val → p ≠ addr `Rstd j.val →
        p ∈ ({fragAddr cta `dw_terms j.val} ∪ if hasBias then {fragAddr cta `db_terms j.val} else ∅ : Set Addr) := by
      intro h1 h2 h3 h4
      rcases hq with hread | hwrite
      · rcases hread with rfl | rfl | rfl | rfl <;> contradiction
      · exact hwrite
    rcases hp with rfl | hpb
    · have hw := hqNotGlobal frag_ne_global frag_ne_global frag_ne_global frag_ne_global
      rcases hw with h1 | h2
      · exact fragAddr_ne_of_offset (Fin.val_ne_of_ne hne) h1
      · cases hasBias
        · exact h2
        · exact fragAddr_ne_of_region (by name_ne) h2
    · cases hasBias
      · exact hpb
      · subst hpb
        have hw := hqNotGlobal frag_ne_global frag_ne_global frag_ne_global frag_ne_global
        rcases hw with h1 | h2
        · exact fragAddr_ne_of_region (by name_ne) h1
        · exact fragAddr_ne_of_offset (Fin.val_ne_of_ne hne) h2

/-! ## 9. End-to-end composed Forward → Backward (saved `Mean`/`Rstd` round-trip) -/

/-- **End-to-end Forward → Backward composition (TileLang, `RoundingModel.triv`).**
Runs `runForwardGrid` followed by `runBackwardXGrid` and `runBackwardAffineGrid` on the
same `DistState`, consuming the exact `Mean` and `Rstd` saved by forward, producing `Y`,
`Mean`, `Rstd`, `DX`, `DW`, and optional `DB` matching the shared LayerNorm spec. -/
theorem forward_then_backward_grid (m n : Nat) (hm0 : 0 < m) (hm : m < 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (x dy : Fin m → Row n) (w : Row n)
    (rowOrder1 rowOrder2 : List (Fin m)) (colOrder : List (Fin n))
    (hnd1 : rowOrder1.Nodup) (hcov1 : ∀ r : Fin m, r ∈ rowOrder1)
    (hnd2 : rowOrder2.Nodup) (hcov2 : ∀ r : Fin m, r ∈ rowOrder2)
    (hndC : colOrder.Nodup) (hcovC : ∀ c : Fin n, c ∈ colOrder)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hdy : ∀ (r : Fin m) (j : Fin n), s.cell (addr `DY (r.val * n + j.val)) = .of .fp32 (some (dy r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ s1 s2 s3,
      runForwardGrid .triv m n hasBias rowOrder1 s = .ok s1 ∧
      runBackwardXGrid .triv m n rowOrder2 s1 = .ok s2 ∧
      runBackwardAffineGrid .triv m n hasBias colOrder s2 = .ok s3 ∧
      (∀ (r : Fin m) (j : Fin n), s3.cell (addr `Y (r.val * n + j.val)) = .of .fp32 (some (affine (x r) w bias j))) ∧
      (∀ r : Fin m, s3.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r)))) ∧
      (∀ r : Fin m, s3.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) ∧
      (∀ (r : Fin m) (j : Fin n), s3.cell (addr `DX (r.val * n + j.val)) = .of .fp32 (some (inputGrad (x r) w (dy r) j))) ∧
      (∀ c : Fin n, s3.cell (addr `DW c.val) = .of .fp32 (some (weightGrad x dy c))) ∧
      (hasBias = true → ∀ c : Fin n, s3.cell (addr `DB c.val) = .of .fp32 (some (biasGrad dy c))) := by
  have htriv : ∀ v : ℝ, Expr.storeCell .triv (.global 0) .fp32 .fp32 (some v) = .of .fp32 (some v) :=
    fun _ => rfl
  obtain ⟨s1, hF, hR1, hM1, hRs1, hY1, hFr1⟩ :=
    forward_grid .triv m n (Nat.le_of_lt hm) hn0 hn rfl hasBias bias hbias x w rowOrder1 hnd1 hcov1
      s hr hx hw hb
  have hx1 : ∀ (r : Fin m) (j : Fin n), s1.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)) :=
    fun r j => (hFr1 `X _ (fun _ => addr_ne_of_region (by name_ne))
      (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne))).trans (hx r j)
  have hdy1 : ∀ (r : Fin m) (j : Fin n), s1.cell (addr `DY (r.val * n + j.val)) = .of .fp32 (some (dy r j)) :=
    fun r j => (hFr1 `DY _ (fun _ => addr_ne_of_region (by name_ne))
      (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne))).trans (hdy r j)
  have hw1 : ∀ j : Fin n, s1.cell (addr `W j.val) = .of .fp32 (some (w j)) :=
    fun j => (hFr1 `W _ (fun _ => addr_ne_of_region (by name_ne))
      (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne))).trans (hw j)
  obtain ⟨s2, hBX, hR2, hDX2, hFr2⟩ :=
    backwardX_grid .triv m n (Nat.le_of_lt hm) hn0 hn rfl x dy w rowOrder2 hnd2 hcov2
      s1 (hR1 ▸ hr) hx1 hdy1 hw1 (fun r => (hM1 r).trans (htriv _)) (fun r => (hRs1 r).trans (htriv _))
  have hx2 : ∀ (r : Fin m) (c : Fin n), s2.cell (addr `X (r.val * n + c.val)) = .of .fp32 (some (x r c)) :=
    fun r c => (hFr2 `X _ (fun _ _ => addr_ne_of_region (by name_ne))).trans (hx1 r c)
  have hdy2 : ∀ (r : Fin m) (c : Fin n), s2.cell (addr `DY (r.val * n + c.val)) = .of .fp32 (some (dy r c)) :=
    fun r c => (hFr2 `DY _ (fun _ _ => addr_ne_of_region (by name_ne))).trans (hdy1 r c)
  have hM2 : ∀ r : Fin m, s2.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))) :=
    fun r => (hFr2 `Mean _ (fun _ _ => addr_ne_of_region (by name_ne))).trans ((hM1 r).trans (htriv _))
  have hRs2 : ∀ r : Fin m, s2.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r))) :=
    fun r => (hFr2 `Rstd _ (fun _ _ => addr_ne_of_region (by name_ne))).trans ((hRs1 r).trans (htriv _))
  obtain ⟨s3, hBA, _, hDW3, hDB3, hFr3⟩ :=
    backwardAffine_grid .triv m n hm0 hm (Nat.le_of_lt hn) hasBias x dy colOrder hndC hcovC
      s2 (hR2 ▸ hR1 ▸ hr) hx2 hdy2 hM2 hRs2
  refine ⟨s1, s2, s3, hF, hBX, hBA, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r j
    rw [hFr3 `Y _ (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne)),
      hFr2 `Y _ (fun _ _ => addr_ne_of_region (by name_ne)), hY1 r j, htriv]
  · intro r
    rw [hFr3 `Mean _ (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne)),
      hM2 r]
  · intro r
    rw [hFr3 `Rstd _ (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne)),
      hRs2 r]
  · intro r j
    rw [hFr3 `DX _ (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne)),
      hDX2 r j, htriv]
  · intro c; exact (hDW3 c).trans (htriv _)
  · intro hhb c; exact (hDB3 hhb c).trans (htriv _)

/-! ## 10. Negative controls (every `RoundingModel R`) -/

/-- **Negative control 1 (dropping `- mean_g` in `backwardXBody`):**
On the constant 1-feature row `x = [0]`, `w = [1]`, `dy = [1]`, the true `DX` RHS of
`backwardXBody` evaluates to `inputGrad x w dy 0 = 0`, whereas dropping `- mean_g`
evaluates to `(1 - 0 * 0) * invStd [0] = invStd [0] > 0`, disagreeing strictly before any
global-store rounding for EVERY `RoundingModel R`. -/
theorem negative_drop_mean_in_dx (R : RoundingModel) (s : DistState) :
    let x1 : Row 1 := fun _ => 0
    let w1 : Row 1 := fun _ => 1
    let dy1 : Row 1 := fun _ => 1
    let cta : Cta := ⟨0, [0]⟩
    let σ := (s.putCell (fragAddr cta `g_frag 0) (.of .fp32 (some 1))).putCell
      (fragAddr cta `z_frag 0) (.of .fp32 (some (normalized x1 0)))
    let f : Expr.Frame :=
      { memory := σ
        names := [(`j, .integer 0),
                  (`mean_gz, .float .fp32 (some (mean (fun k => dy1 k * w1 k * normalized x1 k)))),
                  (`mean_g, .float .fp32 (some (mean (fun k => dy1 k * w1 k)))),
                  (`rstd, .float .fp32 (some (invStd x1))),
                  (`g_frag, reg1 (fragAddr cta `g_frag 0) 1),
                  (`z_frag, reg1 (fragAddr cta `z_frag 0) 1)]
        floats := some (.real R) }
    let trueRhs : Value :=
      .binary .mul
        (.binary .sub
          (.binary .sub (.index `g_frag [.atIndex (.ident `j)]) (.ident `mean_g))
          (.binary .mul (.index `z_frag [.atIndex (.ident `j)]) (.ident `mean_gz)))
        (.ident `rstd)
    let droppedMeanRhs : Value :=
      .binary .mul
        (.binary .sub
          (.index `g_frag [.atIndex (.ident `j)])
          (.binary .mul (.index `z_frag [.atIndex (.ident `j)]) (.ident `mean_gz)))
        (.ident `rstd)
    Expr.eval f trueRhs = .ok (.float .fp32 (some (inputGrad x1 w1 dy1 0))) ∧
    Expr.eval f droppedMeanRhs ≠ .ok (.float .fp32 (some (inputGrad x1 w1 dy1 0))) := by
  intro x1 w1 dy1 cta σ f trueRhs droppedMeanRhs
  have hgEval : Expr.eval f (.index `g_frag [.atIndex (.ident `j)]) = .ok (.float .fp32 (some 1)) := by
    refine eval_index1 f R rfl `g_frag (fragAddr cta `g_frag 0) 1 (.ident `j) ⟨0, Nat.zero_lt_one⟩ 1
      rfl (eval_ident f `j (.integer 0) rfl) ?_
    change σ.cell (fragAddr cta `g_frag 0) = _
    rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region (by name_ne)), putCell_cell_eq]
  have hzEval : Expr.eval f (.index `z_frag [.atIndex (.ident `j)]) =
      .ok (.float .fp32 (some (normalized x1 0))) := by
    refine eval_index1 f R rfl `z_frag (fragAddr cta `z_frag 0) 1 (.ident `j) ⟨0, Nat.zero_lt_one⟩ _
      rfl (eval_ident f `j (.integer 0) rfl) ?_
    change σ.cell (fragAddr cta `z_frag 0) = _
    exact putCell_cell_eq _ _ _
  have htrue : Expr.eval f trueRhs = .ok (.float .fp32 (some (inputGrad x1 w1 dy1 0))) := by
    have h := eval_fp32_mul f R rfl _ _ _ (invStd x1)
      (eval_fp32_sub f R rfl _ _ _ _
        (eval_fp32_sub f R rfl _ _ 1 (mean (fun k => dy1 k * w1 k)) hgEval (eval_ident f `mean_g _ rfl))
        (eval_fp32_mul f R rfl _ _ (normalized x1 0) (mean (fun k => dy1 k * w1 k * normalized x1 k))
          hzEval (eval_ident f `mean_gz _ rfl)))
      (eval_ident f `rstd _ rfl)
    simpa [trueRhs, inputGrad, dy1, w1] using h
  have hbad : Expr.eval f droppedMeanRhs =
      .ok (.float .fp32 (some ((1 - normalized x1 0 * mean (normalized x1)) * invStd x1))) := by
    have h := eval_fp32_mul f R rfl _ _ _ (invStd x1)
      (eval_fp32_sub f R rfl _ _ 1 _
        hgEval
        (eval_fp32_mul f R rfl _ _ (normalized x1 0) (mean (fun k => dy1 k * w1 k * normalized x1 k))
          hzEval (eval_ident f `mean_gz _ rfl)))
      (eval_ident f `rstd _ rfl)
    simpa [droppedMeanRhs, dy1, w1, one_mul] using h
  refine ⟨htrue, ?_⟩
  rw [hbad]
  intro heq
  have hval : (1 - normalized x1 0 * mean (normalized x1)) * invStd x1 = inputGrad x1 w1 dy1 0 := by
    injection heq with hs
    injection hs with _ hv
    exact Option.some_injective _ hv
  exact dropping_mean_fails hval.symm

/-- **Negative control 2 (end-to-end stale `Rstd[0] = 0` on `backwardXKernel 1 3`):**
Running the actual `backwardXKernel 1 3` with stale `Rstd[0] = 0` on `x = [-1, 0, 1]`,
`w = [1, 2, 1]`, `dy = [0, 2, 0]` writes `0` to `DX[0, 1]`, strictly disagreeing with
the true `inputGrad x w dy 1 = (8 / 3) * invStd x > 0` for every `RoundingModel R` with
`R.round .fp32 3 = 3` and `R.round .fp32 0 = 0` (including `RoundingModel.triv` and IEEE FP32). -/
theorem negative_stale_rstd_fails (R : RoundingModel)
    (h3 : R.round .fp32 (3 : ℝ) = 3)
    (h0 : R.round .fp32 (0 : ℝ) = 0)
    (s : DistState) (hr : 0 < s.numRanks) :
    let x3 : Row 3 := ![-1, 0, 1]
    let w3 : Row 3 := ![1, 2, 1]
    let dy3 : Row 3 := ![0, 2, 0]
    (∀ j : Fin 3, s.cell (addr `X j.val) = .of .fp32 (some (x3 j))) →
    (∀ j : Fin 3, s.cell (addr `DY j.val) = .of .fp32 (some (dy3 j))) →
    (∀ j : Fin 3, s.cell (addr `W j.val) = .of .fp32 (some (w3 j))) →
    s.cell (addr `Mean 0) = .of .fp32 (some (mean x3)) →
    s.cell (addr `Rstd 0) = .of .fp32 (some 0) →
    ∃ sFinal, execTileLangCta R (backwardXKernel 1 3) ⟨0, [0]⟩ s = .ok sFinal ∧
      sFinal.cell (addr `DX 1) = .of .fp32 (some 0) ∧
      inputGrad x3 w3 dy3 1 ≠ 0 := by
  intro x3 w3 dy3 hx hdy hw hmean hrstd
  obtain ⟨sFinal, hrun, _, hDX, _⟩ :=
    backwardX_cta_raw R 1 3 (by decide) (by decide) (by decide) (by simpa using h3)
      s hr x3 dy3 w3 (mean x3) 0 ⟨0, Nat.zero_lt_one⟩
      (by simpa using hx) (by simpa using hdy) hw hmean hrstd
  refine ⟨sFinal, hrun, ?_, ?_⟩
  · have h1 := hDX ⟨1, by decide⟩
    simp only [zero_mul, zero_add, mul_zero] at h1
    change sFinal.cell (addr `DX 1) = MemCell.of .fp32 (some (R.round .fp32 0)) at h1
    rw [h0] at h1
    exact h1
  · have hmeanX : mean x3 = 0 := by
      simp [mean, Fin.sum_univ_three, x3]
    have hnorm1 : normalized x3 1 = 0 := by
      simp [normalized, center, hmeanX, x3]
    have hmg : mean (fun j : Fin 3 => dy3 j * w3 j) = 4 / 3 := by
      simp [mean, Fin.sum_univ_three, dy3, w3]; norm_num
    have hinv_pos : 0 < invStd x3 := by
      unfold invStd
      rw [inv_pos]
      apply Real.sqrt_pos.2
      unfold variance mean epsilon
      positivity
    unfold inputGrad
    simp only [hnorm1, zero_mul, sub_zero, hmg, dy3, w3, Fin.isValue, Matrix.cons_val_one,
      Matrix.cons_val_zero]
    have hpos : 0 < ((2 : ℝ) * 2 - 4 / 3) * invStd x3 := by positivity
    exact ne_of_gt hpos

/-- **Negative control 3 (Bessel `N - 1` sample variance vs nanoGPT population variance `N`):**
On `x = [-1, 1]` (`N = 2`), dividing `sum_sq[0] = 2` by `N - 1 = 1` instead of `N = 2`
evaluates `rstd` to `(Real.sqrt (2 + epsilon))⁻¹`, which strictly disagrees with
`invStd ![-1, 1] = (Real.sqrt (1 + epsilon))⁻¹` for every `RoundingModel R` with
`R.round .fp32 2 = 2` and `R.round .fp32 1 = 1`. -/
theorem negative_bessel_variance_fails (R : RoundingModel)
    (h1 : R.round .fp32 (1 : ℝ) = 1) (h2 : R.round .fp32 (2 : ℝ) = 2) (s : DistState) :
    let x2 : Row 2 := ![-1, 1]
    let cta : Cta := ⟨0, [0]⟩
    let σ := s.putCell (fragAddr cta `sum_sq 0) (.of .fp32 (some (∑ j : Fin 2, (center x2 j) ^ 2)))
    let f : Expr.Frame :=
      { memory := σ
        names := [(`sum_sq, reg1 (fragAddr cta `sum_sq 0) 1)]
        floats := some (.real R) }
    let rstdOf (denom : Nat) : Value :=
      .binary .div (.decimal "1.0")
        (.binary .pow (.binary .add (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer denom))
          (.decimal "1.0e-5")) (.decimal "0.5"))
    Expr.eval f (rstdOf 2) = .ok (.float .fp32 (some (invStd x2))) ∧
    Expr.eval f (rstdOf 1) ≠ .ok (.float .fp32 (some (invStd x2))) := by
  intro x2 cta σ f rstdOf
  have hsumEval : Expr.eval f (.index `sum_sq [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (∑ j : Fin 2, (center x2 j) ^ 2))) := by
    refine eval_index1 f R rfl `sum_sq (fragAddr cta `sum_sq 0) 1 (.integer 0) ⟨0, Nat.zero_lt_one⟩ _
      rfl (eval_int f 0 (by decide)) ?_
    change σ.cell (fragAddr cta `sum_sq 0) = _
    exact putCell_cell_eq _ _ _
  have hpop : Expr.eval f (rstdOf 2) = .ok (.float .fp32 (some (invStd x2))) := by
    have hdiv := eval_fp32_div_int f R rfl _ 2 (by decide) _ (by simpa using h2) hsumEval
    have hvarEq : (∑ j : Fin 2, (center x2 j) ^ 2) / ((2 : Nat) : ℝ) = variance x2 := rfl
    rw [hvarEq] at hdiv
    have hr := eval_rstd_expr f R rfl _ _ hdiv
    rw [rstd_eq_invStd x2] at hr
    exact hr
  have hsumVal : (∑ j : Fin 2, (center x2 j) ^ 2) = 2 := by
    have hm : mean x2 = 0 := by simp [mean, Fin.sum_univ_two, x2]
    simp [center, hm, Fin.sum_univ_two, x2]; norm_num
  have hbes : Expr.eval f (rstdOf 1) =
      .ok (.float .fp32 (some ((1 : ℝ) / ((2 : ℝ) + epsilon) ^ ((1 : ℝ) / 2)))) := by
    have hdiv := eval_fp32_div_int f R rfl _ 1 (by decide) _ (by simpa using h1) hsumEval
    have hr := eval_rstd_expr f R rfl _ _ hdiv
    simpa [rstdOf, hsumVal] using hr
  refine ⟨hpop, ?_⟩
  rw [hbes]
  intro heq
  have hval : (1 : ℝ) / ((2 : ℝ) + epsilon) ^ ((1 : ℝ) / 2) = invStd x2 := by
    injection heq with hs
    injection hs with _ hv
    exact Option.some_injective _ hv
  have hvar : variance x2 = 1 := by
    unfold variance mean; rw [hsumVal]; norm_num
  rw [← Real.sqrt_eq_rpow, one_div, invStd, hvar] at hval
  have hsq : Real.sqrt (2 + epsilon) = Real.sqrt (1 + epsilon) := inv_injective hval
  have heq2 : (2 : ℝ) + epsilon = 1 + epsilon :=
    (Real.sqrt_inj (by unfold epsilon; positivity) (by unfold epsilon; positivity)).mp hsq
  linarith

/-! ## 11. Axiom and trust-assumption audits (all must print `none`) -/

#axiomsClean forwardBiasAt_eq
#axiomsClean forwardNoBiasAt_eq
#axiomsClean backwardXAt_eq
#axiomsClean backwardAffineBiasAt_eq
#axiomsClean backwardAffineNoBiasAt_eq
#axiomsClean forwardKernel_accepted
#axiomsClean backwardXKernel_accepted
#axiomsClean backwardAffineKernel_accepted
#axiomsClean forwardKernel_fastMath
#axiomsClean backwardXKernel_fastMath
#axiomsClean backwardAffineKernel_fastMath
#axiomsClean forward_execCta
#axiomsClean backwardX_execCta
#axiomsClean backwardAffine_execCta
#axiomsClean copy_row_to_frag
#axiomsClean reduceSum_frag1D
#axiomsClean forward_cta
#axiomsClean forward_grid
#axiomsClean forward_grid_canonical
#axiomsClean forward_parallel_perm
#axiomsClean backwardX_cta
#axiomsClean backwardX_grid
#axiomsClean backwardX_grid_hasDerivAt
#axiomsClean backwardX_parallel_perm
#axiomsClean backwardAffine_cta
#axiomsClean backwardAffine_grid
#axiomsClean backwardAffine_grid_hasDerivAt
#axiomsClean backwardAffine_parallel_perm
#axiomsClean forward_then_backward_grid
#axiomsClean negative_drop_mean_in_dx
#axiomsClean negative_stale_rstd_fails
#axiomsClean negative_bessel_variance_fails

#print_trust_assumptions forward_execCta
#print_trust_assumptions backwardX_execCta
#print_trust_assumptions backwardAffine_execCta
#print_trust_assumptions forward_cta
#print_trust_assumptions forward_grid
#print_trust_assumptions forward_parallel_perm
#print_trust_assumptions backwardX_cta
#print_trust_assumptions backwardX_grid
#print_trust_assumptions backwardX_grid_hasDerivAt
#print_trust_assumptions backwardX_parallel_perm
#print_trust_assumptions backwardAffine_cta
#print_trust_assumptions backwardAffine_grid
#print_trust_assumptions backwardAffine_grid_hasDerivAt
#print_trust_assumptions backwardAffine_parallel_perm
#print_trust_assumptions forward_then_backward_grid
#print_trust_assumptions negative_drop_mean_in_dx
#print_trust_assumptions negative_stale_rstd_fails
#print_trust_assumptions negative_bessel_variance_fails

end
end VeriTile.Bench.NanoGPT.LayerNorm.Tile
