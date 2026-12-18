import bench.nanogpt.residual.tilelang.Kernels
import bench.nanogpt.residual.Spec
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Real-semantics correctness of the TileLang `residual_add` kernel (K-N.15, #212)
against the shared specification `bench/nanogpt/residual/Spec.lean`:
1. Per-CTA execution (`residual_add_cta`) for any length `n ≤ 2^31`, any CTA `b : Fin n`,
   and any `RoundingModel R`.
2. Whole-grid execution (`residual_add_grid` and `residual_add_grid_canonical`) over any
   CTA schedule covering `Fin n`, proving exact values in `Out[0 .. n)` and frame
   preservation on every cell outside `Out[0 .. n)`.
3. Dropout at `p = 0` corollary (`residual_add_dropout_zero_grid`).
4. Negative control (`sub_expr_fails_spec`): replacing `+` with `-` in the actual kernel
   RHS `binExpr` fails `Spec.residualAdd` on every nonzero `y`.

Claim boundary: real-arithmetic semantics with rounding abstracted at global store via
`RoundingModel R`; IEEE-754 rounding error bounds are tracked separately (#1677–#1691). -/
namespace VeriTile.Bench.NanoGPT.Residual.Tile

open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.Residual

noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 2000000

/-- Global memory address for buffer `name` at offset `off` on rank 0. -/
def addr (name : Lean.Name) (off : Nat := 0) : Addr :=
  ⟨.global 0, ⟨name.toString⟩, off⟩

private def vecView (name : Lean.Name) (n : Nat) : Expr.Scalar :=
  .region { base := addr name 0, axes := [⟨n, 1⟩], dtype := .fp32 }

private def ctaFrame (R : RoundingModel) (n : Nat) (b : Fin n) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`b, .integer b.val), (`X, vecView `X n), (`Y, vecView `Y n), (`Out, vecView `Out n)]
    fixed := [`X, `Y, `Out, `b]
    floats := some (.real R) }

private theorem addr_ne_of_region {a b : Lean.Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : addr a i ≠ addr b j := by
  intro heq
  exact h (congrArg (fun x => x.region.name) heq)

private theorem addr_ne_of_offset {a : Lean.Name} {i j : Nat}
    (h : i ≠ j) : addr a i ≠ addr a j := by
  intro heq
  exact h (congrArg Addr.offset heq)

private theorem addr_ne_of_offset_any {a b : Lean.Name} {i j : Nat}
    (h : i ≠ j) : addr a i ≠ addr b j := by
  intro heq
  exact h (congrArg Addr.offset heq)

private theorem residualAddKernel_context (n : Nat) :
    (residualAddKernel n).kernelContext =
      .ok ⟨[.integer n], [`b], [.integer 1, .integer 1, .integer 1]⟩ := by
  with_unfolding_all rfl

private theorem residualAddKernel_allocations (n : Nat) :
    (residualAddKernel n).allocations = .ok [] := by
  with_unfolding_all rfl

open private deviceStep from VeriTile.TileLang.DSL.Expr in
private theorem runBody (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (_fast : (residualAddKernel n).fastMath = some false)
    (b : Fin n) (s : DistState) (hr : 0 < s.numRanks) :
    (residualAddKernel n).evalFloatThread R ⟨0, [b.val]⟩ 0 s =
      (do
        let f ← (bodyWith .add).foldlM Expr.step (ctaFrame R n b s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [residualAddKernel_accepted n, residualAddKernel_context n, residualAddKernel_allocations n]
  have h1 : decide (0 < s.numRanks) = true := decide_eq_true hr
  have h2 : decide (b.val < n) = true := decide_eq_true b.isLt
  have h3 : decide (n ≤ 2 ^ 31) = true := decide_eq_true hn
  simp only [h1, Bool.and_true, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    h2, h3, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  with_unfolding_all rfl

private theorem selectPoint (name : Lean.Name) (n : Nat) (b : Fin n) :
    Expr.Region.select { base := addr name 0, axes := [⟨n, 1⟩], dtype := .fp32 }
      [.point (b.val : Int)] =
      .ok { base := addr name b.val, axes := [], dtype := .fp32 } := by
  have hb0 : decide ((0 : Int) ≤ (b.val : Int)) = true := decide_eq_true (Int.natCast_nonneg b.val)
  have hbn : decide ((b.val : Int) < (n : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr b.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hb0, hbn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, Nat.zero_add,
    addr, beq_self_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]

open private read from VeriTile.TileLang.DSL.Expr in
private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read (ctaFrame R 1 ⟨0, Nat.zero_lt_one⟩ { DistState.single default with cell := fun _ => v })
    { base := addr `X 0, axes := [], dtype := .fp32 }

open private lookupView from VeriTile.TileLang.DSL.Expr in
private theorem evalAtB (R : RoundingModel) (n : Nat) (b : Fin n) (s : DistState)
    (buf : Lean.Name) (v : ℝ)
    (hbuf : buf = `X ∨ buf = `Y)
    (hv : s.cell (addr buf b.val) = .of .fp32 (some v)) :
    Expr.eval (ctaFrame R n b s) (atB buf) = .ok (.float .fp32 (some v)) := by
  have hsub : Expr.subscripts (ctaFrame R n b s) [.atIndex (.ident `b)] =
      .ok [.point (b.val : Int)] := by
    with_unfolding_all rfl
  rcases hbuf with rfl | rfl
  · have hlk : lookupView (ctaFrame R n b s) `X =
        .ok { base := addr `X 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
      with_unfolding_all rfl
    have hread : Expr.eval (ctaFrame R n b s) (atB `X) = readFpCell R (s.cell (addr `X b.val)) := by
      rw [atB, Expr.eval, hlk, hsub]
      simp only [bind, Except.bind, selectPoint `X n b]
      with_unfolding_all rfl
    rw [hread, hv]
    with_unfolding_all rfl
  · have hlk : lookupView (ctaFrame R n b s) `Y =
        .ok { base := addr `Y 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
      with_unfolding_all rfl
    have hread : Expr.eval (ctaFrame R n b s) (atB `Y) = readFpCell R (s.cell (addr `Y b.val)) := by
      rw [atB, Expr.eval, hlk, hsub]
      simp only [bind, Except.bind, selectPoint `Y n b]
      with_unfolding_all rfl
    rw [hread, hv]
    with_unfolding_all rfl

private theorem evalBinAdd (R : RoundingModel) (n : Nat) (b : Fin n) (s : DistState)
    (x y : ℝ)
    (hx : s.cell (addr `X b.val) = .of .fp32 (some x))
    (hy : s.cell (addr `Y b.val) = .of .fp32 (some y)) :
    Expr.eval (ctaFrame R n b s) (binExpr .add) =
      .ok (.float .fp32 (some (residualAddScalar x y))) := by
  have hX := evalAtB R n b s `X x (Or.inl rfl) hx
  have hY := evalAtB R n b s `Y y (Or.inr rfl) hy
  rw [binExpr, Expr.eval, hX, hY]
  · with_unfolding_all rfl
  all_goals intro h; cases h

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
/-- **Per-CTA correctness (TileLang).** For any length `n ≤ 2^31`, any CTA `b : Fin n`,
and any `RoundingModel R`, executing `residualAddKernel n` via `Program.evalFloatThread`
succeeds and updates only `Out[b]` with `Expr.storeCell R (.global 0) .fp32 .fp32 (some (residualAdd xs ys b))`. -/
theorem residual_add_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (residualAddKernel n).fastMath = some false)
    (s : DistState) (hr : 0 < s.numRanks)
    (xs ys : Fin n → ℝ) (b : Fin n)
    (hx : s.cell (addr `X b.val) = .of .fp32 (some (xs b)))
    (hy : s.cell (addr `Y b.val) = .of .fp32 (some (ys b))) :
    (residualAddKernel n).evalFloatThread R ⟨0, [b.val]⟩ 0 s =
      .ok (s.putCell (addr `Out b.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (residualAdd xs ys b)))) := by
  rw [runBody R n hn fast b s hr]
  unfold bodyWith
  simp only [List.foldlM_cons, List.foldlM_nil]
  have heval := evalBinAdd R n b s (xs b) (ys b) hx hy
  have hlk : lookupView (ctaFrame R n b s) `Out =
      .ok { base := addr `Out 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsub : Expr.subscripts (ctaFrame R n b s) [.atIndex (.ident `b)] =
      .ok [.point (b.val : Int)] := by
    with_unfolding_all rfl
  simp only [Expr.step, bind, Except.bind, pure, Except.pure, heval, assign, hlk, hsub,
    selectPoint `Out n b]
  with_unfolding_all rfl

/-- Sequential execution of a list of CTAs of `residualAddKernel n` on shared `DistState`. -/
def runGrid (R : RoundingModel) (n : Nat) : List (Fin n) → DistState → Except String DistState
  | [], s => .ok s
  | b :: rest, s => do
      let s' ← (residualAddKernel n).evalFloatThread R ⟨0, [b.val]⟩ 0 s
      runGrid R n rest s'

private theorem runGrid_prefix (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (residualAddKernel n).fastMath = some false)
    (xs ys : Fin n → ℝ) (order : List (Fin n)) (hnodup : order.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i ∈ order, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i ∈ order, s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sFinal, runGrid R n order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ i ∈ order, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (residualAdd xs ys i))) ∧
      (∀ a : Addr, (∀ i ∈ order, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  induction order generalizing s with
  | nil =>
      exact ⟨s, rfl, rfl, by simp, by simp⟩
  | cons b rest ih =>
      rcases List.nodup_cons.mp hnodup with ⟨hbnot, hnodup_rest⟩
      have hstep := residual_add_cta R n hn fast s hr xs ys b
        (hx b List.mem_cons_self) (hy b List.mem_cons_self)
      let s' := s.putCell (addr `Out b.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (residualAdd xs ys b)))
      have hr' : 0 < s'.numRanks := hr
      have hx' : ∀ i ∈ rest, s'.cell (addr `X i.val) = .of .fp32 (some (xs i)) := by
        intro i hi
        have hne_idx : i.val ≠ b.val := fun h => hbnot (Fin.ext h ▸ hi)
        have hne : addr `X i.val ≠ addr `Out b.val := addr_ne_of_offset_any hne_idx
        simp [s', DistState.putCell, hne, hx i (List.mem_cons_of_mem b hi)]
      have hy' : ∀ i ∈ rest, s'.cell (addr `Y i.val) = .of .fp32 (some (ys i)) := by
        intro i hi
        have hne_idx : i.val ≠ b.val := fun h => hbnot (Fin.ext h ▸ hi)
        have hne : addr `Y i.val ≠ addr `Out b.val := addr_ne_of_offset_any hne_idx
        simp [s', DistState.putCell, hne, hy i (List.mem_cons_of_mem b hi)]
      obtain ⟨sFinal, hRun, hRanks, hOut, hFrame⟩ := ih hnodup_rest s' hr' hx' hy'
      refine ⟨sFinal, ?_, hRanks, ?_, ?_⟩
      · simp only [runGrid, hstep, bind, Except.bind]
        exact hRun
      · intro i hi
        by_cases hmem : i ∈ rest
        · exact hOut i hmem
        · have hEq : i = b := (List.mem_cons.mp hi).resolve_right hmem
          subst hEq
          have hno : ∀ j ∈ rest, addr `Out i.val ≠ addr `Out j.val := by
            intro j hj hEq'
            exact hmem (Fin.ext (congrArg Addr.offset hEq') ▸ hj)
          rw [hFrame (addr `Out i.val) hno]
          simp [s', DistState.putCell]
      · intro a ha
        have hrest : ∀ j ∈ rest, a ≠ addr `Out j.val :=
          fun j hj => ha j (List.mem_cons_of_mem b hj)
        have hbne : a ≠ addr `Out b.val := ha b List.mem_cons_self
        rw [hFrame a hrest]
        simp [s', DistState.putCell, hbne]

/-- **Headline (TileLang whole-grid, arbitrary permutation schedule).** For any length
`n ≤ 2^31`, any `RoundingModel R`, and any duplicate-free CTA execution order
`order : List (Fin n)` covering all `n` CTAs, `runGrid R n order s` succeeds, writes
`Out[i] = Expr.storeCell R (.global 0) .fp32 .fp32 (some (residualAdd xs ys i))` for every
`i : Fin n`, and preserves every address outside `Out[0 .. n)`. -/
theorem residual_add_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (residualAddKernel n).fastMath = some false)
    (xs ys : Fin n → ℝ) (order : List (Fin n))
    (hnodup : order.Nodup) (hcovers : ∀ i : Fin n, i ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sFinal, runGrid R n order s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (residualAdd xs ys i))) ∧
      (∀ a : Addr, (∀ i : Fin n, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hRun, _, hOut, hFrame⟩ :=
    runGrid_prefix R n hn fast xs ys order hnodup s hr (fun i _ => hx i) (fun i _ => hy i)
  exact ⟨sFinal, hRun, fun i => hOut i (hcovers i), fun a ha => hFrame a (fun i _ => ha i)⟩

/-- Canonical ascending grid schedule `[0, 1, ..., n-1]`. -/
theorem residual_add_grid_canonical (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (residualAddKernel n).fastMath = some false)
    (xs ys : Fin n → ℝ) (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sFinal, runGrid R n (List.finRange n) s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (residualAdd xs ys i))) ∧
      (∀ a : Addr, (∀ i : Fin n, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) :=
  residual_add_grid R n hn fast xs ys (List.finRange n) (List.nodup_finRange n) List.mem_finRange
    s hr hx hy

/-- Whole-grid TileLang corollary incorporating nanoGPT's `train.py` default `dropout(p = 0)`:
`residual_add` implements `x + dropout(y, p = 0)` on every covering permutation schedule. -/
theorem residual_add_dropout_zero_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (residualAddKernel n).fastMath = some false)
    (xs ys : Fin n → ℝ) (training : Bool) (u : Fin n → ℝ) (hu : ∀ i : Fin n, 0 ≤ u i)
    (order : List (Fin n)) (hnodup : order.Nodup) (hcovers : ∀ i : Fin n, i ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sFinal, runGrid R n order s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (residualAdd xs
          (dropout training trainDefaultDropoutP
            (fun j => bernoulliKeep trainDefaultDropoutP (u j)) ys) i))) ∧
      (∀ a : Addr, (∀ i : Fin n, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  simpa only [residualAdd_dropout_zero training u hu xs ys] using
    residual_add_grid R n hn fast xs ys order hnodup hcovers s hr hx hy

/-- Negative control (TileLang): replacing `+` by `-` in the actual kernel RHS `binExpr`
evaluates to `x - y`, which strictly disagrees with `Spec.residualAddScalar x y` whenever
`y ≠ 0` (before any global-store rounding, for every `RoundingModel R`). -/
theorem sub_expr_fails_spec (R : RoundingModel) (n : Nat) (b : Fin n) (s : DistState)
    (x y : ℝ) (hy : y ≠ 0)
    (hx : s.cell (addr `X b.val) = .of .fp32 (some x))
    (hyc : s.cell (addr `Y b.val) = .of .fp32 (some y)) :
    Expr.eval (ctaFrame R n b s) (binExpr .add) =
      .ok (.float .fp32 (some (residualAddScalar x y))) ∧
    Expr.eval (ctaFrame R n b s) (binExpr .sub) =
      .ok (.float .fp32 (some (x - y))) ∧
    Expr.eval (ctaFrame R n b s) (binExpr .sub) ≠
      .ok (.float .fp32 (some (residualAddScalar x y))) := by
  have hadd := evalBinAdd R n b s x y hx hyc
  have hX := evalAtB R n b s `X x (Or.inl rfl) hx
  have hY := evalAtB R n b s `Y y (Or.inr rfl) hyc
  have hsub : Expr.eval (ctaFrame R n b s) (binExpr .sub) = .ok (.float .fp32 (some (x - y))) := by
    rw [binExpr, Expr.eval, hX, hY]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  refine ⟨hadd, hsub, ?_⟩
  rw [hsub]
  intro heq
  have h1 : (some (x - y) : WithBot ℝ) = some (residualAddScalar x y) := by
    injection heq with hscalar
    injection hscalar
  exact sub_ne_residualAddScalar hy (Option.some_injective _ h1)

#axiomsClean residualAddAt_eq
#axiomsClean residualAddKernel_accepted
#axiomsClean residualAddKernel_fastMath
#axiomsClean residual_add_cta
#axiomsClean residual_add_grid
#axiomsClean residual_add_grid_canonical
#axiomsClean residual_add_dropout_zero_grid
#axiomsClean sub_expr_fails_spec
#print_trust_assumptions residual_add_cta
#print_trust_assumptions residual_add_grid
#print_trust_assumptions sub_expr_fails_spec

end
end VeriTile.Bench.NanoGPT.Residual.Tile
