import bench.nanogpt.generate.topk.tilelang.Kernels
import bench.nanogpt.generate.topk.Spec
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.NanoGPT.Generate.TopK.Tile
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 1500000

def addr (n : Lean.Name) : Addr := ⟨.global 0, ⟨n.toString⟩, 0⟩
private def view (n : Lean.Name) : Expr.Scalar :=
  .region { base := addr n, axes := [⟨1, 1⟩], dtype := .fp32 }

private def frame (R : RoundingModel) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`b, .integer 0), (`X, view `X), (`Temp, view `Temp),
      (`Cut, view `Cut), (`Z, view `Z)]
    fixed := [`X, `Temp, `Cut, `Z, `b]
    floats := some (.real R) }

private def body (op : Binary) : List Statement :=
  [.assign (.variable `scaled) scaleExpr,
   .assign (.index `Z [.atIndex (.integer 0)]) (filterExpr op)]

open private deviceStep from VeriTile.TileLang.DSL.Expr in
private theorem runBody (R : RoundingModel) (_fast : kernel.fastMath = some false)
    (s : DistState) (hr : 0 < s.numRanks) :
    kernel.evalFloatThread R ⟨0, [0]⟩ 0 s =
      (do
        let f ← (body .lt).foldlM Expr.step (frame R s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  simp only [show decide (0 < s.numRanks) = true from decide_eq_true hr]
  with_unfolding_all rfl

open private read from VeriTile.TileLang.DSL.Expr in
private def readCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read (frame R { DistState.single default with cell := fun _ => v })
    { base := addr `X, axes := [], dtype := .fp32 }

private def scaledFrame (R : RoundingModel) (s : DistState) (y : ℝ) :=
  { frame R s with names := (`scaled, Expr.Scalar.float .fp32 (some y)) :: (frame R s).names }

private theorem scaled (R : RoundingModel) (_fast : kernel.fastMath = some false)
    (s : DistState) (x t : ℝ) (hx : s.cell (addr `X) = .of .fp32 (some x))
    (ht : s.cell (addr `Temp) = .of .fp32 (some t)) :
    Expr.step (frame R s) (.assign (.variable `scaled) scaleExpr) =
      .ok (scaledFrame R s (x/t)) := by
  have left : Expr.eval (frame R s) (atZero `X) = readCell R (s.cell (addr `X)) := by
    with_unfolding_all rfl
  have right : Expr.eval (frame R s) (atZero `Temp) = readCell R (s.cell (addr `Temp)) := by
    with_unfolding_all rfl
  rw [Expr.step, scaleExpr, Expr.eval, left, right, hx, ht]
  · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem filter (R : RoundingModel) (_fast : kernel.fastMath = some false)
    (s : DistState) (y cut : ℝ) (hc : s.cell (addr `Cut) = .of .fp32 (some cut)) :
    Expr.eval (scaledFrame R s y) (filterExpr .lt) =
      .ok (.float .fp32 (if y < cut then ⊥ else some y)) := by
  have right : Expr.eval (scaledFrame R s y) (atZero `Cut) = readCell R (s.cell (addr `Cut)) := by
    with_unfolding_all rfl
  have cmp : Expr.eval (scaledFrame R s y) (.binary .lt (.ident `scaled) (atZero `Cut)) =
      .ok (.boolean ((Expr.Floats.real R).lt (some y) (some cut))) := by
    rw [Expr.eval, right, hc]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  rw [filterExpr, Expr.eval, cmp]
  · with_unfolding_all change (if (Expr.Floats.real R).lt (some y) (some cut) then
        (Except.ok (.float .fp32 ⊥) : Except String Expr.Scalar)
      else .ok (.float .fp32 (some y))) = _
    simp only [Expr.Floats.real, decide_eq_true_eq]
    change (if (y : WithBot ℝ) < (cut : WithBot ℝ) then _ else _) = _
    simp only [WithBot.coe_lt_coe]
    split <;> rfl

open private assign from VeriTile.TileLang.DSL.Expr in
/-- Execution of the complete one-cell program. The host passes the k-th largest scaled
value. The global store follows the evaluator’s rounding model, including its encoding of ⊥. -/
theorem filter_cell (R : RoundingModel) (fast : kernel.fastMath = some false)
    (s : DistState) (hr : 0 < s.numRanks)
    {V : Nat} (x : Fin V → ℝ) (j : Fin V) (t : ℝ) (k : Nat)
    (hx : s.cell (addr `X) = .of .fp32 (some (x j)))
    (ht : s.cell (addr `Temp) = .of .fp32 (some t))
    (hc : s.cell (addr `Cut) = .of .fp32 (some (kthLargest (scaleRow t x) k))) :
    kernel.evalFloatThread R ⟨0, [0]⟩ 0 s =
      .ok (s.putCell (addr `Z) (Expr.storeCell R (.global 0) .fp32 .fp32
        (temperatureTopK t k x j))) := by
  rw [runBody R fast s hr]
  unfold body
  simp only [List.foldlM_cons, List.foldlM_nil]
  rw [scaled R fast s _ _ hx ht]
  let g := scaledFrame R s (x j / t)
  with_unfolding_all change (do
    let out ← (do
      let h ← (do
        let v ← Expr.eval g (filterExpr .lt)
        assign g (.index `Z [.atIndex (.integer 0)]) v)
      pure h)
    pure out.memory : Except String DistState) = _
  rw [filter R fast s _ _ hc]
  with_unfolding_all rfl

/-- On a tie, replacing the strict test in the actual RHS by ≤ discards the cell.
The distinction holds before any lossy global store, for every rounding model. -/
theorem le_drops_tie (R : RoundingModel) (fast : kernel.fastMath = some false)
    (s : DistState) (y : ℝ) (hc : s.cell (addr `Cut) = .of .fp32 (some y)) :
    Expr.eval (scaledFrame R s y) (filterExpr .lt) = .ok (.float .fp32 (some y)) ∧
    Expr.eval (scaledFrame R s y) (filterExpr .le) = .ok (.float .fp32 ⊥) := by
  constructor
  · rw [filter R fast s y y hc, if_neg (lt_irrefl _)]
  have right : Expr.eval (scaledFrame R s y) (atZero `Cut) = readCell R (s.cell (addr `Cut)) := by
    with_unfolding_all rfl
  have cmp : Expr.eval (scaledFrame R s y) (.binary .le (.ident `scaled) (atZero `Cut)) =
      .ok (.boolean (!(Expr.Floats.real R).lt (some y) (some y))) := by
    rw [Expr.eval, right, hc]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  rw [filterExpr, Expr.eval, cmp]
  simp only [Expr.Floats.real, lt_self_iff_false, decide_false, Bool.not_false]
  with_unfolding_all rfl

#axiomsClean le_drops_tie
#print_trust_assumptions le_drops_tie
#axiomsClean filter_cell
#print_trust_assumptions filter_cell

end
end VeriTile.Bench.NanoGPT.Generate.TopK.Tile
