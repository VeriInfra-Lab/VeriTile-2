import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import bench.nanogpt.grad_clip.tilelang.Correct
import bench.nanogpt.grad_clip.tilelang.KernelsSqrt
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! #2782 (owner decision (a)): the coefficient and protocol theorems of `Correct.lean` re-proved
for the `T.sqrt` restatement in `KernelsSqrt.lean`, under the same names in namespace `Sqrt`, with
the same statements except that the coefficient kernel is the `T.sqrt` one: `coefficient_eval`,
`coefficient_eval_exact`, `unclampedCoefficient_eval`, the composed protocol `runClipProtocol` with
`clip_protocol_correct` and `clip_protocol_no_clip_unchanged`, and the negative control
`unclamped_coefficient_disagrees_spec`. The reduction and scaling theorems (`firstPass_correct`,
`treeReduce_exact`, `runScaleAll_correct`, ...) do not involve the coefficient kernel and are used
from `Correct.lean`, as are `unsquared_pass1_disagrees_spec` and `dropped_tensor_disagrees_spec`,
which do not mention it. `Correct.lean` is kept unchanged. The square-root step uses
`Expr.eval_sqrt_eq_pow_half`: on a `float32` operand `T.sqrt e` and `e ** 0.5` evaluate alike.
Model boundary as in `Correct.lean`: real-number arithmetic with abstract store rounding; no claim
about IEEE-754 rounding or GPU execution. -/
namespace VeriTile.Bench.NanoGPT.GradClip.TileLang.Sqrt

open scoped BigOperators
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.NanoGPT.GradClip

noncomputable section
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

private theorem gAddr_ne_of_region {r₁ r₂ : RegionName} {o₁ o₂ : Nat}
    (h : r₁ ≠ r₂) : gAddr r₁ o₁ ≠ gAddr r₂ o₂ :=
  fun heq => h (congrArg Addr.region heq)

private theorem nameAddr_ne_of_toString {n₁ n₂ : Lean.Name} {o₁ o₂ : Nat}
    (h : n₁.toString ≠ n₂.toString) : nameAddr n₁ o₁ ≠ nameAddr n₂ o₂ :=
  fun heq => h (congrArg (fun a => a.region.name) heq)

private theorem gAddr_ne_of_offset {r : RegionName} {o₁ o₂ : Nat}
    (h : o₁ ≠ o₂) : gAddr r o₁ ≠ gAddr r o₂ :=
  fun heq => h (congrArg Addr.offset heq)

/-! ### Section 2: Direct `Program.evalFloatThread` correctness for `coefficientKernel` -/

private def vecView (n : Lean.Name) (len : Nat) : Expr.Scalar :=
  .region { base := nameAddr n 0, axes := [⟨len, 1⟩], dtype := .fp32 }

private def coeffFrame (R : RoundingModel) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`pid, .integer 0), (`Total, vecView `Total 1), (`MaxNorm, vecView `MaxNorm 1),
      (`Norm, vecView `Norm 1), (`Coeff, vecView `Coeff 1)]
    fixed := [`Total, `MaxNorm, `Norm, `Coeff, `pid]
    floats := some (.real R) }

private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num
private theorem ofSci_0_5 : (OfScientific.ofScientific 5 Bool.true 1 : ℝ) = 1 / 2 := by norm_num
private theorem ofSci_1e_6 :
    (OfScientific.ofScientific 10 Bool.true 7 : ℝ) = epsilon := by
  unfold epsilon
  norm_num

private theorem coefficientKernel_kernelContext :
    coefficientKernel.kernelContext =
      .ok ⟨[.integer 1], [`pid], [.integer 1, .integer 1, .integer 1]⟩ := rfl

private theorem unclampedCoefficientKernel_kernelContext :
    unclampedCoefficientKernel.kernelContext =
      .ok ⟨[.integer 1], [`pid], [.integer 1, .integer 1, .integer 1]⟩ := rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem coefficientKernel_allocations : coefficientKernel.allocations = .ok [] := by
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem unclampedCoefficientKernel_allocations :
    unclampedCoefficientKernel.allocations = .ok [] := by
  with_unfolding_all rfl

private theorem forIn_singleton_except {α β : Type} (a : α) (init : β)
    (f : α → β → Except String (ForInStep β)) :
    (forIn [a] init f : Except String β) = (do
      match ← f a init with
      | .done b => pure b
      | .yield b => pure b) := by
  change List.forIn' [a] init (fun x _ b => f x b) = _
  unfold List.forIn' List.forIn'.loop
  cases h : f a init with
  | error e => simp [Bind.bind, Except.bind]
  | ok step => cases step <;> simp [List.forIn'.loop, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runCoefficientBody (R : RoundingModel) (s : DistState) (hr : 0 < s.numRanks) :
    coefficientKernel.evalFloatThread R ⟨0, [0]⟩ 0 s =
      (do
        let f ← (coefficientBody true).foldlM Expr.step (coeffFrame R s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [coefficientKernel_accepted, coefficientKernel_kernelContext, coefficientKernel_allocations]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hdev : Expr.deviceStep [] ⟨0, [0]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`Total, `MaxNorm, `Norm, `Coeff, `pid] : List Lean.Name).Nodup := by decide
  have hpre : Params.readPrelude {} [
      .annotate `Total (.list [.integer 1]) (.ident `T.float32),
      .annotate `MaxNorm (.list [.integer 1]) (.ident `T.float32),
      .annotate `Norm (.list [.integer 1]) (.ident `T.float32),
      .assign (.variable `Coeff) (.call `T.empty [.pos (.list [.integer 1]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`Total, .list [.integer 1], .ident `T.float32),
              (`MaxNorm, .list [.integer 1], .ident `T.float32),
              (`Norm, .list [.integer 1], .ident `T.float32)],
            created := [(`Coeff, .list [.integer 1], .ident `T.float32)] } := rfl
  have hdecls : ([`Total, `MaxNorm, `Norm].all fun n =>
      (([(`Total, Value.list [.integer 1], Value.ident `T.float32),
         (`MaxNorm, .list [.integer 1], .ident `T.float32),
         (`Norm, .list [.integer 1], .ident `T.float32)].lookup n).isSome)) = true := rfl
  have hres : (([(`Coeff, Value.list [.integer 1], Value.ident `T.float32)].lookup `Coeff).isSome) = true := rfl
  have hp1 : Expr.parameter 0 [(`Total, Value.list [.integer 1], Value.ident `T.float32),
      (`MaxNorm, .list [.integer 1], .ident `T.float32),
      (`Norm, .list [.integer 1], .ident `T.float32)] (.required `Total) =
      .ok (`Total, vecView `Total 1) := by with_unfolding_all rfl
  have hp2 : Expr.parameter 0 [(`Total, Value.list [.integer 1], Value.ident `T.float32),
      (`MaxNorm, .list [.integer 1], .ident `T.float32),
      (`Norm, .list [.integer 1], .ident `T.float32)] (.required `MaxNorm) =
      .ok (`MaxNorm, vecView `MaxNorm 1) := by with_unfolding_all rfl
  have hp3 : Expr.parameter 0 [(`Total, Value.list [.integer 1], Value.ident `T.float32),
      (`MaxNorm, .list [.integer 1], .ident `T.float32),
      (`Norm, .list [.integer 1], .ident `T.float32)] (.required `Norm) =
      .ok (`Norm, vecView `Norm 1) := by with_unfolding_all rfl
  have hgt : Expr.globalTensor 0 (`Coeff, Value.list [.integer 1], Value.ident `T.float32) =
      .ok (`Coeff, vecView `Coeff 1) := by with_unfolding_all rfl
  simp only [coefficientKernel, Params.preludeOf, hpre, hdecls, hres, hp1, hp2, hp3, hgt, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup, hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl]
  rw [forIn_singleton_except]
  have h01 : decide (0 < 1) = Bool.true := rfl
  have h1b : decide (1 ≤ 2 ^ 31) = Bool.true := rfl
  simp only [h01, h1b, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runUnclampedCoefficientBody (R : RoundingModel) (s : DistState)
    (hr : 0 < s.numRanks) :
    unclampedCoefficientKernel.evalFloatThread R ⟨0, [0]⟩ 0 s =
      (do
        let f ← (coefficientBody false).foldlM Expr.step (coeffFrame R s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [unclampedCoefficientKernel_accepted, unclampedCoefficientKernel_kernelContext,
    unclampedCoefficientKernel_allocations]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hdev : Expr.deviceStep [] ⟨0, [0]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`Total, `MaxNorm, `Norm, `Coeff, `pid] : List Lean.Name).Nodup := by decide
  have hpre : Params.readPrelude {} [
      .annotate `Total (.list [.integer 1]) (.ident `T.float32),
      .annotate `MaxNorm (.list [.integer 1]) (.ident `T.float32),
      .annotate `Norm (.list [.integer 1]) (.ident `T.float32),
      .assign (.variable `Coeff) (.call `T.empty [.pos (.list [.integer 1]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`Total, .list [.integer 1], .ident `T.float32),
              (`MaxNorm, .list [.integer 1], .ident `T.float32),
              (`Norm, .list [.integer 1], .ident `T.float32)],
            created := [(`Coeff, .list [.integer 1], .ident `T.float32)] } := rfl
  have hdecls : ([`Total, `MaxNorm, `Norm].all fun n =>
      (([(`Total, Value.list [.integer 1], Value.ident `T.float32),
         (`MaxNorm, .list [.integer 1], .ident `T.float32),
         (`Norm, .list [.integer 1], .ident `T.float32)].lookup n).isSome)) = true := rfl
  have hres : (([(`Coeff, Value.list [.integer 1], Value.ident `T.float32)].lookup `Coeff).isSome) = true := rfl
  have hp1 : Expr.parameter 0 [(`Total, Value.list [.integer 1], Value.ident `T.float32),
      (`MaxNorm, .list [.integer 1], .ident `T.float32),
      (`Norm, .list [.integer 1], .ident `T.float32)] (.required `Total) =
      .ok (`Total, vecView `Total 1) := by with_unfolding_all rfl
  have hp2 : Expr.parameter 0 [(`Total, Value.list [.integer 1], Value.ident `T.float32),
      (`MaxNorm, .list [.integer 1], .ident `T.float32),
      (`Norm, .list [.integer 1], .ident `T.float32)] (.required `MaxNorm) =
      .ok (`MaxNorm, vecView `MaxNorm 1) := by with_unfolding_all rfl
  have hp3 : Expr.parameter 0 [(`Total, Value.list [.integer 1], Value.ident `T.float32),
      (`MaxNorm, .list [.integer 1], .ident `T.float32),
      (`Norm, .list [.integer 1], .ident `T.float32)] (.required `Norm) =
      .ok (`Norm, vecView `Norm 1) := by with_unfolding_all rfl
  have hgt : Expr.globalTensor 0 (`Coeff, Value.list [.integer 1], Value.ident `T.float32) =
      .ok (`Coeff, vecView `Coeff 1) := by with_unfolding_all rfl
  simp only [unclampedCoefficientKernel, coefficientKernel, Params.preludeOf, hpre, hdecls, hres,
    hp1, hp2, hp3, hgt, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup, hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl]
  rw [forIn_singleton_except]
  have h01 : decide (0 < 1) = Bool.true := rfl
  have h1b : decide (1 ≤ 2 ^ 31) = Bool.true := rfl
  simp only [h01, h1b, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

private theorem select_zero_1 (n : Lean.Name) :
    ({ base := nameAddr n 0, axes := [⟨1, 1⟩], dtype := .fp32 } : Expr.Region).select [.point 0] =
      .ok { base := nameAddr n 0, axes := [], dtype := .fp32 } := by
  unfold Expr.Region.select
  simp only [List.length, beq_self_eq_true, ↓reduceIte, List.zip, List.zipWith,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [forIn_singleton_except]
  simp [nameAddr, gAddr, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem withBot_realPow_half {x : ℝ} (_hx : 0 ≤ x) :
    WithBot.realPow (some x) (some (1 / 2 : ℝ)) = some (Real.sqrt x) := by
  change (Option.map₂ (fun a b => Real.rpow a b) (some x) (some (1 / 2 : ℝ))) = some (Real.sqrt x)
  simp only [Option.map₂_some_some]
  congr 1
  exact (Real.sqrt_eq_rpow x).symm

private theorem withBot_realAdd_some (a b : ℝ) :
    WithBot.realAdd (some a) (some b) = some (a + b) := rfl

private theorem withBot_realDiv_some {a b : ℝ} (_hb : b ≠ 0) :
    WithBot.realDiv (some a) (some b) = some (a / b) := rfl

private theorem min_decide_lt (a b : ℝ) [Decidable ((a : WithBot ℝ) < (b : WithBot ℝ))] :
    (if (decide ((a : WithBot ℝ) < (b : WithBot ℝ)) == false) = true
     then (b : WithBot ℝ) else (a : WithBot ℝ)) = ((min a b : ℝ) : WithBot ℝ) := by
  by_cases h : a < b
  · have hlt : (a : WithBot ℝ) < (b : WithBot ℝ) := WithBot.coe_lt_coe.mpr h
    simp [hlt, min_eq_left h.le]
  · have hge : b ≤ a := le_of_not_gt h
    have hnlt : ¬ ((a : WithBot ℝ) < (b : WithBot ℝ)) := fun hc => h (WithBot.coe_lt_coe.mp hc)
    simp [hnlt, min_eq_right hge]

private theorem fp32_floatCell_eq (x : WithBot ℝ) :
    floatCell .fp32 x = MemCell.of .fp32 x := rfl

private theorem storeCell_triv_global_fp32 (x : ℝ) :
    Expr.storeCell .triv (.global 0) .fp32 .fp32 (some x) = floatCell .fp32 (some x) := by
  simp [Expr.storeCell, floatCell, RoundingModel.triv, RoundingModel.storeValue,
    FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]

open private Expr.read Expr.floats Expr.integer Expr.lookupView Expr.binary Expr.floatBinary
    Expr.floatPair Expr.target Expr.wider Expr.castTo Expr.scientific Expr.digits Expr.assign
    Expr.floatOfTile Expr.extreme Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_coeff_body_general (R : RoundingModel) (s : DistState)
    {total maxNorm : ℝ} (htotal : 0 ≤ total)
    (hT : s.cell (nameAddr `Total 0) = floatCell .fp32 (some total))
    (hM : s.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm))
    (clamped : Bool) :
    let norm := Real.sqrt total
    let coeffVal := if clamped then coefficient maxNorm norm else maxNorm / (norm + epsilon)
    let s1 := s.putCell (nameAddr `Norm 0)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some norm))
    let s2 := s1.putCell (nameAddr `Coeff 0)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some coeffVal))
    ((coefficientBody clamped).foldlM Expr.step (coeffFrame R s) : Except String Expr.Frame).map
      (·.memory) = .ok s2 := by
  dsimp only
  have hden : Real.sqrt total + epsilon ≠ 0 := (denominator_pos (Real.sqrt_nonneg total)).ne'
  have hsci05 : Expr.scientific "0.5" = some (5, true, 1) := by decide
  have hsci10 : Expr.scientific "1.0" = some (10, true, 1) := by decide
  have hsci1e6 : Expr.scientific "1.0e-6" = some (10, true, 7) := by decide
  have hnormNotFixed : `norm ∉ ([`Total, `MaxNorm, `Norm, `Coeff, `pid] : List Lean.Name) := by decide
  have hcoeffNotFixed : `coeff ∉ ([`Total, `MaxNorm, `Norm, `Coeff, `pid] : List Lean.Name) := by decide
  have hsub0 : ∀ (fr : Expr.Frame), Expr.subscripts fr [.atIndex (.integer 0)] = .ok [.point 0] := by
    intro fr
    simp [Expr.subscripts, Expr.eval, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hevalT : Expr.eval (coeffFrame R s) (.index `Total [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some total)) := by
    rw [Expr.eval, hsub0]
    simp only [Expr.lookupView, coeffFrame, vecView, List.lookup,
      show (`Total == `pid) = false from rfl, beq_self_eq_true, select_zero_1, Expr.read,
      Expr.floatOfTile, Expr.floats, List.isEmpty, ↓reduceIte,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [hT]
    rfl
  have heval05 : Expr.eval (coeffFrame R s) (.decimal "0.5") =
      .ok (.float .real (some (1 / 2 : ℝ))) := by
    rw [Expr.eval]
    simp only [Expr.floats, coeffFrame, hsci05, Expr.Floats.real, ofSci_0_5,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hevalNormExpr : Expr.eval (coeffFrame R s) normExpr =
      .ok (.float .fp32 (some (Real.sqrt total))) := by
    unfold normExpr
    rw [Expr.eval_sqrt_eq_pow_half _ _ _ hevalT, Expr.eval]
    · rw [hevalT, heval05]
      simp only [Expr.binary, Expr.floatBinary, Expr.floatPair, Expr.target, Expr.wider, Expr.castTo,
        coeffFrame, Expr.Floats.real, withBot_realPow_half htotal,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte,
        show (FloatDType.fp32 == FloatDType.fp32) = true from rfl,
        show (FloatDType.real == FloatDType.fp32) = false from rfl,
        show (FloatDType.real == FloatDType.real) = true from rfl, Bool.or_true, Bool.true_or]
    · intro h; cases h
    · intro h; cases h
  have hstep1 :
      Expr.step (coeffFrame R s) (.assign (.variable `norm) normExpr) =
        .ok { coeffFrame R s with
          names := (`norm, .float .fp32 (some (Real.sqrt total))) :: (coeffFrame R s).names } := by
    rw [Expr.step, hevalNormExpr]
    simp only [Expr.assign, coeffFrame, hnormNotFixed, List.lookup,
      Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte,
      show (`norm == `pid) = false from rfl, show (`norm == `Total) = false from rfl,
      show (`norm == `MaxNorm) = false from rfl, show (`norm == `Norm) = false from rfl,
      show (`norm == `Coeff) = false from rfl]
  let fr1 : Expr.Frame :=
    { coeffFrame R s with
      names := (`norm, .float .fp32 (some (Real.sqrt total))) :: (coeffFrame R s).names }
  have hevalM : Expr.eval fr1 (.index `MaxNorm [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some maxNorm)) := by
    rw [Expr.eval, hsub0]
    simp only [Expr.lookupView, fr1, coeffFrame, vecView, List.lookup,
      show (`MaxNorm == `norm) = false from rfl, show (`MaxNorm == `pid) = false from rfl,
      show (`MaxNorm == `Total) = false from rfl, beq_self_eq_true, select_zero_1, Expr.read,
      Expr.floatOfTile, Expr.floats, List.isEmpty, ↓reduceIte,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [hM]
    rfl
  have hevalNormVar : Expr.eval fr1 (.ident `norm) =
      .ok (.float .fp32 (some (Real.sqrt total))) := by
    rw [Expr.eval]
    simp [fr1, List.lookup, Pure.pure, Except.pure]
  have hevalEps : Expr.eval fr1 (.decimal "1.0e-6") =
      .ok (.float .real (some epsilon)) := by
    rw [Expr.eval]
    simp only [Expr.floats, fr1, coeffFrame, hsci1e6, Expr.Floats.real, ofSci_1e_6,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hevalOne : Expr.eval fr1 (.decimal "1.0") =
      .ok (.float .real (some (1 : ℝ))) := by
    rw [Expr.eval]
    simp only [Expr.floats, fr1, coeffFrame, hsci10, Expr.Floats.real, ofSci_1_0,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hevalDen : Expr.eval fr1 (.binary .add (.ident `norm) (.decimal "1.0e-6")) =
      .ok (.float .fp32 (some (Real.sqrt total + epsilon))) := by
    rw [Expr.eval]
    · rw [hevalNormVar, hevalEps]
      simp only [Expr.binary, Expr.floatBinary, Expr.floatPair, Expr.target, Expr.wider, Expr.castTo,
        fr1, coeffFrame, Expr.Floats.real, withBot_realAdd_some,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte,
        show (FloatDType.fp32 == FloatDType.fp32) = true from rfl,
        show (FloatDType.real == FloatDType.fp32) = false from rfl,
        show (FloatDType.real == FloatDType.real) = true from rfl, Bool.or_true, Bool.true_or]
    · intro h; cases h
    · intro h; cases h
  have hevalRaw : Expr.eval fr1 rawRatioExpr =
      .ok (.float .fp32 (some (maxNorm / (Real.sqrt total + epsilon)))) := by
    unfold rawRatioExpr
    rw [Expr.eval]
    · rw [hevalM, hevalDen]
      simp only [Expr.binary, Expr.floatBinary, Expr.floatPair, Expr.target, Expr.wider, Expr.castTo,
        fr1, coeffFrame, Expr.Floats.real, withBot_realDiv_some hden,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte,
        show (FloatDType.fp32 == FloatDType.fp32) = true from rfl, Bool.true_or]
    · intro h; cases h
    · intro h; cases h
  have hevalMin : Expr.eval fr1 (coeffExpr true) =
      .ok (.float .fp32 (some (coefficient maxNorm (Real.sqrt total)))) := by
    simp only [coeffExpr, ↓reduceIte]
    rw [Expr.eval, hevalOne, hevalRaw]
    simp only [Expr.extreme, Expr.intOf, Expr.floats, Expr.floatPair, Expr.target, Expr.wider,
      Expr.castTo, fr1, coeffFrame, Expr.Floats.real,
      Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte,
      show (FloatDType.fp32 == FloatDType.fp32) = true from rfl,
      show (FloatDType.real == FloatDType.fp32) = false from rfl,
      show (FloatDType.real == FloatDType.real) = true from rfl, Bool.or_true, Bool.true_or]
    congr 1; congr 1
    exact min_decide_lt 1 (maxNorm / (Real.sqrt total + epsilon))
  have hstep2 :
      Expr.step fr1 (.assign (.variable `coeff) (coeffExpr clamped)) =
        .ok { coeffFrame R s with
          names := (`coeff, .float .fp32 (some (if clamped then coefficient maxNorm (Real.sqrt total)
            else maxNorm / (Real.sqrt total + epsilon)))) ::
            (`norm, .float .fp32 (some (Real.sqrt total))) :: (coeffFrame R s).names } := by
    cases clamped
    · simp only [Bool.false_eq_true, ↓reduceIte, Expr.step]
      have hraw : Expr.eval fr1 (coeffExpr false) =
          .ok (.float .fp32 (some (maxNorm / (Real.sqrt total + epsilon)))) := hevalRaw
      rw [hraw]
      simp only [Expr.assign, fr1, coeffFrame, hcoeffNotFixed, List.lookup,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte,
        show (`coeff == `norm) = false from rfl, show (`coeff == `pid) = false from rfl,
        show (`coeff == `Total) = false from rfl, show (`coeff == `MaxNorm) = false from rfl,
        show (`coeff == `Norm) = false from rfl, show (`coeff == `Coeff) = false from rfl]
    · simp only [↓reduceIte, Expr.step]
      rw [hevalMin]
      simp only [Expr.assign, fr1, coeffFrame, hcoeffNotFixed, List.lookup,
        Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte,
        show (`coeff == `norm) = false from rfl, show (`coeff == `pid) = false from rfl,
        show (`coeff == `Total) = false from rfl, show (`coeff == `MaxNorm) = false from rfl,
        show (`coeff == `Norm) = false from rfl, show (`coeff == `Coeff) = false from rfl]
  let fr2 : Expr.Frame :=
    { coeffFrame R s with
      names := (`coeff, .float .fp32 (some (if clamped then coefficient maxNorm (Real.sqrt total)
        else maxNorm / (Real.sqrt total + epsilon)))) ::
        (`norm, .float .fp32 (some (Real.sqrt total))) :: (coeffFrame R s).names }
  have hstep3 :
      Expr.step fr2 (.assign (.index `Norm [.atIndex (.integer 0)]) (.ident `norm)) =
        .ok { fr2 with memory := (s.putCell (nameAddr `Norm 0)
                (Expr.storeCell R (.global 0) .fp32 .fp32 (some (Real.sqrt total)))) } := by
    rw [Expr.step, Expr.eval]
    simp only [Expr.assign, Expr.lookupView, hsub0, select_zero_1,
      Expr.floatOfTile, Expr.floats, fr2, coeffFrame, vecView, List.lookup, Expr.Floats.real,
      List.isEmpty, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
      beq_self_eq_true, show (`norm == `coeff) = false from rfl,
      show (`Norm == `coeff) = false from rfl, show (`Norm == `norm) = false from rfl,
      show (`Norm == `pid) = false from rfl, show (`Norm == `Total) = false from rfl,
      show (`Norm == `MaxNorm) = false from rfl]
    rfl
  let fr3 : Expr.Frame :=
    { fr2 with memory := (s.putCell (nameAddr `Norm 0)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (Real.sqrt total)))) }
  have hstep4 :
      Expr.step fr3 (.assign (.index `Coeff [.atIndex (.integer 0)]) (.ident `coeff)) =
        .ok { fr2 with memory := ((s.putCell (nameAddr `Norm 0)
                (Expr.storeCell R (.global 0) .fp32 .fp32 (some (Real.sqrt total)))).putCell
                (nameAddr `Coeff 0)
                (Expr.storeCell R (.global 0) .fp32 .fp32
                  (some (if clamped then coefficient maxNorm (Real.sqrt total)
                    else maxNorm / (Real.sqrt total + epsilon))))) } := by
    rw [Expr.step, Expr.eval]
    simp only [Expr.assign, Expr.lookupView, hsub0, select_zero_1,
      Expr.floatOfTile, Expr.floats, fr3, fr2, coeffFrame, vecView, List.lookup, Expr.Floats.real,
      List.isEmpty, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
      beq_self_eq_true,
      show (`Coeff == `coeff) = false from rfl, show (`Coeff == `norm) = false from rfl,
      show (`Coeff == `pid) = false from rfl, show (`Coeff == `Total) = false from rfl,
      show (`Coeff == `MaxNorm) = false from rfl, show (`Coeff == `Norm) = false from rfl]
    rfl
  have hfold : (coefficientBody clamped).foldlM Expr.step (coeffFrame R s) =
      .ok { fr2 with memory := ((s.putCell (nameAddr `Norm 0)
              (Expr.storeCell R (.global 0) .fp32 .fp32 (some (Real.sqrt total)))).putCell
              (nameAddr `Coeff 0)
              (Expr.storeCell R (.global 0) .fp32 .fp32
                (some (if clamped then coefficient maxNorm (Real.sqrt total)
                  else maxNorm / (Real.sqrt total + epsilon))))) } := by
    simp only [coefficientBody, List.foldlM, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [hstep1]; dsimp only
    rw [hstep2]; dsimp only
    rw [hstep3]; dsimp only
    rw [hstep4]
  rw [hfold]
  rfl

/-- Direct `Program.evalFloatThread` correctness for `coefficientKernel` under any
`RoundingModel R`, with `TL_ENABLE_FAST_MATH = False` (`coefficientKernel_fastMath`)
and zero `#guard`-only region-name premises. -/
theorem coefficient_eval (R : RoundingModel) (s : DistState) (hr : 0 < s.numRanks)
    {total maxNorm : ℝ} (htotal : 0 ≤ total)
    (hT : s.cell (nameAddr `Total 0) = floatCell .fp32 (some total))
    (hM : s.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm)) :
    ∃ s', coefficientKernel.evalFloatThread R ⟨0, [0]⟩ 0 s = .ok s' ∧
      s'.numRanks = s.numRanks ∧
      s'.cell (nameAddr `Norm 0) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (Real.sqrt total)) ∧
      s'.cell (nameAddr `Coeff 0) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some (coefficient maxNorm (Real.sqrt total))) ∧
      ∀ a, a ≠ nameAddr `Norm 0 → a ≠ nameAddr `Coeff 0 → s'.cell a = s.cell a := by
  have heval := eval_coeff_body_general R s htotal hT hM true
  dsimp only at heval
  rw [runCoefficientBody R s hr]
  cases hf : (coefficientBody true).foldlM Expr.step (coeffFrame R s) with
  | error e => simp [hf, Except.map] at heval
  | ok fr =>
    simp only [hf, Except.map, Except.ok.injEq] at heval
    refine ⟨fr.memory, by simp [Bind.bind, Except.bind, Pure.pure, Except.pure], ?_, ?_, ?_, ?_⟩
    · rw [heval]; rfl
    · rw [heval]
      rw [DistState.cell_putCell_ne _ (nameAddr_ne_of_toString norm_toString_ne_coeff)]
      exact DistState.cell_putCell _ _ _
    · rw [heval]
      exact DistState.cell_putCell _ _ _
    · intro a hN hC
      rw [heval, DistState.cell_putCell_ne _ hC, DistState.cell_putCell_ne _ hN]

/-- Exact-real specialization (`RoundingModel.triv`) of `coefficient_eval`. -/
theorem coefficient_eval_exact (s : DistState) (hr : 0 < s.numRanks)
    {total maxNorm : ℝ} (htotal : 0 ≤ total)
    (hT : s.cell (nameAddr `Total 0) = floatCell .fp32 (some total))
    (hM : s.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm)) :
    ∃ s', coefficientKernel.evalFloatThread .triv ⟨0, [0]⟩ 0 s = .ok s' ∧
      s'.numRanks = s.numRanks ∧
      s'.cell (nameAddr `Norm 0) = floatCell .fp32 (some (Real.sqrt total)) ∧
      s'.cell (nameAddr `Coeff 0) =
        floatCell .fp32 (some (coefficient maxNorm (Real.sqrt total))) ∧
      ∀ a, a ≠ nameAddr `Norm 0 → a ≠ nameAddr `Coeff 0 → s'.cell a = s.cell a := by
  obtain ⟨s', hrun, hnr, hN, hC, hF⟩ := coefficient_eval .triv s hr htotal hT hM
  rw [storeCell_triv_global_fp32] at hN hC
  exact ⟨s', hrun, hnr, hN, hC, hF⟩

/-- Direct `Program.evalFloatThread` execution of the unclamped negative-control kernel
`unclampedCoefficientKernel` (omitting `T.min(1.0, ...)`). -/
theorem unclampedCoefficient_eval (R : RoundingModel) (s : DistState) (hr : 0 < s.numRanks)
    {total maxNorm : ℝ} (htotal : 0 ≤ total)
    (hT : s.cell (nameAddr `Total 0) = floatCell .fp32 (some total))
    (hM : s.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm)) :
    ∃ s', unclampedCoefficientKernel.evalFloatThread R ⟨0, [0]⟩ 0 s = .ok s' ∧
      s'.cell (nameAddr `Norm 0) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (Real.sqrt total)) ∧
      s'.cell (nameAddr `Coeff 0) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some (maxNorm / (Real.sqrt total + epsilon))) ∧
      ∀ a, a ≠ nameAddr `Norm 0 → a ≠ nameAddr `Coeff 0 → s'.cell a = s.cell a := by
  have heval := eval_coeff_body_general R s htotal hT hM false
  dsimp only at heval
  rw [runUnclampedCoefficientBody R s hr]
  cases hf : (coefficientBody false).foldlM Expr.step (coeffFrame R s) with
  | error e => simp [hf, Except.map] at heval
  | ok fr =>
    simp only [hf, Except.map, Except.ok.injEq] at heval
    refine ⟨fr.memory, by simp [Bind.bind, Except.bind, Pure.pure, Except.pure], ?_, ?_, ?_⟩
    · rw [heval]
      rw [DistState.cell_putCell_ne _ (nameAddr_ne_of_toString norm_toString_ne_coeff)]
      exact DistState.cell_putCell _ _ _
    · rw [heval]
      exact DistState.cell_putCell _ _ _
    · intro a hN hC
      rw [heval, DistState.cell_putCell_ne _ hC, DistState.cell_putCell_ne _ hN]

/-! ### Section 6: Composed Multi-Tensor Multi-Stage Protocol (`clip_protocol_correct`) -/

/-- Complete multi-tensor, multi-stage TileLang gradient-clipping protocol matching
`clip_grad_norm_` in `kernels.py`:
1. Empty/all-zero-length guard: returns `(0, σ)` untouched.
2. Pass 1: `reduce_tile` (`sq = true`) across all present gradient tensors into `scratch 0`.
3. Pass 2+: tree reduction `reduce_tile` (`sq = false`) until a single scalar remains in
   `scratch finalPass` (`Total`).
4. Scalar stage: direct `coefficientKernel.evalFloatThread .triv ⟨0, [0]⟩ 0` reading
   `Total[0]` and `MaxNorm[0]` and writing `Norm[0]` and `Coeff[0]`.
5. Scaling stage: in-place `scale` across all present gradient tensors reading `Coeff[0]`. -/
def runClipProtocol {count : Nat} (regions : ClipBuf count → RegionName)
    (lengths : Fin count → Nat) (block : Nat) (hb : 2 ≤ block)
    (reduceScheds : Fin count → List Nat) (treeScheds : Nat → List Nat)
    (scaleScheds : Fin count → List Nat) (σ : DistState) : Option (ℝ × DistState) := do
  let order := List.finRange count
  let countPartials := firstTileCount lengths block order
  if countPartials = 0 then
    return (0, σ)
  let σ₁ ← runFirstPass (fun t => regions (.grad t)) lengths (regions (.scratch 0))
    block reduceScheds 0 order σ
  let (_, σ₂) ← runTreeReduce (fun k => regions (.scratch k)) block hb
    treeScheds 0 countPartials σ₁
  let σ₃ ← (coefficientKernel.evalFloatThread .triv ⟨0, [0]⟩ 0 σ₂).toOption
  let σ₄ ← runScaleAll (fun t => regions (.grad t)) lengths (regions .coeff)
    block scaleScheds order σ₃
  return ((readFloat .fp32 (σ₄.cell (nameAddr `Norm 0))).unbotD 0, σ₄)

/-- Composed multi-tensor, multi-stage exact-real correctness theorem for TileLang
gradient clipping against `VeriTile.Bench.NanoGPT.GradClip` (`Spec.lean`):
for arbitrary tensor count, arbitrary per-tensor lengths (including empty tensors and
non-divisible tails), arbitrary tile width `block ≥ 2`, arbitrary `Nodup` covering CTA
schedules, and disjoint buffer regions whose final scratch pass binds `Total`,
`runClipProtocol` succeeds, returns `Spec.globalNorm g`, overwrites every live gradient
entry with `Spec.clipped g maxNorm`, writes `Spec.globalNorm g` and
`Spec.coefficient maxNorm (Spec.globalNorm g)` to `Norm[0]` and `Coeff[0]` when any
tile launches, and preserves every exterior global memory cell (including padding past
`lengths t` in every gradient region). -/
theorem clip_protocol_correct {count : Nat} {lengths : Fin count → Nat} (g : Gradients lengths)
    (regions : ClipBuf count → RegionName) (hdisj : Function.Injective regions)
    (block : Nat) (hb : 2 ≤ block) (maxNorm : ℝ)
    (reduceScheds : Fin count → List Nat) (treeScheds : Nat → List Nat)
    (scaleScheds : Fin count → List Nat)
    (hndR : ∀ t, (reduceScheds t).Nodup)
    (hcovR : ∀ t p, p ∈ reduceScheds t ↔ p < tileCount (lengths t) block)
    (htree : TreeSchedOk block hb treeScheds 0 (firstTileCount lengths block (List.finRange count)))
    (hndS : ∀ t, (scaleScheds t).Nodup)
    (hcovS : ∀ t p, p ∈ scaleScheds t ↔ p < tileCount (lengths t) block)
    (hTotal : regions (.scratch (treeFinalPass block hb 0
        (firstTileCount lengths block (List.finRange count)))) = ⟨(`Total).toString⟩)
    (hMaxNormReg : regions .maxNorm = ⟨(`MaxNorm).toString⟩)
    (hNormReg : regions .norm = ⟨(`Norm).toString⟩)
    (hCoeffReg : regions .coeff = ⟨(`Coeff).toString⟩)
    (σ : DistState) (hr : 0 < σ.numRanks)
    (hgrad : ∀ t (i : Fin (lengths t)),
      σ.cell (gAddr (regions (.grad t)) i.val) = floatCell .fp32 (some (g t i)))
    (hmax : σ.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm)) :
    ∃ σ', runClipProtocol regions lengths block hb reduceScheds treeScheds scaleScheds σ =
        some (globalNorm g, σ') ∧
      (∀ t (i : Fin (lengths t)),
        σ'.cell (gAddr (regions (.grad t)) i.val) =
          floatCell .fp32 (some (clipped g maxNorm t i))) ∧
      (firstTileCount lengths block (List.finRange count) ≠ 0 →
        σ'.cell (nameAddr `Norm 0) = floatCell .fp32 (some (globalNorm g)) ∧
        σ'.cell (nameAddr `Coeff 0) =
          floatCell .fp32 (some (coefficient maxNorm (globalNorm g)))) ∧
      ∀ r o, (∀ k, r ≠ regions (.scratch k)) → r ≠ regions .norm → r ≠ regions .coeff →
        (∀ t, r ≠ regions (.grad t) ∨ lengths t ≤ o) →
        σ'.cell (gAddr r o) = σ.cell (gAddr r o) := by
  let order := List.finRange count
  let countPartials := firstTileCount lengths block order
  have hb0 : 0 < block := by omega
  have hlist : (order.map fun t => tensorSumSquares (g t)).sum = sumSquares g := by
    simp [order, List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp, sumSquares]
  by_cases hempty : countPartials = 0
  · have hzeroLen : ∀ t : Fin count, lengths t = 0 := by
      have haux : ∀ (l : List (Fin count)), firstTileCount lengths block l = 0 →
          ∀ t ∈ l, lengths t = 0 := by
        intro l
        induction l with
        | nil => intro _ _ ht; cases ht
        | cons t rest ih =>
          intro h0 u hu
          simp only [firstTileCount, Nat.add_eq_zero_iff] at h0
          rcases List.mem_cons.mp hu with rfl | hur
          · by_contra hne
            exact absurd h0.1 (Nat.ne_of_gt (tileCount_pos (Nat.pos_of_ne_zero hne) hb0))
          · exact ih h0.2 u hur
      exact fun t => haux order hempty t (List.mem_finRange t)
    have hsum0 : sumSquares g = 0 := by
      unfold sumSquares
      refine Finset.sum_eq_zero fun t _ => ?_
      have hlt0 := hzeroLen t
      unfold tensorSumSquares
      refine Finset.sum_eq_zero fun i _ => absurd i.isLt (by omega)
    have hnorm0 : globalNorm g = 0 := by simp [globalNorm, hsum0]
    refine ⟨σ, by simp [runClipProtocol, order, countPartials, hempty, hnorm0], ?_, ?_, ?_⟩
    · intro t i
      have hi := i.isLt
      have h0 := hzeroLen t
      omega
    · intro hne; exact absurd hempty hne
    · intro _ _ _ _ _ _; rfl
  · have hcpPos : 0 < countPartials := Nat.pos_of_ne_zero hempty
    have hsepGradScratch : ∀ t k, regions (.grad t) ≠ regions (.scratch k) :=
      fun _ _ h => by cases hdisj h
    have hsepScratch : Function.Injective (fun k => regions (.scratch k)) :=
      fun _ _ h => ClipBuf.scratch.inj (hdisj h)
    have hsepGrad : Function.Injective (fun t => regions (.grad t)) :=
      fun _ _ h => ClipBuf.grad.inj (hdisj h)
    have hsepGradCoeff : ∀ t, regions (.grad t) ≠ regions .coeff :=
      fun _ h => by cases hdisj h
    -- Stage 1: Pass 1 over all gradient tensors
    obtain ⟨σ₁, hfirst, hnr₁, hloaded₁, hsum₁, hframe₁⟩ :=
      firstPass_correct g (fun t => regions (.grad t)) (regions (.scratch 0))
        (fun t => hsepGradScratch t 0) block hb0 reduceScheds hndR hcovR order 0 σ hgrad
    rw [hlist] at hsum₁
    -- Stage 2: Tree reduction
    have hloaded₁' : ∀ i : Fin countPartials, ∃ v : ℝ,
        σ₁.cell (gAddr (regions (.scratch 0)) i.val) = floatCell .fp32 (some v) := by
      intro i; simpa using hloaded₁ i.val i.isLt
    obtain ⟨σ₂, htreeRun, hnr₂, hfinalVal, hframe₂⟩ :=
      treeReduce_exact (fun k => regions (.scratch k)) hsepScratch block hb treeScheds
        0 countPartials hcpPos htree σ₁ hloaded₁'
    rw [hsum₁] at hfinalVal
    -- Stage 3: Direct `coefficientKernel.evalFloatThread`
    have hT₂ : σ₂.cell (nameAddr `Total 0) = floatCell .fp32 (some (sumSquares g)) := by
      change σ₂.cell (gAddr ⟨(`Total).toString⟩ 0) = _
      rw [← hTotal]
      exact hfinalVal
    have hM₂ : σ₂.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm) := by
      change σ₂.cell (gAddr ⟨(`MaxNorm).toString⟩ 0) = _
      rw [← hMaxNormReg]
      have h1 := hframe₂ (regions .maxNorm) 0 (fun k _ h => by cases hdisj h)
      have h2 := hframe₁ (regions .maxNorm) 0 (Or.inl fun h => by cases hdisj h)
      rw [h1, h2, hMaxNormReg]
      exact hmax
    have hr₂ : 0 < σ₂.numRanks := by rw [hnr₂, hnr₁]; exact hr
    obtain ⟨σ₃, hcoeffRun, hnr₃, hNorm₃, hCoeff₃, hframe₃⟩ :=
      coefficient_eval_exact σ₂ hr₂ (sumSquares_nonneg g) hT₂ hM₂
    -- Stage 4: In-place scaling across all gradient tensors
    have hgrad₃ : ∀ t ∈ order, ∀ i : Fin (lengths t),
        σ₃.cell (gAddr (regions (.grad t)) i.val) = floatCell .fp32 (some (g t i)) := by
      intro t _ i
      have hneN : gAddr (regions (.grad t)) i.val ≠ nameAddr `Norm 0 := by
        change gAddr (regions (.grad t)) i.val ≠ gAddr ⟨(`Norm).toString⟩ 0
        rw [← hNormReg]; exact gAddr_ne_of_region fun h => by cases hdisj h
      have hneC : gAddr (regions (.grad t)) i.val ≠ nameAddr `Coeff 0 := by
        change gAddr (regions (.grad t)) i.val ≠ gAddr ⟨(`Coeff).toString⟩ 0
        rw [← hCoeffReg]; exact gAddr_ne_of_region fun h => by cases hdisj h
      rw [hframe₃ _ hneN hneC,
          hframe₂ _ _ (fun k _ => hsepGradScratch t k),
          hframe₁ _ _ (Or.inl (hsepGradScratch t 0))]
      exact hgrad t i
    have hcoeffAddr : gAddr (regions .coeff) 0 = nameAddr `Coeff 0 := by
      rw [hCoeffReg]; rfl
    have hC₃ : σ₃.cell (gAddr (regions .coeff) 0) =
        floatCell .fp32 (some (coefficient maxNorm (globalNorm g))) := by
      rw [hcoeffAddr]; exact hCoeff₃
    obtain ⟨σ₄, hscaleRun, _, hscaled₄, hframe₄⟩ :=
      runScaleAll_correct g (fun t => regions (.grad t)) (regions .coeff) hsepGrad hsepGradCoeff
        (coefficient maxNorm (globalNorm g)) block hb0 scaleScheds hndS hcovS
        order (List.nodup_finRange count) σ₃ hgrad₃ hC₃
    have hNorm₄ : σ₄.cell (nameAddr `Norm 0) = floatCell .fp32 (some (globalNorm g)) := by
      have hpres : σ₄.cell (nameAddr `Norm 0) = σ₃.cell (nameAddr `Norm 0) := by
        refine hframe₄ _ fun t _ _ => ?_
        change gAddr ⟨(`Norm).toString⟩ 0 ≠ gAddr (regions (.grad t)) _
        rw [← hNormReg]; exact gAddr_ne_of_region fun h => by cases hdisj h
      exact hpres.trans hNorm₃
    have hCoeff₄ : σ₄.cell (nameAddr `Coeff 0) =
        floatCell .fp32 (some (coefficient maxNorm (globalNorm g))) := by
      have hpres : σ₄.cell (nameAddr `Coeff 0) = σ₃.cell (nameAddr `Coeff 0) := by
        refine hframe₄ _ fun t _ _ => ?_
        change gAddr ⟨(`Coeff).toString⟩ 0 ≠ gAddr (regions (.grad t)) _
        rw [← hCoeffReg]; exact gAddr_ne_of_region fun h => by cases hdisj h
      exact hpres.trans hCoeff₃
    have hret : (readFloat .fp32 (σ₄.cell (nameAddr `Norm 0))).unbotD 0 = globalNorm g := by
      rw [hNorm₄]; rfl
    refine ⟨σ₄, ?_, ?_, ?_, ?_⟩
    · simp only [runClipProtocol, order, countPartials, hempty, ↓reduceIte,
        hfirst, htreeRun, hcoeffRun, Except.toOption, hscaleRun, hret,
        Bind.bind, Option.bind_some, Pure.pure]
    · intro t i
      exact hscaled₄ t (List.mem_finRange t) i
    · intro _
      exact ⟨hNorm₄, hCoeff₄⟩
    · intro r o hSc hN hC hGr
      have hneScale : ∀ t ∈ order, ∀ i : Fin (lengths t), gAddr r o ≠ gAddr (regions (.grad t)) i.val := by
        intro t _ i heq
        rcases hGr t with hrne | hge
        · exact hrne (congrArg Addr.region heq)
        · have ho : o = i.val := congrArg Addr.offset heq
          omega
      have hneN : gAddr r o ≠ nameAddr `Norm 0 := by
        change gAddr r o ≠ gAddr ⟨(`Norm).toString⟩ 0
        rw [← hNormReg]; exact gAddr_ne_of_region hN
      have hneC : gAddr r o ≠ nameAddr `Coeff 0 := by
        change gAddr r o ≠ gAddr ⟨(`Coeff).toString⟩ 0
        rw [← hCoeffReg]; exact gAddr_ne_of_region hC
      exact (hframe₄ _ hneScale).trans
        ((hframe₃ _ hneN hneC).trans
          ((hframe₂ r o fun k _ => hSc k).trans
            (hframe₁ r o (Or.inl (hSc 0)))))

/-- No-clip corollary: when `globalNorm g + epsilon ≤ maxNorm`, `runClipProtocol`
leaves every live gradient entry unchanged and returns `globalNorm g`. -/
theorem clip_protocol_no_clip_unchanged {count : Nat} {lengths : Fin count → Nat}
    (g : Gradients lengths)
    (regions : ClipBuf count → RegionName) (hdisj : Function.Injective regions)
    (block : Nat) (hb : 2 ≤ block) {maxNorm : ℝ}
    (hnoClip : globalNorm g + epsilon ≤ maxNorm)
    (reduceScheds : Fin count → List Nat) (treeScheds : Nat → List Nat)
    (scaleScheds : Fin count → List Nat)
    (hndR : ∀ t, (reduceScheds t).Nodup)
    (hcovR : ∀ t p, p ∈ reduceScheds t ↔ p < tileCount (lengths t) block)
    (htree : TreeSchedOk block hb treeScheds 0 (firstTileCount lengths block (List.finRange count)))
    (hndS : ∀ t, (scaleScheds t).Nodup)
    (hcovS : ∀ t p, p ∈ scaleScheds t ↔ p < tileCount (lengths t) block)
    (hTotal : regions (.scratch (treeFinalPass block hb 0
        (firstTileCount lengths block (List.finRange count)))) = ⟨(`Total).toString⟩)
    (hMaxNormReg : regions .maxNorm = ⟨(`MaxNorm).toString⟩)
    (hNormReg : regions .norm = ⟨(`Norm).toString⟩)
    (hCoeffReg : regions .coeff = ⟨(`Coeff).toString⟩)
    (σ : DistState) (hr : 0 < σ.numRanks)
    (hgrad : ∀ t (i : Fin (lengths t)),
      σ.cell (gAddr (regions (.grad t)) i.val) = floatCell .fp32 (some (g t i)))
    (hmax : σ.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm)) :
    ∃ σ', runClipProtocol regions lengths block hb reduceScheds treeScheds scaleScheds σ =
        some (globalNorm g, σ') ∧
      (∀ t (i : Fin (lengths t)),
        σ'.cell (gAddr (regions (.grad t)) i.val) = floatCell .fp32 (some (g t i))) := by
  obtain ⟨σ', hrun, hclip, _, _⟩ := clip_protocol_correct g regions hdisj block hb maxNorm
    reduceScheds treeScheds scaleScheds hndR hcovR htree hndS hcovS
    hTotal hMaxNormReg hNormReg hCoeffReg σ hr hgrad hmax
  refine ⟨σ', hrun, fun t i => ?_⟩
  rw [hclip t i, unchanged_of_norm_add_epsilon_le g hnoClip]

/-! ### Section 7: Negative Controls -/

/-- Negative control (a): omitting `T.min(1.0, ...)` (`unclampedCoefficientKernel`,
executed directly via `Program.evalFloatThread`) produces a coefficient strictly greater
than `1 = Spec.coefficient maxNorm (globalNorm g)` whenever `globalNorm g + epsilon < maxNorm`,
and strictly disagrees with `Spec.clipped g maxNorm` on every nonzero gradient entry. -/
theorem unclamped_coefficient_disagrees_spec {count : Nat} {lengths : Fin count → Nat}
    (g : Gradients lengths) {maxNorm : ℝ} (hlt : globalNorm g + epsilon < maxNorm)
    (σ : DistState) (hr : 0 < σ.numRanks)
    (hT : σ.cell (nameAddr `Total 0) = floatCell .fp32 (some (sumSquares g)))
    (hM : σ.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm)) :
    ∃ σ', unclampedCoefficientKernel.evalFloatThread .triv ⟨0, [0]⟩ 0 σ = .ok σ' ∧
      let rawCoeff := maxNorm / (globalNorm g + epsilon)
      σ'.cell (nameAddr `Coeff 0) = floatCell .fp32 (some rawCoeff) ∧
      1 < rawCoeff ∧
      rawCoeff ≠ coefficient maxNorm (globalNorm g) ∧
      ∀ (t : Fin count) (i : Fin (lengths t)),
        g t i ≠ 0 → rawCoeff * g t i ≠ clipped g maxNorm t i := by
  obtain ⟨σ', hrun, _, hC, _⟩ :=
    unclampedCoefficient_eval .triv σ hr (sumSquares_nonneg g) hT hM
  rw [storeCell_triv_global_fp32] at hC
  have hden : 0 < globalNorm g + epsilon := denominator_pos (globalNorm_nonneg g)
  have hgt1 : 1 < maxNorm / (globalNorm g + epsilon) := by
    rw [one_lt_div hden]; exact hlt
  have hcoeff1 : coefficient maxNorm (globalNorm g) = 1 :=
    (coefficient_eq_one_iff (globalNorm_nonneg g)).mpr hlt.le
  refine ⟨σ', hrun, hC, hgt1, ?_, ?_⟩
  · rw [hcoeff1]; exact hgt1.ne'
  · intro t i hnz heq
    simp only [clipped, hcoeff1, one_mul] at heq
    have hmul : (maxNorm / (globalNorm g + epsilon) - 1) * g t i = 0 := by linarith
    rcases mul_eq_zero.mp hmul with h0 | h0
    · linarith
    · exact hnz h0

/-! ### Section 8: Axiom and trust-assumption audits -/

#axiomsClean coefficient_eval
#axiomsClean coefficient_eval_exact
#axiomsClean unclampedCoefficient_eval
#axiomsClean clip_protocol_correct
#axiomsClean clip_protocol_no_clip_unchanged
#axiomsClean unclamped_coefficient_disagrees_spec

#print_trust_assumptions coefficient_eval
#print_trust_assumptions coefficient_eval_exact
#print_trust_assumptions unclampedCoefficient_eval
#print_trust_assumptions clip_protocol_correct
#print_trust_assumptions clip_protocol_no_clip_unchanged
#print_trust_assumptions unclamped_coefficient_disagrees_spec

end
end VeriTile.Bench.NanoGPT.GradClip.TileLang.Sqrt

