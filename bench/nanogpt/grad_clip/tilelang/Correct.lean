import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import bench.nanogpt.grad_clip.Spec
import bench.nanogpt.grad_clip.tilelang.Kernels
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Real-semantics correctness for nanoGPT L2 gradient clipping in TileLang (#219)
against the shared exact-real contract `VeriTile.Bench.NanoGPT.GradClip` (`Spec.lean`).

Architecture & model boundary:
1. `coefficientKernel` (and its unclamped negative control `unclampedCoefficientKernel`)
   are executed directly through `Program.evalFloatThread` for any `RoundingModel R`
   with `TL_ENABLE_FAST_MATH = False`.
2. `reduceTileKernel` (`T.clear`, `T.Parallel`, static `if SQUARE:`, `T.reduce_sum`,
   `T.copy`) and `scaleKernel` (`T.Parallel` guarded in-place multiply) are proved on
   a composed signed-A5 contract model (`clearContract`, A5.7 `Parallel`,
   `reduceContract .sum`, `copyContract`, `writeContract`) tied to the admitted
   quoted `Program` AST (`reduceTileBound_accepted`, `reduceTileBound_tileOps`,
   `reduceTileExpanded_loops`, `scaleBound_loops`).
3. Every `Name.toString` inequality needed by `coefficientKernel` is proved in-kernel
   via `simpleName_toString_cases` (standard axioms only, zero `#guard`-only premises,
   zero `native_decide`).
4. Composed multi-tensor, multi-stage `clip_protocol_correct` runs Pass 1 (`sq = true`),
   Pass 2+ tree reduction (`sq = false`), direct `coefficientKernel.evalFloatThread`,
   and in-place multi-tensor `scale` under arbitrary `Nodup` covering CTA schedules,
   proving final gradients equal `Spec.clipped g maxNorm`, final norm equals
   `Spec.globalNorm g`, and every exterior global memory cell is preserved.
5. Negative controls cover: (a) unclamped scaling (`unclampedCoefficientKernel` via
   `evalFloatThread` inflates gradients when `globalNorm g + epsilon < maxNorm`),
   (b) forgetting to square on Pass 1 (`sq = false`), and (c) dropping a nonzero tensor.

No claim is made about IEEE-754 floating-point rounding or GPU hardware execution. -/
namespace VeriTile.Bench.NanoGPT.GradClip.TileLang

open scoped BigOperators
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.NanoGPT.GradClip

noncomputable section
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

/-! ### Section 1: Addresses, tile counts, and in-kernel `Name.toString` distinctness -/

/-- Global memory address on rank 0 at region `r` and offset `off`. -/
def gAddr (r : RegionName) (off : Nat) : Addr := ⟨.global 0, r, off⟩

/-- Global memory address on rank 0 for a `Lean.Name` buffer. -/
def nameAddr (n : Lean.Name) (off : Nat) : Addr := gAddr ⟨n.toString⟩ off

/-- Number of tiles of width `block` needed to cover `n` elements (`ceil(n / block)`). -/
def tileCount (n block : Nat) : Nat := (n + block - 1) / block

theorem tileCount_zero (block : Nat) (hb : 0 < block) : tileCount 0 block = 0 := by
  unfold tileCount
  exact Nat.div_eq_of_lt (by omega)

theorem tileCount_pos {n block : Nat} (hn : 0 < n) (hb : 0 < block) : 0 < tileCount n block := by
  unfold tileCount
  exact Nat.div_pos (by omega) hb

theorem tileCount_covers (n block : Nat) (hb : 0 < block) : n ≤ tileCount n block * block := by
  unfold tileCount
  have hm : (n + block - 1) % block < block := Nat.mod_lt _ hb
  have hd := Nat.div_add_mod (n + block - 1) block
  rw [Nat.mul_comm _ block]
  omega

theorem tileCount_lt {n block : Nat} (hn : 1 < n) (hb : 2 ≤ block) : tileCount n block < n := by
  unfold tileCount
  have hb0 : 0 < block := by omega
  have h0 : n + block ≤ n * block := by nlinarith
  have h1 : n + block - 1 < n * block := by omega
  exact (Nat.div_lt_iff_lt_mul hb0).mpr h1

open private Lean.Name.toStringWithSep.maybeEscape Lean.Name.escape from Init.Data.ToString.Name in
theorem simpleName_toString_cases (s : String) :
    (Lean.Name.str .anonymous s).toString = s ∨
    (Lean.Name.str .anonymous s).toString =
      Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString := by
  unfold Lean.Name.toString Lean.Name.toStringWithToken Lean.Name.toStringWithSep
    Lean.Name.toStringWithSep.maybeEscape Lean.Name.escapePart Lean.Name.escape
  split
  · split
    · split
      · simp
      · split <;> simp
    · simp
  · simp

/-- In-kernel proof of `(Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString`
using only standard axioms (no `native_decide`, no `#guard`-only premise). -/
theorem simpleName_toString_ne {s₁ s₂ : String}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
      Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString := by
  rcases simpleName_toString_cases s₁ with h₁ | h₁ <;>
    rcases simpleName_toString_cases s₂ with h₂ | h₂ <;>
    rw [h₁, h₂] <;> assumption

theorem total_toString_ne_norm : (`Total).toString ≠ (`Norm).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)

theorem total_toString_ne_coeff : (`Total).toString ≠ (`Coeff).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)

theorem total_toString_ne_maxNorm : (`Total).toString ≠ (`MaxNorm).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)

theorem maxNorm_toString_ne_norm : (`MaxNorm).toString ≠ (`Norm).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)

theorem maxNorm_toString_ne_coeff : (`MaxNorm).toString ≠ (`Coeff).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)

theorem norm_toString_ne_coeff : (`Norm).toString ≠ (`Coeff).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)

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
    rw [Expr.eval]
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

/-! ### Section 3: Signed A5 contract model for `reduce_tile` -/

/-- CTA fragment buffer `tile` of shape `[block]` matching `reduceTileBound`. -/
def tileFrag (pid block : Nat) : Expr.Region :=
  { base := ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, 0⟩, axes := [⟨block, 1⟩], dtype := .fp32 }

/-- CTA fragment buffer `acc` of shape `[1]` matching `reduceTileBound`. -/
def accFrag (pid : Nat) : Expr.Region :=
  { base := ⟨.fragment ⟨0, [pid]⟩, ⟨"acc"⟩, 0⟩, axes := [⟨1, 1⟩], dtype := .fp32 }

/-- Global slice `Partial[off : off + 1]` of shape `[1]` matching `reduceTileBound`. -/
def partialSlice (dstReg : RegionName) (off : Nat) : Expr.Region :=
  { base := gAddr dstReg off, axes := [⟨1, 1⟩], dtype := .fp32 }

/-- Expected real sum of tile `pid` of width `block` over `x : Fin n → ℝ`. -/
def tileSum {n : Nat} (x : Fin n → ℝ) (block : Nat) (sq : Bool) (pid : Nat) : ℝ :=
  ∑ i : Fin block,
    if h : pid * block + i.val < n then
      if sq then (x ⟨pid * block + i.val, h⟩) ^ 2 else x ⟨pid * block + i.val, h⟩
    else 0

/-- One iteration `i` of `reduce_tile`'s `for i in T.Parallel(block)` loop as a signed
A5 `writeContract` segment (`FootprintSound`, `KeepsLocal`), run by agent `a`. -/
def reduceLaneContract (a : Agent) (srcReg : RegionName) (n block pid : Nat) (sq : Bool)
    (i : Nat) : Contract :=
  if pid * block + i < n then
    let src := gAddr srcReg (pid * block + i)
    let dst := (tileFrag pid block).pointAddr [i]
    writeContract a (a.cta? = some ⟨0, [pid]⟩) {src} {dst} fun f _ =>
      floatCell .fp32 ((readFloat .fp32 (f src)).map fun r => if sq then r * r else r)
  else
    writeContract a (a.cta? = some ⟨0, [pid]⟩) ∅ ∅ fun f p => f p

/-- Segment of iteration `is = [i]` of `reduce_tile`'s `T.Parallel(block)` loop. -/
def reduceLaneSegment (srcReg : RegionName) (n block pid : Nat) (sq : Bool)
    (a : Agent) (is : List Nat) : Segment :=
  (reduceLaneContract a srcReg n block pid sq (is.headD 0)).segment

private theorem tileFrag_pointAddr (pid block i : Nat) :
    (tileFrag pid block).pointAddr [i] = ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, i⟩ := by
  simp [tileFrag, Expr.Region.pointAddr]

private theorem accFrag_pointAddr (pid : Nat) :
    (accFrag pid).pointAddr [0] = ⟨.fragment ⟨0, [pid]⟩, ⟨"acc"⟩, 0⟩ := by
  simp [accFrag, Expr.Region.pointAddr]

private theorem visible_fragment_of_cta {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (r : RegionName) (o : Nat) : ViewName.Visible a ⟨.fragment c, r, o⟩ := by
  rw [ViewName.visible_iff_accessible]
  cases a <;> simp_all [Accessible, Agent.within, Agent.cta?]

private theorem reduceLaneContract_sound (a : Agent) (srcReg : RegionName)
    (n block pid : Nat) (sq : Bool) (i : Nat) :
    (reduceLaneContract a srcReg n block pid sq i).Sound := by
  unfold reduceLaneContract
  split
  · refine writeContract_sound (fun h => ⟨⟨⟨0, [pid]⟩, h⟩, ?_⟩) ?_
    · intro p hp
      rw [Set.mem_singleton_iff.mp hp, tileFrag_pointAddr]
      exact visible_fragment_of_cta h _ _
    · intro f f' hf p _
      simp [hf _ (Set.mem_singleton _)]
  · refine writeContract_sound (fun h => ⟨⟨⟨0, [pid]⟩, h⟩, fun _ hp => False.elim hp⟩)
      (fun _ _ _ _ hp => False.elim hp)

private theorem reduceLaneSegment_keepsLocal (a : Agent) (srcReg : RegionName)
    (n block pid : Nat) (sq : Bool) (i : Nat) :
    Parallel.KeepsLocal (reduceLaneContract a srcReg n block pid sq i).segment := by
  intro σ σ' h
  unfold reduceLaneContract at h
  split at h
  · obtain ⟨-, rfl⟩ := writeContract_run h; rfl
  · obtain ⟨-, rfl⟩ := writeContract_run h; rfl

/-- A5.7 `ParallelObligation.Holds` for `reduce_tile`'s `T.Parallel(block)` loop under any
thread assignment `assign` inside CTA `⟨0, [pid]⟩`. -/
theorem reduceTile_parallel_holds (srcReg : RegionName) (n block pid : Nat) (sq : Bool)
    (assign : List Nat → Agent)
    (_hcta : ∀ is, (assign is).cta? = some ⟨0, [pid]⟩) (σ : DistState) :
    (reduceTileParallelObligation n block sq).Holds
      (fun is => reduceLaneSegment srcReg n block pid sq (assign is) is) σ := by
  refine ⟨(List.range block).map fun i => [i],
    reduceTileParallelObligation_iterations n block sq, ?_⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact List.Nodup.map (fun _ _ h => List.cons.inj h |>.1) List.nodup_range
  · intro is _
    exact reduceLaneContract_sound _ _ _ _ _ _ _
  · intro is₁ his₁ is₂ his₂ hne
    obtain ⟨i₁, -, rfl⟩ := List.mem_map.mp his₁
    obtain ⟨i₂, -, rfl⟩ := List.mem_map.mp his₂
    have hi : i₁ ≠ i₂ := fun h => hne (by rw [h])
    by_cases h₁ : pid * block + i₁ < n
    · by_cases h₂ : pid * block + i₂ < n
      · simp only [reduceLaneSegment, Contract.segment, reduceLaneContract, List.headD, h₁, h₂,
          ↓reduceIte, writeContract, tileFrag_pointAddr, Set.disjoint_union_right,
          Set.disjoint_singleton_left, Set.mem_singleton_iff]
        refine ⟨?_, ?_⟩
        · intro heq; cases heq
        · intro heq; exact hi (congrArg Addr.offset heq)
      · simp [reduceLaneSegment, Contract.segment, reduceLaneContract, List.headD, h₁, h₂,
          writeContract]
    · simp [reduceLaneSegment, Contract.segment, reduceLaneContract, List.headD, h₁, writeContract]
  · intro is₁ _ is₂ _ _
    exact Or.inr ⟨reduceLaneSegment_keepsLocal _ _ _ _ _ _ _,
      reduceLaneSegment_keepsLocal _ _ _ _ _ _ _⟩

/-- A5.7 `ParallelObligation.parallel_eq_sequential`: any thread assignment inside CTA `pid`
and any permutation of iterations `0..block-1` runs `reduce_tile`'s `T.Parallel(block)` loop
to the exact same state as source order under CTA agent `.cta ⟨0, [pid]⟩`. -/
theorem reduceTile_parallel_perm (srcReg : RegionName) (n block pid : Nat) (sq : Bool)
    (assign : List Nat → Agent)
    (hcta : ∀ is, (assign is).cta? = some ⟨0, [pid]⟩)
    (order : List (List Nat)) (hp : order.Perm ((List.range block).map fun i => [i]))
    (σ : DistState) :
    Parallel.runAll (order.map fun is => reduceLaneSegment srcReg n block pid sq (assign is) is) σ =
      Parallel.runAll
        (((List.range block).map fun i => [i]).map
          (reduceLaneSegment srcReg n block pid sq (.cta ⟨0, [pid]⟩))) σ := by
  have hholds := reduceTile_parallel_holds srcReg n block pid sq assign hcta σ
  obtain ⟨idx, hidx, hseq⟩ :=
    ParallelObligation.parallel_eq_sequential _ (reduceLaneSegment srcReg n block pid sq)
      assign (.cta ⟨0, [pid]⟩) hholds
  rw [reduceTileParallelObligation_iterations, Option.some.injEq] at hidx
  subst hidx
  refine hseq (fun is _ => ?_) order hp
  funext τ
  simp only [reduceLaneSegment, Contract.segment, reduceLaneContract]
  by_cases hlt : pid * block + is.headD 0 < n
  · simp only [hlt, ↓reduceIte]
    rw [Contract.run_eq_some_of_pre _ (hcta is), Contract.run_eq_some_of_pre _ rfl]
    rfl
  · simp only [hlt, ↓reduceIte]
    rw [Contract.run_eq_some_of_pre _ (hcta is), Contract.run_eq_some_of_pre _ rfl]
    rfl

/-- Composed signed-A5 execution of one CTA `pid` of `reduce_tile`:
1. `T.clear(tile)` (`clearContract`, A5.5),
2. `for i in T.Parallel(block): ...` (`Parallel.runAll`, A5.7, in any permutation `order`),
3. `T.reduce_sum(tile, acc, dim=0)` (`reduceContract .sum`, A5.5),
4. `T.copy(acc, Partial[base + pid : base + pid + 1])` (`copyContract`, A5.2). -/
def reduceTileCtaRun (R : RoundingModel) (srcReg dstReg : RegionName)
    (n block base : Nat) (sq : Bool) (pid : Nat)
    (assign : List Nat → Agent) (order : List (List Nat)) (σ : DistState) : Option DistState := do
  let a : Agent := .cta ⟨0, [pid]⟩
  let σ₁ ← (clearContract a (tileFrag pid block)).run σ
  let σ₂ ← Parallel.runAll
    (order.map fun is => reduceLaneSegment srcReg n block pid sq (assign is) is) σ₁
  let σ₃ ← (reduceContract .sum a (tileFrag pid block) (accFrag pid) 0 true).run σ₂
  (copyContract R a (accFrag pid) (partialSlice dstReg (base + pid))).run σ₃

/-- Canonical CTA step for `reduce_tile` (source order `0..block-1`, CTA agent). -/
def reduceTileCtaStep (R : RoundingModel) (srcReg dstReg : RegionName)
    (n block base : Nat) (sq : Bool) (pid : Nat) (σ : DistState) : Option DistState :=
  reduceTileCtaRun R srcReg dstReg n block base sq pid
    (fun _ => .cta ⟨0, [pid]⟩) ((List.range block).map fun i => [i]) σ

/-- The first two A3.6 tile ops of `reduceTileExpectedOps` (`T.clear` and `T.reduce_sum`)
dispatch directly through the signed A5.5 `reduceLibrary` to the exact `clearContract`
and `reduceContract .sum` used in `reduceTileCtaRun`. -/
theorem reduceTile_tileOps_dispatch (pid block base : Nat) (σ : DistState) :
    let a : Agent := .cta ⟨0, [pid]⟩
    let names : List (Lean.Name × Expr.Scalar) :=
      [(`tile, .region (tileFrag pid block)), (`acc, .region (accFrag pid))]
    (reduceTileExpectedOps base)[0]!.run reduceLibrary a names σ =
      (clearContract a (tileFrag pid block)).run σ ∧
    (reduceTileExpectedOps base)[1]!.run reduceLibrary a names σ =
      (reduceContract .sum a (tileFrag pid block) (accFrag pid) 0 true).run σ := by
  constructor
  · exact TileOpCall.run_of_build (lib := reduceLibrary) (c := (reduceTileExpectedOps base)[0]!)
      rfl rfl σ
  · exact TileOpCall.run_of_build (lib := reduceLibrary) (c := (reduceTileExpectedOps base)[1]!)
      rfl rfl σ

private theorem indices_1d (m : Nat) :
    Expr.indices [m] = (List.range m).map fun i => [i] := by
  unfold Expr.indices
  simp only [List.flatMap, Expr.indices, List.map_cons, List.map_nil]
  induction List.range m with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem clearContract_tile_ok (pid block : Nat) :
    FillOk (.cta ⟨0, [pid]⟩) (tileFrag pid block)
      (MemCell.of (tileFrag pid block).dtype (BlockState.defaultCarrier (tileFrag pid block).dtype)) :=
  ⟨rfl, rfl, visible_fragment_of_cta rfl _ _⟩

private theorem tileFrag_cells_iff (pid block : Nat) (p : Addr) :
    p ∈ (tileFrag pid block).cells ↔
      ∃ i < block, p = ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, i⟩ := by
  constructor
  · rintro ⟨idx, d, hsel, rfl⟩
    unfold Expr.Region.select at hsel
    cases idx with
    | nil => cases hsel
    | cons i rest =>
      cases rest with
      | cons _ _ => cases hsel
      | nil =>
        simp only [tileFrag, List.length, List.map, beq_self_eq_true, ↓reduceIte, List.zip,
          List.zipWith, Bind.bind, Except.bind, Pure.pure, Except.pure] at hsel
        rw [forIn_singleton_except] at hsel
        dsimp only at hsel
        by_cases hi : i < block
        · have hbi : (0 : Int) ≤ (i : Int) ∧ (i : Int) < (block : Nat) := by omega
          simp only [Int.ofNat_eq_natCast, hbi, decide_true, Bool.and_true, ↓reduceIte,
            Bind.bind, Except.bind, Pure.pure, Except.pure, Except.ok.injEq] at hsel
          subst hsel
          exact ⟨i, hi, by simp⟩
        · have hbi : ¬ ((i : Int) < (block : Nat)) := by omega
          simp only [Int.ofNat_eq_natCast, hbi, decide_false, Bool.and_false,
            Bind.bind, Except.bind] at hsel
          cases hsel
  · rintro ⟨i, hi, rfl⟩
    refine ⟨[i], { base := ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, i⟩, axes := [], dtype := .fp32 }, ?_, rfl⟩
    unfold Expr.Region.select
    have hbi : (0 : Int) ≤ (i : Int) ∧ (i : Int) < (block : Nat) := by omega
    simp only [tileFrag, List.length, List.map, beq_self_eq_true, ↓reduceIte, List.zip,
      List.zipWith, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [forIn_singleton_except]
    simp [Int.ofNat_eq_natCast, hbi, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem reduceOk_tile_acc (pid block : Nat) (hb : 0 < block) :
    ReduceOk (.cta ⟨0, [pid]⟩) (tileFrag pid block) (accFrag pid) 0 := by
  refine ⟨by simp [tileFrag], Or.inr (by simp [tileFrag, accFrag]), by simpa [tileFrag, Expr.Region.extents],
    rfl, rfl, rfl, rfl, visible_fragment_of_cta rfl _ _, visible_fragment_of_cta rfl _ _, ?_⟩
  simp [accFrag, Expr.Region.extents, Expr.indices]

private theorem copyAdmits_acc_partial (pid : Nat) (dstReg : RegionName) (off : Nat) :
    copyAdmits (.cta ⟨0, [pid]⟩) (accFrag pid) (partialSlice dstReg off) = true := by
  unfold copyAdmits
  have hne : (⟨.fragment ⟨0, [pid]⟩, ⟨"acc"⟩, 0⟩ : Addr) ≠ ⟨.global 0, dstReg, off⟩ := by
    intro h; cases h
  have hbeq : ((⟨.fragment ⟨0, [pid]⟩, ⟨"acc"⟩, 0⟩ : Addr) == ⟨.global 0, dstReg, off⟩) = false :=
    beq_false_of_ne hne
  simp only [Agent.cta?, accFrag, partialSlice, copySpace, copyDTypes, Expr.Region.extents,
    Expr.squeeze, isFragment, Expr.Region.addrs, copyIndices, Expr.indices, Expr.expand,
    Expr.Region.addrAt, Expr.offsetOf, gAddr, List.map, List.filter, List.all,
    List.contains, List.elem, List.flatMap, List.flatten, List.append_eq, List.append_nil,
    List.range, List.range.loop, List.nodup_singleton,
    beq_self_eq_true, Bool.and_true, Bool.true_and,
    Bool.not_false, Bool.true_or, decide_true, ne_eq, not_true_eq_false, decide_false,
    Nat.mul_one, Nat.add_zero, hbeq]

private theorem foldl_sum_some (init : ℝ) (xs : List ℝ) :
    (xs.map fun r => (some r : WithBot ℝ)).foldl
      (fun acc y => lift₂ (· + ·) acc (y.map id)) (some init) =
      some (init + xs.sum) := by
  induction xs generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.foldl_cons, List.sum_cons]
    have hstep : lift₂ (· + ·) (some init) ((some x : WithBot ℝ).map id) = some (init + x) := rfl
    rw [hstep, ih (init + x)]
    ring_nf

private theorem reduceSum_fold_eq_finset_sum {block : Nat} (hb : 0 < block) (f : Nat → ℝ) :
    ReduceKind.sum.fold ((List.range block).map fun j => (some (f j) : WithBot ℝ)) =
      some (∑ i : Fin block, f i.val) := by
  cases block with
  | zero => exact absurd hb (Nat.lt_irrefl 0)
  | succ m =>
    have hrange : List.range (m + 1) = 0 :: (List.range m).map (· + 1) := List.range_succ_eq_map
    rw [hrange]
    simp only [List.map_cons, ReduceKind.fold, ReduceKind.op, ReduceKind.pre]
    have hmap : List.map (fun j => (some (f j) : WithBot ℝ)) (List.map (· + 1) (List.range m)) =
        ((List.range m).map fun j => f (j + 1)).map fun r => (some r : WithBot ℝ) := by
      simp [List.map_map, Function.comp]
    change List.foldl (fun acc y => lift₂ (· + ·) acc (y.map id)) (some (f 0))
        (List.map (fun j => (some (f j) : WithBot ℝ)) (List.map (· + 1) (List.range m))) = _
    rw [hmap, foldl_sum_some]
    congr 1
    rw [Fin.sum_univ_succ]
    congr 1
    simp only [Fin.val_succ]
    rw [← List.sum_ofFn (f := fun i : Fin m => f (i.val + 1))]
    congr 1
    apply List.ext_getElem
    · simp
    · intro k hk1 hk2
      simp

private theorem runAll_reduceLanes (srcReg : RegionName) (n block pid : Nat) (sq : Bool)
    (k : Nat) (σ : DistState) :
    ∃ σ', Parallel.runAll
      (((List.range k).map fun i => [i]).map
        (reduceLaneSegment srcReg n block pid sq (.cta ⟨0, [pid]⟩))) σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ i < k, σ'.cell ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, i⟩ =
        if pid * block + i < n then
          floatCell .fp32
            ((readFloat .fp32 (σ.cell (gAddr srcReg (pid * block + i)))).map
              fun r => if sq then r * r else r)
        else
          σ.cell ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, i⟩) ∧
      (∀ p, (∀ i < k, p ≠ ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, i⟩) → σ'.cell p = σ.cell p) := by
  induction k generalizing σ with
  | zero => exact ⟨σ, rfl, rfl, fun _ h => absurd h (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ m ih =>
    have happend : (((List.range (m + 1)).map fun i => [i]).map
        (reduceLaneSegment srcReg n block pid sq (.cta ⟨0, [pid]⟩))) =
        (((List.range m).map fun i => [i]).map
          (reduceLaneSegment srcReg n block pid sq (.cta ⟨0, [pid]⟩))) ++
        [reduceLaneSegment srcReg n block pid sq (.cta ⟨0, [pid]⟩) [m]] := by
      simp [List.range_succ]
    have hrunAll_append : ∀ (l₁ l₂ : List Segment) (τ : DistState),
        Parallel.runAll (l₁ ++ l₂) τ = (Parallel.runAll l₁ τ).bind (Parallel.runAll l₂) := by
      intro l₁ l₂
      induction l₁ with
      | nil => intro τ; rfl
      | cons s ss ih1 =>
        intro τ
        simp only [List.cons_append, Parallel.runAll]
        cases s.run τ with
        | none => rfl
        | some τ' => exact ih1 τ'
    obtain ⟨σ₁, hrun₁, hnr₁, hvals₁, hframe₁⟩ := ih σ
    rw [happend, hrunAll_append, hrun₁, Option.bind_some]
    simp only [Parallel.runAll, reduceLaneSegment, Contract.segment, List.headD, reduceLaneContract]
    by_cases hm : pid * block + m < n
    · simp only [hm, ↓reduceIte]
      have hpre : (writeContract (.cta ⟨0, [pid]⟩) ((Agent.cta ⟨0, [pid]⟩).cta? = some ⟨0, [pid]⟩)
          {gAddr srcReg (pid * block + m)} {(tileFrag pid block).pointAddr [m]}
          (fun f _ => floatCell .fp32 ((readFloat .fp32 (f (gAddr srcReg (pid * block + m)))).map
            fun r => if sq then r * r else r))).run σ₁ =
          some (overlay σ₁ {(tileFrag pid block).pointAddr [m]}
            (fun _ => floatCell .fp32 ((readFloat .fp32 (σ₁.cell (gAddr srcReg (pid * block + m)))).map
              fun r => if sq then r * r else r))) :=
        Contract.run_eq_some_of_pre _ rfl
      rw [hpre, Option.bind_some]
      have hsrc : σ₁.cell (gAddr srcReg (pid * block + m)) =
          σ.cell (gAddr srcReg (pid * block + m)) :=
        hframe₁ _ fun _ _ h => by cases h
      refine ⟨_, rfl, hnr₁, ?_, ?_⟩
      · intro i hi
        by_cases him : i = m
        · subst him
          rw [overlay_cell_of_mem _ _ (by rw [tileFrag_pointAddr]; exact Set.mem_singleton _)]
          simp [hm, hsrc]
        · have him' : i < m := by omega
          rw [overlay_cell_of_not_mem _ _ (by
            rw [tileFrag_pointAddr, Set.mem_singleton_iff]
            intro h; exact him (congrArg Addr.offset h))]
          exact hvals₁ i him'
      · intro p hp
        rw [overlay_cell_of_not_mem _ _ (by
          rw [tileFrag_pointAddr, Set.mem_singleton_iff]
          exact hp m (Nat.lt_succ_self m))]
        exact hframe₁ p fun i hi => hp i (Nat.lt_succ_of_lt hi)
    · simp only [hm, ↓reduceIte]
      have hpre : (writeContract (.cta ⟨0, [pid]⟩) ((Agent.cta ⟨0, [pid]⟩).cta? = some ⟨0, [pid]⟩)
          ∅ ∅ fun f p => f p).run σ₁ = some (overlay σ₁ ∅ σ₁.cell) :=
        Contract.run_eq_some_of_pre _ rfl
      rw [hpre, Option.bind_some]
      refine ⟨_, rfl, hnr₁, ?_, ?_⟩
      · intro i hi
        rw [overlay_cell_of_not_mem _ _ (Set.notMem_empty _)]
        by_cases him : i = m
        · subst him
          simp only [hm, ↓reduceIte]
          exact hframe₁ _ fun j hj h => by
            have hne := congrArg Addr.offset h
            dsimp only at hne
            omega
        · exact hvals₁ i (by omega)
      · intro p hp
        rw [overlay_cell_of_not_mem _ _ (Set.notMem_empty _)]
        exact hframe₁ p fun i hi => hp i (Nat.lt_succ_of_lt hi)

/-- Per-CTA correctness of `reduce_tile` (both `sq = true` and `sq = false`), under any
`RoundingModel R`, any thread assignment inside CTA `pid`, and any permutation `order`
of the `T.Parallel(block)` iterations, with full global frame preservation. -/
theorem reduceTile_cta_correct (R : RoundingModel) (srcReg dstReg : RegionName)
    {n : Nat} (x : Fin n → ℝ) (block base pid : Nat) (hb : 0 < block) (sq : Bool)
    (assign : List Nat → Agent) (hcta : ∀ is, (assign is).cta? = some ⟨0, [pid]⟩)
    (order : List (List Nat)) (hp : order.Perm ((List.range block).map fun i => [i]))
    (σ : DistState)
    (hx : ∀ i : Fin n, σ.cell (gAddr srcReg i.val) = floatCell .fp32 (some (x i))) :
    ∃ σ', reduceTileCtaRun R srcReg dstReg n block base sq pid assign order σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (gAddr dstReg (base + pid)) =
        floatCell .fp32 (some (R.round .fp32 (tileSum x block sq pid))) ∧
      ∀ r o, (r ≠ dstReg ∨ o ≠ base + pid) → σ'.cell (gAddr r o) = σ.cell (gAddr r o) := by
  unfold reduceTileCtaRun
  dsimp only
  let a : Agent := .cta ⟨0, [pid]⟩
  have hclr : (clearContract a (tileFrag pid block)).run σ =
      some (overlay σ (tileFrag pid block).cells fun _ => floatCell .fp32 (some 0)) := by
    have h0 : MemCell.of (tileFrag pid block).dtype
        (BlockState.defaultCarrier (tileFrag pid block).dtype) = floatCell .fp32 (some 0) := rfl
    rw [clearContract, h0]
    exact Contract.run_eq_some_of_pre _ (clearContract_tile_ok pid block)
  change ∃ σ', ((clearContract a (tileFrag pid block)).run σ).bind _ = some σ' ∧ _
  rw [hclr, Option.bind_some]
  set σ₁ := overlay σ (tileFrag pid block).cells fun _ => floatCell .fp32 (some 0)
  rw [reduceTile_parallel_perm srcReg n block pid sq assign hcta order hp σ₁]
  obtain ⟨σ₂, hpar, hnr₂, htile₂, hframe₂⟩ := runAll_reduceLanes srcReg n block pid sq block σ₁
  simp only [hpar, Bind.bind, Option.bind_some]
  have hredOk : ReduceOk a (tileFrag pid block) (accFrag pid) 0 := reduceOk_tile_acc pid block hb
  obtain ⟨σ₃, hred⟩ : ∃ σ₃, (reduceContract .sum a (tileFrag pid block) (accFrag pid) 0 true).run σ₂ = some σ₃ :=
    ⟨_, Contract.run_eq_some_of_pre _ hredOk⟩
  rw [show (reduceContract .sum (.cta ⟨0, [pid]⟩) (tileFrag pid block) (accFrag pid) 0 true).run σ₂ =
      some σ₃ from hred]
  simp only [Option.bind_some]
  have hcpyPre : copyAdmits a (accFrag pid) (partialSlice dstReg (base + pid)) = true :=
    copyAdmits_acc_partial pid dstReg (base + pid)
  obtain ⟨σ₄, hcpy⟩ : ∃ σ₄,
      (copyContract R a (accFrag pid) (partialSlice dstReg (base + pid))).run σ₃ = some σ₄ :=
    ⟨_, Contract.run_eq_some_of_pre _ hcpyPre⟩
  rw [hcpy]
  -- Compute the value stored in `acc[0]` after `reduceContract .sum`.
  have htileVal : ∀ j < block,
      readFloat .fp32 (σ₂.cell ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, j⟩) =
        some (if h : pid * block + j < n then
          if sq then (x ⟨pid * block + j, h⟩) ^ 2 else x ⟨pid * block + j, h⟩ else 0) := by
    intro j hj
    rw [htile₂ j hj]
    by_cases hlt : pid * block + j < n
    · have hg₁ : σ₁.cell (gAddr srcReg (pid * block + j)) =
          floatCell .fp32 (some (x ⟨pid * block + j, hlt⟩)) := by
        rw [overlay_cell_of_not_mem _ _ (by
          rw [tileFrag_cells_iff]; rintro ⟨_, _, h⟩; cases h)]
        exact hx ⟨pid * block + j, hlt⟩
      simp only [hlt, ↓reduceIte, hg₁]
      cases sq
      · rfl
      · change some (x ⟨pid * block + j, hlt⟩ * x ⟨pid * block + j, hlt⟩) =
          some ((x ⟨pid * block + j, hlt⟩) ^ 2)
        rw [sq]
    · have ht₁ : σ₁.cell ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, j⟩ = floatCell .fp32 (some 0) :=
        overlay_cell_of_mem _ _ ((tileFrag_cells_iff pid block _).mpr ⟨j, hj, rfl⟩)
      simp only [hlt, ↓reduceIte, ht₁]
      rfl
  have hacc : σ₃.cell ⟨.fragment ⟨0, [pid]⟩, ⟨"acc"⟩, 0⟩ =
      floatCell .fp32 (some (tileSum x block sq pid)) := by
    have hread := reduceContract_read .sum a hred (o := [0]) (by simp [accFrag, Expr.Region.extents, Expr.indices])
    rw [accFrag_pointAddr] at hread
    rw [hread]
    unfold reduceValue reduceInputs
    simp only [tileFrag, accFrag, Expr.Region.extents, floatDType?, Option.getD_some,
      reduceSrcIdx, List.length, lt_self_iff_false, ↓reduceIte, List.set,
      Expr.Region.pointAddr, List.zip, List.zipWith, List.map, Nat.mul_one, List.sum_cons,
      List.sum_nil, Nat.add_zero, Nat.zero_add, List.getD, List.getElem?_cons_zero]
    have hlist : (List.range block).map (fun j =>
        readFloat .fp32 (σ₂.cell ⟨.fragment ⟨0, [pid]⟩, ⟨"tile"⟩, j⟩)) =
        (List.range block).map (fun j =>
          (some (if h : pid * block + j < n then
            if sq then (x ⟨pid * block + j, h⟩) ^ 2 else x ⟨pid * block + j, h⟩ else 0) : WithBot ℝ)) :=
      List.map_congr_left fun j hj => htileVal j (List.mem_range.mp hj)
    rw [hlist]
    have hfold := reduceSum_fold_eq_finset_sum hb
      (fun j => if h : pid * block + j < n then
        if sq then (x ⟨pid * block + j, h⟩) ^ 2 else x ⟨pid * block + j, h⟩ else 0)
    exact congrArg (floatCell .fp32) hfold
  have hselAcc : (accFrag pid).select [.point 0] =
      .ok { base := ⟨.fragment ⟨0, [pid]⟩, ⟨"acc"⟩, 0⟩, axes := [], dtype := .fp32 } := by
    unfold Expr.Region.select
    simp only [accFrag, List.length, beq_self_eq_true, ↓reduceIte, List.zip, List.zipWith,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [forIn_singleton_except]
    simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hselDst : (partialSlice dstReg (base + pid)).select [.point 0] =
      .ok { base := gAddr dstReg (base + pid), axes := [], dtype := .fp32 } := by
    unfold Expr.Region.select
    simp only [partialSlice, List.length, beq_self_eq_true, ↓reduceIte, List.zip, List.zipWith,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [forIn_singleton_except]
    simp [gAddr, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hdstVal : σ₄.cell (gAddr dstReg (base + pid)) =
      floatCell .fp32 (some (R.round .fp32 (tileSum x block sq pid))) := by
    have hcr := copyContract_read_store R a (sf := .fp32) (df := .fp32) rfl rfl rfl hcpy
      (idx := [0]) hselAcc hselDst
    dsimp only at hcr
    rw [hacc] at hcr
    simpa [readFloat, floatCell, MemCell.readAs, MemCell.of, FloatDType.toTileDType,
      FloatDType.toWithBot, FloatDType.ofWithBot] using hcr
  have hnr₃ : σ₃.numRanks = σ₂.numRanks := by
    obtain ⟨-, rfl⟩ := writeContract_run hred; rfl
  have hnr₄ : σ₄.numRanks = σ₃.numRanks := by
    obtain ⟨-, rfl⟩ := (Contract.run_eq_some_iff _).1 hcpy; rfl
  refine ⟨σ₄, rfl, hnr₄.trans (hnr₃.trans hnr₂), hdstVal, ?_⟩
  intro r o hout
  have hnotCpy : gAddr r o ∉ (copyContract R a (accFrag pid) (partialSlice dstReg (base + pid))).writes σ₃ := by
    intro hmem
    have hsub := copyContract_writes_subset R a (accFrag pid) (partialSlice dstReg (base + pid)) σ₃ hmem
    obtain ⟨idx, d, hsel, hd⟩ := hsub
    unfold Expr.Region.select at hsel
    cases idx with
    | nil => cases hsel
    | cons j rest =>
      cases rest with
      | cons _ _ => cases hsel
      | nil =>
        simp only [partialSlice, List.length, List.map, beq_self_eq_true, ↓reduceIte, List.zip,
          List.zipWith, Bind.bind, Except.bind, Pure.pure, Except.pure] at hsel
        rw [forIn_singleton_except] at hsel
        dsimp only at hsel
        by_cases hj : j = 0
        · subst hj
          simp [Int.ofNat_eq_natCast, Bind.bind, Except.bind, Pure.pure, Except.pure] at hsel
          subst hsel
          rcases hout with hrne | hone
          · exact hrne (congrArg Addr.region hd).symm
          · exact hone (congrArg Addr.offset hd).symm
        · have hj1 : ¬ ((j : Int) < (1 : Nat)) := by omega
          simp only [Int.ofNat_eq_natCast, hj1, decide_false, Bool.and_false,
            Bind.bind, Except.bind] at hsel
          cases hsel
  have hf4 := (copyContract_sound R a _ _).frame hcpy hnotCpy
  have hf3 := (reduceContract_sound .sum a _ _ 0 true).frame (p := gAddr r o) hred (by
    simp only [reduceContract, writeContract, regionCells, Set.mem_setOf_eq, not_exists, not_and]
    intro o' _ heq
    have hsp := congrArg Addr.space heq
    simp [accFrag, Expr.Region.pointAddr, gAddr] at hsp)
  have hf2 := hframe₂ (gAddr r o) (fun _ _ h => by cases h)
  have hf1 : σ₁.cell (gAddr r o) = σ.cell (gAddr r o) :=
    overlay_cell_of_not_mem σ (fun _ => floatCell .fp32 (some 0)) (by
      rw [tileFrag_cells_iff]; rintro ⟨_, _, h⟩; cases h)
  exact hf4.trans (hf3.trans (hf2.trans hf1))

/-- Execute a `reduce_tile` grid over an arbitrary CTA schedule `sched`. -/
def runReduceGrid (R : RoundingModel) (srcReg dstReg : RegionName)
    (n block base : Nat) (sq : Bool) : List Nat → DistState → Option DistState
  | [], σ => some σ
  | pid :: rest, σ => (reduceTileCtaStep R srcReg dstReg n block base sq pid σ).bind
      (runReduceGrid R srcReg dstReg n block base sq rest)

/-- Whole-grid schedule-independent correctness of `reduce_tile` for any `Nodup` CTA
schedule `sched`, any `RoundingModel R`, and both `sq = true` and `sq = false`,
with full global frame preservation. -/
theorem reduceTile_grid_schedule (R : RoundingModel) (srcReg dstReg : RegionName)
    (hsep : srcReg ≠ dstReg) {n : Nat} (x : Fin n → ℝ) (block base : Nat) (hb : 0 < block)
    (sq : Bool) (sched : List Nat) (hnd : sched.Nodup) (σ : DistState)
    (hx : ∀ i : Fin n, σ.cell (gAddr srcReg i.val) = floatCell .fp32 (some (x i))) :
    ∃ σ', runReduceGrid R srcReg dstReg n block base sq sched σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ pid ∈ sched, σ'.cell (gAddr dstReg (base + pid)) =
        floatCell .fp32 (some (R.round .fp32 (tileSum x block sq pid)))) ∧
      ∀ r o, (r ≠ dstReg ∨ ∀ pid ∈ sched, o ≠ base + pid) →
        σ'.cell (gAddr r o) = σ.cell (gAddr r o) := by
  induction sched generalizing σ with
  | nil => exact ⟨σ, rfl, rfl, by simp, fun _ _ _ => rfl⟩
  | cons pid rest ih =>
    obtain ⟨hnotmem, hndRest⟩ := List.nodup_cons.mp hnd
    obtain ⟨σ₁, hstep, hnr₁, hval₁, hframe₁⟩ :=
      reduceTile_cta_correct R srcReg dstReg x block base pid hb sq
        (fun _ => .cta ⟨0, [pid]⟩) (fun _ => rfl)
        ((List.range block).map fun i => [i]) (List.Perm.refl _) σ hx
    have hx₁ : ∀ i : Fin n, σ₁.cell (gAddr srcReg i.val) = floatCell .fp32 (some (x i)) :=
      fun i => (hframe₁ srcReg i.val (Or.inl hsep)).trans (hx i)
    obtain ⟨σ₂, hrest, hnr₂, hvals₂, hframe₂⟩ := ih hndRest σ₁ hx₁
    refine ⟨σ₂, ?_, hnr₂.trans hnr₁, ?_, ?_⟩
    · simp only [runReduceGrid]
      rw [show reduceTileCtaStep R srcReg dstReg n block base sq pid σ = some σ₁ from hstep,
        Option.bind_some]
      exact hrest
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | hpr
      · exact (hframe₂ dstReg (base + p) (Or.inr fun q hq heq =>
          hnotmem (by rwa [show p = q by omega]))).trans hval₁
      · exact hvals₂ p hpr
    · intro r o hout
      have hout₂ : r ≠ dstReg ∨ ∀ q ∈ rest, o ≠ base + q :=
        hout.imp_right fun h q hq => h q (List.mem_cons_of_mem pid hq)
      have hout₁ : r ≠ dstReg ∨ o ≠ base + pid :=
        hout.imp_right fun h => h pid List.mem_cons_self
      exact (hframe₂ r o hout₂).trans (hframe₁ r o hout₁)

/-- Exact-real covering sum identity: summing `tileSum x block sq` over `0 .. numBlocks - 1`
recovers the exact sum of `(x i)^2` (when `sq = true`) or `x i` (when `sq = false`). -/
theorem sum_tileSum_eq {n : Nat} (x : Fin n → ℝ) (block numBlocks : Nat)
    (_hb : 0 < block) (hcov : n ≤ numBlocks * block) (sq : Bool) :
    ∑ p : Fin numBlocks, tileSum x block sq p.val =
      ∑ i : Fin n, if sq then (x i) ^ 2 else x i := by
  let f : Nat → ℝ := fun k =>
    if h : k < n then if sq then (x ⟨k, h⟩) ^ 2 else x ⟨k, h⟩ else 0
  have h1 : ∑ p : Fin numBlocks, tileSum x block sq p.val =
      ∑ p : Fin numBlocks, ∑ i : Fin block, f (p.val * block + i.val) := rfl
  rw [h1]
  have hbij : ∑ p : Fin numBlocks, ∑ i : Fin block, f (p.val * block + i.val) =
      ∑ k : Fin (numBlocks * block), f k.val := by
    rw [← Fintype.sum_prod_type']
    refine Fintype.sum_equiv finProdFinEquiv _ _ fun ⟨p, i⟩ => ?_
    simp [finProdFinEquiv, Nat.mul_comm, Nat.add_comm]
  rw [hbij, Fin.sum_univ_eq_sum_range f (numBlocks * block)]
  have hright : (∑ i : Fin n, if sq then (x i) ^ 2 else x i) = ∑ k ∈ Finset.range n, f k := by
    rw [← Fin.sum_univ_eq_sum_range f n]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [f, i.isLt]
  rw [hright]
  symm
  refine Finset.sum_subset (Finset.range_mono hcov) ?_
  intro k hk hkn
  have hge : ¬ (k < n) := fun h => hkn (Finset.mem_range.mpr h)
  simp [f, hge]

/-! ### Section 4: Multi-tensor Pass 1 and Multi-pass Tree Reduction -/

/-- Total number of first-pass partial tiles across a list of tensor indices. -/
def firstTileCount {count : Nat} (lengths : Fin count → Nat) (block : Nat) :
    List (Fin count) → Nat
  | [] => 0
  | t :: rest => tileCount (lengths t) block + firstTileCount lengths block rest

/-- Run Pass 1 (`reduce_tile`, `sq = true`) over a list of tensors, packing each tensor's
partial sums contiguously starting at `base` in `scratch0`. -/
def runFirstPass {count : Nat} (gradRegs : Fin count → RegionName) (lengths : Fin count → Nat)
    (scratch0 : RegionName) (block : Nat)
    (scheds : Fin count → List Nat) : Nat → List (Fin count) → DistState → Option DistState
  | _, [], σ => some σ
  | base, t :: rest, σ =>
    (runReduceGrid .triv (gradRegs t) scratch0 (lengths t) block base true (scheds t) σ).bind
      (runFirstPass gradRegs lengths scratch0 block scheds (base + tileCount (lengths t) block) rest)

/-- Sum of `k` consecutive `fp32` real values starting at `base` in global region `r`. -/
def spanSum (σ : DistState) (r : RegionName) (base k : Nat) : ℝ :=
  ∑ i : Fin k, (readFloat .fp32 (σ.cell (gAddr r (base + i.val)))).unbotD 0

private theorem spanSum_add (σ : DistState) (r : RegionName) (base a b : Nat) :
    spanSum σ r base (a + b) = spanSum σ r base a + spanSum σ r (base + a) b := by
  unfold spanSum
  rw [Fin.sum_univ_add]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  simp [Nat.add_assoc]

/-- Pass 1 correctness: under arbitrary `Nodup` covering CTA schedules for each tensor,
`runFirstPass` writes every partial sum into `scratch0[base .. base + firstTileCount - 1]`,
their sum equals the sum of `Spec.tensorSumSquares (g t)` over `order`, and every global
cell outside that slice is preserved. -/
theorem firstPass_correct {count : Nat} {lengths : Fin count → Nat} (g : Gradients lengths)
    (gradRegs : Fin count → RegionName) (scratch0 : RegionName)
    (hsep : ∀ t, gradRegs t ≠ scratch0) (block : Nat) (hb : 0 < block)
    (scheds : Fin count → List Nat)
    (hnd : ∀ t, (scheds t).Nodup)
    (hcov : ∀ t p, p ∈ scheds t ↔ p < tileCount (lengths t) block)
    (order : List (Fin count)) (base : Nat) (σ : DistState)
    (hinit : ∀ t (i : Fin (lengths t)),
      σ.cell (gAddr (gradRegs t) i.val) = floatCell .fp32 (some (g t i))) :
    ∃ σ', runFirstPass gradRegs lengths scratch0 block scheds base order σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ o < firstTileCount lengths block order,
        ∃ v : ℝ, σ'.cell (gAddr scratch0 (base + o)) = floatCell .fp32 (some v)) ∧
      spanSum σ' scratch0 base (firstTileCount lengths block order) =
        (order.map fun t => tensorSumSquares (g t)).sum ∧
      ∀ r o, (r ≠ scratch0 ∨ o < base ∨ base + firstTileCount lengths block order ≤ o) →
        σ'.cell (gAddr r o) = σ.cell (gAddr r o) := by
  induction order generalizing base σ with
  | nil =>
    exact ⟨σ, rfl, rfl, fun _ h => absurd h (Nat.not_lt_zero _),
      by simp [spanSum, firstTileCount], fun _ _ _ => rfl⟩
  | cons t rest ih =>
    let k := tileCount (lengths t) block
    obtain ⟨σ₁, hgrid, hnr₁, hvals₁, hframe₁⟩ :=
      reduceTile_grid_schedule .triv (gradRegs t) scratch0 (hsep t) (g t) block base hb true
        (scheds t) (hnd t) σ (hinit t)
    have hinit₁ : ∀ u (i : Fin (lengths u)),
        σ₁.cell (gAddr (gradRegs u) i.val) = floatCell .fp32 (some (g u i)) :=
      fun u i => (hframe₁ (gradRegs u) i.val (Or.inl (hsep u))).trans (hinit u i)
    obtain ⟨σ₂, hrest, hnr₂, hloaded₂, hsum₂, hframe₂⟩ :=
      ih (base + k) σ₁ hinit₁
    refine ⟨σ₂, ?_, hnr₂.trans hnr₁, ?_, ?_, ?_⟩
    · simp only [runFirstPass, hgrid, Option.bind_some]; exact hrest
    · intro o ho
      simp only [firstTileCount] at ho
      by_cases hok : o < k
      · refine ⟨tileSum (g t) block true o, ?_⟩
        rw [hframe₂ scratch0 (base + o) (Or.inr (Or.inl (by omega)))]
        simpa [RoundingModel.triv] using hvals₁ o ((hcov t o).mpr hok)
      · have hsub : o - k < firstTileCount lengths block rest := by omega
        have heq : base + k + (o - k) = base + o := by omega
        rw [← heq]
        exact hloaded₂ (o - k) hsub
    · simp only [firstTileCount, List.map_cons, List.sum_cons]
      rw [spanSum_add, hsum₂]
      congr 1
      have hpart : spanSum σ₂ scratch0 base k =
          ∑ p : Fin k, tileSum (g t) block true p.val := by
        unfold spanSum
        refine Finset.sum_congr rfl fun p _ => ?_
        have hcell : σ₂.cell (gAddr scratch0 (base + p.val)) =
            floatCell .fp32 (some (tileSum (g t) block true p.val)) := by
          rw [hframe₂ scratch0 (base + p.val) (Or.inr (Or.inl (by omega)))]
          simpa [RoundingModel.triv] using hvals₁ p.val ((hcov t p.val).mpr p.isLt)
        rw [hcell]
        rfl
      rw [hpart, sum_tileSum_eq (g t) block k hb (tileCount_covers (lengths t) block hb) true]
      simp [tensorSumSquares]
    · intro r o hout
      simp only [firstTileCount] at hout
      have hout₂ : r ≠ scratch0 ∨ o < base + k ∨
          base + k + firstTileCount lengths block rest ≤ o := by
        rcases hout with hr | hlo | hhi
        · exact Or.inl hr
        · exact Or.inr (Or.inl (by omega))
        · exact Or.inr (Or.inr (by omega))
      have hout₁ : r ≠ scratch0 ∨ ∀ pid ∈ scheds t, o ≠ base + pid := by
        rcases hout with hr | hlo | hhi
        · exact Or.inl hr
        · exact Or.inr fun pid _ => by omega
        · exact Or.inr fun pid hp => by
            have := (hcov t pid).mp hp
            omega
      exact (hframe₂ r o hout₂).trans (hframe₁ r o hout₁)

/-- Final scratch-pass index reached by the multi-pass tree reduction loop. -/
def treeFinalPass (block : Nat) (hb : 2 ≤ block) (pass n : Nat) : Nat :=
  if h : 1 < n then treeFinalPass block hb (pass + 1) (tileCount n block) else pass
termination_by n
decreasing_by exact tileCount_lt h hb

/-- Multi-pass tree reduction (`reduce_tile`, `sq = false`) from `(pass, n)` until `n ≤ 1`. -/
def runTreeReduce (scratchRegs : Nat → RegionName) (block : Nat) (hb : 2 ≤ block)
    (treeScheds : Nat → List Nat) (pass n : Nat) (σ : DistState) : Option (Nat × DistState) :=
  if h : 1 < n then
    let blocks := tileCount n block
    (runReduceGrid .triv (scratchRegs pass) (scratchRegs (pass + 1)) n block 0 false
      (treeScheds pass) σ).bind
      (runTreeReduce scratchRegs block hb treeScheds (pass + 1) blocks)
  else
    some (pass, σ)
termination_by n
decreasing_by exact tileCount_lt h hb

/-- Schedule validity predicate for multi-pass tree reduction: each pass `p` with `1 < n`
has a `Nodup` schedule covering `0 .. tileCount n block - 1`. -/
def TreeSchedOk (block : Nat) (hb : 2 ≤ block) (treeScheds : Nat → List Nat)
    (pass n : Nat) : Prop :=
  if h : 1 < n then
    (treeScheds pass).Nodup ∧
    (∀ i, i ∈ treeScheds pass ↔ i < tileCount n block) ∧
    TreeSchedOk block hb treeScheds (pass + 1) (tileCount n block)
  else True
termination_by n
decreasing_by exact tileCount_lt h hb

/-- Tree reduction correctness: starting from `n > 0` loaded `fp32` partials at
`scratchRegs pass[0..n-1]`, `runTreeReduce` finishes at `finalPass = treeFinalPass block hb pass n`
with `gAddr (scratchRegs finalPass) 0 = floatCell .fp32 (some (spanSum σ (scratchRegs pass) 0 n))`
and preserves every global cell outside `scratchRegs (pass + 1 + j)`. -/
theorem treeReduce_exact (scratchRegs : Nat → RegionName)
    (hinj : Function.Injective scratchRegs) (block : Nat) (hb : 2 ≤ block)
    (treeScheds : Nat → List Nat) (pass n : Nat) (hn : 0 < n)
    (htree : TreeSchedOk block hb treeScheds pass n) (σ : DistState)
    (hloaded : ∀ i : Fin n, ∃ v : ℝ, σ.cell (gAddr (scratchRegs pass) i.val) = floatCell .fp32 (some v)) :
    ∃ σ', runTreeReduce scratchRegs block hb treeScheds pass n σ =
        some (treeFinalPass block hb pass n, σ') ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (gAddr (scratchRegs (treeFinalPass block hb pass n)) 0) =
        floatCell .fp32 (some (spanSum σ (scratchRegs pass) 0 n)) ∧
      ∀ r o, (∀ k, pass < k → r ≠ scratchRegs k) → σ'.cell (gAddr r o) = σ.cell (gAddr r o) := by
  rw [runTreeReduce, treeFinalPass]
  unfold TreeSchedOk at htree
  by_cases hgt : 1 < n
  · simp only [hgt, ↓reduceDIte] at htree ⊢
    obtain ⟨hndP, hcovP, htreeNext⟩ := htree
    have hb0 : 0 < block := by omega
    have hsep : scratchRegs pass ≠ scratchRegs (pass + 1) := fun h => by
      have := hinj h; omega
    let x : Fin n → ℝ := fun i => (readFloat .fp32 (σ.cell (gAddr (scratchRegs pass) i.val))).unbotD 0
    have hx : ∀ i : Fin n, σ.cell (gAddr (scratchRegs pass) i.val) = floatCell .fp32 (some (x i)) := by
      intro i
      obtain ⟨v, hv⟩ := hloaded i
      have hxv : x i = v := by
        dsimp only [x]
        rw [hv]
        rfl
      rw [hxv, hv]
    let blocks := tileCount n block
    have hblocksPos : 0 < blocks := tileCount_pos hn hb0
    obtain ⟨σ₁, hgrid, hnr₁, hvals₁, hframe₁⟩ :=
      reduceTile_grid_schedule .triv (scratchRegs pass) (scratchRegs (pass + 1)) hsep x block 0 hb0
        false (treeScheds pass) hndP σ hx
    have hloaded₁ : ∀ i : Fin blocks, ∃ v : ℝ,
        σ₁.cell (gAddr (scratchRegs (pass + 1)) i.val) = floatCell .fp32 (some v) := by
      intro i
      refine ⟨tileSum x block false i.val, ?_⟩
      simpa [RoundingModel.triv] using hvals₁ i.val ((hcovP i.val).mpr i.isLt)
    obtain ⟨σ₂, hrec, hnr₂, hfinal, hframe₂⟩ :=
      treeReduce_exact scratchRegs hinj block hb treeScheds (pass + 1) blocks hblocksPos
        htreeNext σ₁ hloaded₁
    have hsumEq : spanSum σ₁ (scratchRegs (pass + 1)) 0 blocks =
        spanSum σ (scratchRegs pass) 0 n := by
      have h1 : spanSum σ₁ (scratchRegs (pass + 1)) 0 blocks =
          ∑ p : Fin blocks, tileSum x block false p.val := by
        unfold spanSum
        refine Finset.sum_congr rfl fun p _ => ?_
        have hc : σ₁.cell (gAddr (scratchRegs (pass + 1)) (0 + p.val)) =
            floatCell .fp32 (some (tileSum x block false p.val)) := by
          simpa [RoundingModel.triv] using hvals₁ p.val ((hcovP p.val).mpr p.isLt)
        rw [hc]; rfl
      rw [h1, sum_tileSum_eq x block blocks hb0 (tileCount_covers n block hb0) false]
      simp [spanSum, x]
    refine ⟨σ₂, by simp only [hgrid, Option.bind_some]; exact hrec, hnr₂.trans hnr₁, ?_, ?_⟩
    · rw [hfinal, hsumEq]
    · intro r o hout
      exact (hframe₂ r o fun k hk => hout k (by omega)).trans
        (hframe₁ r o (Or.inl (hout (pass + 1) (Nat.lt_succ_self pass))))
  · simp only [hgt, ↓reduceDIte]
    have hn1 : n = 1 := by omega
    subst hn1
    obtain ⟨v, hv⟩ := hloaded ⟨0, Nat.zero_lt_one⟩
    have hspan : spanSum σ (scratchRegs pass) 0 1 = v := by
      unfold spanSum
      rw [Fin.sum_univ_one]
      simp only [Fin.val_zero, Nat.add_zero, hv]
      rfl
    exact ⟨σ, rfl, rfl, by rw [hspan]; exact hv, fun _ _ _ => rfl⟩
termination_by n
decreasing_by exact tileCount_lt hgt hb

/-! ### Section 5: Signed A5 `Parallel` contract model for `scale` -/

/-- One iteration `i` of `scale`'s `for i in T.Parallel(block)` loop as a signed A5
`writeContract` segment (`FootprintSound`, `KeepsLocal`), run by agent `a`. -/
def scaleLaneContract (R : RoundingModel) (a : Agent) (gradReg coeffReg : RegionName)
    (n block pid i : Nat) : Contract :=
  if pid * block + i < n then
    let g := gAddr gradReg (pid * block + i)
    let c := gAddr coeffReg 0
    writeContract a (a.cta? = some ⟨0, [pid]⟩) {g, c} {g} fun f _ =>
      Expr.storeCell R (.global 0) .fp32 .fp32
        (WithBot.realMul (readFloat .fp32 (f c)) (readFloat .fp32 (f g)))
  else
    writeContract a (a.cta? = some ⟨0, [pid]⟩) ∅ ∅ fun f p => f p

/-- Segment of iteration `is = [i]` of `scale`'s `T.Parallel(block)` loop. -/
def scaleLaneSegment (R : RoundingModel) (gradReg coeffReg : RegionName)
    (n block pid : Nat) (a : Agent) (is : List Nat) : Segment :=
  (scaleLaneContract R a gradReg coeffReg n block pid (is.headD 0)).segment

private theorem visible_global_of_cta {a : Agent} {c : Cta} (_ha : a.cta? = some c)
    (r : RegionName) (o : Nat) : ViewName.Visible a (gAddr r o) := by
  rw [ViewName.visible_iff_accessible]
  exact accessible_global a 0

private theorem scaleLaneContract_sound (R : RoundingModel) (a : Agent)
    (gradReg coeffReg : RegionName) (n block pid i : Nat) :
    (scaleLaneContract R a gradReg coeffReg n block pid i).Sound := by
  unfold scaleLaneContract
  split
  · refine writeContract_sound (fun h => ⟨⟨⟨0, [pid]⟩, h⟩, ?_⟩) ?_
    · intro p hp
      rw [Set.mem_singleton_iff.mp hp]
      exact visible_global_of_cta h _ _
    · intro f f' hf p _
      have hg : f (gAddr gradReg (pid * block + i)) = f' (gAddr gradReg (pid * block + i)) :=
        hf _ (Set.mem_insert _ _)
      have hc : f (gAddr coeffReg 0) = f' (gAddr coeffReg 0) :=
        hf _ (Set.mem_insert_of_mem _ (Set.mem_singleton _))
      rw [hg, hc]
  · refine writeContract_sound (fun h => ⟨⟨⟨0, [pid]⟩, h⟩, fun _ hp => False.elim hp⟩)
      (fun _ _ _ _ hp => False.elim hp)

private theorem scaleLaneSegment_keepsLocal (R : RoundingModel) (a : Agent)
    (gradReg coeffReg : RegionName) (n block pid i : Nat) :
    Parallel.KeepsLocal (scaleLaneContract R a gradReg coeffReg n block pid i).segment := by
  intro σ σ' h
  unfold scaleLaneContract at h
  split at h
  · obtain ⟨-, rfl⟩ := writeContract_run h; rfl
  · obtain ⟨-, rfl⟩ := writeContract_run h; rfl

/-- A5.7 `ParallelObligation.Holds` for `scale`'s `T.Parallel(block)` loop under any
thread assignment `assign` inside CTA `⟨0, [pid]⟩`, requiring `gradReg ≠ coeffReg`. -/
theorem scale_parallel_holds (R : RoundingModel) (gradReg coeffReg : RegionName)
    (hsep : gradReg ≠ coeffReg) (n block pid : Nat)
    (assign : List Nat → Agent) (_hcta : ∀ is, (assign is).cta? = some ⟨0, [pid]⟩)
    (σ : DistState) :
    (scaleParallelObligation n block).Holds
      (fun is => scaleLaneSegment R gradReg coeffReg n block pid (assign is) is) σ := by
  refine ⟨(List.range block).map fun i => [i], scaleParallelObligation_iterations n block, ?_⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact List.Nodup.map (fun _ _ h => List.cons.inj h |>.1) List.nodup_range
  · intro is _
    exact scaleLaneContract_sound R _ _ _ _ _ _ _
  · intro is₁ his₁ is₂ his₂ hne
    obtain ⟨i₁, -, rfl⟩ := List.mem_map.mp his₁
    obtain ⟨i₂, -, rfl⟩ := List.mem_map.mp his₂
    have hi : i₁ ≠ i₂ := fun h => hne (by rw [h])
    simp only [scaleLaneSegment, Contract.segment, scaleLaneContract, List.headD]
    split
    · split
      · simp only [writeContract, Set.disjoint_union_right, Set.disjoint_singleton_left,
          Set.mem_insert_iff, Set.mem_singleton_iff, not_or]
        refine ⟨⟨?_, ?_⟩, ?_⟩
        · exact gAddr_ne_of_offset (by omega)
        · exact gAddr_ne_of_region hsep
        · exact gAddr_ne_of_offset (by omega)
      · simp [writeContract]
    · simp [writeContract]
  · intro is₁ _ is₂ _ _
    exact Or.inr ⟨scaleLaneSegment_keepsLocal _ _ _ _ _ _ _ _,
      scaleLaneSegment_keepsLocal _ _ _ _ _ _ _ _⟩

/-- A5.7 `ParallelObligation.parallel_eq_sequential`: any thread assignment inside CTA `pid`
and any permutation of iterations `0..block-1` runs `scale`'s `T.Parallel(block)` loop
to the exact same state as source order. -/
theorem scale_parallel_perm (R : RoundingModel) (gradReg coeffReg : RegionName)
    (hsep : gradReg ≠ coeffReg) (n block pid : Nat)
    (assign : List Nat → Agent) (hcta : ∀ is, (assign is).cta? = some ⟨0, [pid]⟩)
    (order : List (List Nat)) (hp : order.Perm ((List.range block).map fun i => [i]))
    (σ : DistState) :
    Parallel.runAll
      (order.map fun is => scaleLaneSegment R gradReg coeffReg n block pid (assign is) is) σ =
      Parallel.runAll
        (((List.range block).map fun i => [i]).map
          (scaleLaneSegment R gradReg coeffReg n block pid (.cta ⟨0, [pid]⟩))) σ := by
  have hholds := scale_parallel_holds R gradReg coeffReg hsep n block pid assign hcta σ
  obtain ⟨idx, hidx, hseq⟩ :=
    ParallelObligation.parallel_eq_sequential _ (scaleLaneSegment R gradReg coeffReg n block pid)
      assign (.cta ⟨0, [pid]⟩) hholds
  rw [scaleParallelObligation_iterations, Option.some.injEq] at hidx
  subst hidx
  refine hseq (fun is _ => ?_) order hp
  funext τ
  simp only [scaleLaneSegment, Contract.segment, scaleLaneContract]
  by_cases hlt : pid * block + is.headD 0 < n
  · simp only [hlt, ↓reduceIte]
    rw [Contract.run_eq_some_of_pre _ (hcta is), Contract.run_eq_some_of_pre _ rfl]
    rfl
  · simp only [hlt, ↓reduceIte]
    rw [Contract.run_eq_some_of_pre _ (hcta is), Contract.run_eq_some_of_pre _ rfl]
    rfl

/-- Execute one CTA `pid` of `scale` under thread assignment `assign` and iteration order `order`. -/
def scaleCtaRun (R : RoundingModel) (gradReg coeffReg : RegionName)
    (n block pid : Nat) (assign : List Nat → Agent) (order : List (List Nat))
    (σ : DistState) : Option DistState :=
  Parallel.runAll
    (order.map fun is => scaleLaneSegment R gradReg coeffReg n block pid (assign is) is) σ

/-- Canonical CTA step for `scale` (source order `0..block-1`, CTA agent). -/
def scaleCtaStep (R : RoundingModel) (gradReg coeffReg : RegionName)
    (n block pid : Nat) (σ : DistState) : Option DistState :=
  scaleCtaRun R gradReg coeffReg n block pid
    (fun _ => .cta ⟨0, [pid]⟩) ((List.range block).map fun i => [i]) σ

private theorem runAll_scaleLanes (R : RoundingModel) (gradReg coeffReg : RegionName)
    (hsep : gradReg ≠ coeffReg) (n block pid k : Nat) (σ : DistState) :
    ∃ σ', Parallel.runAll
      (((List.range k).map fun i => [i]).map
        (scaleLaneSegment R gradReg coeffReg n block pid (.cta ⟨0, [pid]⟩))) σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ i < k, pid * block + i < n →
        σ'.cell (gAddr gradReg (pid * block + i)) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (WithBot.realMul
              (readFloat .fp32 (σ.cell (gAddr coeffReg 0)))
              (readFloat .fp32 (σ.cell (gAddr gradReg (pid * block + i)))))) ∧
      (∀ p, (∀ i < k, pid * block + i < n → p ≠ gAddr gradReg (pid * block + i)) →
        σ'.cell p = σ.cell p) := by
  induction k generalizing σ with
  | zero => exact ⟨σ, rfl, rfl, fun _ h => absurd h (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ m ih =>
    have happend : (((List.range (m + 1)).map fun i => [i]).map
        (scaleLaneSegment R gradReg coeffReg n block pid (.cta ⟨0, [pid]⟩))) =
        (((List.range m).map fun i => [i]).map
          (scaleLaneSegment R gradReg coeffReg n block pid (.cta ⟨0, [pid]⟩))) ++
        [scaleLaneSegment R gradReg coeffReg n block pid (.cta ⟨0, [pid]⟩) [m]] := by
      simp [List.range_succ]
    have hrunAll_append : ∀ (l₁ l₂ : List Segment) (τ : DistState),
        Parallel.runAll (l₁ ++ l₂) τ = (Parallel.runAll l₁ τ).bind (Parallel.runAll l₂) := by
      intro l₁ l₂
      induction l₁ with
      | nil => intro τ; rfl
      | cons s ss ih1 =>
        intro τ
        simp only [List.cons_append, Parallel.runAll]
        cases s.run τ with
        | none => rfl
        | some τ' => exact ih1 τ'
    obtain ⟨σ₁, hrun₁, hnr₁, hvals₁, hframe₁⟩ := ih σ
    rw [happend, hrunAll_append, hrun₁, Option.bind_some]
    simp only [Parallel.runAll, scaleLaneSegment, Contract.segment, List.headD, scaleLaneContract]
    by_cases hm : pid * block + m < n
    · simp only [hm, ↓reduceIte]
      have hpre : (writeContract (.cta ⟨0, [pid]⟩) ((Agent.cta ⟨0, [pid]⟩).cta? = some ⟨0, [pid]⟩)
          {gAddr gradReg (pid * block + m), gAddr coeffReg 0}
          {gAddr gradReg (pid * block + m)}
          (fun f _ => Expr.storeCell R (.global 0) .fp32 .fp32
            (WithBot.realMul (readFloat .fp32 (f (gAddr coeffReg 0)))
              (readFloat .fp32 (f (gAddr gradReg (pid * block + m))))))).run σ₁ =
          some (overlay σ₁ {gAddr gradReg (pid * block + m)}
            (fun _ => Expr.storeCell R (.global 0) .fp32 .fp32
              (WithBot.realMul (readFloat .fp32 (σ₁.cell (gAddr coeffReg 0)))
                (readFloat .fp32 (σ₁.cell (gAddr gradReg (pid * block + m))))))) :=
        Contract.run_eq_some_of_pre _ rfl
      rw [hpre, Option.bind_some]
      have hcoeff₁ : σ₁.cell (gAddr coeffReg 0) = σ.cell (gAddr coeffReg 0) :=
        hframe₁ _ fun _ _ _ => gAddr_ne_of_region hsep.symm
      have hgrad₁ : σ₁.cell (gAddr gradReg (pid * block + m)) =
          σ.cell (gAddr gradReg (pid * block + m)) :=
        hframe₁ _ fun i hi _ => gAddr_ne_of_offset (by omega)
      refine ⟨_, rfl, hnr₁, ?_, ?_⟩
      · intro i hi hlt
        by_cases him : i = m
        · subst him
          rw [overlay_cell_of_mem _ _ (Set.mem_singleton _), hcoeff₁, hgrad₁]
        · rw [overlay_cell_of_not_mem _ _ (by
            rw [Set.mem_singleton_iff]
            exact gAddr_ne_of_offset (by omega))]
          exact hvals₁ i (by omega) hlt
      · intro p hp
        rw [overlay_cell_of_not_mem _ _ (by
          rw [Set.mem_singleton_iff]
          exact hp m (Nat.lt_succ_self m) hm)]
        exact hframe₁ p fun i hi hlt => hp i (Nat.lt_succ_of_lt hi) hlt
    · simp only [hm, ↓reduceIte]
      have hpre : (writeContract (.cta ⟨0, [pid]⟩) ((Agent.cta ⟨0, [pid]⟩).cta? = some ⟨0, [pid]⟩)
          ∅ ∅ fun f p => f p).run σ₁ = some (overlay σ₁ ∅ σ₁.cell) :=
        Contract.run_eq_some_of_pre _ rfl
      rw [hpre, Option.bind_some]
      refine ⟨_, rfl, hnr₁, ?_, ?_⟩
      · intro i hi hlt
        rw [overlay_cell_of_not_mem _ _ (Set.notMem_empty _)]
        have him : i < m := by
          by_cases he : i = m
          · subst he; exact absurd hlt hm
          · omega
        exact hvals₁ i him hlt
      · intro p hp
        rw [overlay_cell_of_not_mem _ _ (Set.notMem_empty _)]
        exact hframe₁ p fun i hi hlt => hp i (Nat.lt_succ_of_lt hi) hlt

/-- Per-CTA correctness of `scale` under any `RoundingModel R`, any thread assignment inside
CTA `pid`, and any permutation of the `T.Parallel(block)` iterations. -/
theorem scale_cta_correct (R : RoundingModel) (gradReg coeffReg : RegionName)
    (hsep : gradReg ≠ coeffReg) {n : Nat} (g : Fin n → ℝ) (c : ℝ) (block pid : Nat)
    (assign : List Nat → Agent) (hcta : ∀ is, (assign is).cta? = some ⟨0, [pid]⟩)
    (order : List (List Nat)) (hp : order.Perm ((List.range block).map fun i => [i]))
    (σ : DistState)
    (hg : ∀ i : Fin n, σ.cell (gAddr gradReg i.val) = floatCell .fp32 (some (g i)))
    (hc : σ.cell (gAddr coeffReg 0) = floatCell .fp32 (some c)) :
    ∃ σ', scaleCtaRun R gradReg coeffReg n block pid assign order σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ i < block, (hlt : pid * block + i < n) →
        σ'.cell (gAddr gradReg (pid * block + i)) =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some (c * g ⟨pid * block + i, hlt⟩))) ∧
      ∀ p, (∀ i < block, pid * block + i < n → p ≠ gAddr gradReg (pid * block + i)) →
        σ'.cell p = σ.cell p := by
  unfold scaleCtaRun
  rw [scale_parallel_perm R gradReg coeffReg hsep n block pid assign hcta order hp σ]
  obtain ⟨σ', hrun, hnr, hvals, hframe⟩ := runAll_scaleLanes R gradReg coeffReg hsep n block pid block σ
  refine ⟨σ', hrun, hnr, ?_, hframe⟩
  intro i hi hlt
  rw [hvals i hi hlt, hc, hg ⟨pid * block + i, hlt⟩]
  rfl

/-- Execute a `scale` grid over an arbitrary CTA schedule `sched`. -/
def runScaleGrid (R : RoundingModel) (gradReg coeffReg : RegionName)
    (n block : Nat) : List Nat → DistState → Option DistState
  | [], σ => some σ
  | pid :: rest, σ => (scaleCtaStep R gradReg coeffReg n block pid σ).bind
      (runScaleGrid R gradReg coeffReg n block rest)

/-- Whole-grid schedule-independent correctness of `scale` for any `Nodup` covering CTA
schedule `sched`, any `RoundingModel R`, with full frame preservation. -/
theorem scale_grid_schedule (R : RoundingModel) (gradReg coeffReg : RegionName)
    (hsep : gradReg ≠ coeffReg) {n : Nat} (g : Fin n → ℝ) (c : ℝ) (block : Nat) (hb : 0 < block)
    (sched : List Nat) (hnd : sched.Nodup)
    (hcov : ∀ pid, pid ∈ sched ↔ pid < tileCount n block) (σ : DistState)
    (hg : ∀ i : Fin n, σ.cell (gAddr gradReg i.val) = floatCell .fp32 (some (g i)))
    (hc : σ.cell (gAddr coeffReg 0) = floatCell .fp32 (some c)) :
    ∃ σ', runScaleGrid R gradReg coeffReg n block sched σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ i : Fin n, σ'.cell (gAddr gradReg i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (c * g i))) ∧
      ∀ p, (∀ i : Fin n, p ≠ gAddr gradReg i.val) → σ'.cell p = σ.cell p := by
  have haux : ∀ (s : List Nat), s.Nodup →
      ∀ (τ : DistState),
        (∀ pid ∈ s, ∀ i < block, (hlt : pid * block + i < n) →
          τ.cell (gAddr gradReg (pid * block + i)) = floatCell .fp32 (some (g ⟨pid * block + i, hlt⟩))) →
        τ.cell (gAddr coeffReg 0) = floatCell .fp32 (some c) →
        ∃ τ', runScaleGrid R gradReg coeffReg n block s τ = some τ' ∧
          τ'.numRanks = τ.numRanks ∧
          (∀ pid ∈ s, ∀ i < block, (hlt : pid * block + i < n) →
            τ'.cell (gAddr gradReg (pid * block + i)) =
              Expr.storeCell R (.global 0) .fp32 .fp32 (some (c * g ⟨pid * block + i, hlt⟩))) ∧
          ∀ p, (∀ pid ∈ s, ∀ i < block, pid * block + i < n → p ≠ gAddr gradReg (pid * block + i)) →
            τ'.cell p = τ.cell p := by
    intro s
    induction s with
    | nil => intro _ τ _ _; exact ⟨τ, rfl, rfl, by simp, fun _ _ => rfl⟩
    | cons pid rest ih =>
      intro hndS τ hgτ hcτ
      obtain ⟨hnotmem, hndR⟩ := List.nodup_cons.mp hndS
      obtain ⟨τ₁, hstep, hnr₁, hvals₁, hframe₁⟩ :=
        runAll_scaleLanes R gradReg coeffReg hsep n block pid block τ
      have hcτ₁ : τ₁.cell (gAddr coeffReg 0) = floatCell .fp32 (some c) :=
        (hframe₁ _ fun _ _ _ => gAddr_ne_of_region hsep.symm).trans hcτ
      have hgτ₁ : ∀ q ∈ rest, ∀ i < block, (hlt : q * block + i < n) →
          τ₁.cell (gAddr gradReg (q * block + i)) = floatCell .fp32 (some (g ⟨q * block + i, hlt⟩)) := by
        intro q hq i hi hlt
        have hqp : q ≠ pid := fun h => hnotmem (h ▸ hq)
        have hdisj : ∀ j < block, pid * block + j < n →
            gAddr gradReg (q * block + i) ≠ gAddr gradReg (pid * block + j) := by
          intro j hj _
          apply gAddr_ne_of_offset
          intro heq
          have hdiv : (q * block + i) / block = (pid * block + j) / block := congrArg (· / block) heq
          rw [Nat.mul_comm q block, Nat.mul_comm pid block, Nat.mul_add_div hb, Nat.mul_add_div hb,
            Nat.div_eq_of_lt hi, Nat.div_eq_of_lt hj, Nat.add_zero, Nat.add_zero] at hdiv
          exact hqp hdiv
        exact (hframe₁ _ hdisj).trans (hgτ q (List.mem_cons_of_mem pid hq) i hi hlt)
      obtain ⟨τ₂, hrest, hnr₂, hvals₂, hframe₂⟩ := ih hndR τ₁ hgτ₁ hcτ₁
      refine ⟨τ₂, ?_, hnr₂.trans hnr₁, ?_, ?_⟩
      · simp only [runScaleGrid, scaleCtaStep, scaleCtaRun, hstep, Option.bind_some, hrest]
      · intro q hq i hi hlt
        rcases List.mem_cons.mp hq with rfl | hqr
        · have hpres : τ₂.cell (gAddr gradReg (q * block + i)) =
              τ₁.cell (gAddr gradReg (q * block + i)) := by
            refine hframe₂ _ fun r hr j hj _ => ?_
            have hrq : q ≠ r := fun h => hnotmem (h ▸ hr)
            apply gAddr_ne_of_offset
            intro heq
            have hdiv : (q * block + i) / block = (r * block + j) / block := congrArg (· / block) heq
            rw [Nat.mul_comm q block, Nat.mul_comm r block, Nat.mul_add_div hb, Nat.mul_add_div hb,
              Nat.div_eq_of_lt hi, Nat.div_eq_of_lt hj, Nat.add_zero, Nat.add_zero] at hdiv
            exact hrq hdiv
          rw [hpres, hvals₁ i hi hlt, hcτ, hgτ q List.mem_cons_self i hi hlt]
          rfl
        · exact hvals₂ q hqr i hi hlt
      · intro p hp
        exact (hframe₂ p fun q hq i hi hlt => hp q (List.mem_cons_of_mem pid hq) i hi hlt).trans
          (hframe₁ p fun i hi hlt => hp pid List.mem_cons_self i hi hlt)
  obtain ⟨σ', hrun, hnr, hvals, hframe⟩ := haux sched hnd σ (fun _ _ _ _ hlt => hg ⟨_, hlt⟩) hc
  refine ⟨σ', hrun, hnr, ?_, ?_⟩
  · intro i
    let pid := i.val / block
    let lane := i.val % block
    have hlane : lane < block := Nat.mod_lt _ hb
    have hpid : pid < tileCount n block :=
      (Nat.div_lt_iff_lt_mul hb).mpr (i.isLt.trans_le (tileCount_covers n block hb))
    have haddr : pid * block + lane = i.val := by
      simpa only [pid, lane, Nat.mul_comm _ block] using Nat.div_add_mod i.val block
    have hlt : pid * block + lane < n := by rw [haddr]; exact i.isLt
    have hres := hvals pid ((hcov pid).mpr hpid) lane hlane hlt
    have hfin : (⟨pid * block + lane, hlt⟩ : Fin n) = i := Fin.ext haddr
    simpa only [haddr, hfin] using hres
  · intro p hp
    exact hframe p fun _ _ _ _ hlt => hp ⟨_, hlt⟩

/-- Launch in-place `scale` grids across a list of gradient tensors. -/
def runScaleAll {count : Nat} (gradRegs : Fin count → RegionName) (lengths : Fin count → Nat)
    (coeffReg : RegionName) (block : Nat) (scheds : Fin count → List Nat) :
    List (Fin count) → DistState → Option DistState
  | [], σ => some σ
  | t :: rest, σ =>
    (runScaleGrid .triv (gradRegs t) coeffReg (lengths t) block (scheds t) σ).bind
      (runScaleAll gradRegs lengths coeffReg block scheds rest)

/-- Multi-tensor in-place scaling correctness under arbitrary `Nodup` covering CTA schedules. -/
theorem runScaleAll_correct {count : Nat} {lengths : Fin count → Nat} (g : Gradients lengths)
    (gradRegs : Fin count → RegionName) (coeffReg : RegionName)
    (hinj : Function.Injective gradRegs) (hcoeffSep : ∀ t, gradRegs t ≠ coeffReg)
    (c : ℝ) (block : Nat) (hb : 0 < block)
    (scheds : Fin count → List Nat)
    (hnd : ∀ t, (scheds t).Nodup)
    (hcov : ∀ t pid, pid ∈ scheds t ↔ pid < tileCount (lengths t) block)
    (order : List (Fin count)) (horder : order.Nodup) (σ : DistState)
    (hg : ∀ t ∈ order, ∀ i : Fin (lengths t),
      σ.cell (gAddr (gradRegs t) i.val) = floatCell .fp32 (some (g t i)))
    (hc : σ.cell (gAddr coeffReg 0) = floatCell .fp32 (some c)) :
    ∃ σ', runScaleAll gradRegs lengths coeffReg block scheds order σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ t ∈ order, ∀ i : Fin (lengths t),
        σ'.cell (gAddr (gradRegs t) i.val) = floatCell .fp32 (some (c * g t i))) ∧
      ∀ p, (∀ t ∈ order, ∀ i : Fin (lengths t), p ≠ gAddr (gradRegs t) i.val) →
        σ'.cell p = σ.cell p := by
  induction order generalizing σ with
  | nil => exact ⟨σ, rfl, rfl, by simp, fun _ _ => rfl⟩
  | cons t rest ih =>
    obtain ⟨hnotmem, hndRest⟩ := List.nodup_cons.mp horder
    obtain ⟨σ₁, hgrid, hnr₁, hvals₁, hframe₁⟩ :=
      scale_grid_schedule .triv (gradRegs t) coeffReg (hcoeffSep t) (g t) c block hb
        (scheds t) (hnd t) (hcov t) σ (hg t List.mem_cons_self) hc
    have hc₁ : σ₁.cell (gAddr coeffReg 0) = floatCell .fp32 (some c) :=
      (hframe₁ _ fun _ => gAddr_ne_of_region (hcoeffSep t).symm).trans hc
    have hg₁ : ∀ u ∈ rest, ∀ i : Fin (lengths u),
        σ₁.cell (gAddr (gradRegs u) i.val) = floatCell .fp32 (some (g u i)) := by
      intro u hu i
      have hut : u ≠ t := fun h => hnotmem (h ▸ hu)
      have hreg : gradRegs u ≠ gradRegs t := fun h => hut (hinj h)
      exact (hframe₁ _ fun _ => gAddr_ne_of_region hreg).trans (hg u (List.mem_cons_of_mem t hu) i)
    obtain ⟨σ₂, hrest, hnr₂, hvals₂, hframe₂⟩ := ih hndRest σ₁ hg₁ hc₁
    refine ⟨σ₂, by simp only [runScaleAll, hgrid, Option.bind_some, hrest], hnr₂.trans hnr₁, ?_, ?_⟩
    · intro u hu i
      rcases List.mem_cons.mp hu with rfl | hur
      · have hpres : σ₂.cell (gAddr (gradRegs u) i.val) = σ₁.cell (gAddr (gradRegs u) i.val) :=
          hframe₂ _ fun v hv _ => gAddr_ne_of_region fun h => hnotmem (hinj h ▸ hv)
        rw [hpres, hvals₁ i, storeCell_triv_global_fp32]
      · exact hvals₂ u hur i
    · intro p hp
      exact (hframe₂ p fun u hu i => hp u (List.mem_cons_of_mem t hu) i).trans
        (hframe₁ p fun i => hp t List.mem_cons_self i)

/-! ### Section 6: Composed Multi-Tensor Multi-Stage Protocol (`clip_protocol_correct`) -/

/-- Buffer allocation roles for the composed TileLang gradient-clipping protocol. -/
inductive ClipBuf (count : Nat) where
  | grad (t : Fin count)
  | scratch (pass : Nat)
  | maxNorm
  | norm
  | coeff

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

/-- Negative control (b1): forgetting to square on Pass 1 (`sq = false` in `reduce_tile`)
yields a tile sum strictly different from `Spec.tensorSumSquares` whenever the sum of
entries differs from the sum of squares (e.g. negative entries or `|x i| ≠ 0, 1`). -/
theorem unsquared_pass1_disagrees_spec {n : Nat} (x : Fin n → ℝ)
    (hdiff : ∑ i : Fin n, x i ≠ tensorSumSquares x)
    (srcReg dstReg : RegionName) (hsep : srcReg ≠ dstReg) (block : Nat) (hb : 0 < block)
    (sched : List Nat) (hnd : sched.Nodup)
    (hcov : ∀ p, p ∈ sched ↔ p < tileCount n block) (σ : DistState)
    (hx : ∀ i : Fin n, σ.cell (gAddr srcReg i.val) = floatCell .fp32 (some (x i))) :
    ∃ σ', runReduceGrid .triv srcReg dstReg n block 0 false sched σ = some σ' ∧
      spanSum σ' dstReg 0 (tileCount n block) ≠ tensorSumSquares x := by
  obtain ⟨σ', hrun, _, hvals, _⟩ :=
    reduceTile_grid_schedule .triv srcReg dstReg hsep x block 0 hb false sched hnd σ hx
  refine ⟨σ', hrun, ?_⟩
  have hspan : spanSum σ' dstReg 0 (tileCount n block) = ∑ i : Fin n, x i := by
    have h1 : spanSum σ' dstReg 0 (tileCount n block) =
        ∑ p : Fin (tileCount n block), tileSum x block false p.val := by
      unfold spanSum
      refine Finset.sum_congr rfl fun p _ => ?_
      have hc : σ'.cell (gAddr dstReg (0 + p.val)) =
          floatCell .fp32 (some (tileSum x block false p.val)) := by
        simpa [RoundingModel.triv] using hvals p.val ((hcov p.val).mpr p.isLt)
      rw [hc]; rfl
    rw [h1, sum_tileSum_eq x block (tileCount n block) hb (tileCount_covers n block hb) false]
    simp
  rw [hspan]
  exact hdiff

/-- Negative control (b2): dropping a present gradient tensor `t₀` with positive squared norm
strictly underestimates `Spec.globalNorm g` and (when clipping is active with `0 < maxNorm`)
strictly disagrees with `Spec.clipped g maxNorm` on every nonzero entry. -/
theorem dropped_tensor_disagrees_spec {count : Nat} {lengths : Fin count → Nat}
    (g : Gradients lengths) (t₀ : Fin count) (hpos : 0 < tensorSumSquares (g t₀)) :
    let droppedSumSq : ℝ := ∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t)
    let droppedNorm : ℝ := Real.sqrt droppedSumSq
    droppedSumSq < sumSquares g ∧
    droppedNorm < globalNorm g ∧
    ∀ {maxNorm : ℝ}, 0 < maxNorm → maxNorm < globalNorm g + epsilon →
      coefficient maxNorm (globalNorm g) < coefficient maxNorm droppedNorm ∧
      ∀ (t : Fin count) (i : Fin (lengths t)),
        g t i ≠ 0 →
        coefficient maxNorm droppedNorm * g t i ≠ clipped g maxNorm t i := by
  dsimp only
  have hsplit : sumSquares g =
      tensorSumSquares (g t₀) + ∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t) := by
    unfold sumSquares
    exact (Finset.add_sum_erase Finset.univ (fun t => tensorSumSquares (g t)) (Finset.mem_univ t₀)).symm
  have hdropNonneg : 0 ≤ ∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t) :=
    Finset.sum_nonneg fun t _ => tensorSumSquares_nonneg (g t)
  have hltSq : ∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t) < sumSquares g := by linarith
  have hltNorm : Real.sqrt (∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t)) < globalNorm g :=
    Real.sqrt_lt_sqrt hdropNonneg hltSq
  refine ⟨hltSq, hltNorm, ?_⟩
  intro maxNorm hmPos hmLt
  have hdFull : 0 < globalNorm g + epsilon := denominator_pos (globalNorm_nonneg g)
  have hdDrop : 0 < Real.sqrt (∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t)) + epsilon :=
    denominator_pos (Real.sqrt_nonneg _)
  have hfullEq : coefficient maxNorm (globalNorm g) = maxNorm / (globalNorm g + epsilon) := by
    unfold coefficient
    exact min_eq_right (le_of_lt ((div_lt_one hdFull).mpr hmLt))
  have hfullLt1 : coefficient maxNorm (globalNorm g) < 1 :=
    coefficient_lt_one_of_lt (globalNorm_nonneg g) hmLt
  have hratioLt : maxNorm / (globalNorm g + epsilon) <
      maxNorm / (Real.sqrt (∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t)) + epsilon) :=
    div_lt_div_of_pos_left hmPos hdDrop (by linarith)
  have hcoeffLt : coefficient maxNorm (globalNorm g) <
      coefficient maxNorm (Real.sqrt (∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t))) := by
    change coefficient maxNorm (globalNorm g) <
      min 1 (maxNorm / (Real.sqrt (∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t)) + epsilon))
    exact lt_min hfullLt1 (hfullEq.symm ▸ hratioLt)
  refine ⟨hcoeffLt, ?_⟩
  intro t i hnz heq
  simp only [clipped] at heq
  have hmul : (coefficient maxNorm (Real.sqrt (∑ t ∈ Finset.univ.erase t₀, tensorSumSquares (g t))) -
      coefficient maxNorm (globalNorm g)) * g t i = 0 := by linarith
  rcases mul_eq_zero.mp hmul with h0 | h0
  · linarith
  · exact hnz h0

/-! ### Section 8: Axiom and trust-assumption audits -/

#axiomsClean tileCount_covers
#axiomsClean tileCount_lt
#axiomsClean simpleName_toString_ne
#axiomsClean coefficient_eval
#axiomsClean coefficient_eval_exact
#axiomsClean unclampedCoefficient_eval
#axiomsClean reduceTile_parallel_holds
#axiomsClean reduceTile_parallel_perm
#axiomsClean reduceTile_tileOps_dispatch
#axiomsClean reduceTile_cta_correct
#axiomsClean reduceTile_grid_schedule
#axiomsClean firstPass_correct
#axiomsClean treeReduce_exact
#axiomsClean scale_parallel_holds
#axiomsClean scale_parallel_perm
#axiomsClean scale_cta_correct
#axiomsClean scale_grid_schedule
#axiomsClean runScaleAll_correct
#axiomsClean clip_protocol_correct
#axiomsClean clip_protocol_no_clip_unchanged
#axiomsClean unclamped_coefficient_disagrees_spec
#axiomsClean unsquared_pass1_disagrees_spec
#axiomsClean dropped_tensor_disagrees_spec

#print_trust_assumptions coefficient_eval
#print_trust_assumptions coefficient_eval_exact
#print_trust_assumptions unclampedCoefficient_eval
#print_trust_assumptions reduceTile_parallel_holds
#print_trust_assumptions reduceTile_parallel_perm
#print_trust_assumptions reduceTile_tileOps_dispatch
#print_trust_assumptions reduceTile_cta_correct
#print_trust_assumptions reduceTile_grid_schedule
#print_trust_assumptions firstPass_correct
#print_trust_assumptions treeReduce_exact
#print_trust_assumptions scale_parallel_holds
#print_trust_assumptions scale_parallel_perm
#print_trust_assumptions scale_cta_correct
#print_trust_assumptions scale_grid_schedule
#print_trust_assumptions runScaleAll_correct
#print_trust_assumptions clip_protocol_correct
#print_trust_assumptions clip_protocol_no_clip_unchanged
#print_trust_assumptions unclamped_coefficient_disagrees_spec
#print_trust_assumptions unsquared_pass1_disagrees_spec
#print_trust_assumptions dropped_tensor_disagrees_spec

end
end VeriTile.Bench.NanoGPT.GradClip.TileLang
