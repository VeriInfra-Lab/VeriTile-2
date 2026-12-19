import bench.nanogpt.gelu.tilelang.Correct

/-! Concrete witnesses and negative controls for #211
(exact-erf GELU forward and backward in TileLang).

Exercises:
1. Executable front-end shape/bounds checks via `Program.evalExprThread`
   for both `forwardBound 2` and `backwardBound 2` (in-bounds CTAs succeed;
   out-of-bounds CTA and thread fail).
2. Executable `#guard` verification of the remaining region-name distinctness
   premises (Lean 4's kernel cannot reduce `Name.toString`).
3. Closed concrete forward and negative-control witnesses with zero region-name
   premises (`witness_forward_zero`, `witness_forward_grid_2_reversed`,
   `witness_backward_drop_density_at_1_2`, `witness_tanh_not_exact`).
4. Concrete witnesses conditional on `#guard`-checked region-name premises:
   `witness_forward_grid_2` (depends only on `hOutOther` for the unrelated region
   frame check), `witness_backward_zero`, `witness_backward_deriv_one`,
   `witness_backward_grid_2`, `witness_backward_grid_2_reversed`, and
   `witness_backward_pos_exponent_at_1_2` (depend on `#guard`-checked distinctness
   premises for regions sharing offsets `0` and `1`). -/
namespace VeriTile.Bench.NanoGPT.GELU.TileLang.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.GELU
open VeriTile.Bench.NanoGPT.GELU.TileLang

example : forwardKernel.accepted = Bool.true := by with_unfolding_all rfl
example : backwardKernel.accepted = Bool.true := by with_unfolding_all rfl
example : forwardKernel.fastMath = some Bool.false := by with_unfolding_all rfl
example : backwardKernel.fastMath = some Bool.false := by with_unfolding_all rfl

-- Executable verification of remaining region-name distinctness premises
-- (compiled evaluation only; Lean 4's kernel cannot reduce `Name.toString`).
#guard (`Consts).toString != (`DX).toString
#guard (`X).toString != (`DY).toString
#guard (`X).toString != (`Consts).toString
#guard (`DY).toString != (`Consts).toString
#guard (`Out).toString != (`Other).toString
#guard (`DX).toString != (`Other).toString

-- Executable front-end shape and launch-bounds checks (not a real-number claim).
private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩

private def baseState : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }

#guard ((forwardBound 2).evalExprThread ⟨0, [0]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((forwardBound 2).evalExprThread ⟨0, [1]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((forwardBound 2).evalExprThread ⟨0, [2]⟩ 0 baseState (some shapeOnly)).toOption.isNone
#guard ((forwardBound 2).evalExprThread ⟨0, [0]⟩ 1 baseState (some shapeOnly)).toOption.isNone
#guard ((backwardBound 2).evalExprThread ⟨0, [0]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((backwardBound 2).evalExprThread ⟨0, [1]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((backwardBound 2).evalExprThread ⟨0, [2]⟩ 0 baseState (some shapeOnly)).toOption.isNone
#guard ((backwardBound 2).evalExprThread ⟨0, [0]⟩ 1 baseState (some shapeOnly)).toOption.isNone

/-! ### Concrete per-CTA witnesses -/

private noncomputable def singleInput (v g : ℝ) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some v)
      else if a = addr `DY 0 then .of .fp32 (some g)
      else if a = addr `Consts 0 then .of .fp32 (some log2e)
      else if a = addr `Consts 1 then .of .fp32 (some Real.pi)
      else .of .fp32 (some 0) }

/-- Closed concrete forward witness at `x = 0`: stores `forward 0 = 0` to `Out[0]`. -/
theorem witness_forward_zero (R : RoundingModel) :
    (forwardBound 1).evalFloatThread R ⟨0, [0]⟩ 0 (singleInput 0 6) =
      .ok ((singleInput 0 6).putCell (addr `Out 0)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some 0))) := by
  have h := forward_eval R 1 (by decide) (singleInput 0 6) (by decide) ⟨0, by decide⟩ 0
    (by simp [singleInput])
  simpa [forward_eq] using h

/-- Concrete backward witness at `x = 0, dy = 6` (conditional on `#guard`-checked
region-name premises `hXDY`, `hXC`, `hDYC`): stores `backward 0 6 = 3` to `DX[0]`. -/
theorem witness_backward_zero (R : RoundingModel)
    (hXDY : (`X).toString ≠ (`DY).toString)
    (hXC : (`X).toString ≠ (`Consts).toString)
    (hDYC : (`DY).toString ≠ (`Consts).toString) :
    (backwardBound 1).evalFloatThread R ⟨0, [0]⟩ 0 (singleInput 0 6) =
      .ok ((singleInput 0 6).putCell (addr `DX 0)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some 3))) := by
  have h1 : addr `DY 0 ≠ addr `X 0 := fun heq => hXDY (congrArg (fun a => a.region.name) heq).symm
  have h2 : addr `Consts 0 ≠ addr `X 0 := fun heq => hXC (congrArg (fun a => a.region.name) heq).symm
  have h3 : addr `Consts 0 ≠ addr `DY 0 := fun heq => hDYC (congrArg (fun a => a.region.name) heq).symm
  have h4 : addr `Consts 1 ≠ addr `X 0 := fun heq => hXC (congrArg (fun a => a.region.name) heq).symm
  have h5 : addr `Consts 1 ≠ addr `DY 0 := fun heq => hDYC (congrArg (fun a => a.region.name) heq).symm
  have h6 : addr `Consts 1 ≠ addr `Consts 0 := fun heq => by
    have := congrArg Addr.offset heq
    simp [addr] at this
  have h := backward_eval R 1 (by decide) (singleInput 0 6) (by decide) ⟨0, by decide⟩ 0 6
    (by simp [singleInput])
    (by simp [singleInput, h1])
    (by simp [singleInput, h2, h3])
    (by simp [singleInput, h4, h5, h6])
  have hval : backward 0 6 = 3 := by norm_num [backward, normalCdf]
  simpa [hval] using h

/-- Concrete derivative-linked backward witness at `x = 1, dy = 2` (conditional on
`#guard`-checked region-name premises `hXDY`, `hXC`, `hDYC`). -/
theorem witness_backward_deriv_one (R : RoundingModel)
    (hXDY : (`X).toString ≠ (`DY).toString)
    (hXC : (`X).toString ≠ (`Consts).toString)
    (hDYC : (`DY).toString ≠ (`Consts).toString) :
    (backwardBound 1).evalFloatThread R ⟨0, [0]⟩ 0 (singleInput 1 2) =
      .ok ((singleInput 1 2).putCell (addr `DX 0)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (2 * deriv forward 1)))) := by
  have h1 : addr `DY 0 ≠ addr `X 0 := fun heq => hXDY (congrArg (fun a => a.region.name) heq).symm
  have h2 : addr `Consts 0 ≠ addr `X 0 := fun heq => hXC (congrArg (fun a => a.region.name) heq).symm
  have h3 : addr `Consts 0 ≠ addr `DY 0 := fun heq => hDYC (congrArg (fun a => a.region.name) heq).symm
  have h4 : addr `Consts 1 ≠ addr `X 0 := fun heq => hXC (congrArg (fun a => a.region.name) heq).symm
  have h5 : addr `Consts 1 ≠ addr `DY 0 := fun heq => hDYC (congrArg (fun a => a.region.name) heq).symm
  have h6 : addr `Consts 1 ≠ addr `Consts 0 := fun heq => by
    have := congrArg Addr.offset heq
    simp [addr] at this
  exact backward_eval_deriv R 1 (by decide) (singleInput 1 2) (by decide) ⟨0, by decide⟩ 1 2
    (by simp [singleInput])
    (by simp [singleInput, h1])
    (by simp [singleInput, h2, h3])
    (by simp [singleInput, h4, h5, h6])

/-! ### Concrete 2-element whole-grid witnesses (canonical & reversed CTA schedules) -/

private def xs2 : Fin 2 → ℝ := ![0, 1]
private def dys2 : Fin 2 → ℝ := ![6, 2]

private noncomputable def gridInput : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 0)
      else if a = addr `X 1 then .of .fp32 (some 1)
      else if a = addr `DY 0 then .of .fp32 (some 6)
      else if a = addr `DY 1 then .of .fp32 (some 2)
      else if a = addr `Consts 0 then .of .fp32 (some log2e)
      else if a = addr `Consts 1 then .of .fp32 (some Real.pi)
      else if a = addr `Out 2 then .of .fp32 (some 99)
      else if a = addr `DX 2 then .of .fp32 (some 99)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem gridInput_x (j : Fin 2) :
    gridInput.cell (addr `X j.val) = .of .fp32 (some (xs2 j)) := by
  fin_cases j
  · simp [gridInput, xs2]
  · have h10 : addr `X 1 ≠ addr `X 0 := fun h => by
      have := congrArg Addr.offset h; simp [addr] at this
    simp [gridInput, xs2, h10]

private theorem gridInput_dy (hXDY : (`X).toString ≠ (`DY).toString) (j : Fin 2) :
    gridInput.cell (addr `DY j.val) = .of .fp32 (some (dys2 j)) := by
  have hne : ∀ k m : Nat, addr `DY k ≠ addr `X m := fun _ _ h =>
    hXDY (congrArg (fun a => a.region.name) h).symm
  fin_cases j
  · simp [gridInput, dys2, hne]
  · have h10 : addr `DY 1 ≠ addr `DY 0 := fun h => by
      have := congrArg Addr.offset h; simp [addr] at this
    simp [gridInput, dys2, hne, h10]

private theorem gridInput_consts
    (hXC : (`X).toString ≠ (`Consts).toString)
    (hDYC : (`DY).toString ≠ (`Consts).toString) :
    gridInput.cell (addr `Consts 0) = .of .fp32 (some log2e) ∧
    gridInput.cell (addr `Consts 1) = .of .fp32 (some Real.pi) := by
  have hcx : ∀ k m : Nat, addr `Consts k ≠ addr `X m := fun _ _ h =>
    hXC (congrArg (fun a => a.region.name) h).symm
  have hcdy : ∀ k m : Nat, addr `Consts k ≠ addr `DY m := fun _ _ h =>
    hDYC (congrArg (fun a => a.region.name) h).symm
  have h10 : addr `Consts 1 ≠ addr `Consts 0 := fun h => by
    have := congrArg Addr.offset h; simp [addr] at this
  exact ⟨by simp [gridInput, hcx, hcdy], by simp [gridInput, hcx, hcdy, h10]⟩

/-- Concrete 2-element whole-grid forward witness (canonical order `[0, 1]`):
no `X`/`Out` premise is needed; only `hOutOther` (checked by `#guard`) is needed for
the unrelated-region sentinel `Other[0]`. -/
theorem witness_forward_grid_2 (R : RoundingModel)
    (hOutOther : (`Out).toString ≠ (`Other).toString) :
    ∃ sFinal, runForwardSchedule R 2 (List.finRange 2) gridInput = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      sFinal.cell (addr `Out 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward 1)) ∧
      sFinal.cell (addr `Out 2) = gridInput.cell (addr `Out 2) ∧
      sFinal.cell (addr `Other 0) = gridInput.cell (addr `Other 0) := by
  obtain ⟨sFinal, hrun, hout, hframe⟩ :=
    forward_grid R 2 (by decide) gridInput (by decide) xs2 gridInput_x
  refine ⟨sFinal, hrun, ?_, ?_, ?_, ?_⟩
  · simpa [xs2, forward_eq] using hout ⟨0, by decide⟩
  · simpa [xs2] using hout ⟨1, by decide⟩
  · exact hframe (addr `Out 2) (fun j h => by
      have := congrArg Addr.offset h
      simp [addr] at this
      omega)
  · exact hframe (addr `Other 0) (fun j h =>
      hOutOther (congrArg (fun a => a.region.name) h).symm)

/-- Closed concrete 2-element whole-grid forward witness in reversed CTA order `[1, 0]`
(zero region-name premises), verifying `Out[0..1]` and out-of-slice sentinel `Out[2]`. -/
theorem witness_forward_grid_2_reversed (R : RoundingModel) :
    ∃ sFinal, runForwardSchedule R 2 [⟨1, by decide⟩, ⟨0, by decide⟩] gridInput = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      sFinal.cell (addr `Out 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward 1)) ∧
      sFinal.cell (addr `Out 2) = gridInput.cell (addr `Out 2) := by
  have hnodup : ([⟨1, by decide⟩, ⟨0, by decide⟩] : List (Fin 2)).Nodup := by decide
  have hcov : ∀ j : Fin 2, j ∈ ([⟨1, by decide⟩, ⟨0, by decide⟩] : List (Fin 2)) := by
    intro j; fin_cases j <;> simp
  obtain ⟨sFinal, hrun, hout, hframe⟩ :=
    forward_grid_schedule R 2 (by decide) _ hnodup hcov gridInput (by decide) xs2 gridInput_x
  refine ⟨sFinal, hrun, by simpa [xs2, forward_eq] using hout ⟨0, by decide⟩,
    by simpa [xs2] using hout ⟨1, by decide⟩, ?_⟩
  exact hframe (addr `Out 2) (fun j h => by
    have := congrArg Addr.offset h
    simp [addr] at this
    omega)

/-- Concrete 2-element whole-grid backward witness (canonical order `[0, 1]`),
conditional on `#guard`-checked region-name premises (`hXDX` and `hDYDX` are no longer
needed). -/
theorem witness_backward_grid_2 (R : RoundingModel)
    (hXDY : (`X).toString ≠ (`DY).toString)
    (hXC : (`X).toString ≠ (`Consts).toString)
    (hDYC : (`DY).toString ≠ (`Consts).toString)
    (hCDX : (`Consts).toString ≠ (`DX).toString)
    (hDXOther : (`DX).toString ≠ (`Other).toString) :
    ∃ sFinal, runBackwardSchedule R 2 (List.finRange 2) gridInput = .ok sFinal ∧
      sFinal.cell (addr `DX 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 3) ∧
      sFinal.cell (addr `DX 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward 1 2)) ∧
      sFinal.cell (addr `DX 2) = gridInput.cell (addr `DX 2) ∧
      sFinal.cell (addr `Other 0) = gridInput.cell (addr `Other 0) := by
  obtain ⟨hc0, hc1⟩ := gridInput_consts hXC hDYC
  obtain ⟨sFinal, hrun, hdx, hframe⟩ :=
    backward_grid R 2 (by decide) hCDX gridInput (by decide) xs2 dys2
      gridInput_x (gridInput_dy hXDY) hc0 hc1
  refine ⟨sFinal, hrun, ?_, ?_, ?_, ?_⟩
  · have h0 := hdx ⟨0, by decide⟩
    have hval : backward 0 6 = 3 := by norm_num [backward, normalCdf]
    simpa [xs2, dys2, hval] using h0
  · simpa [xs2, dys2] using hdx ⟨1, by decide⟩
  · exact hframe (addr `DX 2) (fun j h => by
      have := congrArg Addr.offset h
      simp [addr] at this
      omega)
  · exact hframe (addr `Other 0) (fun j h =>
      hDXOther (congrArg (fun a => a.region.name) h).symm)

/-- Concrete 2-element whole-grid backward witness in reversed CTA order `[1, 0]`,
conditional on `#guard`-checked region-name premises (`hXDX` and `hDYDX` are no longer
needed). -/
theorem witness_backward_grid_2_reversed (R : RoundingModel)
    (hXDY : (`X).toString ≠ (`DY).toString)
    (hXC : (`X).toString ≠ (`Consts).toString)
    (hDYC : (`DY).toString ≠ (`Consts).toString)
    (hCDX : (`Consts).toString ≠ (`DX).toString) :
    ∃ sFinal, runBackwardSchedule R 2 [⟨1, by decide⟩, ⟨0, by decide⟩] gridInput = .ok sFinal ∧
      sFinal.cell (addr `DX 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 3) ∧
      sFinal.cell (addr `DX 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward 1 2)) := by
  have hnodup : ([⟨1, by decide⟩, ⟨0, by decide⟩] : List (Fin 2)).Nodup := by decide
  have hcov : ∀ j : Fin 2, j ∈ ([⟨1, by decide⟩, ⟨0, by decide⟩] : List (Fin 2)) := by
    intro j; fin_cases j <;> simp
  obtain ⟨hc0, hc1⟩ := gridInput_consts hXC hDYC
  obtain ⟨sFinal, hrun, hdx, _⟩ :=
    backward_grid_schedule R 2 (by decide) hCDX _ hnodup hcov gridInput (by decide)
      xs2 dys2 gridInput_x (gridInput_dy hXDY) hc0 hc1
  have hval : backward 0 6 = 3 := by norm_num [backward, normalCdf]
  exact ⟨sFinal, hrun, by simpa [xs2, dys2, hval] using hdx ⟨0, by decide⟩,
    by simpa [xs2, dys2] using hdx ⟨1, by decide⟩⟩

/-! ### Concrete negative-control witnesses -/

/-- Closed concrete negative control at `x = 1, dy = 2`: dropping `x * density` disagrees
with `backward 1 2`. -/
theorem witness_backward_drop_density_at_1_2 (R : RoundingModel) :
    2 * normalCdf 1 ≠ backward 1 2 :=
  (backward_drop_density_wrong R baseState 1 2 (by norm_num) (by norm_num)).2.2

/-- Concrete negative control at `x = 1` (conditional on `#guard`-checked `hXC`, `hDYC`):
flipping the Gaussian exponent sign disagrees with `normalDensity 1`. -/
theorem witness_backward_pos_exponent_at_1_2 (R : RoundingModel)
    (hXC : (`X).toString ≠ (`Consts).toString)
    (hDYC : (`DY).toString ≠ (`Consts).toString) :
    Real.exp ((1 : ℝ) * 1 / 2) / (Real.sqrt 2 * Real.sqrt Real.pi) ≠ normalDensity 1 := by
  obtain ⟨hc0, hc1⟩ := gridInput_consts hXC hDYC
  exact (backward_pos_exponent_wrong R gridInput 1 2 (by norm_num) hc0 hc1).2.2

/-- Concrete negative control: PyTorch's exact-constant tanh GELU and third-order matched
tanh GELU both differ from the exact-erf forward kernel's pre-store function. -/
theorem witness_tanh_not_exact :
    tanhApprox (Real.sqrt (2 / Real.pi)) (44715 / 1000000) ≠ (fun x => x * normalCdf x) ∧
    tanhApprox (Real.sqrt (2 / Real.pi)) (2 / (3 * Real.pi) - 1 / 6) ≠ (fun x => x * normalCdf x) :=
  ⟨forward_preStore_ne_tanhApprox _ _, forward_preStore_ne_tanhApprox _ _⟩

#axiomsClean witness_forward_zero
#axiomsClean witness_backward_zero
#axiomsClean witness_backward_deriv_one
#axiomsClean witness_forward_grid_2
#axiomsClean witness_forward_grid_2_reversed
#axiomsClean witness_backward_grid_2
#axiomsClean witness_backward_grid_2_reversed
#axiomsClean witness_backward_drop_density_at_1_2
#axiomsClean witness_backward_pos_exponent_at_1_2
#axiomsClean witness_tanh_not_exact

#print_trust_assumptions witness_forward_zero
#print_trust_assumptions witness_backward_zero
#print_trust_assumptions witness_forward_grid_2
#print_trust_assumptions witness_backward_grid_2

end VeriTile.Bench.NanoGPT.GELU.TileLang.Tests
