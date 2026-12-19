import bench.nanogpt.adamw.tilelang.Correct

/-! Closed concrete positive witnesses and coupled-L2 negative witnesses
for #217 (nanoGPT grouped AdamW in TileLang).

All concrete inputs and outputs use exact FP32 dyadic rationals, and all
region-name distinctness facts (`P_in`, `G`, `M`, `V`, `P`, `Cfg`, `Other`)
are discharged in-kernel via `VeriTile.TileLang.DSL.atomicName_toString_ne`
(#2229), so every witness theorem below is closed with zero region-name
hypotheses.

Exercises:
1. Executable front-end shape/bounds checks via `Program.evalExprThread` for
   both `adamwBound 2` and `coupledL2Bound 2` (in-bounds CTAs `0, 1` succeed;
   out-of-bounds CTA `2` and thread `1` fail).
2. Closed concrete per-CTA positive witnesses (`witness_adamw_rank2`,
   `witness_adamw_rank1_no_decay`) demonstrating both decayed (`rank = 2`) and
   non-decayed (`rank = 1`) parameter groups.
3. Closed concrete 2-element whole-grid witnesses in both canonical `[0, 1]`
   (`witness_adamw_grid_2`) and reversed `[1, 0]` (`witness_adamw_grid_2_reversed`)
   CTA schedules — including nonzero initial moments at index 1 — verifying
   `P[0..1]`, `M[0..1]`, `V[0..1]`, and untouched sentinel cells `P[2]`, `M[2]`,
   `V[2]`, `P_in[0]`, `G[0]`, `Other[0]`.
4. Closed concrete coupled-L2 negative witnesses directly executing
   `(coupledL2Bound 1).evalFloatThread` (`witness_coupledL2_fails_spec` with
   `eps = 1 > 0, g = 0` and `witness_coupledL2_nonzero_grad_fails_spec` with
   `g = 1 ≠ 0`), proving strict disagreement with `Spec.update` on all three
   output cells `P[0]`, `M[0]`, and `V[0]`. -/
namespace VeriTile.Bench.NanoGPT.AdamW.TileLang.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.NanoGPT.AdamW
open VeriTile.Bench.NanoGPT.AdamW.TileLang

example : adamwKernel.accepted = Bool.true := by with_unfolding_all rfl
example : coupledL2Kernel.accepted = Bool.true := by with_unfolding_all rfl
example : adamwKernel.fastMath = some Bool.false := by with_unfolding_all rfl
example : coupledL2Kernel.fastMath = some Bool.false := by with_unfolding_all rfl

-- Executable front-end shape and launch-bounds checks (not a real-number claim).
private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩

private def baseState : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }

#guard ((adamwBound 2).evalExprThread ⟨0, [0]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((adamwBound 2).evalExprThread ⟨0, [1]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((adamwBound 2).evalExprThread ⟨0, [2]⟩ 0 baseState (some shapeOnly)).toOption.isNone
#guard ((adamwBound 2).evalExprThread ⟨0, [0]⟩ 1 baseState (some shapeOnly)).toOption.isNone
#guard ((coupledL2Bound 2).evalExprThread ⟨0, [0]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((coupledL2Bound 2).evalExprThread ⟨0, [1]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((coupledL2Bound 2).evalExprThread ⟨0, [2]⟩ 0 baseState (some shapeOnly)).toOption.isNone
#guard ((coupledL2Bound 2).evalExprThread ⟨0, [0]⟩ 1 baseState (some shapeOnly)).toOption.isNone

/-! ### Exact dyadic witness parameters -/

private noncomputable def sepOpts : Options where
  lr := 1 / 4
  beta1 := 1 / 2
  beta2 := 3 / 4
  eps := 4
  weightDecay := 1 / 2

private noncomputable def testOpts : Options where
  lr := 1 / 4
  beta1 := 1 / 2
  beta2 := 1 / 2
  eps := 1
  weightDecay := 1 / 2

private noncomputable def testOptsGrad : Options where
  lr := 1 / 4
  beta1 := 1 / 2
  beta2 := 1 / 2
  eps := 0
  weightDecay := 3 / 2

private theorem ne_reg {s₁ s₂ : String} {o1 o2 : Nat}
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString := by
      exact DSL.atomicName_toString_ne) :
    addr (Lean.Name.str .anonymous s₁) o1 ≠ addr (Lean.Name.str .anonymous s₂) o2 :=
  fun heq => h (congrArg (fun a => a.region.name) heq)

private theorem ne_off {r : Lean.Name} {o1 o2 : Nat} (h : o1 ≠ o2) :
    addr r o1 ≠ addr r o2 := fun heq => h (congrArg Addr.offset heq)

private noncomputable def singleState (o : Options) (step rank : Nat) (old : Cell) (g : ℝ) :
    DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `P_in 0 then .of .fp32 (some old.parameter)
      else if a = addr `G 0 then .of .fp32 (some g)
      else if a = addr `M 0 then .of .fp32 (some old.first)
      else if a = addr `V 0 then .of .fp32 (some old.second)
      else if a = addr `Cfg 0 then .of .fp32 (some o.lr)
      else if a = addr `Cfg 1 then .of .fp32 (some (groupDecay o rank))
      else if a = addr `Cfg 2 then .of .fp32 (some o.beta1)
      else if a = addr `Cfg 3 then .of .fp32 (some o.beta2)
      else if a = addr `Cfg 4 then .of .fp32 (some (1 - o.beta1 ^ step))
      else if a = addr `Cfg 5 then .of .fp32 (some (1 - o.beta2 ^ step))
      else if a = addr `Cfg 6 then .of .fp32 (some o.eps)
      else .of .fp32 (some 0) }

private theorem singleState_inputs (o : Options) (step rank : Nat)
    (old : Cell) (g : ℝ) :
    (singleState o step rank old g).cell (addr `P_in 0) = .of .fp32 (some old.parameter) ∧
    (singleState o step rank old g).cell (addr `G 0) = .of .fp32 (some g) ∧
    (singleState o step rank old g).cell (addr `M 0) = .of .fp32 (some old.first) ∧
    (singleState o step rank old g).cell (addr `V 0) = .of .fp32 (some old.second) ∧
    CfgMatches (singleState o step rank old g) o step rank := by
  have hGPin : ∀ {o1 o2}, addr `G o1 ≠ addr `P_in o2 := ne_reg
  have hMPin : ∀ {o1 o2}, addr `M o1 ≠ addr `P_in o2 := ne_reg
  have hMG : ∀ {o1 o2}, addr `M o1 ≠ addr `G o2 := ne_reg
  have hVPin : ∀ {o1 o2}, addr `V o1 ≠ addr `P_in o2 := ne_reg
  have hVG : ∀ {o1 o2}, addr `V o1 ≠ addr `G o2 := ne_reg
  have hVM : ∀ {o1 o2}, addr `V o1 ≠ addr `M o2 := ne_reg
  have hCfgPin : ∀ {o1 o2}, addr `Cfg o1 ≠ addr `P_in o2 := ne_reg
  have hCfgG : ∀ {o1 o2}, addr `Cfg o1 ≠ addr `G o2 := ne_reg
  have hCfgM : ∀ {o1 o2}, addr `Cfg o1 ≠ addr `M o2 := ne_reg
  have hCfgV : ∀ {o1 o2}, addr `Cfg o1 ≠ addr `V o2 := ne_reg
  refine ⟨by simp [singleState],
    by simp [singleState, hGPin],
    by simp [singleState, hMPin, hMG],
    by simp [singleState, hVPin, hVG, hVM],
    ⟨by simp [singleState, hCfgPin, hCfgG, hCfgM, hCfgV],
     by simp [singleState, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 1 ≠ 0)],
     by simp [singleState, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 2 ≠ 0),
        ne_off (by decide : 2 ≠ 1)],
     by simp [singleState, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 3 ≠ 0),
        ne_off (by decide : 3 ≠ 1), ne_off (by decide : 3 ≠ 2)],
     by simp [singleState, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 4 ≠ 0),
        ne_off (by decide : 4 ≠ 1), ne_off (by decide : 4 ≠ 2), ne_off (by decide : 4 ≠ 3)],
     by simp [singleState, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 5 ≠ 0),
        ne_off (by decide : 5 ≠ 1), ne_off (by decide : 5 ≠ 2), ne_off (by decide : 5 ≠ 3),
        ne_off (by decide : 5 ≠ 4)],
     by simp [singleState, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 6 ≠ 0),
        ne_off (by decide : 6 ≠ 1), ne_off (by decide : 6 ≠ 2), ne_off (by decide : 6 ≠ 3),
        ne_off (by decide : 6 ≠ 4), ne_off (by decide : 6 ≠ 5)]⟩⟩

/-! ### Concrete per-CTA positive witnesses -/

/-- Closed concrete rank-2 (decayed) separating per-CTA witness:
`p = 2, g = 2, m = 0, v = 4`, `lr = 1/4, wd = 1/2, beta1 = 1/2, beta2 = 3/4, eps = 4, step = 1`
(distinct `beta1 ≠ beta2`, `corr1 = 1/2 ≠ 1/4 = corr2`, `g = 2 ≠ 4 = g^2`, and distinct outputs
`M[0] = 1 ≠ 4 = V[0]`) produces `P[0] = 27/16`, `M[0] = 1`, `V[0] = 4`. -/
theorem witness_adamw_rank2 (R : RoundingModel) :
    (adamwBound 1).evalFloatThread R ⟨0, [0]⟩ 0 (singleState sepOpts 1 2 ⟨2, 0, 4⟩ 2) =
      .ok (writeCell R (singleState sepOpts 1 2 ⟨2, 0, 4⟩ 2) 0 ⟨27 / 16, 1, 4⟩) := by
  obtain ⟨hp, hg, hm, hv, hcfg⟩ := singleState_inputs sepOpts 1 2 ⟨2, 0, 4⟩ 2
  have h := adamw_eval R 1 (by decide) (singleState sepOpts 1 2 ⟨2, 0, 4⟩ 2) (by decide)
    ⟨0, by decide⟩ sepOpts 1 2 ⟨2, 0, 4⟩ 2 hp hg hm hv hcfg
  have hupd : update sepOpts 1 2 ⟨2, 0, 4⟩ 2 = ⟨27 / 16, 1, 4⟩ := by
    simp only [update, groupDecay, sepOpts]
    have hsqrt16 : Real.sqrt (16 : ℝ) = 4 := by
      rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    norm_num [hsqrt16]
  simpa [hupd] using h

/-- Closed concrete rank-1 (no-decay) separating per-CTA witness on the same input: produces
`P[0] = 31/16`, `M[0] = 1`, `V[0] = 4` (differing from rank-2 by `lr * wd * p = 1/4`). -/
theorem witness_adamw_rank1_no_decay (R : RoundingModel) :
    (adamwBound 1).evalFloatThread R ⟨0, [0]⟩ 0 (singleState sepOpts 1 1 ⟨2, 0, 4⟩ 2) =
      .ok (writeCell R (singleState sepOpts 1 1 ⟨2, 0, 4⟩ 2) 0 ⟨31 / 16, 1, 4⟩) := by
  obtain ⟨hp, hg, hm, hv, hcfg⟩ := singleState_inputs sepOpts 1 1 ⟨2, 0, 4⟩ 2
  have h := adamw_eval_no_decay R 1 (by decide) (singleState sepOpts 1 1 ⟨2, 0, 4⟩ 2)
    (by decide) ⟨0, by decide⟩ sepOpts 1 (by decide : 1 < 2) ⟨2, 0, 4⟩ 2 hp hg hm hv hcfg
  have hupd : update { sepOpts with weightDecay := 0 } 1 1 ⟨2, 0, 4⟩ 2 =
      ⟨31 / 16, 1, 4⟩ := by
    simp only [update, groupDecay, sepOpts]
    have hsqrt16 : Real.sqrt (16 : ℝ) = 4 := by
      rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    norm_num [hsqrt16]
  simpa [hupd] using h

/-! ### Concrete 2-element whole-grid witnesses (canonical `[0, 1]` and reversed `[1, 0]`) -/

private noncomputable def gridOld : Fin 2 → Cell
  | ⟨0, _⟩ => ⟨2, 0, 4⟩
  | ⟨1, _⟩ => ⟨4, 2, 0⟩

private noncomputable def gridGrad : Fin 2 → ℝ
  | ⟨0, _⟩ => 2
  | ⟨1, _⟩ => 0

private noncomputable def gridState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `P_in 0 then .of .fp32 (some 2)
      else if a = addr `P_in 1 then .of .fp32 (some 4)
      else if a = addr `G 0 then .of .fp32 (some 2)
      else if a = addr `G 1 then .of .fp32 (some 0)
      else if a = addr `M 0 then .of .fp32 (some 0)
      else if a = addr `M 1 then .of .fp32 (some 2)
      else if a = addr `V 0 then .of .fp32 (some 4)
      else if a = addr `V 1 then .of .fp32 (some 0)
      else if a = addr `Cfg 0 then .of .fp32 (some (1 / 4))
      else if a = addr `Cfg 1 then .of .fp32 (some (1 / 2))
      else if a = addr `Cfg 2 then .of .fp32 (some (1 / 2))
      else if a = addr `Cfg 3 then .of .fp32 (some (3 / 4))
      else if a = addr `Cfg 4 then .of .fp32 (some (1 / 2))
      else if a = addr `Cfg 5 then .of .fp32 (some (1 / 4))
      else if a = addr `Cfg 6 then .of .fp32 (some 4)
      else .of .fp32 (some 7) }

private theorem gridState_inputs :
    (∀ j : Fin 2, gridState.cell (addr `P_in j.val) = .of .fp32 (some (gridOld j).parameter)) ∧
    (∀ j : Fin 2, gridState.cell (addr `G j.val) = .of .fp32 (some (gridGrad j))) ∧
    (∀ j : Fin 2, gridState.cell (addr `M j.val) = .of .fp32 (some (gridOld j).first)) ∧
    (∀ j : Fin 2, gridState.cell (addr `V j.val) = .of .fp32 (some (gridOld j).second)) ∧
    CfgMatches gridState sepOpts 1 2 := by
  have hGPin : ∀ {o1 o2}, addr `G o1 ≠ addr `P_in o2 := ne_reg
  have hMPin : ∀ {o1 o2}, addr `M o1 ≠ addr `P_in o2 := ne_reg
  have hMG : ∀ {o1 o2}, addr `M o1 ≠ addr `G o2 := ne_reg
  have hVPin : ∀ {o1 o2}, addr `V o1 ≠ addr `P_in o2 := ne_reg
  have hVG : ∀ {o1 o2}, addr `V o1 ≠ addr `G o2 := ne_reg
  have hVM : ∀ {o1 o2}, addr `V o1 ≠ addr `M o2 := ne_reg
  have hCfgPin : ∀ {o1 o2}, addr `Cfg o1 ≠ addr `P_in o2 := ne_reg
  have hCfgG : ∀ {o1 o2}, addr `Cfg o1 ≠ addr `G o2 := ne_reg
  have hCfgM : ∀ {o1 o2}, addr `Cfg o1 ≠ addr `M o2 := ne_reg
  have hCfgV : ∀ {o1 o2}, addr `Cfg o1 ≠ addr `V o2 := ne_reg
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro j; fin_cases j
    · simp [gridState, gridOld]
    · simp [gridState, gridOld, ne_off (by decide : 1 ≠ 0)]
  · intro j; fin_cases j
    · simp [gridState, gridGrad, hGPin]
    · simp [gridState, gridGrad, hGPin, ne_off (by decide : 1 ≠ 0)]
  · intro j; fin_cases j
    · simp [gridState, gridOld, hMPin, hMG]
    · simp [gridState, gridOld, hMPin, hMG, ne_off (by decide : 1 ≠ 0)]
  · intro j; fin_cases j
    · simp [gridState, gridOld, hVPin, hVG, hVM]
    · simp [gridState, gridOld, hVPin, hVG, hVM, ne_off (by decide : 1 ≠ 0)]
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp [gridState, sepOpts, hCfgPin, hCfgG, hCfgM, hCfgV]
    · simp [gridState, sepOpts, groupDecay, hCfgPin, hCfgG, hCfgM, hCfgV,
        ne_off (by decide : 1 ≠ 0)]
    · simp [gridState, sepOpts, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 2 ≠ 0),
        ne_off (by decide : 2 ≠ 1)]
    · simp [gridState, sepOpts, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 3 ≠ 0),
        ne_off (by decide : 3 ≠ 1), ne_off (by decide : 3 ≠ 2)]
    · simp only [gridState, sepOpts, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 4 ≠ 0),
        ne_off (by decide : 4 ≠ 1), ne_off (by decide : 4 ≠ 2), ne_off (by decide : 4 ≠ 3),
        ↓reduceIte]
      norm_num
    · simp only [gridState, sepOpts, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 5 ≠ 0),
        ne_off (by decide : 5 ≠ 1), ne_off (by decide : 5 ≠ 2), ne_off (by decide : 5 ≠ 3),
        ne_off (by decide : 5 ≠ 4), ↓reduceIte]
      norm_num
    · simp [gridState, sepOpts, hCfgPin, hCfgG, hCfgM, hCfgV, ne_off (by decide : 6 ≠ 0),
        ne_off (by decide : 6 ≠ 1), ne_off (by decide : 6 ≠ 2), ne_off (by decide : 6 ≠ 3),
        ne_off (by decide : 6 ≠ 4), ne_off (by decide : 6 ≠ 5)]

private theorem gridStep_0 :
    tensorStep sepOpts 1 2 gridOld gridGrad ⟨0, by decide⟩ = ⟨27 / 16, 1, 4⟩ := by
  simp only [tensorStep, update, groupDecay, sepOpts, gridOld, gridGrad]
  have hsqrt16 : Real.sqrt (16 : ℝ) = 4 := by
    rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  norm_num [hsqrt16]

private theorem gridStep_1 :
    tensorStep sepOpts 1 2 gridOld gridGrad ⟨1, by decide⟩ = ⟨27 / 8, 1, 0⟩ := by
  simp only [tensorStep, update, groupDecay, sepOpts, gridOld, gridGrad]
  norm_num

/-- Closed concrete 2-element canonical whole-grid witness (`[0, 1]`):
verifies `P[0] = 27/16, P[1] = 27/8, M[0] = 1, M[1] = 1, V[0] = 4, V[1] = 0`
(separating `beta1 ≠ beta2`, `corr1 ≠ corr2`, `g ≠ g^2`, and `M ≠ V` on both lanes),
plus untouched sentinels `P[2]`, `M[2]`, `V[2]`, `P_in[0]`, `G[0]`, and `Other[0]`. -/
theorem witness_adamw_grid_2 (R : RoundingModel) :
    ∃ sFinal, runAdamWSchedule R 2 (List.finRange 2) gridState = .ok sFinal ∧
      sFinal.cell (addr `P 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (27 / 16)) ∧
      sFinal.cell (addr `P 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (27 / 8)) ∧
      sFinal.cell (addr `M 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 1) ∧
      sFinal.cell (addr `M 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 1) ∧
      sFinal.cell (addr `V 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 4) ∧
      sFinal.cell (addr `V 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      sFinal.cell (addr `P 2) = gridState.cell (addr `P 2) ∧
      sFinal.cell (addr `M 2) = gridState.cell (addr `M 2) ∧
      sFinal.cell (addr `V 2) = gridState.cell (addr `V 2) ∧
      sFinal.cell (addr `P_in 0) = gridState.cell (addr `P_in 0) ∧
      sFinal.cell (addr `G 0) = gridState.cell (addr `G 0) ∧
      sFinal.cell (addr `Other 0) = gridState.cell (addr `Other 0) := by
  obtain ⟨hp, hg, hm, hv, hcfg⟩ := gridState_inputs
  obtain ⟨sFinal, hrun, hout, hframe⟩ :=
    adamw_grid R 2 (by decide) gridState (by decide) sepOpts 1 2 gridOld gridGrad
      hp hg hm hv hcfg
  obtain ⟨hP0, hM0, hV0⟩ := hout ⟨0, by decide⟩
  obtain ⟨hP1, hM1, hV1⟩ := hout ⟨1, by decide⟩
  rw [gridStep_0] at hP0 hM0 hV0
  rw [gridStep_1] at hP1 hM1 hV1
  refine ⟨sFinal, hrun, hP0, hP1, hM0, hM1, hV0, hV1, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hframe (addr `P 2) (fun j => ⟨ne_off (by omega), ne_reg, ne_reg⟩)
  · exact hframe (addr `M 2) (fun j => ⟨ne_reg, ne_off (by omega), ne_reg⟩)
  · exact hframe (addr `V 2) (fun j => ⟨ne_reg, ne_reg, ne_off (by omega)⟩)
  · exact hframe (addr `P_in 0) (fun _ => ⟨ne_reg, ne_reg, ne_reg⟩)
  · exact hframe (addr `G 0) (fun _ => ⟨ne_reg, ne_reg, ne_reg⟩)
  · exact hframe (addr `Other 0) (fun _ => ⟨ne_reg, ne_reg, ne_reg⟩)

/-- Closed concrete 2-element reversed CTA schedule witness (`[1, 0]`): produces the exact
same outputs and frame preservation as canonical `[0, 1]`. -/
theorem witness_adamw_grid_2_reversed (R : RoundingModel) :
    ∃ sFinal, runAdamWSchedule R 2 [⟨1, by decide⟩, ⟨0, by decide⟩] gridState = .ok sFinal ∧
      sFinal.cell (addr `P 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (27 / 16)) ∧
      sFinal.cell (addr `P 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (27 / 8)) ∧
      sFinal.cell (addr `M 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 1) ∧
      sFinal.cell (addr `M 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 1) ∧
      sFinal.cell (addr `V 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 4) ∧
      sFinal.cell (addr `V 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      sFinal.cell (addr `Other 0) = gridState.cell (addr `Other 0) := by
  obtain ⟨hp, hg, hm, hv, hcfg⟩ := gridState_inputs
  have hnd : ([⟨1, by decide⟩, ⟨0, by decide⟩] : List (Fin 2)).Nodup := by decide
  have hcov : ∀ j : Fin 2, j ∈ ([⟨1, by decide⟩, ⟨0, by decide⟩] : List (Fin 2)) := by
    intro j; fin_cases j <;> simp
  obtain ⟨sFinal, hrun, hout, hframe⟩ :=
    adamw_grid_schedule R 2 (by decide) _ hnd hcov gridState (by decide) sepOpts 1 2
      gridOld gridGrad hp hg hm hv hcfg
  obtain ⟨hP0, hM0, hV0⟩ := hout ⟨0, by decide⟩
  obtain ⟨hP1, hM1, hV1⟩ := hout ⟨1, by decide⟩
  rw [gridStep_0] at hP0 hM0 hV0
  rw [gridStep_1] at hP1 hM1 hV1
  refine ⟨sFinal, hrun, hP0, hP1, hM0, hM1, hV0, hV1, ?_⟩
  exact hframe (addr `Other 0) (fun _ => ⟨ne_reg, ne_reg, ne_reg⟩)

/-! ### Concrete coupled-L2 negative witnesses (directly executing `coupledL2Bound 1`) -/

/-- **Closed concrete negative witness 1 (zero gradient, `eps = 1 > 0`):**
On `p = 2, g = 0, m = 0, v = 0, lr = 1/4, wd = 1/2, beta1 = 1/2, beta2 = 1/2, eps = 1,
step = 1, rank = 2`:
- `coupledL2Bound 1` writes `P[0] = 15/8`, `M[0] = 1/2`, `V[0] = 1/2`;
- decoupled `Spec.update` requires `P[0] = 7/4`, `M[0] = 0`, `V[0] = 0`.
Under `RoundingModel.triv` (exact reals), all three stored cells strictly fail `Spec.update`. -/
theorem witness_coupledL2_fails_spec :
    let s0 := singleState testOpts 1 2 ⟨2, 0, 0⟩ 0
    ∃ sFinal, (coupledL2Bound 1).evalFloatThread .triv ⟨0, [0]⟩ 0 s0 = .ok sFinal ∧
      sFinal.cell (addr `P 0) = .of .fp32 (some (15 / 8)) ∧
      sFinal.cell (addr `M 0) = .of .fp32 (some (1 / 2)) ∧
      sFinal.cell (addr `V 0) = .of .fp32 (some (1 / 2)) ∧
      sFinal.cell (addr `P 0) ≠
        Expr.storeCell .triv (.global 0) .fp32 .fp32
          (some (update testOpts 1 2 ⟨2, 0, 0⟩ 0).parameter) ∧
      sFinal.cell (addr `M 0) ≠
        Expr.storeCell .triv (.global 0) .fp32 .fp32
          (some (update testOpts 1 2 ⟨2, 0, 0⟩ 0).first) ∧
      sFinal.cell (addr `V 0) ≠
        Expr.storeCell .triv (.global 0) .fp32 .fp32
          (some (update testOpts 1 2 ⟨2, 0, 0⟩ 0).second) := by
  intro s0
  obtain ⟨hp, hg, hm, hv, hcfg⟩ := singleState_inputs testOpts 1 2 ⟨2, 0, 0⟩ 0
  have hl2 : coupledL2Update testOpts 1 2 ⟨2, 0, 0⟩ 0 = ⟨15 / 8, 1 / 2, 1 / 2⟩ := by
    simp only [coupledL2Update, groupDecay, testOpts]
    norm_num
  have haw : update testOpts 1 2 ⟨2, 0, 0⟩ 0 = ⟨7 / 4, 0, 0⟩ := by
    simp only [update, groupDecay, testOpts]
    norm_num
  have hsepP : RoundingModel.triv.round .fp32 (coupledL2Update testOpts 1 2 ⟨2, 0, 0⟩ 0).parameter ≠
      RoundingModel.triv.round .fp32 (update testOpts 1 2 ⟨2, 0, 0⟩ 0).parameter := by
    rw [hl2, haw]; change (15 : ℝ) / 8 ≠ 7 / 4; norm_num
  have hsepM : RoundingModel.triv.round .fp32 (coupledL2Update testOpts 1 2 ⟨2, 0, 0⟩ 0).first ≠
      RoundingModel.triv.round .fp32 (update testOpts 1 2 ⟨2, 0, 0⟩ 0).first := by
    rw [hl2, haw]; change (1 : ℝ) / 2 ≠ 0; norm_num
  have hsepV : RoundingModel.triv.round .fp32 (coupledL2Update testOpts 1 2 ⟨2, 0, 0⟩ 0).second ≠
      RoundingModel.triv.round .fp32 (update testOpts 1 2 ⟨2, 0, 0⟩ 0).second := by
    rw [hl2, haw]; change (1 : ℝ) / 2 ≠ 0; norm_num
  obtain ⟨sFinal, hrun, hneP, hneM, hneV⟩ :=
    coupledL2_eval_fails_spec .triv 1 (by decide) s0 (by decide) ⟨0, by decide⟩
      testOpts 1 2 ⟨2, 0, 0⟩ 0 hp hg hm hv hcfg hsepP hsepM hsepV
  have hdet := coupledL2_eval .triv 1 (by decide) s0 (by decide) ⟨0, by decide⟩
    testOpts 1 2 ⟨2, 0, 0⟩ 0 hp hg hm hv hcfg
  have hsEq : sFinal = writeCell .triv s0 0 ⟨15 / 8, 1 / 2, 1 / 2⟩ := by
    rw [hl2] at hdet
    exact Option.some_injective _ (by simpa [Except.toOption] using congrArg Except.toOption (hrun.symm.trans hdet))
  refine ⟨sFinal, hrun, ?_, ?_, ?_, hneP, hneM, hneV⟩
  · rw [hsEq]
    have hPV : addr `P 0 ≠ addr `V 0 := ne_reg
    have hPM : addr `P 0 ≠ addr `M 0 := ne_reg
    simp [writeCell, DistState.putCell, Function.update_of_ne hPV, Function.update_of_ne hPM,
      Expr.storeCell, RoundingModel.storeValue, RoundingModel.triv, FloatDType.storeValue,
      FloatDType.ofReal]
  · rw [hsEq]
    have hMV : addr `M 0 ≠ addr `V 0 := ne_reg
    simp [writeCell, DistState.putCell, Function.update_of_ne hMV,
      Expr.storeCell, RoundingModel.storeValue, RoundingModel.triv, FloatDType.storeValue,
      FloatDType.ofReal]
  · rw [hsEq]
    simp [writeCell, DistState.putCell,
      Expr.storeCell, RoundingModel.storeValue, RoundingModel.triv, FloatDType.storeValue,
      FloatDType.ofReal]

/-- **Closed concrete negative witness 2 (nonzero gradient `g = 1`):**
On `p = 2, g = 1, m = 0, v = 0, lr = 1/4, wd = 3/2, beta1 = 1/2, beta2 = 1/2, eps = 0,
step = 1, rank = 2`:
- `coupledL2Bound 1` writes `P[0] = 7/4`, `M[0] = 2`, `V[0] = 8`;
- decoupled `Spec.update` requires `P[0] = 1`, `M[0] = 1/2`, `V[0] = 1/2`.
All three stored cells strictly fail `Spec.update`. -/
theorem witness_coupledL2_nonzero_grad_fails_spec :
    let s0 := singleState testOptsGrad 1 2 ⟨2, 0, 0⟩ 1
    ∃ sFinal, (coupledL2Bound 1).evalFloatThread .triv ⟨0, [0]⟩ 0 s0 = .ok sFinal ∧
      sFinal.cell (addr `P 0) = .of .fp32 (some (7 / 4)) ∧
      sFinal.cell (addr `M 0) = .of .fp32 (some 2) ∧
      sFinal.cell (addr `V 0) = .of .fp32 (some 8) ∧
      sFinal.cell (addr `P 0) ≠
        Expr.storeCell .triv (.global 0) .fp32 .fp32
          (some (update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).parameter) ∧
      sFinal.cell (addr `M 0) ≠
        Expr.storeCell .triv (.global 0) .fp32 .fp32
          (some (update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).first) ∧
      sFinal.cell (addr `V 0) ≠
        Expr.storeCell .triv (.global 0) .fp32 .fp32
          (some (update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).second) := by
  intro s0
  obtain ⟨hp, hg, hm, hv, hcfg⟩ := singleState_inputs testOptsGrad 1 2 ⟨2, 0, 0⟩ 1
  have hl2 : coupledL2Update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1 = ⟨7 / 4, 2, 8⟩ := by
    simp only [coupledL2Update, groupDecay, testOptsGrad]
    have hsqrt16 : Real.sqrt (16 : ℝ) = 4 := by
      rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    norm_num [hsqrt16]
  have haw : update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1 = ⟨1, 1 / 2, 1 / 2⟩ := by
    simp only [update, groupDecay, testOptsGrad]
    norm_num
  have hsepP : RoundingModel.triv.round .fp32 (coupledL2Update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).parameter ≠
      RoundingModel.triv.round .fp32 (update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).parameter := by
    rw [hl2, haw]; change (7 : ℝ) / 4 ≠ 1; norm_num
  have hsepM : RoundingModel.triv.round .fp32 (coupledL2Update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).first ≠
      RoundingModel.triv.round .fp32 (update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).first := by
    rw [hl2, haw]; change (2 : ℝ) ≠ 1 / 2; norm_num
  have hsepV : RoundingModel.triv.round .fp32 (coupledL2Update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).second ≠
      RoundingModel.triv.round .fp32 (update testOptsGrad 1 2 ⟨2, 0, 0⟩ 1).second := by
    rw [hl2, haw]; change (8 : ℝ) ≠ 1 / 2; norm_num
  obtain ⟨sFinal, hrun, hneP, hneM, hneV⟩ :=
    coupledL2_eval_fails_spec .triv 1 (by decide) s0 (by decide) ⟨0, by decide⟩
      testOptsGrad 1 2 ⟨2, 0, 0⟩ 1 hp hg hm hv hcfg hsepP hsepM hsepV
  have hdet := coupledL2_eval .triv 1 (by decide) s0 (by decide) ⟨0, by decide⟩
    testOptsGrad 1 2 ⟨2, 0, 0⟩ 1 hp hg hm hv hcfg
  have hsEq : sFinal = writeCell .triv s0 0 ⟨7 / 4, 2, 8⟩ := by
    rw [hl2] at hdet
    exact Option.some_injective _ (by simpa [Except.toOption] using congrArg Except.toOption (hrun.symm.trans hdet))
  refine ⟨sFinal, hrun, ?_, ?_, ?_, hneP, hneM, hneV⟩
  · rw [hsEq]
    have hPV : addr `P 0 ≠ addr `V 0 := ne_reg
    have hPM : addr `P 0 ≠ addr `M 0 := ne_reg
    simp [writeCell, DistState.putCell, Function.update_of_ne hPV, Function.update_of_ne hPM,
      Expr.storeCell, RoundingModel.storeValue, RoundingModel.triv, FloatDType.storeValue,
      FloatDType.ofReal]
  · rw [hsEq]
    have hMV : addr `M 0 ≠ addr `V 0 := ne_reg
    simp [writeCell, DistState.putCell, Function.update_of_ne hMV,
      Expr.storeCell, RoundingModel.storeValue, RoundingModel.triv, FloatDType.storeValue,
      FloatDType.ofReal]
  · rw [hsEq]
    simp [writeCell, DistState.putCell,
      Expr.storeCell, RoundingModel.storeValue, RoundingModel.triv, FloatDType.storeValue,
      FloatDType.ofReal]

#axiomsClean witness_adamw_rank2
#axiomsClean witness_adamw_rank1_no_decay
#axiomsClean witness_adamw_grid_2
#axiomsClean witness_adamw_grid_2_reversed
#axiomsClean witness_coupledL2_fails_spec
#axiomsClean witness_coupledL2_nonzero_grad_fails_spec

#print_trust_assumptions witness_adamw_rank2
#print_trust_assumptions witness_adamw_rank1_no_decay
#print_trust_assumptions witness_adamw_grid_2
#print_trust_assumptions witness_adamw_grid_2_reversed
#print_trust_assumptions witness_coupledL2_fails_spec
#print_trust_assumptions witness_coupledL2_nonzero_grad_fails_spec

end VeriTile.Bench.NanoGPT.AdamW.TileLang.Tests
