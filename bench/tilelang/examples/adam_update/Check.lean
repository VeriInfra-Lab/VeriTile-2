import bench.tilelang.examples.adam_update.Correct

/-! Closed zero-binder concrete witnesses and negative controls for TileLang
AdamUpdateGridLaunch (Lion update, #2585, Part A).

Covers:
1. Executable front-end shape/launch-bounds checks via `Program.evalExprThread`.
2. 4-CTA tail-masked (`M = 4`, `N = 3`) reversed-schedule witness (`[3, 2, 1, 0]`) for both
   `adam_update` and `adam_update_commuted`, exercising all three Lion sign branches:
   - Lane 0 (`update > 0`): `p = 2, grad = 1, exp_avg = 3`, `lr = 1/4, wd = 1/2, beta1 = 1/2, beta2 = 1/2`
     -> `update = 2 > 0`, `p_new = (7/8)*2 - 1/4 = 3/2`, `exp_avg_new = 2`
   - Lane 1 (`update < 0`): `p = 4, grad = -2, exp_avg = -4`
     -> `update = -3 < 0`, `p_new = (7/8)*4 + 1/4 = 15/4`, `exp_avg_new = -3`
   - Lane 2 (`update = 0`): `p = 8, grad = 2, exp_avg = -2`
     -> `update = 0`, `p_new = (7/8)*8 + 0 = 7`, `exp_avg_new = 0`
   - Tail lane 3 (`i = 3 >= N`): preserved `P[3] = 99`, `ExpAvg[3] = -55`, `POut[3] = 99`.
   - Exterior sentinels: `P[4] = 77`, `Other[0] = 42` untouched.
3. Negative-control witnesses:
   - `adam_update_wrong_sign` produces `P[0] = 2 ≠ 3/2` on lane 0 (`update > 0`).
   - `adam_update_unmasked` overwrites tail lane `P[3]` with `0 ≠ 99`. -/
namespace VeriTile.Bench.TileLang.Examples.AdamUpdate.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.AdamUpdate

private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩

private def fp32State : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }

#guard ((adamUpdateBound 4 3).evalExprThread ⟨0, [0]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((adamUpdateBound 4 3).evalExprThread ⟨0, [3]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((adamUpdateBound 4 3).evalExprThread ⟨0, [4]⟩ 0 fp32State (some shapeOnly)).toOption.isNone
#guard ((adamUpdateBound 4 3).evalExprThread ⟨0, [0]⟩ 1 fp32State (some shapeOnly)).toOption.isNone
#guard ((adamUpdateCommutedBound 4 3).evalExprThread ⟨0, [1]⟩ 0 fp32State (some shapeOnly)).toOption.isSome

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

private noncomputable def adamLr : ℝ := 1 / 4
private noncomputable def adamWd : ℝ := 1 / 2
private noncomputable def adamB1 : ℝ := 1 / 2
private noncomputable def adamB2 : ℝ := 1 / 2

private def adamPInit : Fin 4 → ℝ := ![2, 4, 8, 99]
private def adamGrads : Fin 3 → ℝ := ![1, -2, 2]
private def adamEAInit : Fin 4 → ℝ := ![3, -4, -2, -55]

private noncomputable def adamState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `Params 0 then .of .fp32 (some adamLr)
      else if a = addr `Params 1 then .of .fp32 (some adamWd)
      else if a = addr `Params 2 then .of .fp32 (some adamB1)
      else if a = addr `Params 3 then .of .fp32 (some adamB2)
      else if a = addr `P 0 then .of .fp32 (some 2)
      else if a = addr `P 1 then .of .fp32 (some 4)
      else if a = addr `P 2 then .of .fp32 (some 8)
      else if a = addr `P 3 then .of .fp32 (some 99)
      else if a = addr `Grad 0 then .of .fp32 (some 1)
      else if a = addr `Grad 1 then .of .fp32 (some (-2))
      else if a = addr `Grad 2 then .of .fp32 (some 2)
      else if a = addr `ExpAvg 0 then .of .fp32 (some 3)
      else if a = addr `ExpAvg 1 then .of .fp32 (some (-4))
      else if a = addr `ExpAvg 2 then .of .fp32 (some (-2))
      else if a = addr `ExpAvg 3 then .of .fp32 (some (-55))
      else if a = addr `P 4 then .of .fp32 (some 77)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem adamState_params :
    adamState.cell (addr `Params 0) = .of .fp32 (some adamLr) ∧
    adamState.cell (addr `Params 1) = .of .fp32 (some adamWd) ∧
    adamState.cell (addr `Params 2) = .of .fp32 (some adamB1) ∧
    adamState.cell (addr `Params 3) = .of .fp32 (some adamB2) := by
  refine ⟨by simp [adamState],
    by simp [adamState, ne_addr_off `Params (by decide : 1 ≠ 0)],
    by simp [adamState, ne_addr_off `Params (by decide : 2 ≠ 0), ne_addr_off `Params (by decide : 2 ≠ 1)],
    by simp [adamState, ne_addr_off `Params (by decide : 3 ≠ 0), ne_addr_off `Params (by decide : 3 ≠ 1),
             ne_addr_off `Params (by decide : 3 ≠ 2)]⟩

private theorem adamState_p (j : Fin 4) :
    adamState.cell (addr `P j.val) = .of .fp32 (some (adamPInit j)) := by
  have hPPar : ∀ k m, addr `P k ≠ addr `Params m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`P).toString ≠ (`Params).toString)
  fin_cases j
  · simp [adamState, adamPInit, hPPar]
  · simp [adamState, adamPInit, hPPar, ne_addr_off `P (by decide : 1 ≠ 0)]
  · simp [adamState, adamPInit, hPPar, ne_addr_off `P (by decide : 2 ≠ 0), ne_addr_off `P (by decide : 2 ≠ 1)]
  · simp [adamState, adamPInit, hPPar, ne_addr_off `P (by decide : 3 ≠ 0), ne_addr_off `P (by decide : 3 ≠ 1),
          ne_addr_off `P (by decide : 3 ≠ 2)]

private theorem adamState_grad (j : Fin 3) :
    adamState.cell (addr `Grad j.val) = .of .fp32 (some (adamGrads j)) := by
  have hGPar : ∀ k m, addr `Grad k ≠ addr `Params m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Grad).toString ≠ (`Params).toString)
  have hGP : ∀ k m, addr `Grad k ≠ addr `P m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Grad).toString ≠ (`P).toString)
  fin_cases j
  · simp [adamState, adamGrads, hGPar, hGP]
  · simp [adamState, adamGrads, hGPar, hGP, ne_addr_off `Grad (by decide : 1 ≠ 0)]
  · simp [adamState, adamGrads, hGPar, hGP, ne_addr_off `Grad (by decide : 2 ≠ 0), ne_addr_off `Grad (by decide : 2 ≠ 1)]

private theorem adamState_ea (j : Fin 4) :
    adamState.cell (addr `ExpAvg j.val) = .of .fp32 (some (adamEAInit j)) := by
  have hEPar : ∀ k m, addr `ExpAvg k ≠ addr `Params m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`ExpAvg).toString ≠ (`Params).toString)
  have hEP : ∀ k m, addr `ExpAvg k ≠ addr `P m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`ExpAvg).toString ≠ (`P).toString)
  have hEG : ∀ k m, addr `ExpAvg k ≠ addr `Grad m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`ExpAvg).toString ≠ (`Grad).toString)
  fin_cases j
  · simp [adamState, adamEAInit, hEPar, hEP, hEG]
  · simp [adamState, adamEAInit, hEPar, hEP, hEG, ne_addr_off `ExpAvg (by decide : 1 ≠ 0)]
  · simp [adamState, adamEAInit, hEPar, hEP, hEG, ne_addr_off `ExpAvg (by decide : 2 ≠ 0), ne_addr_off `ExpAvg (by decide : 2 ≠ 1)]
  · simp [adamState, adamEAInit, hEPar, hEP, hEG, ne_addr_off `ExpAvg (by decide : 3 ≠ 0), ne_addr_off `ExpAvg (by decide : 3 ≠ 1),
          ne_addr_off `ExpAvg (by decide : 3 ≠ 2)]

/-- Closed 4-CTA tail-masked (`M = 4`, `N = 3`) reversed-schedule witness (`[3, 2, 1, 0]`) for
`adam_update` and `adam_update_commuted`, covering positive/negative/zero Lion update directions,
tail preservation (`P[3] = 99`, `ExpAvg[3] = -55`), and exterior frame (`P[4] = 77`, `Other[0] = 42`). -/
theorem witness_adam_update_tail_reversed :
    let rev : List (Fin 4) := [⟨3, by decide⟩, ⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ s1 s2,
      runSchedule .triv (adamUpdateBound 4 3) rev adamState = .ok s1 ∧
      runSchedule .triv (adamUpdateCommutedBound 4 3) rev adamState = .ok s2 ∧
      s1.cell (addr `P 0) = .of .fp32 (some (3 / 2)) ∧
      s1.cell (addr `P 1) = .of .fp32 (some (15 / 4)) ∧
      s1.cell (addr `P 2) = .of .fp32 (some 7) ∧
      s1.cell (addr `P 3) = .of .fp32 (some 99) ∧
      s1.cell (addr `ExpAvg 0) = .of .fp32 (some 2) ∧
      s1.cell (addr `ExpAvg 1) = .of .fp32 (some (-3)) ∧
      s1.cell (addr `ExpAvg 2) = .of .fp32 (some 0) ∧
      s1.cell (addr `ExpAvg 3) = .of .fp32 (some (-55)) ∧
      (∀ j : Fin 4, s2.cell (addr `P j.val) = s1.cell (addr `P j.val)) ∧
      (∀ j : Fin 4, s2.cell (addr `ExpAvg j.val) = s1.cell (addr `ExpAvg j.val)) ∧
      s1.cell (addr `P 4) = adamState.cell (addr `P 4) ∧
      s1.cell (addr `Other 0) = adamState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ j : Fin 4, j ∈ rev := by intro j; fin_cases j <;> simp [rev]
  rcases adamState_params with ⟨hlr, hwd, hb1, hb2⟩
  obtain ⟨s1, hr1, hp1, hea1, _, hf1⟩ := adam_update_grid .triv 4 3 (by decide) (by decide)
    adamLr adamWd adamB1 adamB2 adamPInit adamGrads adamEAInit rev hnd hcov adamState (by decide)
    hlr hwd hb1 hb2 adamState_p adamState_grad adamState_ea
  obtain ⟨s2, hr2, hp2, hea2, _, _⟩ := adam_update_commuted_grid .triv 4 3 (by decide) (by decide)
    adamLr adamWd adamB1 adamB2 adamPInit adamGrads adamEAInit rev hnd hcov adamState (by decide)
    hlr hwd hb1 hb2 adamState_p adamState_grad adamState_ea
  have hd0 : TiledOptimizer.lionUpdateDir 3 1 adamB1 = 2 := by norm_num [TiledOptimizer.lionUpdateDir, adamB1]
  have hd1 : TiledOptimizer.lionUpdateDir (-4) (-2) adamB1 = -3 := by norm_num [TiledOptimizer.lionUpdateDir, adamB1]
  have hd2 : TiledOptimizer.lionUpdateDir (-2) 2 adamB1 = 0 := by norm_num [TiledOptimizer.lionUpdateDir, adamB1]
  have hp0 : TiledOptimizer.lionParam 2 3 1 adamLr adamWd adamB1 = 3 / 2 := by
    rw [TiledOptimizer.lionParam, hd0, Real.sign_of_pos (by norm_num : (0 : ℝ) < 2)]
    norm_num [adamLr, adamWd]
  have hp1_val : TiledOptimizer.lionParam 4 (-4) (-2) adamLr adamWd adamB1 = 15 / 4 := by
    rw [TiledOptimizer.lionParam, hd1, Real.sign_of_neg (by norm_num : (-3 : ℝ) < 0)]
    norm_num [adamLr, adamWd]
  have hp2_val : TiledOptimizer.lionParam 8 (-2) 2 adamLr adamWd adamB1 = 7 := by
    rw [TiledOptimizer.lionParam, hd2, Real.sign_zero]
    norm_num [adamLr, adamWd]
  have he0 : TiledOptimizer.lionMomentum 3 1 adamB2 = 2 := by norm_num [TiledOptimizer.lionMomentum, adamB2]
  have he1 : TiledOptimizer.lionMomentum (-4) (-2) adamB2 = -3 := by norm_num [TiledOptimizer.lionMomentum, adamB2]
  have he2 : TiledOptimizer.lionMomentum (-2) 2 adamB2 = 0 := by norm_num [TiledOptimizer.lionMomentum, adamB2]
  refine ⟨s1, s2, hr1, hr2, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [adamPInit, adamGrads, adamEAInit, hp0, Expr.storeCell, RoundingModel.triv] using hp1 0
  · simpa [adamPInit, adamGrads, adamEAInit, hp1_val, Expr.storeCell, RoundingModel.triv] using hp1 1
  · simpa [adamPInit, adamGrads, adamEAInit, hp2_val, Expr.storeCell, RoundingModel.triv] using hp1 2
  · simpa [adamPInit, Expr.storeCell, RoundingModel.triv] using hp1 3
  · simpa [adamGrads, adamEAInit, he0, Expr.storeCell, RoundingModel.triv] using hea1 0
  · simpa [adamGrads, adamEAInit, he1, Expr.storeCell, RoundingModel.triv] using hea1 1
  · simpa [adamGrads, adamEAInit, he2, Expr.storeCell, RoundingModel.triv] using hea1 2
  · simpa [adamEAInit, Expr.storeCell, RoundingModel.triv] using hea1 3
  · intro j; exact (hp2 j).trans (hp1 j).symm
  · intro j; exact (hea2 j).trans (hea1 j).symm
  · exact hf1 (addr `P 4) (fun j =>
      ⟨fun h => by have := congrArg Addr.offset h; simp [addr] at this; omega,
       ne_addr_reg 4 j.val (DSL.atomicName_toString_ne : (`P).toString ≠ (`ExpAvg).toString),
       ne_addr_reg 4 j.val (DSL.atomicName_toString_ne : (`P).toString ≠ (`POut).toString)⟩)
  · exact hf1 (addr `Other 0) (fun j =>
      ⟨ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`P).toString),
       ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`ExpAvg).toString),
       ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`POut).toString)⟩)

/-- Closed negative-control witness 1: `adam_update_wrong_sign` produces `P[0] = 2 ≠ 3/2`. -/
theorem witness_adam_update_wrong_sign_negative :
    ∃ sBad, (adamUpdateWrongSignBound 4 3).evalFloatThread .triv ⟨0, [0]⟩ 0 adamState = .ok sBad ∧
      sBad.cell (addr `P 0) = .of .fp32 (some 2) ∧
      sBad.cell (addr `P 0) ≠ .of .fp32 (some (3 / 2)) := by
  rcases adamState_params with ⟨hlr, hwd, hb1, hb2⟩
  have hd0 : TiledOptimizer.lionUpdateDir (adamEAInit 0) (adamGrads 0) adamB1 = 2 := by
    norm_num [TiledOptimizer.lionUpdateDir, adamEAInit, adamGrads, adamB1]
  obtain ⟨sBad, hr, hval, hne⟩ := adam_update_wrong_sign_disagrees_spec 4 3 (by decide) (by decide)
    adamState (by decide) adamLr adamWd adamB1 adamB2 adamPInit adamGrads adamEAInit 0
    (by decide) (by norm_num [adamLr])
    (by change TiledOptimizer.lionUpdateDir (adamEAInit 0) (adamGrads 0) adamB1 ≠ 0; rw [hd0]; norm_num)
    hlr hwd hb1 hb2 (adamState_p 0) (adamState_grad 0) (adamState_ea 0)
  have hbad : (1 - adamLr * adamWd) * adamPInit 0 + adamLr * Real.sign (TiledOptimizer.lionUpdateDir (adamEAInit 0) (adamGrads 0) adamB1) = 2 := by
    rw [hd0, Real.sign_of_pos (by norm_num : (0 : ℝ) < 2)]
    norm_num [adamLr, adamWd, adamPInit]
  have hgood : TiledOptimizer.lionParam (adamPInit 0) (adamEAInit 0) (adamGrads 0) adamLr adamWd adamB1 = 3 / 2 := by
    rw [TiledOptimizer.lionParam, hd0, Real.sign_of_pos (by norm_num : (0 : ℝ) < 2)]
    norm_num [adamLr, adamWd, adamPInit]
  exact ⟨sBad, hr, by simpa [hbad] using hval, by simpa [hgood] using hne⟩

/-- Closed negative-control witness 2: `adam_update_unmasked` overwrites tail lane `P[3]` with `0 ≠ 99`. -/
theorem witness_adam_update_unmasked_negative :
    ∃ sBad, (adamUpdateUnmaskedBound 4 3).evalFloatThread .triv ⟨0, [3]⟩ 0 adamState = .ok sBad ∧
      sBad.cell (addr `P 3) = .of .fp32 (some 0) ∧
      sBad.cell (addr `P 3) ≠ .of .fp32 (some 99) := by
  rcases adamState_params with ⟨hlr, hwd, hb1, hb2⟩
  obtain ⟨sBad, hr, hval, hne⟩ := adam_update_unmasked_corrupts_tail 4 3 (by decide) (by decide)
    adamState (by decide) adamLr adamWd adamB1 adamB2 adamPInit adamGrads adamEAInit ⟨3, by decide⟩
    (by decide) (by norm_num [adamPInit]) hlr hwd hb1 hb2
  exact ⟨sBad, hr, hval, by simpa [adamPInit] using hne⟩

#axiomsClean witness_adam_update_tail_reversed
#axiomsClean witness_adam_update_wrong_sign_negative
#axiomsClean witness_adam_update_unmasked_negative

#print_trust_assumptions witness_adam_update_tail_reversed
#print_trust_assumptions witness_adam_update_wrong_sign_negative
#print_trust_assumptions witness_adam_update_unmasked_negative

end VeriTile.Bench.TileLang.Examples.AdamUpdate.Tests
