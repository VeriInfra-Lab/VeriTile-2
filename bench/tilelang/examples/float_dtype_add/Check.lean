import bench.tilelang.examples.float_dtype_add.Correct

/-! Closed zero-binder concrete witnesses and negative control for TileLang
FloatDTypeAdd (#2585, Part A).

Covers:
1. Executable front-end shape/launch-bounds checks via `Program.evalExprThread`.
2. 3-CTA reversed-schedule witness (`[2, 1, 0]`) for both `float_add` and
   `float_add_commuted`, verifying exact FP32 outputs `[15, 4, 0]` and untouched
   exterior sentinels `Out[3] = 99` and `Other[0] = 42`.
3. Negative-control witness: `float_sub` produces `1 - 3 = -2 ≠ 4 = 1 + 3`. -/
namespace VeriTile.Bench.TileLang.Examples.FloatDTypeAdd.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.FloatDTypeAdd

private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩

private def fp32State : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }

#guard ((floatAddBound 3).evalExprThread ⟨0, [0]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((floatAddBound 3).evalExprThread ⟨0, [2]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((floatAddBound 3).evalExprThread ⟨0, [3]⟩ 0 fp32State (some shapeOnly)).toOption.isNone
#guard ((floatAddBound 3).evalExprThread ⟨0, [0]⟩ 1 fp32State (some shapeOnly)).toOption.isNone
#guard ((floatAddCommutedBound 3).evalExprThread ⟨0, [1]⟩ 0 fp32State (some shapeOnly)).toOption.isSome

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

private def faddXs : Fin 3 → ℝ := ![10, 1, -4]
private def faddYs : Fin 3 → ℝ := ![5, 3, 4]

private noncomputable def faddState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 10)
      else if a = addr `X 1 then .of .fp32 (some 1)
      else if a = addr `X 2 then .of .fp32 (some (-4))
      else if a = addr `Y 0 then .of .fp32 (some 5)
      else if a = addr `Y 1 then .of .fp32 (some 3)
      else if a = addr `Y 2 then .of .fp32 (some 4)
      else if a = addr `Out 3 then .of .fp32 (some 99)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem faddState_x (j : Fin 3) :
    faddState.cell (addr `X j.val) = .of .fp32 (some (faddXs j)) := by
  fin_cases j
  · simp [faddState, faddXs]
  · simp [faddState, faddXs, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [faddState, faddXs, ne_addr_off `X (by decide : 2 ≠ 0), ne_addr_off `X (by decide : 2 ≠ 1)]

private theorem faddState_y (j : Fin 3) :
    faddState.cell (addr `Y j.val) = .of .fp32 (some (faddYs j)) := by
  have hyx : ∀ k m, addr `Y k ≠ addr `X m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Y).toString ≠ (`X).toString)
  fin_cases j
  · simp [faddState, faddYs, hyx]
  · simp [faddState, faddYs, hyx, ne_addr_off `Y (by decide : 1 ≠ 0)]
  · simp [faddState, faddYs, hyx, ne_addr_off `Y (by decide : 2 ≠ 0), ne_addr_off `Y (by decide : 2 ≠ 1)]

/-- Closed 3-CTA reversed-schedule witness (`[2, 1, 0]`) for both `float_add` and
`float_add_commuted`: outputs `[15, 4, 0]` and untouched exterior sentinels
`Out[3] = 99` and `Other[0] = 42`. -/
theorem witness_float_add_reversed :
    let rev : List (Fin 3) := [⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ s1 s2,
      runSchedule .triv (floatAddBound 3) rev faddState = .ok s1 ∧
      runSchedule .triv (floatAddCommutedBound 3) rev faddState = .ok s2 ∧
      s1.cell (addr `Out 0) = .of .fp32 (some 15) ∧
      s1.cell (addr `Out 1) = .of .fp32 (some 4) ∧
      s1.cell (addr `Out 2) = .of .fp32 (some 0) ∧
      s2.cell (addr `Out 0) = s1.cell (addr `Out 0) ∧
      s2.cell (addr `Out 1) = s1.cell (addr `Out 1) ∧
      s2.cell (addr `Out 2) = s1.cell (addr `Out 2) ∧
      s1.cell (addr `Out 3) = faddState.cell (addr `Out 3) ∧
      s1.cell (addr `Other 0) = faddState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ j : Fin 3, j ∈ rev := by intro j; fin_cases j <;> simp [rev]
  obtain ⟨s1, hr1, ho1, hf1⟩ := float_add_grid .triv 3 (by decide) faddXs faddYs rev hnd hcov
    faddState (by decide) faddState_x faddState_y
  obtain ⟨s2, hr2, ho2, _⟩ := float_add_commuted_grid .triv 3 (by decide) faddXs faddYs rev hnd hcov
    faddState (by decide) faddState_x faddState_y
  have h0 : floatAddSpec faddXs faddYs 0 = 15 := by norm_num [floatAddSpec, faddXs, faddYs]
  have h1 : floatAddSpec faddXs faddYs 1 = 4 := by norm_num [floatAddSpec, faddXs, faddYs]
  have h2 : floatAddSpec faddXs faddYs 2 = 0 := by simp [floatAddSpec, faddXs, faddYs]
  refine ⟨s1, s2, hr1, hr2, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [h0, Expr.storeCell, RoundingModel.triv] using ho1 0
  · simpa [h1, Expr.storeCell, RoundingModel.triv] using ho1 1
  · simpa [h2, Expr.storeCell, RoundingModel.triv] using ho1 2
  · exact (ho2 0).trans (ho1 0).symm
  · exact (ho2 1).trans (ho1 1).symm
  · exact (ho2 2).trans (ho1 2).symm
  · exact hf1 `Out 3 (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hf1 `Other 0 (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))

/-- Closed negative-control witness: `float_sub` computes `1 - 3 = -2 ≠ 4 = 1 + 3`. -/
theorem witness_float_sub_negative :
    ∃ sBad, (floatSubBound 3).evalFloatThread .triv ⟨0, [1]⟩ 0 faddState = .ok sBad ∧
      sBad.cell (addr `Out 1) = .of .fp32 (some (-2)) ∧
      sBad.cell (addr `Out 1) ≠ .of .fp32 (some 4) := by
  obtain ⟨sBad, hr, hval, hne⟩ := float_sub_disagrees_spec 3 (by decide) faddState (by decide)
    faddXs faddYs ⟨1, by decide⟩ (by norm_num [faddYs])
    (faddState_x ⟨1, by decide⟩) (faddState_y ⟨1, by decide⟩)
  have hsub : faddXs 1 - faddYs 1 = -2 := by norm_num [faddXs, faddYs]
  have hadd : floatAddSpec faddXs faddYs 1 = 4 := by norm_num [floatAddSpec, faddXs, faddYs]
  exact ⟨sBad, hr, by simpa [hsub] using hval, by simpa [hadd] using hne⟩

#axiomsClean witness_float_add_reversed
#axiomsClean witness_float_sub_negative

#print_trust_assumptions witness_float_add_reversed
#print_trust_assumptions witness_float_sub_negative

end VeriTile.Bench.TileLang.Examples.FloatDTypeAdd.Tests
