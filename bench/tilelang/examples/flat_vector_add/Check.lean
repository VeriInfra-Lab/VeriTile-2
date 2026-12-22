import bench.tilelang.examples.flat_vector_add.Correct

/-! Closed zero-binder concrete witnesses and negative controls for TileLang
FlatVectorAdd (#2585, Part A).

Covers:
1. Executable front-end shape/launch-bounds checks via `Program.evalExprThread`.
2. 4-CTA tail-masked (`M = 4`, `N = 3`) reversed-schedule witness (`[3, 2, 1, 0]`) for both
   `flat_vector_add` and `flat_vector_add_commuted`, verifying exact active outputs
   `[15, 4, 0]`, preserved inactive tail sentinel `Out[3] = 99`, and untouched exterior
   sentinels `Out[4] = 77` and `Other[0] = 42`.
3. Negative-control witnesses:
   - `flat_vector_add_unmasked` overwrites tail sentinel `Out[3]` with `0 ≠ 99`.
   - `flat_vector_sub` computes `1 - 3 = -2 ≠ 4 = 1 + 3` at active lane `1`. -/
namespace VeriTile.Bench.TileLang.Examples.FlatVectorAdd.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.FlatVectorAdd

private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩

private def fp32State : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }

#guard ((flatVectorAddBound 4 3).evalExprThread ⟨0, [0]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((flatVectorAddBound 4 3).evalExprThread ⟨0, [3]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((flatVectorAddBound 4 3).evalExprThread ⟨0, [4]⟩ 0 fp32State (some shapeOnly)).toOption.isNone
#guard ((flatVectorAddBound 4 3).evalExprThread ⟨0, [0]⟩ 1 fp32State (some shapeOnly)).toOption.isNone
#guard ((flatVectorAddCommutedBound 4 3).evalExprThread ⟨0, [2]⟩ 0 fp32State (some shapeOnly)).toOption.isSome

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

private def fvXs : Fin 3 → ℝ := ![10, 1, -4]
private def fvYs : Fin 3 → ℝ := ![5, 3, 4]
private def fvOutInit : Fin 4 → ℝ := ![0, 0, 0, 99]

private noncomputable def fvState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 10)
      else if a = addr `X 1 then .of .fp32 (some 1)
      else if a = addr `X 2 then .of .fp32 (some (-4))
      else if a = addr `Y 0 then .of .fp32 (some 5)
      else if a = addr `Y 1 then .of .fp32 (some 3)
      else if a = addr `Y 2 then .of .fp32 (some 4)
      else if a = addr `Out 3 then .of .fp32 (some 99)
      else if a = addr `Out 4 then .of .fp32 (some 77)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem fvState_x (j : Fin 3) :
    fvState.cell (addr `X j.val) = .of .fp32 (some (fvXs j)) := by
  fin_cases j
  · simp [fvState, fvXs]
  · simp [fvState, fvXs, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [fvState, fvXs, ne_addr_off `X (by decide : 2 ≠ 0), ne_addr_off `X (by decide : 2 ≠ 1)]

private theorem fvState_y (j : Fin 3) :
    fvState.cell (addr `Y j.val) = .of .fp32 (some (fvYs j)) := by
  have hyx : ∀ k m, addr `Y k ≠ addr `X m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Y).toString ≠ (`X).toString)
  fin_cases j
  · simp [fvState, fvYs, hyx]
  · simp [fvState, fvYs, hyx, ne_addr_off `Y (by decide : 1 ≠ 0)]
  · simp [fvState, fvYs, hyx, ne_addr_off `Y (by decide : 2 ≠ 0), ne_addr_off `Y (by decide : 2 ≠ 1)]

private theorem fvState_out_tail (j : Fin 4) (htail : ¬ j.val < 3) :
    fvState.cell (addr `Out j.val) = .of .fp32 (some (fvOutInit j)) := by
  have hox : ∀ k m, addr `Out k ≠ addr `X m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Out).toString ≠ (`X).toString)
  have hoy : ∀ k m, addr `Out k ≠ addr `Y m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Out).toString ≠ (`Y).toString)
  fin_cases j
  · exact absurd (by decide) htail
  · exact absurd (by decide) htail
  · exact absurd (by decide) htail
  · simp [fvState, fvOutInit, hox, hoy]

/-- Closed 4-CTA tail-masked (`M = 4`, `N = 3`) reversed-schedule witness (`[3, 2, 1, 0]`) for
`flat_vector_add` and `flat_vector_add_commuted`: active outputs `[15, 4, 0]`, preserved tail
`Out[3] = 99`, and untouched exterior sentinels `Out[4] = 77` and `Other[0] = 42`. -/
theorem witness_flat_vector_add_tail_reversed :
    let rev : List (Fin 4) := [⟨3, by decide⟩, ⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ s1 s2,
      runSchedule .triv (flatVectorAddBound 4 3) rev fvState = .ok s1 ∧
      runSchedule .triv (flatVectorAddCommutedBound 4 3) rev fvState = .ok s2 ∧
      s1.cell (addr `Out 0) = .of .fp32 (some 15) ∧
      s1.cell (addr `Out 1) = .of .fp32 (some 4) ∧
      s1.cell (addr `Out 2) = .of .fp32 (some 0) ∧
      s1.cell (addr `Out 3) = .of .fp32 (some 99) ∧
      s2.cell (addr `Out 0) = s1.cell (addr `Out 0) ∧
      s2.cell (addr `Out 1) = s1.cell (addr `Out 1) ∧
      s2.cell (addr `Out 2) = s1.cell (addr `Out 2) ∧
      s2.cell (addr `Out 3) = s1.cell (addr `Out 3) ∧
      s1.cell (addr `Out 4) = fvState.cell (addr `Out 4) ∧
      s1.cell (addr `Other 0) = fvState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ j : Fin 4, j ∈ rev := by intro j; fin_cases j <;> simp [rev]
  obtain ⟨s1, hr1, ho1, hf1⟩ := flat_vector_add_grid .triv 4 3 (by decide) (by decide)
    fvXs fvYs fvOutInit rev hnd hcov fvState (by decide) fvState_x fvState_y fvState_out_tail
  obtain ⟨s2, hr2, ho2, _⟩ := flat_vector_add_commuted_grid .triv 4 3 (by decide) (by decide)
    fvXs fvYs fvOutInit rev hnd hcov fvState (by decide) fvState_x fvState_y fvState_out_tail
  have h0 : flatVectorAddSpec fvXs fvYs 0 = 15 := by norm_num [flatVectorAddSpec, fvXs, fvYs]
  have h1 : flatVectorAddSpec fvXs fvYs 1 = 4 := by norm_num [flatVectorAddSpec, fvXs, fvYs]
  have h2 : flatVectorAddSpec fvXs fvYs 2 = 0 := by simp [flatVectorAddSpec, fvXs, fvYs]
  have h3 : fvOutInit 3 = 99 := by simp [fvOutInit]
  refine ⟨s1, s2, hr1, hr2, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [h0, Expr.storeCell, RoundingModel.triv] using ho1 0
  · simpa [h1, Expr.storeCell, RoundingModel.triv] using ho1 1
  · simpa [h2, Expr.storeCell, RoundingModel.triv] using ho1 2
  · simpa [h3, Expr.storeCell, RoundingModel.triv] using ho1 3
  · exact (ho2 0).trans (ho1 0).symm
  · exact (ho2 1).trans (ho1 1).symm
  · exact (ho2 2).trans (ho1 2).symm
  · exact (ho2 3).trans (ho1 3).symm
  · exact hf1 (addr `Out 4) (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hf1 (addr `Other 0) (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))

/-- Closed negative-control witness 1: `flat_vector_add_unmasked` overwrites inactive tail
lane `Out[3]` with `0 ≠ 99`. -/
theorem witness_flat_vector_add_unmasked_negative :
    ∃ sBad, (flatVectorAddUnmaskedBound 4 3).evalFloatThread .triv ⟨0, [3]⟩ 0 fvState = .ok sBad ∧
      sBad.cell (addr `Out 3) = .of .fp32 (some 0) ∧
      sBad.cell (addr `Out 3) ≠ .of .fp32 (some 99) := by
  obtain ⟨sBad, hr, hval, hne⟩ := flat_vector_add_unmasked_corrupts_tail 4 3 (by decide) (by decide)
    fvState (by decide) fvOutInit ⟨3, by decide⟩ (by decide) (by norm_num [fvOutInit])
  exact ⟨sBad, hr, hval, by simpa [fvOutInit] using hne⟩

/-- Closed negative-control witness 2: `flat_vector_sub` computes `1 - 3 = -2 ≠ 4 = 1 + 3`. -/
theorem witness_flat_vector_sub_negative :
    ∃ sBad, (flatVectorSubBound 4 3).evalFloatThread .triv ⟨0, [1]⟩ 0 fvState = .ok sBad ∧
      sBad.cell (addr `Out 1) = .of .fp32 (some (-2)) ∧
      sBad.cell (addr `Out 1) ≠ .of .fp32 (some 4) := by
  obtain ⟨sBad, hr, hval, hne⟩ := flat_vector_sub_disagrees_spec 4 3 (by decide) (by decide)
    fvState (by decide) fvXs fvYs ⟨1, by decide⟩ (by decide) (by norm_num [fvYs])
    (fvState_x ⟨1, by decide⟩) (fvState_y ⟨1, by decide⟩)
  have hsub : fvXs 1 - fvYs 1 = -2 := by norm_num [fvXs, fvYs]
  have hadd : flatVectorAddSpec fvXs fvYs 1 = 4 := by norm_num [flatVectorAddSpec, fvXs, fvYs]
  exact ⟨sBad, hr, by simpa [hsub] using hval, by simpa [hadd] using hne⟩

#axiomsClean witness_flat_vector_add_tail_reversed
#axiomsClean witness_flat_vector_add_unmasked_negative
#axiomsClean witness_flat_vector_sub_negative

#print_trust_assumptions witness_flat_vector_add_tail_reversed
#print_trust_assumptions witness_flat_vector_add_unmasked_negative
#print_trust_assumptions witness_flat_vector_sub_negative

end VeriTile.Bench.TileLang.Examples.FlatVectorAdd.Tests
