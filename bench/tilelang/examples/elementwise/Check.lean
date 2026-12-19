import bench.tilelang.examples.elementwise.Correct

/-! Closed zero-binder concrete witnesses and negative controls for K-L.2 (#229):
VectorAdd, FusedSiLU, and FusedSwiglu in TileLang.

Every region-name distinctness premise is discharged in-kernel via
`VeriTile.TileLang.DSL.atomicName_toString_ne` (zero `#guard`-only premises,
zero `native_decide`, zero `sorry`, zero new axioms).

Covers:
1. Executable front-end shape/launch-bounds checks via `Program.evalExprThread`.
2. **VectorAdd**: 3-CTA reversed-schedule witness (`vector_add` + `vector_add_commuted`
   + sentinel frame), 4-element tiled shared/fragment witness with reversed `T.Parallel`
   iteration order and 2-thread assignment (`runTiledVectorAddCta`), and `vector_sub`
   negative-control witness.
3. **FusedSiLU**: 2-CTA reversed-schedule witness (`fused_silu` + 3-launch unfused
   pipeline + sentinel frame) and `fused_silu_no_residual` negative-control witness.
4. **FusedSwiglu**: 4-CTA tail-masked (`M = 4`, `N = 3`) reversed-schedule witness
   verifying active outputs `Out[0..2]`, untouched tail sentinel `Out[3] = 99`,
   untouched scratch tail `S[3] = 77`, and global sentinels `Out[4]`, `Other[0]` for
   BOTH fused and 2-launch unfused pipelines, plus `fused_swiglu_unmasked` tail-corruption
   and `swiglu_no_sigmoid` negative-control witnesses. -/
namespace VeriTile.Bench.TileLang.Examples.Elementwise.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.Elementwise

/-! ### Executable front-end shape and launch-bounds checks -/

private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩

private def fp32State : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }

private def mixedState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.region.name == (`Out).toString || a.region.name == (`S).toString then
        .of .bf16 (some 0)
      else
        .of .fp32 (some 0) }

#guard ((vectorAddBound 2).evalExprThread ⟨0, [0]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((vectorAddBound 2).evalExprThread ⟨0, [1]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((vectorAddBound 2).evalExprThread ⟨0, [2]⟩ 0 fp32State (some shapeOnly)).toOption.isNone
#guard ((vectorAddBound 2).evalExprThread ⟨0, [0]⟩ 1 fp32State (some shapeOnly)).toOption.isNone
#guard ((vectorAddCommutedBound 2).evalExprThread ⟨0, [1]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((fusedSiLUBound 2).evalExprThread ⟨0, [1]⟩ 0 mixedState (some shapeOnly)).toOption.isSome
#guard ((fusedSiLUBound 2).evalExprThread ⟨0, [2]⟩ 0 mixedState (some shapeOnly)).toOption.isNone
#guard ((fusedSwigluBound 4 3).evalExprThread ⟨0, [0]⟩ 0 mixedState (some shapeOnly)).toOption.isSome
#guard ((fusedSwigluBound 4 3).evalExprThread ⟨0, [3]⟩ 0 mixedState (some shapeOnly)).toOption.isSome
#guard ((fusedSwigluBound 4 3).evalExprThread ⟨0, [4]⟩ 0 mixedState (some shapeOnly)).toOption.isNone

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

/-! ### Family 1: VectorAdd closed witnesses -/

private def vaddXs : Fin 3 → ℝ := ![10, 1, -4]
private def vaddYs : Fin 3 → ℝ := ![5, 3, 4]

private noncomputable def vaddState : DistState :=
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

private theorem vaddState_x (j : Fin 3) :
    vaddState.cell (addr `X j.val) = .of .fp32 (some (vaddXs j)) := by
  fin_cases j
  · simp [vaddState, vaddXs]
  · simp [vaddState, vaddXs, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [vaddState, vaddXs, ne_addr_off `X (by decide : 2 ≠ 0), ne_addr_off `X (by decide : 2 ≠ 1)]

private theorem vaddState_y (j : Fin 3) :
    vaddState.cell (addr `Y j.val) = .of .fp32 (some (vaddYs j)) := by
  have hyx : ∀ k m, addr `Y k ≠ addr `X m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Y).toString ≠ (`X).toString)
  fin_cases j
  · simp [vaddState, vaddYs, hyx]
  · simp [vaddState, vaddYs, hyx, ne_addr_off `Y (by decide : 1 ≠ 0)]
  · simp [vaddState, vaddYs, hyx, ne_addr_off `Y (by decide : 2 ≠ 0), ne_addr_off `Y (by decide : 2 ≠ 1)]

/-- Closed 3-CTA reversed-schedule witness (`[2, 1, 0]`) for both `vector_add` and
`vector_add_commuted`, verifying exact outputs `[15, 4, 0]` and untouched sentinels
`Out[3] = 99` and `Other[0] = 42`. -/
theorem witness_vector_add_reversed (R : RoundingModel) :
    let rev : List (Fin 3) := [⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ s1 s2,
      runSchedule R (vectorAddBound 3) rev vaddState = .ok s1 ∧
      runSchedule R (vectorAddCommutedBound 3) rev vaddState = .ok s2 ∧
      s1.cell (addr `Out 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 15) ∧
      s1.cell (addr `Out 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 4) ∧
      s1.cell (addr `Out 2) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      s2.cell (addr `Out 0) = s1.cell (addr `Out 0) ∧
      s2.cell (addr `Out 1) = s1.cell (addr `Out 1) ∧
      s2.cell (addr `Out 2) = s1.cell (addr `Out 2) ∧
      s1.cell (addr `Out 3) = vaddState.cell (addr `Out 3) ∧
      s1.cell (addr `Other 0) = vaddState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ j : Fin 3, j ∈ rev := by intro j; fin_cases j <;> simp [rev]
  obtain ⟨s1, hr1, ho1, hf1⟩ := vector_add_grid R 3 (by decide) vaddXs vaddYs rev hnd hcov vaddState (by decide) vaddState_x vaddState_y
  obtain ⟨s2, hr2, ho2, _⟩ := vector_add_commuted_grid R 3 (by decide) vaddXs vaddYs rev hnd hcov vaddState (by decide) vaddState_x vaddState_y
  have h0 : vectorAddSpec vaddXs vaddYs 0 = 15 := by norm_num [vectorAddSpec, vaddXs, vaddYs]
  have h1 : vectorAddSpec vaddXs vaddYs 1 = 4 := by norm_num [vectorAddSpec, vaddXs, vaddYs]
  have h2 : vectorAddSpec vaddXs vaddYs 2 = 0 := by simp [vectorAddSpec, vaddXs, vaddYs]
  refine ⟨s1, s2, hr1, hr2, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [h0] using ho1 0
  · simpa [h1] using ho1 1
  · simpa [h2] using ho1 2
  · simpa using (ho2 0).trans (ho1 0).symm
  · simpa using (ho2 1).trans (ho1 1).symm
  · simpa using (ho2 2).trans (ho1 2).symm
  · exact hf1 (addr `Out 3) (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hf1 (addr `Other 0) (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))

private def tiledXs : Fin 4 → ℝ := ![1, 2, 3, 4]
private def tiledYs : Fin 4 → ℝ := ![10, 20, 30, 40]

private noncomputable def tiledState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 1)
      else if a = addr `X 1 then .of .fp32 (some 2)
      else if a = addr `X 2 then .of .fp32 (some 3)
      else if a = addr `X 3 then .of .fp32 (some 4)
      else if a = addr `Y 0 then .of .fp32 (some 10)
      else if a = addr `Y 1 then .of .fp32 (some 20)
      else if a = addr `Y 2 then .of .fp32 (some 30)
      else if a = addr `Y 3 then .of .fp32 (some 40)
      else if a = addr `Out 4 then .of .fp32 (some 99)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem tiledState_x (j : Fin 4) :
    tiledState.cell (addr `X (0 + j.val)) = .of .fp32 (some (tiledXs j)) := by
  fin_cases j
  · simp [tiledState, tiledXs]
  · simp [tiledState, tiledXs, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [tiledState, tiledXs, ne_addr_off `X (by decide : 2 ≠ 0), ne_addr_off `X (by decide : 2 ≠ 1)]
  · simp [tiledState, tiledXs, ne_addr_off `X (by decide : 3 ≠ 0), ne_addr_off `X (by decide : 3 ≠ 1),
      ne_addr_off `X (by decide : 3 ≠ 2)]

private theorem tiledState_y (j : Fin 4) :
    tiledState.cell (addr `Y (0 + j.val)) = .of .fp32 (some (tiledYs j)) := by
  have hyx : ∀ k m, addr `Y k ≠ addr `X m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Y).toString ≠ (`X).toString)
  fin_cases j
  · simp [tiledState, tiledYs, hyx]
  · simp [tiledState, tiledYs, hyx, ne_addr_off `Y (by decide : 1 ≠ 0)]
  · simp [tiledState, tiledYs, hyx, ne_addr_off `Y (by decide : 2 ≠ 0), ne_addr_off `Y (by decide : 2 ≠ 1)]
  · simp [tiledState, tiledYs, hyx, ne_addr_off `Y (by decide : 3 ≠ 0), ne_addr_off `Y (by decide : 3 ≠ 1),
      ne_addr_off `Y (by decide : 3 ≠ 2)]

/-- Closed 4-element tiled shared/fragment witness (A5.2 `copyContract` + A5.7 `Parallel`)
running `T.Parallel(4)` in reversed iteration order `[[3], [2], [1], [0]]` across 2 threads,
for both `commuted = false` and `commuted = true`. -/
theorem witness_vector_add_tiled_reversed :
    let cta : Cta := ⟨0, [0]⟩
    let assign : List Nat → Agent := fun is => .thread cta 0 (is.headD 0 % 2)
    let rev : List (List Nat) := [[3], [2], [1], [0]]
    ∃ s1 s2,
      runTiledVectorAddCta .triv Bool.false cta 0 4 assign rev tiledState = some s1 ∧
      runTiledVectorAddCta .triv Bool.true cta 0 4 assign rev tiledState = some s2 ∧
      s1.cell (addr `Out 0) = .of .fp32 (some 11) ∧
      s1.cell (addr `Out 3) = .of .fp32 (some 44) ∧
      s2.cell (addr `Out 0) = s1.cell (addr `Out 0) ∧
      s2.cell (addr `Out 3) = s1.cell (addr `Out 3) ∧
      s1.cell (addr `Out 4) = tiledState.cell (addr `Out 4) ∧
      s1.cell (addr `Other 0) = tiledState.cell (addr `Other 0) := by
  intro cta assign rev
  have hperm : rev.Perm ((List.range 4).map fun j => [j]) := by decide
  obtain ⟨s1, hr1, ho1, hf1⟩ :=
    vector_add_tiled_tile_correct Bool.false cta rfl 0 4 assign (fun _ => rfl) rev hperm tiledXs tiledYs
      tiledState tiledState_x tiledState_y
  obtain ⟨s2, hr2, ho2, _⟩ :=
    vector_add_tiled_tile_correct Bool.true cta rfl 0 4 assign (fun _ => rfl) rev hperm tiledXs tiledYs
      tiledState tiledState_x tiledState_y
  have h0 : vectorAddSpec tiledXs tiledYs 0 = 11 := by simp [vectorAddSpec, tiledXs, tiledYs]; norm_num
  have h3 : vectorAddSpec tiledXs tiledYs 3 = 44 := by simp [vectorAddSpec, tiledXs, tiledYs]; norm_num
  refine ⟨s1, s2, hr1, hr2, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [h0] using ho1 0
  · simpa [h3] using ho1 3
  · simpa using (ho2 0).trans (ho1 0).symm
  · simpa using (ho2 3).trans (ho1 3).symm
  · exact hf1 `Out 4 (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hf1 `Other 0 (fun j => ne_addr_reg 0 (0 + j.val) (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))

/-- Closed negative-control witness for VectorAdd: `vector_sub` produces `1 - 3 = -2 ≠ 4 = 1 + 3`. -/
theorem witness_vector_sub_negative :
    ∃ sBad, (vectorSubBound 3).evalFloatThread .triv ⟨0, [1]⟩ 0 vaddState = .ok sBad ∧
      sBad.cell (addr `Out 1) = .of .fp32 (some (-2)) ∧
      sBad.cell (addr `Out 1) ≠ .of .fp32 (some 4) := by
  obtain ⟨sBad, hr, hval, hne⟩ := vector_sub_disagrees_spec 3 (by decide) vaddState (by decide)
    vaddXs vaddYs ⟨1, by decide⟩ (by norm_num [vaddYs]) (vaddState_x ⟨1, by decide⟩) (vaddState_y ⟨1, by decide⟩)
  have hsub : vaddXs 1 - vaddYs 1 = -2 := by norm_num [vaddXs, vaddYs]
  have hadd : vectorAddSpec vaddXs vaddYs 1 = 4 := by norm_num [vectorAddSpec, vaddXs, vaddYs]
  exact ⟨sBad, hr, by simpa [hsub] using hval, by simpa [hadd] using hne⟩

/-! ### Family 2: FusedSiLU closed witnesses -/

private def siluXs : Fin 2 → ℝ := ![0, 1]
private def siluGs : Fin 2 → ℝ := ![2, 1]
private def siluRs : Fin 2 → ℝ := ![5, 2]

private noncomputable def siluState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 0)
      else if a = addr `X 1 then .of .fp32 (some 1)
      else if a = addr `Gate 0 then .of .fp32 (some 2)
      else if a = addr `Gate 1 then .of .fp32 (some 1)
      else if a = addr `Residual 0 then .of .fp32 (some 5)
      else if a = addr `Residual 1 then .of .fp32 (some 2)
      else if a = addr `Consts 0 then .of .fp32 (some log2e)
      else if a = addr `Out 2 then .of .bf16 (some 99)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem siluState_x (j : Fin 2) :
    siluState.cell (addr `X j.val) = .of .fp32 (some (siluXs j)) := by
  fin_cases j
  · simp [siluState, siluXs]
  · simp [siluState, siluXs, ne_addr_off `X (by decide : 1 ≠ 0)]

private theorem siluState_g (j : Fin 2) :
    siluState.cell (addr `Gate j.val) = .of .fp32 (some (siluGs j)) := by
  have hgx : ∀ k m, addr `Gate k ≠ addr `X m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Gate).toString ≠ (`X).toString)
  fin_cases j
  · simp [siluState, siluGs, hgx]
  · simp [siluState, siluGs, hgx, ne_addr_off `Gate (by decide : 1 ≠ 0)]

private theorem siluState_r (j : Fin 2) :
    siluState.cell (addr `Residual j.val) = .of .fp32 (some (siluRs j)) := by
  have hrx : ∀ k m, addr `Residual k ≠ addr `X m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Residual).toString ≠ (`X).toString)
  have hrg : ∀ k m, addr `Residual k ≠ addr `Gate m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Residual).toString ≠ (`Gate).toString)
  fin_cases j
  · simp [siluState, siluRs, hrx, hrg]
  · simp [siluState, siluRs, hrx, hrg, ne_addr_off `Residual (by decide : 1 ≠ 0)]

private theorem siluState_c0 : siluState.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
  have hcx : ∀ m, addr `Consts 0 ≠ addr `X m := fun m =>
    ne_addr_reg 0 m (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString)
  have hcg : ∀ m, addr `Consts 0 ≠ addr `Gate m := fun m =>
    ne_addr_reg 0 m (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`Gate).toString)
  have hcr : ∀ m, addr `Consts 0 ≠ addr `Residual m := fun m =>
    ne_addr_reg 0 m (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`Residual).toString)
  simp [siluState, hcx, hcg, hcr]

/-- Closed 2-CTA reversed-schedule witness for BOTH `fused_silu` AND the 3-launch unfused
pipeline `silu_gate → silu_activation → silu_residual` under `RoundingModel.triv`, verifying
exact outputs `Out[0] = 5`, `Out[1] = 2 + Real.sigmoid 1`, and untouched sentinels
`Out[2] = 99` and `Other[0] = 42`. -/
theorem witness_fused_silu_reversed :
    let rev : List (Fin 2) := [⟨1, by decide⟩, ⟨0, by decide⟩]
    let asc : List (Fin 2) := [⟨0, by decide⟩, ⟨1, by decide⟩]
    ∃ sF sU,
      runSchedule .triv (fusedSiLUBound 2) rev siluState = .ok sF ∧
      runUnfusedSiLUPipeline .triv 2 rev asc rev siluState = .ok sU ∧
      sF.cell (addr `Out 0) = .of .bf16 (some 5) ∧
      sF.cell (addr `Out 1) = .of .bf16 (some (2 + Real.sigmoid 1)) ∧
      sU.cell (addr `Out 0) = sF.cell (addr `Out 0) ∧
      sU.cell (addr `Out 1) = sF.cell (addr `Out 1) ∧
      sF.cell (addr `Out 2) = siluState.cell (addr `Out 2) ∧
      sU.cell (addr `Out 2) = siluState.cell (addr `Out 2) ∧
      sF.cell (addr `Other 0) = siluState.cell (addr `Other 0) ∧
      sU.cell (addr `Other 0) = siluState.cell (addr `Other 0) := by
  intro rev asc
  have hndRev : rev.Nodup := by decide
  have hcovRev : ∀ j : Fin 2, j ∈ rev := by intro j; fin_cases j <;> simp [rev]
  have hndAsc : asc.Nodup := by decide
  have hcovAsc : ∀ j : Fin 2, j ∈ asc := by intro j; fin_cases j <;> simp [asc]
  obtain ⟨sF, hrF, hoF, hfF⟩ := fused_silu_grid .triv 2 (by decide) siluXs siluGs siluRs rev hndRev hcovRev
    siluState (by decide) siluState_x siluState_g siluState_r siluState_c0
  obtain ⟨sU, hrU, hoU, hfU⟩ := unfused_silu_grid .triv 2 (by decide) siluXs siluGs siluRs
    rev asc rev hndRev hcovRev hndAsc hcovAsc hndRev hcovRev
    siluState (by decide) siluState_x siluState_g siluState_r siluState_c0
  have h0 : fusedSiLUSpec siluXs siluGs siluRs ⟨0, by decide⟩ = 5 := by
    norm_num [fusedSiLUSpec, siluXs, siluGs, siluRs]
  have h1 : fusedSiLUSpec siluXs siluGs siluRs ⟨1, by decide⟩ = 2 + Real.sigmoid 1 := by
    norm_num [fusedSiLUSpec, siluXs, siluGs, siluRs]
  have hF0 : sF.cell (addr `Out 0) = .of .bf16 (some 5) := by
    have := hoF ⟨0, by decide⟩; rw [h0] at this; exact this
  have hF1 : sF.cell (addr `Out 1) = .of .bf16 (some (2 + Real.sigmoid 1)) := by
    have := hoF ⟨1, by decide⟩; rw [h1] at this; exact this
  have hU0 : sU.cell (addr `Out 0) = .of .bf16 (some 5) := by
    have := hoU ⟨0, by decide⟩
    simpa [RoundingModel.triv, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
      FloatDType.ofReal, FloatDType.ofWithBot, siluXs, siluGs, siluRs] using this
  have hU1 : sU.cell (addr `Out 1) = .of .bf16 (some (2 + Real.sigmoid 1)) := by
    have := hoU ⟨1, by decide⟩
    simpa [RoundingModel.triv, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
      FloatDType.ofReal, FloatDType.ofWithBot, siluXs, siluGs, siluRs] using this
  refine ⟨sF, sU, hrF, hrU, hF0, hF1, hU0.trans hF0.symm, hU1.trans hF1.symm, ?_, ?_, ?_, ?_⟩
  · exact hfF (addr `Out 2) (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hfU (addr `Out 2)
      (fun j => ne_addr_reg 2 j.val (DSL.atomicName_toString_ne : (`Out).toString ≠ (`Z).toString))
      (fun j => ne_addr_reg 2 j.val (DSL.atomicName_toString_ne : (`Out).toString ≠ (`Silu).toString))
      (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hfF (addr `Other 0) (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))
  · exact hfU (addr `Other 0)
      (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Z).toString))
      (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Silu).toString))
      (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))

/-- Closed negative-control witness for FusedSiLU: dropping `+ residual` gives `0 ≠ 5` at `i = 0`. -/
theorem witness_fused_silu_no_residual_negative :
    ∃ sBad, (fusedSiLUNoResidualBound 2).evalFloatThread .triv ⟨0, [0]⟩ 0 siluState = .ok sBad ∧
      sBad.cell (addr `Out 0) = .of .bf16 (some 0) ∧
      sBad.cell (addr `Out 0) ≠ .of .bf16 (some 5) := by
  obtain ⟨sBad, hr, hval, hne⟩ := fused_silu_no_residual_disagrees_spec 2 (by decide) siluState (by decide)
    siluXs siluGs siluRs ⟨0, by decide⟩ (by norm_num [siluRs])
    (siluState_x ⟨0, by decide⟩) (siluState_g ⟨0, by decide⟩) (siluState_r ⟨0, by decide⟩) siluState_c0
  have hz : (siluXs 0 * siluGs 0) * Real.sigmoid (siluXs 0 * siluGs 0) = 0 := by
    norm_num [siluXs, siluGs]
  have hs : fusedSiLUSpec siluXs siluGs siluRs 0 = 5 := by
    norm_num [fusedSiLUSpec, siluXs, siluGs, siluRs]
  exact ⟨sBad, hr, by simpa [hz] using hval, by simpa [hs] using hne⟩

/-! ### Family 3: FusedSwiglu closed tail-masked witnesses (`M = 4`, `N = 3`) -/

private def swigluXs : Fin 3 → ℝ := ![0, 1, 2]
private def swigluYs : Fin 3 → ℝ := ![7, 2, -3]
private def swigluSInit : Fin 4 → ℝ := ![0, 0, 0, 77]
private def swigluOutInit : Fin 4 → ℝ := ![0, 0, 0, 99]

private noncomputable def swigluState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 0)
      else if a = addr `X 1 then .of .fp32 (some 1)
      else if a = addr `X 2 then .of .fp32 (some 2)
      else if a = addr `Y 0 then .of .fp32 (some 7)
      else if a = addr `Y 1 then .of .fp32 (some 2)
      else if a = addr `Y 2 then .of .fp32 (some (-3))
      else if a = addr `Consts 0 then .of .fp32 (some log2e)
      else if a = addr `S 3 then .of .bf16 (some 77)
      else if a = addr `Out 3 then .of .bf16 (some 99)
      else if a = addr `Out 4 then .of .bf16 (some 88)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .bf16 (some 0) }

private theorem swigluState_x (j : Fin 3) :
    swigluState.cell (addr `X j.val) = .of .fp32 (some (swigluXs j)) := by
  fin_cases j
  · simp [swigluState, swigluXs]
  · simp [swigluState, swigluXs, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [swigluState, swigluXs, ne_addr_off `X (by decide : 2 ≠ 0), ne_addr_off `X (by decide : 2 ≠ 1)]

private theorem swigluState_y (j : Fin 3) :
    swigluState.cell (addr `Y j.val) = .of .fp32 (some (swigluYs j)) := by
  have hyx : ∀ k m, addr `Y k ≠ addr `X m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Y).toString ≠ (`X).toString)
  fin_cases j
  · simp [swigluState, swigluYs, hyx]
  · simp [swigluState, swigluYs, hyx, ne_addr_off `Y (by decide : 1 ≠ 0)]
  · simp [swigluState, swigluYs, hyx, ne_addr_off `Y (by decide : 2 ≠ 0), ne_addr_off `Y (by decide : 2 ≠ 1)]

private theorem swigluState_c0 : swigluState.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
  have hcx : ∀ m, addr `Consts 0 ≠ addr `X m := fun m =>
    ne_addr_reg 0 m (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString)
  have hcy : ∀ m, addr `Consts 0 ≠ addr `Y m := fun m =>
    ne_addr_reg 0 m (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`Y).toString)
  simp [swigluState, hcx, hcy]

private theorem swigluState_s_tail (j : Fin 4) (hj : ¬ j.val < 3) :
    swigluState.cell (addr `S j.val) = .of .bf16 (some (swigluSInit j)) := by
  have h3 : j = ⟨3, by decide⟩ := Fin.ext (by have := j.isLt; dsimp; omega)
  subst h3
  have hsx : ∀ m, addr `S 3 ≠ addr `X m := fun m =>
    ne_addr_reg 3 m (DSL.atomicName_toString_ne : (`S).toString ≠ (`X).toString)
  have hsy : ∀ m, addr `S 3 ≠ addr `Y m := fun m =>
    ne_addr_reg 3 m (DSL.atomicName_toString_ne : (`S).toString ≠ (`Y).toString)
  have hsc : addr `S 3 ≠ addr `Consts 0 :=
    ne_addr_reg 3 0 (DSL.atomicName_toString_ne : (`S).toString ≠ (`Consts).toString)
  simp [swigluState, swigluSInit, hsx, hsy, hsc]

private theorem swigluState_out_tail (j : Fin 4) (hj : ¬ j.val < 3) :
    swigluState.cell (addr `Out j.val) = .of .bf16 (some (swigluOutInit j)) := by
  have h3 : j = ⟨3, by decide⟩ := Fin.ext (by have := j.isLt; dsimp; omega)
  subst h3
  have hox : ∀ m, addr `Out 3 ≠ addr `X m := fun m =>
    ne_addr_reg 3 m (DSL.atomicName_toString_ne : (`Out).toString ≠ (`X).toString)
  have hoy : ∀ m, addr `Out 3 ≠ addr `Y m := fun m =>
    ne_addr_reg 3 m (DSL.atomicName_toString_ne : (`Out).toString ≠ (`Y).toString)
  have hoc : addr `Out 3 ≠ addr `Consts 0 :=
    ne_addr_reg 3 0 (DSL.atomicName_toString_ne : (`Out).toString ≠ (`Consts).toString)
  have hos : addr `Out 3 ≠ addr `S 3 :=
    ne_addr_reg 3 3 (DSL.atomicName_toString_ne : (`Out).toString ≠ (`S).toString)
  simp [swigluState, swigluOutInit, hox, hoy, hoc, hos]

/-- Closed 4-CTA tail-masked reversed-schedule witness (`M = 4`, `N = 3`, `N` not divisible by `4`)
for BOTH `fused_swiglu` AND the 2-launch unfused pipeline `swiglu_silu_step → swiglu_mul_step`:
verifies active outputs `Out[0..2]`, untouched tail sentinel `Out[3] = 99`, untouched scratch tail
`S[3] = 77` (unfused), and untouched global sentinels `Out[4] = 88` and `Other[0] = 42`. -/
theorem witness_fused_swiglu_tail_reversed :
    let rev : List (Fin 4) := [⟨3, by decide⟩, ⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]
    let asc : List (Fin 4) := [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩]
    ∃ sF sU,
      runSchedule .triv (fusedSwigluBound 4 3) rev swigluState = .ok sF ∧
      runUnfusedSwigluPipeline .triv 4 3 rev asc swigluState = .ok sU ∧
      sF.cell (addr `Out 0) = .of .bf16 (some 0) ∧
      sF.cell (addr `Out 1) = .of .bf16 (some (Real.sigmoid 1 * 2)) ∧
      sF.cell (addr `Out 2) = .of .bf16 (some (2 * Real.sigmoid 2 * (-3))) ∧
      sF.cell (addr `Out 3) = .of .bf16 (some 99) ∧
      sU.cell (addr `Out 0) = sF.cell (addr `Out 0) ∧
      sU.cell (addr `Out 1) = sF.cell (addr `Out 1) ∧
      sU.cell (addr `Out 2) = sF.cell (addr `Out 2) ∧
      sU.cell (addr `Out 3) = .of .bf16 (some 99) ∧
      sU.cell (addr `S 3) = .of .bf16 (some 77) ∧
      sF.cell (addr `Out 4) = swigluState.cell (addr `Out 4) ∧
      sU.cell (addr `Out 4) = swigluState.cell (addr `Out 4) ∧
      sF.cell (addr `Other 0) = swigluState.cell (addr `Other 0) ∧
      sU.cell (addr `Other 0) = swigluState.cell (addr `Other 0) := by
  intro rev asc
  have hndRev : rev.Nodup := by decide
  have hcovRev : ∀ j : Fin 4, j ∈ rev := by intro j; fin_cases j <;> simp [rev]
  have hndAsc : asc.Nodup := by decide
  have hcovAsc : ∀ j : Fin 4, j ∈ asc := by intro j; fin_cases j <;> simp [asc]
  obtain ⟨sF, hrF, hoF, hfF⟩ := fused_swiglu_grid .triv 4 3 (by decide) (by decide)
    swigluXs swigluYs swigluOutInit rev hndRev hcovRev swigluState (by decide)
    swigluState_x swigluState_y swigluState_out_tail swigluState_c0
  obtain ⟨sU, hrU, hoU, hsU, hfU⟩ := unfused_swiglu_grid .triv 4 3 (by decide) (by decide)
    swigluXs swigluYs swigluSInit swigluOutInit rev asc hndRev hcovRev hndAsc hcovAsc
    swigluState (by decide) swigluState_x swigluState_y swigluState_s_tail swigluState_out_tail swigluState_c0
  have hF0 : sF.cell (addr `Out 0) = .of .bf16 (some 0) := by
    have := hoF ⟨0, by decide⟩
    simpa [swigluRoundedCell, RoundingModel.triv, Expr.storeCell, RoundingModel.storeValue,
      FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot, swigluXs, swigluYs] using this
  have hF1 : sF.cell (addr `Out 1) = .of .bf16 (some (Real.sigmoid 1 * 2)) := by
    have := hoF ⟨1, by decide⟩
    simpa [swigluRoundedCell, RoundingModel.triv, Expr.storeCell, RoundingModel.storeValue,
      FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot, swigluXs, swigluYs] using this
  have hF2 : sF.cell (addr `Out 2) = .of .bf16 (some (2 * Real.sigmoid 2 * (-3))) := by
    have := hoF ⟨2, by decide⟩
    simpa [swigluRoundedCell, RoundingModel.triv, Expr.storeCell, RoundingModel.storeValue,
      FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot, swigluXs, swigluYs] using this
  have hF3 : sF.cell (addr `Out 3) = .of .bf16 (some 99) := by
    have := hoF ⟨3, by decide⟩
    simpa [RoundingModel.triv, Expr.storeCell, RoundingModel.storeValue,
      FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot, swigluOutInit] using this
  have hU0 : sU.cell (addr `Out 0) = sF.cell (addr `Out 0) := by
    have := hoU ⟨0, by decide⟩; have := hoF ⟨0, by decide⟩; simp_all
  have hU1 : sU.cell (addr `Out 1) = sF.cell (addr `Out 1) := by
    have := hoU ⟨1, by decide⟩; have := hoF ⟨1, by decide⟩; simp_all
  have hU2 : sU.cell (addr `Out 2) = sF.cell (addr `Out 2) := by
    have := hoU ⟨2, by decide⟩; have := hoF ⟨2, by decide⟩; simp_all
  have hU3 : sU.cell (addr `Out 3) = .of .bf16 (some 99) := by
    have := hoU ⟨3, by decide⟩
    simpa [RoundingModel.triv, Expr.storeCell, RoundingModel.storeValue,
      FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot, swigluOutInit] using this
  have hUS3 : sU.cell (addr `S 3) = .of .bf16 (some 77) := by
    have := hsU ⟨3, by decide⟩ (by decide)
    simpa [RoundingModel.triv, Expr.storeCell, RoundingModel.storeValue,
      FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot, swigluSInit] using this
  refine ⟨sF, sU, hrF, hrU, hF0, hF1, hF2, hF3, hU0, hU1, hU2, hU3, hUS3, ?_, ?_, ?_, ?_⟩
  · exact hfF `Out 4 (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hfU (addr `Out 4)
      (fun j => ne_addr_reg 4 j.val (DSL.atomicName_toString_ne : (`Out).toString ≠ (`S).toString))
      (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hfF `Other 0 (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))
  · exact hfU (addr `Other 0)
      (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`S).toString))
      (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))

/-- Closed negative-control witness for FusedSwiglu: dropping the store boundary mask corrupts
tail sentinel `Out[3] = 99` by overwriting it with `0`. -/
theorem witness_fused_swiglu_unmasked_negative :
    ∃ sBad, (fusedSwigluUnmaskedBound 4 3).evalFloatThread .triv ⟨0, [3]⟩ 0 swigluState = .ok sBad ∧
      sBad.cell (addr `Out 3) = .of .bf16 (some 0) ∧
      sBad.cell (addr `Out 3) ≠ swigluState.cell (addr `Out 3) :=
  fused_swiglu_unmasked_corrupts_tail 4 3 (by decide) (by decide) swigluState (by decide)
    ⟨3, by decide⟩ (by decide) 99 (by norm_num)
    (by simpa [swigluOutInit] using swigluState_out_tail ⟨3, by decide⟩ (by decide))
    swigluState_c0

/-- Closed algebraic negative-control witness: omitting `Real.sigmoid` in SwiGLU disagrees at `(1, 2)`. -/
theorem witness_swiglu_no_sigmoid_negative :
    (1 : ℝ) * 2 ≠ (1 * Real.sigmoid 1) * 2 :=
  swiglu_no_sigmoid_disagrees_spec 1 2 (by norm_num) (by norm_num)

/-! ### Axiom and Trust Audits -/

#axiomsClean witness_vector_add_reversed
#axiomsClean witness_vector_add_tiled_reversed
#axiomsClean witness_vector_sub_negative
#axiomsClean witness_fused_silu_reversed
#axiomsClean witness_fused_silu_no_residual_negative
#axiomsClean witness_fused_swiglu_tail_reversed
#axiomsClean witness_fused_swiglu_unmasked_negative
#axiomsClean witness_swiglu_no_sigmoid_negative

#print_trust_assumptions witness_vector_add_reversed
#print_trust_assumptions witness_vector_add_tiled_reversed
#print_trust_assumptions witness_fused_silu_reversed
#print_trust_assumptions witness_fused_swiglu_tail_reversed
#print_trust_assumptions witness_fused_swiglu_unmasked_negative

end VeriTile.Bench.TileLang.Examples.Elementwise.Tests
