import bench.nanogpt.dropout.tilelang.Correct
import bench.nanogpt.dropout.triton.Check

/-! Closed zero-binder concrete witnesses and negative controls for nanoGPT
TileLang dropout with `p > 0` (K-N.28, #225).

At concrete `seed = 2`, `p = 1/2` (`0 < p < 1`), `n = 3` (with Triton
`BLOCK_SIZE = 2`, `gridCount 3 2 = 2` programs and partial tail lane `3`, and
TileLang reversed CTA schedule `[2, 1, 0]`):
- Reuses the exact kernel-reduced Philox4x32-10 mask (`seed2_keep0 = true`,
  `seed2_keep1 = false`, `seed2_keep2 = true`, `seed2_keep3 = false`) from
  `bench/nanogpt/dropout/triton/Check.lean` (zero `native_decide`).
- Discharges all buffer region-name inequalities in-kernel via
  `VeriTile.TileLang.DSL.atomicName_toString_ne` (zero region-name hypotheses).
- Exercises:
  1. Executable front-end shape and bounds `#guard` checks for `forwardBound 3`,
     `backwardBound 3`, and `backwardShiftedBound 3 4` (including out-of-bounds
     CTA, thread, and `Mask[i + 1]` overflow on `backwardShiftedBound 3 3`).
  2. `witness_forward_grid_p_half` and `witness_backward_grid_p_half`: whole-grid
     reversed-schedule positive witnesses for arbitrary `RoundingModel R` with
     out-of-slice and exterior-region frame preservation.
  3. `witness_triton_tilelang_forward_equiv_seed2` and
     `witness_triton_tilelang_backward_equiv_seed2`: closed zero-binder
     `Triton ≡ TileLang` witnesses proving exact cell-for-cell agreement
     (`[3, 0, 1/2]` forward, `[6, 0, -3]` backward + exact derivative).
  4. `witness_backward_shifted_negative_seed2`: closed zero-binder negative
     witness executing `dropout_backward_shifted` (`Mask[i + 1]`), producing
     `[0, 8, 0]` and strictly disagreeing with `Spec.backward` and Triton on
     all three lanes (`0 ≠ 6`, `8 ≠ 0`, `0 ≠ -3`).
  5. `witness_inverted_mask_negative_seed2`: closed zero-binder negative witness
     supplying the inverted mask `[false, true, false]` to `dropout_forward`,
     producing `[0, -4, 0]` and strictly disagreeing with `Spec.forward` and
     Triton on all three lanes (`0 ≠ 3`, `-4 ≠ 0`, `0 ≠ 1/2`). -/
namespace VeriTile.Bench.NanoGPT.Dropout.TileLang.Check
open VeriTile VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.Dropout
open VeriTile.Bench.NanoGPT.Dropout.TileLang

example : forwardKernel.accepted = Bool.true := by with_unfolding_all rfl
example : backwardKernel.accepted = Bool.true := by with_unfolding_all rfl
example : backwardShiftedKernel.accepted = Bool.true := by with_unfolding_all rfl
example : forwardKernel.fastMath = some Bool.false := by with_unfolding_all rfl
example : backwardKernel.fastMath = some Bool.false := by with_unfolding_all rfl
example : backwardShiftedKernel.fastMath = some Bool.false := by with_unfolding_all rfl

-- Executable front-end shape and launch-bounds checks (not a real-number claim).
private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩

private def baseState : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }

#guard ((forwardBound 3).evalExprThread ⟨0, [0]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((forwardBound 3).evalExprThread ⟨0, [2]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((forwardBound 3).evalExprThread ⟨0, [3]⟩ 0 baseState (some shapeOnly)).toOption.isNone
#guard ((forwardBound 3).evalExprThread ⟨0, [0]⟩ 1 baseState (some shapeOnly)).toOption.isNone
#guard ((backwardBound 3).evalExprThread ⟨0, [0]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((backwardBound 3).evalExprThread ⟨0, [2]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((backwardBound 3).evalExprThread ⟨0, [3]⟩ 0 baseState (some shapeOnly)).toOption.isNone
#guard ((backwardBound 3).evalExprThread ⟨0, [0]⟩ 1 baseState (some shapeOnly)).toOption.isNone
#guard ((backwardShiftedBound 3 4).evalExprThread ⟨0, [2]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard ((backwardShiftedBound 3 3).evalExprThread ⟨0, [2]⟩ 0 baseState (some shapeOnly)).toOption.isNone

/-! ### Shared concrete `seed = 2, p = 1/2, n = 3` fixtures -/

private theorem block2_domain : Random.ArangeSizeDomain 2 :=
  ⟨by decide, by decide, 1, by decide⟩

private theorem seed2_valid : Triton.Source.seedValid (.i64 2) := by
  simp only [Triton.Source.seedValid, Triton.Source.seedType, Triton.Source.seedInt,
    Random.IntegerType.inRange]
  decide

private noncomputable def xs3 : Fin 3 → ℝ := ![(3 : ℝ) / 2, -2, (1 : ℝ) / 4]
private noncomputable def dys3 : Fin 3 → ℝ := ![3, 4, -(3 : ℝ) / 2]

private def revOrder3 : List (Fin 3) := [⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]

private theorem revOrder3_nodup : revOrder3.Nodup := by decide

private theorem revOrder3_covers (j : Fin 3) : j ∈ revOrder3 := by
  fin_cases j <;> decide

private theorem addr_ne_reg {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : r1.toString ≠ r2.toString) : addr r1 o1 ≠ addr r2 o2 := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem addr_ne_off {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : o1 ≠ o2) : addr r1 o1 ≠ addr r2 o2 := fun heq =>
  h (congrArg Addr.offset heq)

private noncomputable def tlInput3 : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some ((3 : ℝ) / 2))
      else if a = addr `X 1 then .of .fp32 (some (-2))
      else if a = addr `X 2 then .of .fp32 (some ((1 : ℝ) / 4))
      else if a = addr `DY 0 then .of .fp32 (some 3)
      else if a = addr `DY 1 then .of .fp32 (some 4)
      else if a = addr `DY 2 then .of .fp32 (some (-(3 : ℝ) / 2))
      else if a = addr `Mask 0 then .of .fp32 (some 1)
      else if a = addr `Mask 1 then .of .fp32 (some 0)
      else if a = addr `Mask 2 then .of .fp32 (some 1)
      else if a = addr `Mask 3 then .of .fp32 (some 0)
      else if a = addr `Cfg 0 then .of .fp32 (some ((1 : ℝ) / 2))
      else if a = addr `Out 3 then .of .fp32 (some 99)
      else if a = addr `DX 3 then .of .fp32 (some 99)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private noncomputable def tlInput3Inverted : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some ((3 : ℝ) / 2))
      else if a = addr `X 1 then .of .fp32 (some (-2))
      else if a = addr `X 2 then .of .fp32 (some ((1 : ℝ) / 4))
      else if a = addr `Mask 0 then .of .fp32 (some 0)
      else if a = addr `Mask 1 then .of .fp32 (some 1)
      else if a = addr `Mask 2 then .of .fp32 (some 0)
      else if a = addr `Cfg 0 then .of .fp32 (some ((1 : ℝ) / 2))
      else .of .fp32 (some 0) }

private noncomputable def tritonInput3 : BlockState :=
  let s0 : BlockState := default
  let s1 := s0.writeMem "x" 0 ((3 : ℝ) / 2)
  let s2 := s1.writeMem "x" 1 (-2)
  let s3 := s2.writeMem "x" 2 ((1 : ℝ) / 4)
  let s4 := s3.writeMem "dy" 0 3
  let s5 := s4.writeMem "dy" 1 4
  let s6 := s5.writeMem "dy" 2 (-(3 : ℝ) / 2)
  let s7 := s6.writeMem "out" 3 99
  let s8 := s7.writeMem "dx" 3 99
  s8.writeMem "other" 0 42

private theorem tritonInput3_x (i : Fin 3) :
    tritonInput3.readMemValue .real "x" i.val = some (xs3 i) := by
  fin_cases i <;>
    simp [tritonInput3, xs3, BlockState.readMemValue, BlockState.readMem, BlockState.writeMem,
      MemCell.readAs, MemCell.real, MemCell.of]

private theorem tritonInput3_dy (i : Fin 3) :
    tritonInput3.readMemValue .real "dy" i.val = some (dys3 i) := by
  fin_cases i <;>
    simp [tritonInput3, dys3, BlockState.readMemValue, BlockState.readMem, BlockState.writeMem,
      MemCell.readAs, MemCell.real, MemCell.of]

private theorem tlInput3_x (j : Fin 3) :
    tlInput3.cell (addr `X j.val) = .of .fp32 (some (xs3 j)) := by
  fin_cases j
  · simp [tlInput3, xs3]
  · simp [tlInput3, xs3, addr_ne_off (by decide : (1 : Nat) ≠ 0)]
  · simp [tlInput3, xs3, addr_ne_off (by decide : (2 : Nat) ≠ 0),
      addr_ne_off (by decide : (2 : Nat) ≠ 1)]

private theorem tlInput3_dy (j : Fin 3) :
    tlInput3.cell (addr `DY j.val) = .of .fp32 (some (dys3 j)) := by
  have hdyx : ∀ k m : Nat, addr `DY k ≠ addr `X m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  fin_cases j
  · simp [tlInput3, dys3, hdyx]
  · simp [tlInput3, dys3, hdyx, addr_ne_off (by decide : (1 : Nat) ≠ 0)]
  · simp [tlInput3, dys3, hdyx, addr_ne_off (by decide : (2 : Nat) ≠ 0),
      addr_ne_off (by decide : (2 : Nat) ≠ 1)]

private theorem tlInput3_mask (j : Fin 3) :
    tlInput3.cell (addr `Mask j.val) =
      .of .fp32 (some (maskFloat (keepMask ((1 : ℝ) / 2) 2 j.val))) := by
  have hmx : ∀ k m : Nat, addr `Mask k ≠ addr `X m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  have hmdy : ∀ k m : Nat, addr `Mask k ≠ addr `DY m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  fin_cases j
  · change tlInput3.cell (addr `Mask 0) = .of .fp32 (some (maskFloat (keepMask ((1 : ℝ) / 2) 2 0)))
    rw [Triton.Check.seed2_keep0]
    simp [tlInput3, hmx, hmdy, maskFloat]
  · change tlInput3.cell (addr `Mask 1) = .of .fp32 (some (maskFloat (keepMask ((1 : ℝ) / 2) 2 1)))
    rw [Triton.Check.seed2_keep1]
    simp [tlInput3, hmx, hmdy, addr_ne_off (by decide : (1 : Nat) ≠ 0), maskFloat]
  · change tlInput3.cell (addr `Mask 2) = .of .fp32 (some (maskFloat (keepMask ((1 : ℝ) / 2) 2 2)))
    rw [Triton.Check.seed2_keep2]
    simp [tlInput3, hmx, hmdy, addr_ne_off (by decide : (2 : Nat) ≠ 0),
      addr_ne_off (by decide : (2 : Nat) ≠ 1), maskFloat]

private theorem tlInput3_mask_shifted (j : Fin 3) :
    tlInput3.cell (addr `Mask (j.val + 1)) =
      .of .fp32 (some (maskFloat (keepMask ((1 : ℝ) / 2) 2 (j.val + 1)))) := by
  have hmx : ∀ k m : Nat, addr `Mask k ≠ addr `X m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  have hmdy : ∀ k m : Nat, addr `Mask k ≠ addr `DY m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  fin_cases j
  · change tlInput3.cell (addr `Mask 1) = .of .fp32 (some (maskFloat (keepMask ((1 : ℝ) / 2) 2 1)))
    rw [Triton.Check.seed2_keep1]
    simp [tlInput3, hmx, hmdy, addr_ne_off (by decide : (1 : Nat) ≠ 0), maskFloat]
  · change tlInput3.cell (addr `Mask 2) = .of .fp32 (some (maskFloat (keepMask ((1 : ℝ) / 2) 2 2)))
    rw [Triton.Check.seed2_keep2]
    simp [tlInput3, hmx, hmdy, addr_ne_off (by decide : (2 : Nat) ≠ 0),
      addr_ne_off (by decide : (2 : Nat) ≠ 1), maskFloat]
  · change tlInput3.cell (addr `Mask 3) = .of .fp32 (some (maskFloat (keepMask ((1 : ℝ) / 2) 2 3)))
    rw [Triton.Check.seed2_keep3]
    simp [tlInput3, hmx, hmdy, addr_ne_off (by decide : (3 : Nat) ≠ 0),
      addr_ne_off (by decide : (3 : Nat) ≠ 1), addr_ne_off (by decide : (3 : Nat) ≠ 2), maskFloat]

private theorem tlInput3_cfg :
    tlInput3.cell (addr `Cfg 0) = .of .fp32 (some ((1 : ℝ) / 2)) := by
  have hcx : ∀ k m : Nat, addr `Cfg k ≠ addr `X m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  have hcdy : ∀ k m : Nat, addr `Cfg k ≠ addr `DY m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  have hcm : ∀ k m : Nat, addr `Cfg k ≠ addr `Mask m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  simp [tlInput3, hcx, hcdy, hcm]

private theorem tlInput3Inverted_x (j : Fin 3) :
    tlInput3Inverted.cell (addr `X j.val) = .of .fp32 (some (xs3 j)) := by
  fin_cases j
  · simp [tlInput3Inverted, xs3]
  · simp [tlInput3Inverted, xs3, addr_ne_off (by decide : (1 : Nat) ≠ 0)]
  · simp [tlInput3Inverted, xs3, addr_ne_off (by decide : (2 : Nat) ≠ 0),
      addr_ne_off (by decide : (2 : Nat) ≠ 1)]

private theorem tlInput3Inverted_mask (j : Fin 3) :
    tlInput3Inverted.cell (addr `Mask j.val) =
      .of .fp32 (some (maskFloat (!(keepMask ((1 : ℝ) / 2) 2 j.val)))) := by
  have hmx : ∀ k m : Nat, addr `Mask k ≠ addr `X m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  fin_cases j
  · change tlInput3Inverted.cell (addr `Mask 0) =
      .of .fp32 (some (maskFloat (!(keepMask ((1 : ℝ) / 2) 2 0))))
    rw [Triton.Check.seed2_keep0]
    simp [tlInput3Inverted, hmx, maskFloat]
  · change tlInput3Inverted.cell (addr `Mask 1) =
      .of .fp32 (some (maskFloat (!(keepMask ((1 : ℝ) / 2) 2 1))))
    rw [Triton.Check.seed2_keep1]
    simp [tlInput3Inverted, hmx, addr_ne_off (by decide : (1 : Nat) ≠ 0), maskFloat]
  · change tlInput3Inverted.cell (addr `Mask 2) =
      .of .fp32 (some (maskFloat (!(keepMask ((1 : ℝ) / 2) 2 2))))
    rw [Triton.Check.seed2_keep2]
    simp [tlInput3Inverted, hmx, addr_ne_off (by decide : (2 : Nat) ≠ 0),
      addr_ne_off (by decide : (2 : Nat) ≠ 1), maskFloat]

private theorem tlInput3Inverted_cfg :
    tlInput3Inverted.cell (addr `Cfg 0) = .of .fp32 (some ((1 : ℝ) / 2)) := by
  have hcx : ∀ k m : Nat, addr `Cfg k ≠ addr `X m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  have hcm : ∀ k m : Nat, addr `Cfg k ≠ addr `Mask m :=
    fun _ _ => addr_ne_reg DSL.atomicName_toString_ne
  simp [tlInput3Inverted, hcx, hcm]

/-! ### Closed concrete positive witnesses (arbitrary `RoundingModel R`) -/

/-- Closed zero-binder whole-grid TileLang forward witness at `seed = 2`, `p = 1/2`,
`n = 3`, reversed CTA order `[2, 1, 0]`, arbitrary `RoundingModel R`. -/
theorem witness_forward_grid_p_half (R : RoundingModel) :
    ∃ sFinal, runForwardSchedule R 3 revOrder3 tlInput3 = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 3) ∧
      sFinal.cell (addr `Out 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      sFinal.cell (addr `Out 2) = Expr.storeCell R (.global 0) .fp32 .fp32 (some ((1 : ℝ) / 2)) ∧
      sFinal.cell (addr `Out 3) = tlInput3.cell (addr `Out 3) ∧
      sFinal.cell (addr `Other 0) = tlInput3.cell (addr `Other 0) := by
  obtain ⟨sFinal, hRun, hOut, hFrame⟩ :=
    forward_grid_philox_spec R 3 (by decide) revOrder3 revOrder3_nodup revOrder3_covers
      tlInput3 (by decide) ((1 : ℝ) / 2) 2 xs3 tlInput3_x tlInput3_mask tlInput3_cfg
  refine ⟨sFinal, hRun, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hOut ⟨0, by decide⟩
    simp only [forward, forwardCell, Triton.Check.seed2_keep0, ↓reduceIte] at h
    norm_num [xs3] at h
    exact h
  · have h := hOut ⟨1, by decide⟩
    simp only [forward, forwardCell, Triton.Check.seed2_keep1, Bool.false_eq_true, ↓reduceIte] at h
    exact h
  · have h := hOut ⟨2, by decide⟩
    simp only [forward, forwardCell, Triton.Check.seed2_keep2, ↓reduceIte] at h
    norm_num [xs3] at h
    exact h
  · exact hFrame (addr `Out 3) (fun j h => by
      have := congrArg Addr.offset h
      simp [addr] at this
      omega)
  · exact hFrame (addr `Other 0) (fun _ => addr_ne_reg DSL.atomicName_toString_ne)

/-- Closed zero-binder whole-grid TileLang backward witness at `seed = 2`, `p = 1/2`,
`n = 3`, reversed CTA order `[2, 1, 0]`, arbitrary `RoundingModel R`. -/
theorem witness_backward_grid_p_half (R : RoundingModel) :
    ∃ sFinal, runBackwardSchedule R 3 revOrder3 tlInput3 = .ok sFinal ∧
      sFinal.cell (addr `DX 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 6) ∧
      sFinal.cell (addr `DX 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      sFinal.cell (addr `DX 2) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (-3)) ∧
      sFinal.cell (addr `DX 3) = tlInput3.cell (addr `DX 3) ∧
      sFinal.cell (addr `Other 0) = tlInput3.cell (addr `Other 0) := by
  obtain ⟨sFinal, hRun, hDx, _, hFrame⟩ :=
    backward_grid_philox_spec R 3 (by decide) revOrder3 revOrder3_nodup revOrder3_covers
      tlInput3 (by decide) ((1 : ℝ) / 2) 2 xs3 dys3 tlInput3_dy tlInput3_mask tlInput3_cfg
  refine ⟨sFinal, hRun, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hDx ⟨0, by decide⟩
    simp only [backward, backwardCell, Triton.Check.seed2_keep0, ↓reduceIte] at h
    norm_num [dys3] at h
    exact h
  · have h := hDx ⟨1, by decide⟩
    simp only [backward, backwardCell, Triton.Check.seed2_keep1, Bool.false_eq_true, ↓reduceIte] at h
    exact h
  · have h := hDx ⟨2, by decide⟩
    simp only [backward, backwardCell, Triton.Check.seed2_keep2, ↓reduceIte] at h
    norm_num [dys3] at h
    exact h
  · exact hFrame (addr `DX 3) (fun j h => by
      have := congrArg Addr.offset h
      simp [addr] at this
      omega)
  · exact hFrame (addr `Other 0) (fun _ => addr_ne_reg DSL.atomicName_toString_ne)

/-! ### Closed zero-binder cross-frontend (`Triton ≡ TileLang`) witnesses -/

/-- Closed zero-binder `Triton ≡ TileLang` forward equivalence witness at
`seed = 2`, `p = 1/2`, `n = 3`, Triton `BLOCK_SIZE = 2` (2 programs with tail),
TileLang reversed CTA schedule `[2, 1, 0]`: both produce `[3, 0, 1/2]`. -/
theorem witness_triton_tilelang_forward_equiv_seed2 :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel "x" "out" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ tritonInput3 finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel "x" "out" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ tritonInput3 sFinalTr →
      ∃ sFinalTl, runForwardSchedule RoundingModel.triv 3 revOrder3 tlInput3 = .ok sFinalTl ∧
        (∀ i : Fin 3,
          sFinalTl.cell (addr `Out i.val) = .of .fp32 (sFinalTr.readMemValue .real "out" i.val)) ∧
        sFinalTl.cell (addr `Out 0) = .of .fp32 (some 3) ∧
        sFinalTl.cell (addr `Out 1) = .of .fp32 (some 0) ∧
        sFinalTl.cell (addr `Out 2) = .of .fp32 (some ((1 : ℝ) / 2)) := by
  obtain ⟨hex, hall⟩ :=
    triton_tilelang_forward_equiv_exact "x" "out" 3 2 2 block2_domain (by decide) (by decide)
      ((1 : ℝ) / 2) (.i64 2) seed2_valid xs3 tritonInput3 tritonInput3_x
      revOrder3 revOrder3_nodup revOrder3_covers tlInput3 (by decide)
      tlInput3_x tlInput3_mask tlInput3_cfg
  refine ⟨hex, fun sFinalTr hLaunch => ?_⟩
  obtain ⟨sFinalTl, hRun, hEq⟩ := hall sFinalTr hLaunch
  refine ⟨sFinalTl, hRun, fun i => (hEq i).2, ?_, ?_, ?_⟩
  · have h := (hEq ⟨0, by decide⟩).2
    rw [(hEq ⟨0, by decide⟩).1] at h
    simp only [Triton.Source.seedInt, forward, forwardCell, Triton.Check.seed2_keep0, ↓reduceIte] at h
    norm_num [xs3] at h
    exact h
  · have h := (hEq ⟨1, by decide⟩).2
    rw [(hEq ⟨1, by decide⟩).1] at h
    simp only [Triton.Source.seedInt, forward, forwardCell, Triton.Check.seed2_keep1,
      Bool.false_eq_true, ↓reduceIte] at h
    exact h
  · have h := (hEq ⟨2, by decide⟩).2
    rw [(hEq ⟨2, by decide⟩).1] at h
    simp only [Triton.Source.seedInt, forward, forwardCell, Triton.Check.seed2_keep2, ↓reduceIte] at h
    norm_num [xs3] at h
    exact h

/-- Closed zero-binder `Triton ≡ TileLang` backward equivalence witness at
`seed = 2`, `p = 1/2`, `n = 3`: both produce `[6, 0, -3]` and match the exact
partial derivative of `Spec.forwardCell`. -/
theorem witness_triton_tilelang_backward_equiv_seed2 :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ tritonInput3 finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ tritonInput3 sFinalTr →
      ∃ sFinalTl, runBackwardSchedule RoundingModel.triv 3 revOrder3 tlInput3 = .ok sFinalTl ∧
        (∀ i : Fin 3,
          sFinalTl.cell (addr `DX i.val) = .of .fp32 (sFinalTr.readMemValue .real "dx" i.val) ∧
          sFinalTl.cell (addr `DX i.val) =
            .of .fp32 (some (dys3 i * deriv (forwardCell ((1 : ℝ) / 2) 2 i.val) (xs3 i)))) ∧
        sFinalTl.cell (addr `DX 0) = .of .fp32 (some 6) ∧
        sFinalTl.cell (addr `DX 1) = .of .fp32 (some 0) ∧
        sFinalTl.cell (addr `DX 2) = .of .fp32 (some (-3)) := by
  obtain ⟨hex, hall⟩ :=
    triton_tilelang_backward_equiv_exact "dy" "dx" 3 2 2 block2_domain (by decide) (by decide)
      ((1 : ℝ) / 2) (.i64 2) seed2_valid xs3 dys3 tritonInput3 tritonInput3_dy
      revOrder3 revOrder3_nodup revOrder3_covers tlInput3 (by decide)
      tlInput3_dy tlInput3_mask tlInput3_cfg
  refine ⟨hex, fun sFinalTr hLaunch => ?_⟩
  obtain ⟨sFinalTl, hRun, hEq⟩ := hall sFinalTr hLaunch
  refine ⟨sFinalTl, hRun, fun i => ⟨(hEq i).2.1, (hEq i).2.2⟩, ?_, ?_, ?_⟩
  · have h := (hEq ⟨0, by decide⟩).2.1
    rw [(hEq ⟨0, by decide⟩).1] at h
    simp only [Triton.Source.seedInt, backward, backwardCell, Triton.Check.seed2_keep0, ↓reduceIte] at h
    norm_num [dys3] at h
    exact h
  · have h := (hEq ⟨1, by decide⟩).2.1
    rw [(hEq ⟨1, by decide⟩).1] at h
    simp only [Triton.Source.seedInt, backward, backwardCell, Triton.Check.seed2_keep1,
      Bool.false_eq_true, ↓reduceIte] at h
    exact h
  · have h := (hEq ⟨2, by decide⟩).2.1
    rw [(hEq ⟨2, by decide⟩).1] at h
    simp only [Triton.Source.seedInt, backward, backwardCell, Triton.Check.seed2_keep2, ↓reduceIte] at h
    norm_num [dys3] at h
    exact h

/-! ### Closed zero-binder negative witnesses -/

/-- Closed zero-binder negative control executing `dropout_backward_shifted`
(`Mask[i + 1]`) at `seed = 2`, `p = 1/2`, `n = 3`, `m = 4`: outputs `[0, 8, 0]`,
strictly disagreeing with `Spec.backward` and Triton `dropout_backward_kernel`
on all three lanes (`0 ≠ 6`, `8 ≠ 0`, `0 ≠ -3`) while preserving `DX[3]`. -/
theorem witness_backward_shifted_negative_seed2 :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ tritonInput3 finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ tritonInput3 sFinalTr →
      ∃ sFinalTl, runBackwardShiftedSchedule RoundingModel.triv 3 4 revOrder3 tlInput3 = .ok sFinalTl ∧
        sFinalTl.cell (addr `DX 0) = .of .fp32 (some 0) ∧
        sFinalTl.cell (addr `DX 1) = .of .fp32 (some 8) ∧
        sFinalTl.cell (addr `DX 2) = .of .fp32 (some 0) ∧
        sFinalTl.cell (addr `DX 0) ≠ .of .fp32 (sFinalTr.readMemValue .real "dx" 0) ∧
        sFinalTl.cell (addr `DX 1) ≠ .of .fp32 (sFinalTr.readMemValue .real "dx" 1) ∧
        sFinalTl.cell (addr `DX 2) ≠ .of .fp32 (sFinalTr.readMemValue .real "dx" 2) ∧
        sFinalTl.cell (addr `DX 3) = tlInput3.cell (addr `DX 3) := by
  obtain ⟨sFinalTl, hRunTl, hDxTl, hFrameTl⟩ :=
    backwardShifted_grid_schedule RoundingModel.triv 3 4 (by decide) (by decide)
      revOrder3 revOrder3_nodup revOrder3_covers tlInput3 (by decide)
      ((1 : ℝ) / 2) (keepMask ((1 : ℝ) / 2) 2) dys3 tlInput3_dy tlInput3_mask_shifted tlInput3_cfg
  have hneg0 := backwardShifted_breaks_triton_tilelang_equiv "dy" "dx" 3 4 2 2 block2_domain
    (by decide) (by decide) (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    dys3 tritonInput3 tritonInput3_dy revOrder3 revOrder3_nodup revOrder3_covers
    tlInput3 (by decide) tlInput3_dy tlInput3_mask_shifted tlInput3_cfg
    ⟨0, by decide⟩ (by norm_num [dys3])
    (by rw [Triton.Source.seedInt, Triton.Check.seed2_keep0, Triton.Check.seed2_keep1]; decide)
  have hneg1 := (backwardShifted_breaks_triton_tilelang_equiv "dy" "dx" 3 4 2 2 block2_domain
    (by decide) (by decide) (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    dys3 tritonInput3 tritonInput3_dy revOrder3 revOrder3_nodup revOrder3_covers
    tlInput3 (by decide) tlInput3_dy tlInput3_mask_shifted tlInput3_cfg
    ⟨1, by decide⟩ (by norm_num [dys3])
    (by rw [Triton.Source.seedInt, Triton.Check.seed2_keep1, Triton.Check.seed2_keep2]; decide)).2
  have hneg2 := (backwardShifted_breaks_triton_tilelang_equiv "dy" "dx" 3 4 2 2 block2_domain
    (by decide) (by decide) (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    dys3 tritonInput3 tritonInput3_dy revOrder3 revOrder3_nodup revOrder3_covers
    tlInput3 (by decide) tlInput3_dy tlInput3_mask_shifted tlInput3_cfg
    ⟨2, by decide⟩ (by norm_num [dys3])
    (by rw [Triton.Source.seedInt, Triton.Check.seed2_keep2, Triton.Check.seed2_keep3]; decide)).2
  refine ⟨hneg0.1, fun sFinalTr hLaunch => ?_⟩
  obtain ⟨s0, hr0, _, hne0⟩ := hneg0.2 sFinalTr hLaunch
  obtain ⟨s1, hr1, _, hne1⟩ := hneg1 sFinalTr hLaunch
  obtain ⟨s2, hr2, _, hne2⟩ := hneg2 sFinalTr hLaunch
  have hs0 : s0 = sFinalTl := Except.ok.inj (hr0.symm.trans hRunTl)
  have hs1 : s1 = sFinalTl := Except.ok.inj (hr1.symm.trans hRunTl)
  have hs2 : s2 = sFinalTl := Except.ok.inj (hr2.symm.trans hRunTl)
  rw [hs0] at hne0
  rw [hs1] at hne1
  rw [hs2] at hne2
  refine ⟨sFinalTl, hRunTl, ?_, ?_, ?_, hne0, hne1, hne2, ?_⟩
  · have h := hDxTl ⟨0, by decide⟩
    change sFinalTl.cell (addr `DX 0) =
      MemCell.of .fp32 (some (if keepMask ((1 : ℝ) / 2) 2 1 = Bool.true then _ else 0)) at h
    rw [Triton.Check.seed2_keep1] at h
    simpa using h
  · have h := hDxTl ⟨1, by decide⟩
    change sFinalTl.cell (addr `DX 1) =
      MemCell.of .fp32 (some (if keepMask ((1 : ℝ) / 2) 2 2 = Bool.true then dys3 ⟨1, by decide⟩ / (1 - (1 : ℝ) / 2) else 0)) at h
    rw [Triton.Check.seed2_keep2] at h
    simp only [↓reduceIte] at h
    norm_num [dys3] at h
    exact h
  · have h := hDxTl ⟨2, by decide⟩
    change sFinalTl.cell (addr `DX 2) =
      MemCell.of .fp32 (some (if keepMask ((1 : ℝ) / 2) 2 3 = Bool.true then _ else 0)) at h
    rw [Triton.Check.seed2_keep3] at h
    simpa using h
  · exact hFrameTl (addr `DX 3) (fun j h => by
      have := congrArg Addr.offset h
      simp [addr] at this
      omega)

/-- Closed zero-binder negative control passing the inverted mask `[false, true, false]`
to `dropout_forward` at `seed = 2`, `p = 1/2`, `n = 3`: outputs `[0, -4, 0]`, strictly
disagreeing with `Spec.forward` and Triton `dropout_forward_kernel` on all three lanes
(`0 ≠ 3`, `-4 ≠ 0`, `0 ≠ 1/2`). -/
theorem witness_inverted_mask_negative_seed2 :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel "x" "out" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ tritonInput3 finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel "x" "out" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ tritonInput3 sFinalTr →
      ∃ sFinalTl, runForwardSchedule RoundingModel.triv 3 revOrder3 tlInput3Inverted = .ok sFinalTl ∧
        sFinalTl.cell (addr `Out 0) = .of .fp32 (some 0) ∧
        sFinalTl.cell (addr `Out 1) = .of .fp32 (some (-4)) ∧
        sFinalTl.cell (addr `Out 2) = .of .fp32 (some 0) ∧
        sFinalTl.cell (addr `Out 0) ≠ .of .fp32 (sFinalTr.readMemValue .real "out" 0) ∧
        sFinalTl.cell (addr `Out 1) ≠ .of .fp32 (sFinalTr.readMemValue .real "out" 1) ∧
        sFinalTl.cell (addr `Out 2) ≠ .of .fp32 (sFinalTr.readMemValue .real "out" 2) := by
  obtain ⟨sFinalTl, hRunTl, hOutTl, _⟩ :=
    forward_grid_schedule RoundingModel.triv 3 (by decide) revOrder3 revOrder3_nodup revOrder3_covers
      tlInput3Inverted (by decide) ((1 : ℝ) / 2)
      (fun j => !(keepMask ((1 : ℝ) / 2) 2 j.val)) xs3
      tlInput3Inverted_x tlInput3Inverted_mask tlInput3Inverted_cfg
  have hneg0 := invertedMask_breaks_triton_tilelang_equiv "x" "out" 3 2 2 block2_domain
    (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    xs3 tritonInput3 tritonInput3_x revOrder3 revOrder3_nodup revOrder3_covers
    tlInput3Inverted (by decide) tlInput3Inverted_x tlInput3Inverted_mask tlInput3Inverted_cfg
    ⟨0, by decide⟩ (by norm_num [xs3])
  have hneg1 := (invertedMask_breaks_triton_tilelang_equiv "x" "out" 3 2 2 block2_domain
    (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    xs3 tritonInput3 tritonInput3_x revOrder3 revOrder3_nodup revOrder3_covers
    tlInput3Inverted (by decide) tlInput3Inverted_x tlInput3Inverted_mask tlInput3Inverted_cfg
    ⟨1, by decide⟩ (by norm_num [xs3])).2
  have hneg2 := (invertedMask_breaks_triton_tilelang_equiv "x" "out" 3 2 2 block2_domain
    (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    xs3 tritonInput3 tritonInput3_x revOrder3 revOrder3_nodup revOrder3_covers
    tlInput3Inverted (by decide) tlInput3Inverted_x tlInput3Inverted_mask tlInput3Inverted_cfg
    ⟨2, by decide⟩ (by norm_num [xs3])).2
  refine ⟨hneg0.1, fun sFinalTr hLaunch => ?_⟩
  obtain ⟨s0, hr0, _, hne0⟩ := hneg0.2 sFinalTr hLaunch
  obtain ⟨s1, hr1, _, hne1⟩ := hneg1 sFinalTr hLaunch
  obtain ⟨s2, hr2, _, hne2⟩ := hneg2 sFinalTr hLaunch
  have hs0 : s0 = sFinalTl := Except.ok.inj (hr0.symm.trans hRunTl)
  have hs1 : s1 = sFinalTl := Except.ok.inj (hr1.symm.trans hRunTl)
  have hs2 : s2 = sFinalTl := Except.ok.inj (hr2.symm.trans hRunTl)
  rw [hs0] at hne0
  rw [hs1] at hne1
  rw [hs2] at hne2
  refine ⟨sFinalTl, hRunTl, ?_, ?_, ?_, hne0, hne1, hne2⟩
  · have h := hOutTl ⟨0, by decide⟩
    change sFinalTl.cell (addr `Out 0) =
      MemCell.of .fp32 (some (if (!(keepMask ((1 : ℝ) / 2) 2 0)) = Bool.true then _ else 0)) at h
    rw [Triton.Check.seed2_keep0] at h
    simpa using h
  · have h := hOutTl ⟨1, by decide⟩
    change sFinalTl.cell (addr `Out 1) =
      MemCell.of .fp32 (some (if (!(keepMask ((1 : ℝ) / 2) 2 1)) = Bool.true then xs3 ⟨1, by decide⟩ / (1 - (1 : ℝ) / 2) else 0)) at h
    rw [Triton.Check.seed2_keep1] at h
    simp only [Bool.not_false, ↓reduceIte] at h
    norm_num [xs3] at h
    exact h
  · have h := hOutTl ⟨2, by decide⟩
    change sFinalTl.cell (addr `Out 2) =
      MemCell.of .fp32 (some (if (!(keepMask ((1 : ℝ) / 2) 2 2)) = Bool.true then _ else 0)) at h
    rw [Triton.Check.seed2_keep2] at h
    simpa using h

#axiomsClean witness_forward_grid_p_half
#axiomsClean witness_backward_grid_p_half
#axiomsClean witness_triton_tilelang_forward_equiv_seed2
#axiomsClean witness_triton_tilelang_backward_equiv_seed2
#axiomsClean witness_backward_shifted_negative_seed2
#axiomsClean witness_inverted_mask_negative_seed2

#print_trust_assumptions witness_forward_grid_p_half
#print_trust_assumptions witness_backward_grid_p_half
#print_trust_assumptions witness_triton_tilelang_forward_equiv_seed2
#print_trust_assumptions witness_triton_tilelang_backward_equiv_seed2
#print_trust_assumptions witness_backward_shifted_negative_seed2
#print_trust_assumptions witness_inverted_mask_negative_seed2

end VeriTile.Bench.NanoGPT.Dropout.TileLang.Check
