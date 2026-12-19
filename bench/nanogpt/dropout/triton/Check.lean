import bench.nanogpt.dropout.triton.Grid
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Closed zero-binder concrete witnesses and negative controls for nanoGPT
Triton dropout with `p > 0` (K-N.16, #213).

At concrete `seed = 2`, `p = 1/2` (`0 < p < 1`), `n = 3`, `BLOCK_SIZE = 2`
(`gridCount 3 2 = 2` programs, with lane `3` tail-masked in program `1`):
- `seed2_keep0` (`true`), `seed2_keep1` (`false`), `seed2_keep2` (`true`),
  `seed2_keep3` (`false`) establish the exact Philox4x32-10 keep mask via
  kernel reduction (`decide +kernel`, zero `native_decide`).
- `witness_forward_grid_p_half`: multi-program tail-masked positive witness for
  `forward_grid_cdiv` with both kept (`out[0] = 3`, `out[2] = 1/2`) and dropped
  (`out[1] = 0`) elements plus out-of-bounds tail (`out[3]`) and exterior
  (`other[0]`) frame preservation.
- `witness_backward_grid_p_half`: multi-program tail-masked positive witness for
  `backward_grid_cdiv` with kept (`dx[0] = 6`, `dx[2] = -3`) and dropped
  (`dx[1] = 0`) elements plus tail and exterior frame preservation.
- `witness_forward_backward_same_mask`: closed concrete execution of
  `forward_backward_kernel_same_mask` proving forward and backward compute the
  identical `x_keep` register tile and exact derivative.
- `witness_shifted_backward_disagrees_grid`: closed concrete negative witness
  executing `dropout_backward_shifted_kernel` (`tl.rand(seed, offsets + 1)`) at
  `seed = 2`, `p = 1/2`, proving strict disagreement with `Spec.backward` on
  all three in-bounds elements (`0 ≠ 6`, `8 ≠ 0`, `0 ≠ -3`). -/
namespace VeriTile.Bench.NanoGPT.Dropout.Triton.Check

open VeriTile VeriTile.Triton
open VeriTile.Bench.NanoGPT.Dropout
open VeriTile.Bench.NanoGPT.Dropout.Triton

private theorem block2_domain : Random.ArangeSizeDomain 2 :=
  ⟨by decide, by decide, 1, by decide⟩

private theorem seed2_valid : Source.seedValid (.i64 2) := by
  simp only [Source.seedValid, Source.seedType, Source.seedInt, Random.IntegerType.inRange]
  decide

private theorem keepMask_half_seed2 (off : Nat) :
    keepMask ((1 : ℝ) / 2) 2 off =
      decide (Random.Dyadic.uniformDyadic
        (Random.foldSign (Random.randint 2 (off : Int) .bits32 10)) > (1 / 2 : Rat)) := by
  have hcast : ((1 / 2 : Rat) : ℝ) = (1 : ℝ) / 2 := by norm_num
  rw [← hcast, keepMask_rat, keepMaskRat, Random.randRat_eq]

/-- At `seed = 2, p = 1/2`, offset 0 is kept (`randReal 2 0 > 1/2`). -/
theorem seed2_keep0 : keepMask ((1 : ℝ) / 2) 2 0 = Bool.true := by
  rw [keepMask_half_seed2]
  decide +kernel

/-- At `seed = 2, p = 1/2`, offset 1 is dropped (`randReal 2 1 ≤ 1/2`). -/
theorem seed2_keep1 : keepMask ((1 : ℝ) / 2) 2 1 = Bool.false := by
  rw [keepMask_half_seed2]
  decide +kernel

/-- At `seed = 2, p = 1/2`, offset 2 is kept (`randReal 2 2 > 1/2`). -/
theorem seed2_keep2 : keepMask ((1 : ℝ) / 2) 2 2 = Bool.true := by
  rw [keepMask_half_seed2]
  decide +kernel

/-- At `seed = 2, p = 1/2`, offset 3 is dropped (`randReal 2 3 ≤ 1/2`). -/
theorem seed2_keep3 : keepMask ((1 : ℝ) / 2) 2 3 = Bool.false := by
  rw [keepMask_half_seed2]
  decide +kernel

private noncomputable def xs3 : Fin 3 → ℝ := ![(3 : ℝ) / 2, -2, (1 : ℝ) / 4]
private noncomputable def dys3 : Fin 3 → ℝ := ![3, 4, -(3 : ℝ) / 2]

private noncomputable def gridInput : BlockState :=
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

private theorem gridInput_x (i : Fin 3) :
    gridInput.readMemValue .real "x" i.val = some (xs3 i) := by
  fin_cases i <;>
    simp [gridInput, xs3, BlockState.readMemValue, BlockState.readMem, BlockState.writeMem,
      MemCell.readAs, MemCell.real, MemCell.of]

private theorem gridInput_dy (i : Fin 3) :
    gridInput.readMemValue .real "dy" i.val = some (dys3 i) := by
  fin_cases i <;>
    simp [gridInput, dys3, BlockState.readMemValue, BlockState.readMem, BlockState.writeMem,
      MemCell.readAs, MemCell.real, MemCell.of]

/-- Closed zero-binder multi-program tail-masked positive witness for
`dropout_forward_kernel` at `p = 1/2 > 0`, `seed = 2`, `n = 3`, `BLOCK_SIZE = 2`. -/
theorem witness_forward_grid_p_half :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.forwardKernel "x" "out" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ gridInput final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.forwardKernel "x" "out" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ gridInput sFinal →
      sFinal.mem "out" 0 = MemCell.of .real (some 3) ∧
      sFinal.mem "out" 1 = MemCell.of .real (some 0) ∧
      sFinal.mem "out" 2 = MemCell.of .real (some ((1 : ℝ) / 2)) ∧
      sFinal.mem "out" 3 = gridInput.mem "out" 3 ∧
      sFinal.mem "other" 0 = gridInput.mem "other" 0 := by
  obtain ⟨hex, hall⟩ :=
    forward_grid_cdiv "x" "out" 3 2 block2_domain (by decide)
      ((1 : ℝ) / 2) (.i64 2) seed2_valid gridInput xs3 gridInput_x
  refine ⟨hex, fun sFinal hLaunch => ?_⟩
  obtain ⟨hmem, _, hframe⟩ := hall sFinal hLaunch
  refine ⟨?_, ?_, ?_, hframe "out" 3 (Or.inr (by decide)),
    hframe "other" 0 (Or.inl (by decide))⟩
  · rw [hmem ⟨0, by decide⟩]
    congr 2
    simp only [Source.seedInt, forward, forwardCell, seed2_keep0, ↓reduceIte]
    norm_num [xs3]
  · rw [hmem ⟨1, by decide⟩]
    congr 2
    simp only [Source.seedInt, forward, forwardCell, seed2_keep1, Bool.false_eq_true, ↓reduceIte]
  · rw [hmem ⟨2, by decide⟩]
    congr 2
    simp only [Source.seedInt, forward, forwardCell, seed2_keep2, ↓reduceIte]
    norm_num [xs3]

/-- Closed zero-binder multi-program tail-masked positive witness for
`dropout_backward_kernel` at `p = 1/2 > 0`, `seed = 2`, `n = 3`, `BLOCK_SIZE = 2`. -/
theorem witness_backward_grid_p_half :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.backwardKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ gridInput final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.backwardKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ gridInput sFinal →
      sFinal.mem "dx" 0 = MemCell.of .real (some 6) ∧
      sFinal.mem "dx" 1 = MemCell.of .real (some 0) ∧
      sFinal.mem "dx" 2 = MemCell.of .real (some (-3)) ∧
      sFinal.mem "dx" 3 = gridInput.mem "dx" 3 ∧
      sFinal.mem "other" 0 = gridInput.mem "other" 0 := by
  obtain ⟨hex, hall⟩ :=
    backward_grid_cdiv "dy" "dx" 3 2 block2_domain (by decide)
      ((1 : ℝ) / 2) (.i64 2) seed2_valid gridInput dys3 gridInput_dy
  refine ⟨hex, fun sFinal hLaunch => ?_⟩
  obtain ⟨hmem, _, hframe⟩ := hall sFinal hLaunch
  refine ⟨?_, ?_, ?_, hframe "dx" 3 (Or.inr (by decide)),
    hframe "other" 0 (Or.inl (by decide))⟩
  · rw [hmem ⟨0, by decide⟩]
    congr 2
    simp only [Source.seedInt, backward, backwardCell, seed2_keep0, ↓reduceIte]
    norm_num [dys3]
  · rw [hmem ⟨1, by decide⟩]
    congr 2
    simp only [Source.seedInt, backward, backwardCell, seed2_keep1, Bool.false_eq_true, ↓reduceIte]
  · rw [hmem ⟨2, by decide⟩]
    congr 2
    simp only [Source.seedInt, backward, backwardCell, seed2_keep2, ↓reduceIte]
    norm_num [dys3]

/-- Closed zero-binder witness executing both `dropout_forward_kernel` and
`dropout_backward_kernel` on block 0 (`pid = 0`), proving identical `x_keep`
register tiles and exact partial derivative agreement. -/
theorem witness_forward_backward_same_mask :
    ∃ tf tb,
      exec (Source.forwardKernel "x" "out" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        gridInput = some tf ∧
      exec (Source.backwardKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        gridInput = some tb ∧
      tf.regs .bool [2] "x_keep" = tb.regs .bool [2] "x_keep" ∧
      tb.readMemValue .real "dx" 0 =
        some (dys3 ⟨0, by decide⟩ * deriv (forwardCell ((1 : ℝ) / 2) 2 0) (xs3 ⟨0, by decide⟩)) := by
  have hpid0 : gridInput.pids 0 = 0 := rfl
  obtain ⟨tf, tb, hExF, hExB, hSame, hDeriv⟩ :=
    forward_backward_kernel_same_mask "x" "out" "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2
      block2_domain gridInput gridInput rfl xs3 dys3 seed2_valid (by simp [hpid0])
      (fun j hj => gridInput_x ⟨gridInput.pids 0 * 2 + j.val, hj⟩)
      (fun j hj => gridInput_dy ⟨gridInput.pids 0 * 2 + j.val, hj⟩)
  refine ⟨tf, tb, hExF, hExB, hSame, ?_⟩
  simpa [hpid0, Source.seedInt] using hDeriv ⟨0, by decide⟩ (by simp [hpid0])

/-- Closed zero-binder negative witness executing `dropout_backward_shifted_kernel`
(`tl.rand(seed, offsets + 1)`) at concrete `seed = 2`, `p = 1/2 > 0`, `n = 3`,
`BLOCK_SIZE = 2`, proving its output strictly disagrees with `Spec.backward` on
all three in-bounds elements (`0 ≠ 6`, `8 ≠ 0`, `0 ≠ -3`). -/
theorem witness_shifted_backward_disagrees_grid :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (Source.backwardShiftedKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ gridInput final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Source.backwardShiftedKernel "dy" "dx" 3 ((1 : ℝ) / 2) (.i64 2) 2 block2_domain).toAlgKernel
        ⟨[2]⟩ gridInput sFinal →
      sFinal.mem "dx" 0 = MemCell.of .real (some 0) ∧
      sFinal.mem "dx" 1 = MemCell.of .real (some 8) ∧
      sFinal.mem "dx" 2 = MemCell.of .real (some 0) ∧
      sFinal.readMemValue .real "dx" 0 ≠ some (backward ((1 : ℝ) / 2) 2 dys3 ⟨0, by decide⟩) ∧
      sFinal.readMemValue .real "dx" 1 ≠ some (backward ((1 : ℝ) / 2) 2 dys3 ⟨1, by decide⟩) ∧
      sFinal.readMemValue .real "dx" 2 ≠ some (backward ((1 : ℝ) / 2) 2 dys3 ⟨2, by decide⟩) ∧
      sFinal.mem "dx" 3 = gridInput.mem "dx" 3 := by
  obtain ⟨hex, hall⟩ :=
    backward_shifted_grid "dy" "dx" 3 2 2 block2_domain (by decide) (by decide)
      ((1 : ℝ) / 2) (.i64 2) seed2_valid gridInput dys3 gridInput_dy
  have hfail0 := (shifted_backward_grid_fails_spec "dy" "dx" 3 2 2 block2_domain
    (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    gridInput dys3 gridInput_dy ⟨0, by decide⟩ (by norm_num [dys3])
    (by rw [Source.seedInt, seed2_keep0, seed2_keep1]; decide)).2
  have hfail1 := (shifted_backward_grid_fails_spec "dy" "dx" 3 2 2 block2_domain
    (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    gridInput dys3 gridInput_dy ⟨1, by decide⟩ (by norm_num [dys3])
    (by rw [Source.seedInt, seed2_keep1, seed2_keep2]; decide)).2
  have hfail2 := (shifted_backward_grid_fails_spec "dy" "dx" 3 2 2 block2_domain
    (by decide) (by decide) ((1 : ℝ) / 2) (by norm_num) (.i64 2) seed2_valid
    gridInput dys3 gridInput_dy ⟨2, by decide⟩ (by norm_num [dys3])
    (by rw [Source.seedInt, seed2_keep2, seed2_keep3]; decide)).2
  refine ⟨hex, fun sFinal hLaunch => ?_⟩
  obtain ⟨hmem, _, hframe⟩ := hall sFinal hLaunch
  refine ⟨?_, ?_, ?_, hfail0 sFinal hLaunch, hfail1 sFinal hLaunch, hfail2 sFinal hLaunch,
    hframe "dx" 3 (Or.inr (by decide))⟩
  · rw [hmem ⟨0, by decide⟩]
    congr 2
    change (if keepMask ((1 : ℝ) / 2) 2 1 = Bool.true then _ else 0) = 0
    rw [seed2_keep1]
    simp
  · rw [hmem ⟨1, by decide⟩]
    congr 2
    change (if keepMask ((1 : ℝ) / 2) 2 2 = Bool.true then dys3 ⟨1, by decide⟩ / (1 - (1 : ℝ) / 2) else 0) = 8
    rw [seed2_keep2]
    simp only [↓reduceIte]
    norm_num [dys3]
  · rw [hmem ⟨2, by decide⟩]
    congr 2
    change (if keepMask ((1 : ℝ) / 2) 2 3 = Bool.true then _ else 0) = 0
    rw [seed2_keep3]
    simp

#axiomsClean seed2_keep0
#axiomsClean seed2_keep1
#axiomsClean seed2_keep2
#axiomsClean seed2_keep3
#axiomsClean witness_forward_grid_p_half
#axiomsClean witness_backward_grid_p_half
#axiomsClean witness_forward_backward_same_mask
#axiomsClean witness_shifted_backward_disagrees_grid

#print_trust_assumptions witness_forward_grid_p_half
#print_trust_assumptions witness_backward_grid_p_half
#print_trust_assumptions witness_forward_backward_same_mask
#print_trust_assumptions witness_shifted_backward_disagrees_grid

end VeriTile.Bench.NanoGPT.Dropout.Triton.Check
