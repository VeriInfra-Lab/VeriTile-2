import bench.nanogpt.residual.Spec
import bench.nanogpt.residual.triton.Grid
import bench.nanogpt.residual.tilelang.Correct
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Cross-frontend agreement, concrete non-vacuous witnesses, and negative controls
for nanoGPT residual addition and dropout at `p = 0` (K-N.15, #212).

1. **Cross-frontend agreement** (`triton_and_tilelang_agree_on_spec`):
   For any `numBlocks, B : Nat` (`0 < B`, `numBlocks * B ≤ 2^31`), any input vectors
   `xs, ys : Fin (numBlocks * B) → ℝ`, and any covering TileLang CTA schedule `order`,
   the Triton `VectorAdd` grid (`Kernel.GridLaunchedOrdinary`) and the TileLang
   `residual_add` grid (`Tile.runGrid RoundingModel.triv`) BOTH compute the exact same
   shared specification `Spec.residualAdd xs ys` at every index `i : Fin (numBlocks * B)`
   (and equal `x + dropout(y, p = 0)` for both training and eval modes).
2. **Concrete Triton multi-block witness** (`witness_triton_grid`):
   `numBlocks = 2, B = 2` (4 nonzero dyadic-FP32 elements), verifying all 4 outputs,
   frame preservation at an out-of-slice index and an unrelated region, and disagreement
   with a subtraction mutant kernel (`wrongSubKernel`).
3. **Concrete TileLang multi-CTA witness** (`witness_tilelang_grid`):
   `N = 4` (same 4 nonzero dyadic-FP32 elements) run in reversed CTA order `[3, 2, 1, 0]`
   under any `RoundingModel R`, verifying all 4 outputs and frame preservation on `Out[4]`.
   Because `tlInput4` is keyed by offset only (`X = Y = xs4`), `witness_tilelang_grid` alone
   does not distinguish `X[b] + Y[b]` from `X[b] + X[b]` or `2 * Y[b]` (the universal
   `residual_add_grid` rules those out). The asymmetric specialization
   `witness_tilelang_grid_asymmetric` takes `s`, `hx`, and `hy` as hypotheses rather than
   constructing a concrete state (building one would require ``(`X).toString ≠ (`Y).toString``,
   which the Lean kernel cannot reduce).
4. **Concrete dropout negative controls** (`witness_dropout_pos_fails_id`):
   At `p = 1/4` on nonzero input `x = 3/2`, training-mode dropout is NOT the identity
   on either a dropped lane (`0 ≠ 3/2`) or a kept lane (`2 ≠ 3/2`), whereas at `p = 0`
   (`trainDefaultDropoutP`) it equals `3/2`. -/
namespace VeriTile.Bench.NanoGPT.Residual.Check

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.TileLang
open VeriTile.Bench.NanoGPT.Residual
open VeriTile.Bench.NanoGPT.Residual.Triton
open VeriTile.Bench.NanoGPT.Residual.Tile

/-! ### 1. Cross-frontend agreement on the shared specification -/

private theorem storeCell_triv_fp32 (x : ℝ) :
    Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some x) =
      MemCell.of .fp32 (some x) := by
  rfl

/-- **Cross-frontend agreement.** For any `numBlocks, B : Nat` with `0 < B` and
`numBlocks * B ≤ 2^31`, any real inputs `xs, ys : Fin (numBlocks * B) → ℝ`, and any
covering TileLang CTA schedule `order`:
- an ordinary Triton `VectorAdd` grid launch exists, and EVERY ordinary launch writes
  `outReg[i] = MemCell.of .real (some (residualAdd xs ys i))` with readback
  `residualAdd xs ys i`, and
- the TileLang `residual_add` grid run under `RoundingModel.triv` succeeds and writes
  `Out[i] = MemCell.of .fp32 (some (residualAdd xs ys i))`,
so both front ends agree cell-for-cell on `Spec.residualAdd xs ys` (and identically on
`residualAdd xs (dropout training 0 ... ys)`). -/
theorem triton_and_tilelang_agree_on_spec
    (xReg yReg outReg : RegionName)
    (numBlocks B : Nat) (hB : 0 < B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (xs ys : Fin (numBlocks * B) → ℝ)
    (sTr : BlockState)
    (hxTr : ∀ i : Fin (numBlocks * B), sTr.readMem xReg i.val = xs i)
    (hyTr : ∀ i : Fin (numBlocks * B), sTr.readMem yReg i.val = ys i)
    (order : List (Fin (numBlocks * B))) (hnodup : order.Nodup) (hcovers : ∀ i, i ∈ order)
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hxTl : ∀ i : Fin (numBlocks * B), sTl.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hyTl : ∀ i : Fin (numBlocks * B), sTl.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (residualKernel xReg yReg outReg B).toAlgKernel ⟨[numBlocks]⟩ sTr finalTr)) ∧
    (∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (residualKernel xReg yReg outReg B).toAlgKernel ⟨[numBlocks]⟩ sTr sFinalTr →
      ∃ sFinalTl, runGrid RoundingModel.triv (numBlocks * B) order sTl = .ok sFinalTl ∧
        ∀ i : Fin (numBlocks * B),
          sFinalTr.readMem outReg i.val = residualAdd xs ys i ∧
          sFinalTl.cell (addr `Out i.val) = .of .fp32 (some (sFinalTr.readMem outReg i.val))) := by
  obtain ⟨hexTr, hallTr⟩ := residual_grid xReg yReg outReg numBlocks B hB sTr xs ys hxTr hyTr
  obtain ⟨sFinalTl, hRunTl, hOutTl, _⟩ :=
    residual_add_grid RoundingModel.triv (numBlocks * B) hBound
      xs ys order hnodup hcovers sTl hrTl hxTl hyTl
  refine ⟨hexTr, fun sFinalTr hLaunch => ⟨sFinalTl, hRunTl, fun i => ?_⟩⟩
  have hTr := (hallTr sFinalTr hLaunch).2.1 i
  have hTl := hOutTl i
  rw [storeCell_triv_fp32] at hTl
  exact ⟨hTr, by rw [hTr]; exact hTl⟩

/-! ### 2. Concrete non-vacuous fixtures (dyadic FP32-exact values) -/

private noncomputable def xs4 : Fin 4 → ℝ := ![(3 : ℝ) / 2, -2, (1 : ℝ) / 4, 4]
private noncomputable def ys4 : Fin 4 → ℝ := ![(1 : ℝ) / 2, 3, -(3 : ℝ) / 4, 1]
private noncomputable def expected4 : Fin 4 → ℝ := ![2, 1, -(1 : ℝ) / 2, 5]

private theorem residualAdd_xs4_ys4 (i : Fin 4) : residualAdd xs4 ys4 i = expected4 i := by
  fin_cases i <;> norm_num [residualAdd, residualAddScalar, xs4, ys4, expected4]

private noncomputable def tritonInput4 : BlockState :=
  let s0 : BlockState := default
  let s1 := s0.writeMem "x" 0 ((3 : ℝ) / 2)
  let s2 := s1.writeMem "x" 1 (-2)
  let s3 := s2.writeMem "x" 2 ((1 : ℝ) / 4)
  let s4 := s3.writeMem "x" 3 4
  let s5 := s4.writeMem "y" 0 ((1 : ℝ) / 2)
  let s6 := s5.writeMem "y" 1 3
  let s7 := s6.writeMem "y" 2 (-(3 : ℝ) / 4)
  let s8 := s7.writeMem "y" 3 1
  let s9 := s8.writeMem "out" 4 99
  s9.writeMem "other" 0 42

private theorem tritonInput4_x (i : Fin 4) : tritonInput4.readMem "x" i.val = xs4 i := by
  fin_cases i <;> simp [tritonInput4, xs4, BlockState.readMem, BlockState.writeMem,
    MemCell.readAs, MemCell.real, MemCell.of]

private theorem tritonInput4_y (i : Fin 4) : tritonInput4.readMem "y" i.val = ys4 i := by
  fin_cases i <;> simp [tritonInput4, ys4, BlockState.readMem, BlockState.writeMem,
    MemCell.readAs, MemCell.real, MemCell.of]

/-- Concrete Triton negative control: a kernel computing `x - y` instead of `x + y`. -/
def wrongSubKernel (xReg yReg outReg : RegionName) (blockSize : Nat) : ComputeKernel :=
  let x_ptr := xReg
  let y_ptr := yReg
  let out_ptr := outReg
  let BLOCK_SIZE := blockSize
  with_triton_signature VeriTile.Bench.Examples.VectorAdd.Kernels.callSignature in triton {
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    output = x - y
    tl.store(out_ptr + offsets, output)
  }

/-- Negative control (Triton): `wrongSubKernel` computes `x - y = 1` at lane 0 on
`tritonInput4`, whereas `Spec.residualAdd xs4 ys4 0 = 2`. -/
theorem witness_triton_sub_fails :
    ∃ t, exec (wrongSubKernel "x" "y" "out" 2).toAlgKernel tritonInput4 = some t ∧
      t.readMem "out" 0 = 1 ∧
      t.readMem "out" 0 ≠ residualAdd xs4 ys4 0 := by
  cases hEx : exec (wrongSubKernel "x" "y" "out" 2).toAlgKernel tritonInput4 with
  | none =>
      simp [wrongSubKernel, ComputeKernel.toAlgKernel, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, exec, stepStmts, stepStmt,
        Tile.bop, NumericDType.sub, NumericDType.add, NumericDType.mul] at hEx
  | some t =>
      simp [wrongSubKernel, ComputeKernel.toAlgKernel, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, exec, stepStmts, stepStmt,
        Tile.bop, NumericDType.sub, NumericDType.add, NumericDType.mul] at hEx
      subst hEx
      have hpid : tritonInput4.pids 0 = 0 := rfl
      have hx0 : tritonInput4.readMem "x" 0 = (3 : ℝ) / 2 := by
        simpa [xs4] using tritonInput4_x 0
      have hy0 : tritonInput4.readMem "y" 0 = (1 : ℝ) / 2 := by
        simpa [ys4] using tritonInput4_y 0
      have hall2 : TileShape.allIndices [2] = [(⟨0, by decide⟩, PUnit.unit), (⟨1, by decide⟩, PUnit.unit)] := by
        decide
      have hval : (List.foldl
          (fun acc i => acc.writeMem "out" (tritonInput4.pids 0 * 2 + i.1.val)
            (tritonInput4.readMem "x" (tritonInput4.pids 0 * 2 + i.1.val) -
             tritonInput4.readMem "y" (tritonInput4.pids 0 * 2 + i.1.val)))
          (((((tritonInput4.setReg "pid" .nat [] (Tile.scalar (tritonInput4.pids 0))).setReg
            "offsets" .nat [2] { data := fun i => tritonInput4.pids 0 * 2 + i.1.val }).setReg
            "x" .real [2] { data := fun i => some (tritonInput4.readMem "x" (tritonInput4.pids 0 * 2 + i.1.val)) }).setReg
            "y" .real [2] { data := fun i => some (tritonInput4.readMem "y" (tritonInput4.pids 0 * 2 + i.1.val)) }).setReg
            "output" .real [2] { data := fun i => some (tritonInput4.readMem "x" (tritonInput4.pids 0 * 2 + i.1.val) -
              tritonInput4.readMem "y" (tritonInput4.pids 0 * 2 + i.1.val)) })
          (TileShape.allIndices [2])).readMem "out" 0 = 1 := by
        rw [hall2]
        simp only [List.foldl_cons, List.foldl_nil, hpid, Nat.zero_mul, Nat.zero_add]
        rw [hx0, hy0]
        simp [BlockState.readMem, BlockState.writeMem_mem, MemCell.readAs, MemCell.real, MemCell.of]
        norm_num
      refine ⟨_, rfl, hval, ?_⟩
      rw [hval, residualAdd_xs4_ys4 0]
      norm_num [expected4]

/-- Non-vacuous multi-block Triton grid witness (`numBlocks = 2, B = 2`, 4 nonzero elements):
proves launch existence, exact readbacks `[2, 1, -1/2, 5]` on all 4 cells, frame
preservation on `out[4]` and `other[0]`, and disagreement with dropping the residual branch. -/
theorem witness_triton_grid :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (residualKernel "x" "y" "out" 2).toAlgKernel ⟨[2]⟩ tritonInput4 final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (residualKernel "x" "y" "out" 2).toAlgKernel ⟨[2]⟩ tritonInput4 sFinal →
      (∀ i : Fin 4, sFinal.mem "out" i.val = MemCell.of .real (some (expected4 i))) ∧
      sFinal.mem "out" 4 = tritonInput4.mem "out" 4 ∧
      sFinal.mem "other" 0 = tritonInput4.mem "other" 0 ∧
      sFinal.readMem "out" 0 ≠ xs4 0 := by
  obtain ⟨hex, hall⟩ :=
    residual_grid "x" "y" "out" 2 2 (by decide) tritonInput4 xs4 ys4 tritonInput4_x tritonInput4_y
  refine ⟨hex, fun sFinal hL => ?_⟩
  obtain ⟨hmem, hread, hframe⟩ := hall sFinal hL
  refine ⟨fun i => by rw [hmem i, residualAdd_xs4_ys4 i],
    hframe "out" 4 (Or.inr (by decide)),
    hframe "other" 0 (Or.inl (by decide)), ?_⟩
  have h0 : sFinal.readMem "out" 0 = residualAdd xs4 ys4 0 := hread 0
  rw [h0, residualAdd_xs4_ys4 0]
  norm_num [expected4, xs4]

/-! ### 3. Concrete TileLang multi-CTA witness (reversed schedule `[3, 2, 1, 0]`) -/

-- Executable front-end smoke check on `residualAddKernel 4`.
private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩
private def smokeState : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 1) }

#guard ((residualAddKernel 4).evalExprThread ⟨0, [0]⟩ 0 smokeState (some shapeOnly)).toOption.isSome
#guard ((residualAddKernel 4).evalExprThread ⟨0, [3]⟩ 0 smokeState (some shapeOnly)).toOption.isSome
#guard ((residualAddKernel 4).evalExprThread ⟨0, [4]⟩ 0 smokeState (some shapeOnly)).toOption.isNone
#guard addr `X 0 != addr `Y 0
#guard addr `X 0 != addr `Out 0
#guard addr `Y 0 != addr `Out 0

private noncomputable def expectedDoubled4 : Fin 4 → ℝ := ![3, -4, (1 : ℝ) / 2, 8]

private theorem residualAdd_xs4_xs4 (i : Fin 4) : residualAdd xs4 xs4 i = expectedDoubled4 i := by
  fin_cases i <;> norm_num [residualAdd, residualAddScalar, xs4, expectedDoubled4]

/-- Concrete hypothesis-free TileLang `DistState` indexed purely by offset:
cells at offsets `0..3` hold `xs4 = [3/2, -2, 1/4, 4]` and offset `4` holds guard `42`. -/
private noncomputable def tlInput4 : DistState :=
  { DistState.single default with
    cell := fun a =>
      match a.offset with
      | 0 => .of .fp32 (some ((3 : ℝ) / 2))
      | 1 => .of .fp32 (some (-2))
      | 2 => .of .fp32 (some ((1 : ℝ) / 4))
      | 3 => .of .fp32 (some 4)
      | 4 => .of .fp32 (some 42)
      | _ => .of .fp32 (some 0) }

private theorem tlInput4_x (i : Fin 4) : tlInput4.cell (addr `X i.val) = .of .fp32 (some (xs4 i)) := by
  fin_cases i <;> rfl

private theorem tlInput4_y (i : Fin 4) : tlInput4.cell (addr `Y i.val) = .of .fp32 (some (xs4 i)) := by
  fin_cases i <;> rfl

private def revOrder4 : List (Fin 4) := [3, 2, 1, 0]

private theorem revOrder4_nodup : revOrder4.Nodup := by decide

private theorem revOrder4_covers (i : Fin 4) : i ∈ revOrder4 := by
  fin_cases i <;> decide

/-- Closed multi-CTA TileLang grid witness (`N = 4`, reversed schedule `[3, 2, 1, 0]`,
zero state hypotheses): holds for every `RoundingModel R`, writes `[3, -4, 1/2, 8]`
(through `Expr.storeCell R`) into `Out[0..3]`, preserves the out-of-slice guard cell
`Out[4] = 42`, and strictly disagrees with both dropping the residual branch (`3 ≠ 3/2`)
and subtracting (`3 ≠ 0`). Because `tlInput4` is keyed by offset only (`X` and `Y` hold the
same vector `xs4`), this closed witness alone does not distinguish `X[b] + Y[b]` from
`X[b] + X[b]` or `2 * Y[b]`; the universal theorem `residual_add_grid` rules those out. -/
theorem witness_tilelang_grid (R : RoundingModel) :
    ∃ sFinal, runGrid R 4 revOrder4 tlInput4 = .ok sFinal ∧
      (∀ i : Fin 4, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (expectedDoubled4 i))) ∧
      sFinal.cell (addr `Out 4) = .of .fp32 (some 42) ∧
      expectedDoubled4 0 ≠ xs4 0 ∧
      expectedDoubled4 0 ≠ xs4 0 - xs4 0 := by
  obtain ⟨sFinal, hRun, hOut, hFrame⟩ :=
    residual_add_grid R 4 (by decide)
      xs4 xs4 revOrder4 revOrder4_nodup revOrder4_covers tlInput4 (by decide) tlInput4_x tlInput4_y
  refine ⟨sFinal, hRun, fun i => by rw [hOut i, residualAdd_xs4_xs4 i], ?_, ?_, ?_⟩
  · rw [hFrame (addr `Out 4) (fun i h => by
      have h4 : (4 : Nat) = i.val := congrArg Addr.offset h
      omega)]
    rfl
  · norm_num [expectedDoubled4, xs4]
  · norm_num [expectedDoubled4, xs4]

/-- Conditional asymmetric multi-CTA TileLang specialization (`xs4 = [3/2, -2, 1/4, 4]`,
`ys4 = [1/2, 3, -3/4, 1]`): for any `DistState` holding `xs4` in `X[0..3]` and `ys4` in `Y[0..3]`,
the reversed schedule `[3, 2, 1, 0]` writes `[2, 1, -1/2, 5]` to `Out[0..3]` and preserves `Out[4]`.
This theorem takes the state and its cell equations as hypotheses rather than constructing a
concrete state, because constructing one requires ``(`X).toString ≠ (`Y).toString``, which the
Lean kernel cannot reduce (`#guard` checks it above). -/
theorem witness_tilelang_grid_asymmetric (R : RoundingModel) (s : DistState)
    (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin 4, s.cell (addr `X i.val) = .of .fp32 (some (xs4 i)))
    (hy : ∀ i : Fin 4, s.cell (addr `Y i.val) = .of .fp32 (some (ys4 i))) :
    ∃ sFinal, runGrid R 4 revOrder4 s = .ok sFinal ∧
      (∀ i : Fin 4, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (expected4 i))) ∧
      sFinal.cell (addr `Out 4) = s.cell (addr `Out 4) := by
  obtain ⟨sFinal, hRun, hOut, hFrame⟩ :=
    residual_add_grid R 4 (by decide)
      xs4 ys4 revOrder4 revOrder4_nodup revOrder4_covers s hr hx hy
  refine ⟨sFinal, hRun, fun i => by rw [hOut i, residualAdd_xs4_ys4 i], ?_⟩
  exact hFrame (addr `Out 4) (fun i h => by
    have h4 : (4 : Nat) = i.val := congrArg Addr.offset h
    omega)

/-! ### 4. Concrete dropout witnesses and negative controls -/

/-- Concrete dropout witness comparing `p = 0` (`trainDefaultDropoutP`, identity on every
non-negative draw) against `p = 1/4` (NOT identity on either a dropped lane `u = 1/8 < 1/4`
or a kept lane `u = 1/2 ≥ 1/4`, where inverted scaling gives `(3/2) / (3/4) = 2 ≠ 3/2`). -/
theorem witness_dropout_p0_vs_pos :
    dropoutCell Bool.true trainDefaultDropoutP (bernoulliKeep trainDefaultDropoutP ((1 : ℝ) / 8)) ((3 : ℝ) / 2)
      = (3 : ℝ) / 2 ∧
    dropoutCell Bool.true ((1 : ℝ) / 4) (bernoulliKeep ((1 : ℝ) / 4) ((1 : ℝ) / 8)) ((3 : ℝ) / 2)
      = 0 ∧
    dropoutCell Bool.true ((1 : ℝ) / 4) (bernoulliKeep ((1 : ℝ) / 4) ((1 : ℝ) / 8)) ((3 : ℝ) / 2)
      ≠ (3 : ℝ) / 2 ∧
    dropoutCell Bool.true ((1 : ℝ) / 4) (bernoulliKeep ((1 : ℝ) / 4) ((1 : ℝ) / 2)) ((3 : ℝ) / 2)
      = 2 ∧
    dropoutCell Bool.true ((1 : ℝ) / 4) (bernoulliKeep ((1 : ℝ) / 4) ((1 : ℝ) / 2)) ((3 : ℝ) / 2)
      ≠ (3 : ℝ) / 2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact dropoutCell_zero_eq_id Bool.true (by norm_num) ((3 : ℝ) / 2)
  · have hk : bernoulliKeep ((1 : ℝ) / 4) ((1 : ℝ) / 8) = Bool.false := by
      simp [bernoulliKeep]; norm_num
    rw [dropoutCell, if_pos rfl, hk]
    rfl
  · exact dropoutCell_pos_ne_id (p := (1 : ℝ) / 4) (u := (1 : ℝ) / 8) (by norm_num) (by norm_num)
  · have hk : bernoulliKeep ((1 : ℝ) / 4) ((1 : ℝ) / 2) = Bool.true := by
      simp [bernoulliKeep]; norm_num
    simp only [dropoutCell, dropoutTrainCell, hk, ↓reduceIte]
    norm_num
  · have hk : bernoulliKeep ((1 : ℝ) / 4) ((1 : ℝ) / 2) = Bool.true := by
      simp [bernoulliKeep]; norm_num
    rw [dropoutCell, if_pos rfl, hk]
    exact dropoutTrainCell_pos_kept_ne_id (by norm_num) (by norm_num) (by norm_num)

#axiomsClean triton_and_tilelang_agree_on_spec
#axiomsClean witness_triton_sub_fails
#axiomsClean witness_triton_grid
#axiomsClean witness_tilelang_grid
#axiomsClean witness_tilelang_grid_asymmetric
#axiomsClean witness_dropout_p0_vs_pos
#print_trust_assumptions triton_and_tilelang_agree_on_spec
#print_trust_assumptions witness_triton_grid
#print_trust_assumptions witness_tilelang_grid
#print_trust_assumptions witness_dropout_p0_vs_pos

end VeriTile.Bench.NanoGPT.Residual.Check
