import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Semantics
import bench.nanogpt.layernorm.triton.Reductions
import bench.nanogpt.layernorm.triton.Kernels

/-! Real execution of the masked nanoGPT row programs and both saved statistics. -/
open VeriTile VeriTile.Triton

namespace VeriTile.Bench.NanoGPT.LayerNorm
noncomputable section

set_option maxRecDepth 16000
set_option maxHeartbeats 2200000

private theorem intAddr (r n j : Nat) : Int.toNat ((r : Int) * n + j) = r * n + j := by omega
private theorem sumMasked {B n : Nat} (f : Fin B → ℝ) :
    @Finset.sum (Fin B) (WithBot ℝ) _ Finset.univ
        (fun j => @ite (TileCarrier .real) (j.val < n) _ (some (f j)) (some 0)) =
      some (∑ j : Fin B, if j.val < n then f j else 0) := by
  rw [← WithBot.sum_someTerm_eq_some]
  apply Finset.sum_congr rfl
  intro j _
  split <;> rfl

private def liveSum (n b : Nat) (f : Nat → ℝ) : ℝ :=
  ∑ i : Fin b, if i.val < n then f i.val else 0

private def rowAt (s : BlockState) (r : RegionName) (n : Nat) (i : Nat) :=
  s.readMem r (s.pids 0 * n + i)

private def rawMean (n b : Nat) (x : Nat → ℝ) := liveSum n b x / n
private def rawRstd (n b : Nat) (x : Nat → ℝ) :=
  (Real.sqrt (liveSum n b (fun j => (x j - rawMean n b x) ^ 2) / n + epsilon))⁻¹

private theorem liftSum {B : Nat} (g : Fin B → ℝ) (f : Fin B → WithBot ℝ)
    (h : ∀ j, f j = some (g j)) :
    ∑ j, f j = some (∑ j, g j) := by
  simp only [h, WithBot.sum_someTerm_eq_some]

-- Normalize the actual quotations and run their statements on arbitrary memory.
local macro "runRow" : tactic => `(tactic| (
  simp only [exec, Source._forward, Source._backward_x, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeKernel.eraseDType,
      Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
      NumericDType.eraseDType, ComparableDType.eraseDType,
      ComputeDType.eraseDType, Except.bind, bind, List.map]
  simp [stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop, NumericDType.add,
    NumericDType.mul, NumericDType.sub, NumericDType.div, ComparableDType.lt,
    -Tile.scalar_eta, Tile.uop, Option.bind]
  simp only [TileShape.insertAxisIndex, TileShape.axisDim, intAddr, show (0.0 : ℝ) = 0 by norm_num]))

local macro "readLane" state:ident n:ident b:ident lane:ident live:ident region:str : tactic => `(tactic| (
  let offset (i : TileIndex [$b]) := ($state).pids 0 * $n + i.1.val
  have inj : Function.Injective offset := by
    rintro ⟨⟨j,hj⟩,u⟩ ⟨⟨k,hk⟩,v⟩ h
    simp [offset] at h
    subst k
    rfl
  erw [BlockState.scatter_readback_prop_masked_nd (region := $region) _ offset _ (fun i => i.1.val < $n) inj ($lane, PUnit.unit)]
  simp [if_pos $live]))

-- Eliminate the two masked reductions before rewriting sqrt and the reciprocal.
local macro "finishStats" s:ident n:ident b:ident : tactic => `(tactic| (
    erw [sumMasked (fun i : Fin $b => ($s).readMem "x" (($s).pids 0 * $n + i.val))]
    simp only [Option.map_some]
    try simp only [Function.comp_apply]
    erw [liftSum (fun j : Fin $b => if j.val < $n then (rowAt $s "x" $n j - rawMean $n $b (rowAt $s "x" $n)) ^ 2 else 0) _ ?sq]
    case sq =>
      intro k
      by_cases active : k.val < $n <;> simp [active, rowAt, rawMean, liveSum, pow_two]
    simp [rawRstd, rawMean, liveSum, rowAt, epsilon, Function.comp_def, show (1.0 : ℝ) = 1 by norm_num,
      show (10e-6 : ℝ) = 1 / 100000 by norm_num, one_div]))

private theorem forwardLane (N B : Nat) (s : BlockState) (bias : Bool) (j : Fin B) (hj : j.val < N) :
    ((exec ((Source._forward "x" "w" "b" "y" "mean" "rstd" N B bias).eraseDType.toAlgKernel) s).map
        (fun t => t.readMem "y" (s.pids 0 * N + j.val))) = some (
        (rowAt s "x" N j - rawMean N B (rowAt s "x" N)) * rawRstd N B (rowAt s "x" N) *
          s.readMem "w" j + (if bias then s.readMem "b" j else 0)) := by
  cases bias <;> (
    runRow
    readLane s N B j hj "y"
    finishStats s N B
  )

private def rawDX (s : BlockState) (n b k : Nat) : ℝ :=
  let mu := s.readMem "mean" (s.pids 0)
  let rstd := s.readMem "rstd" (s.pids 0)
  let z := fun j => (rowAt s "x" n j - mu) * rstd
  let g := fun j => rowAt s "dy" n j * s.readMem "w" j
  (g k - rawMean n b g - z k * rawMean n b (fun j => g j * z j)) * rstd

private theorem dxLane (N B : Nat) (s : BlockState) (j : Fin B) (hj : j.val < N) :
    ((exec ((Source._backward_x "dy" "x" "w" "mean" "rstd" "dx" N B).eraseDType.toAlgKernel) s).map
        (fun t => t.readMem "dx" (s.pids 0 * N + j.val))) = some (rawDX s N B j) := by
  runRow
  readLane s N B j hj "dx"
  let g := fun k : Nat => rowAt s "dy" N k * s.readMem "w" k
  let z := fun k : Nat => (rowAt s "x" N k - s.readMem "mean" (s.pids 0)) * s.readMem "rstd" (s.pids 0)
  erw [liftSum (fun i : Fin B => if i.val < N then g i else 0) _ ?hg]
  case hg =>
    intro k
    by_cases active : k.val < N <;> simp [active, g, rowAt]
  erw [liftSum (fun i : Fin B => if i.val < N then g i * z i else 0) _ ?hz]
  case hz =>
    intro k
    by_cases active : k.val < N <;> simp [active, g, z, rowAt]
  simp [rawDX, g, z, rawMean, liveSum, rowAt, Function.comp_def]

private theorem liveSum_eq (n b : Nat) (covers : n ≤ b) (f : Nat → ℝ) :
    liveSum n b f = ∑ i : Fin n, f i := by
  unfold liveSum
  rw [Finset.sum_fin_eq_sum_range, Finset.sum_fin_eq_sum_range]
  calc
    _ = ∑ k ∈ Finset.range b, if k < n then f k else 0 := by
      apply Finset.sum_congr rfl
      intro k hk
      simp [Finset.mem_range.mp hk]
    _ = ∑ k ∈ Finset.range n, if k < n then f k else 0 := by
      symm
      apply Finset.sum_subset (Finset.range_mono covers)
      intro k _ hk
      simp [show ¬k < n by simpa using hk]
    _ = _ := by
      apply Finset.sum_congr rfl
      intro k hk
      simp [Finset.mem_range.mp hk]

private theorem rawMean_eq (n b : Nat) (covers : n ≤ b) (x : Nat → ℝ) :
    rawMean n b x = mean (fun j : Fin n => x j) := by
  simp [rawMean, liveSum_eq n b covers, mean]

private theorem rawRstd_eq (n b : Nat) (covers : n ≤ b) (x : Nat → ℝ) :
    rawRstd n b x = invStd (fun j : Fin n => x j) := by
  simp [rawRstd, liveSum_eq n b covers, rawMean_eq n b covers, invStd, variance, center, mean]

private theorem meanRead (n b : Nat) (s : BlockState) (bias : Bool) :
    (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" n b bias).eraseDType.toAlgKernel s).map
      (fun t => t.readMem "mean" (s.pids 0)) = some (rawMean n b (rowAt s "x" n)) := by
  cases bias <;> (
    runRow
    erw [sumMasked (fun j : Fin b => s.readMem "x" (s.pids 0 * n + j.val))]
    rfl)

private theorem rstdRead (n b : Nat) (s : BlockState) (bias : Bool) :
    (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" n b bias).eraseDType.toAlgKernel s).map
      (fun t => t.readMem "rstd" (s.pids 0)) = some (rawRstd n b (rowAt s "x" n)) := by
  cases bias <;> (
    runRow
    finishStats s n b)

/-- Both saved statistics are read from the resulting memory of this source run. -/
theorem forwardStats_exec (n b : Nat) (covers : n ≤ b) (s : BlockState) (bias : Bool) :
    ∃ t, exec (Source._forward "x" "w" "b" "y" "mean" "rstd" n b bias).eraseDType.toAlgKernel s = some t ∧
      t.readMem "mean" (s.pids 0) = mean (fun j : Fin n => s.readMem "x" (s.pids 0 * n + j)) ∧
      t.readMem "rstd" (s.pids 0) = invStd (fun j : Fin n => s.readMem "x" (s.pids 0 * n + j)) := by
  have hm := meanRead n b s bias
  have hr := rstdRead n b s bias
  cases h : exec (Source._forward "x" "w" "b" "y" "mean" "rstd" n b bias).eraseDType.toAlgKernel s with
  | none => simp [h] at hm
  | some t => exact ⟨t, rfl, by simpa [h, rawMean_eq n b covers, rowAt] using hm,
                            by simpa [h, rawRstd_eq n b covers, rowAt] using hr⟩

/-- Real execution of the masked source with the row and parameter ports bound
    to the actual launch. Invalid padding lanes need no input assumptions. -/
theorem forward_exec (n block : Nat) (covers : n ≤ block) (s : BlockState) (bias : Bool) (i : Fin n) :
    (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" n block bias).eraseDType.toAlgKernel s).map
      (fun t => t.readMem "y" (s.pids 0 * n + i.val)) =
      some (affine (fun j : Fin n => s.readMem "x" (s.pids 0 * n + j))
        (fun j => s.readMem "w" j) (if bias then some (fun j => s.readMem "b" j) else none) i) := by
  let j : Fin block := ⟨i.val, lt_of_lt_of_le i.isLt covers⟩
  have h := forwardLane n block s bias j i.isLt
  cases bias <;> simpa [j, affine, normalized, center, rawMean_eq n block covers,
    rawRstd_eq n block covers, rowAt] using h

/-- GPT-2 small executes the same masked source at 768 live features in 1024 lanes. -/
theorem forward768_exec (s : BlockState) (bias : Bool) (i : Fin 768) :
    (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" 768 1024 bias).eraseDType.toAlgKernel s).map
      (fun t => t.readMem "y" (s.pids 0 * 768 + i.val)) =
      some (affine (fun j : Fin 768 => s.readMem "x" (s.pids 0 * 768 + j))
        (fun j => s.readMem "w" j) (if bias then some (fun j => s.readMem "b" j) else none) i) :=
  forward_exec 768 1024 (by decide) s bias i

/-- With the saved statistics for this row, the actual dx source computes the
    derivative already established by inputGrad_correct. -/
theorem backwardX_exec (n block : Nat) (covers : n ≤ block) (s : BlockState) (i : Fin n)
    (hm : s.readMem "mean" (s.pids 0) = mean (fun j : Fin n => s.readMem "x" (s.pids 0 * n + j)))
    (hs : s.readMem "rstd" (s.pids 0) = invStd (fun j : Fin n => s.readMem "x" (s.pids 0 * n + j))) :
    (exec (Source._backward_x "dy" "x" "w" "mean" "rstd" "dx" n block).eraseDType.toAlgKernel s).map
      (fun t => t.readMem "dx" (s.pids 0 * n + i.val)) =
      some (inputGrad (fun j : Fin n => s.readMem "x" (s.pids 0 * n + j))
        (fun j => s.readMem "w" j) (fun j => s.readMem "dy" (s.pids 0 * n + j)) i) := by
  let j : Fin block := ⟨i.val, lt_of_lt_of_le i.isLt covers⟩
  have h := dxLane n block s j i.isLt
  simpa [j, rawDX, inputGrad, normalized, center, rawMean_eq n block covers, rowAt, hm, hs] using h

end
end VeriTile.Bench.NanoGPT.LayerNorm
