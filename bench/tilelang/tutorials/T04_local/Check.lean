import bench.tilelang.tutorials.T04_local.Correct
import bench.dist.tutorials.T04.Proofs.LocalHelpers

/-! Closed zero-binder concrete witnesses and negative-control witnesses for T04 single-GPU
TileLang local kernels K5, K7, K8, and K9 (#2587).

Covers:
1. K5 (`ceil_div_kernel`):
   - Executable front-end bounds checks via `Program.evalExprThread`.
   - 4-CTA reversed-schedule witness (`A = [0, 7, 8, 9]`, `B = [4, 4, 4, 4]`, schedule `[3, 2, 1, 0]`):
     exact outputs `Out = [0, 2, 2, 3]` and preserved exterior sentinels `Out[4] = 77`, `Other[0] = 42`.
   - Negative control witness: `ceil_div_neg_off_by_one` at lane 2 (`a = 8, b = 4`) writes `3 ≠ 2`.
2. K7 (`gather_index_kernel`):
   - 6-CTA (`ntokens = 3`, `topk = 2`, `rowStart = 2`, `rowEnd = 5`, `outLen = 3`) reversed-schedule
     witness with permutation `sortedPos = [4, 1, 5, 0, 2, 3]` (`scatterIndex = [3, 1, 4, 5, 0, 2]`):
     exact outputs `GatherIndex = [2, 0, 1]` and preserved exterior sentinels `GatherIndex[3] = 99`,
     `Other[0] = 42`.
   - Negative control 1: `gather_index_neg_drop_row_start` at `offset = 5` (`s = 2 = rowStart`)
     writes `GatherIndex[2] = 2` and leaves `GatherIndex[0] = 88 ≠ 2`.
   - Negative control 2: `gather_index_neg_no_topk_div` at `offset = 5` (`s = 2`) writes
     `GatherIndex[0] = 5 ≠ 2`.
3. K8 (`quant_kernel`):
   - 2×4 (`M = 2`, `N = 4`, `FP8_GSIZE = 2`, `NUM_GROUPS = 2`) on padded `GRID_M = 3`,
     `SCALE_ROWS = 3` reversed-schedule witness in exact reals (`RoundingModel.triv`), with
     `Input = [[224, -448, 112, 224], [-448, 0, 224, -896]]`: exact `OutScale = [[1, 1/2], [1, 2]]`,
     exact `Out = [[224, -448, 224, 448], [-448, 0, 112, -448]]`, and preserved guard-row sentinels
     `OutScale[4] = 77`, `OutScale[5] = 88`, `Out[8] = 99`, `Other[0] = 42`.
   - Negative control 1a: `quant_neg_drop_scale_row_guard` at padded CTA `(2, 0)` with
     `SCALE_ROWS = 2` returns `.error "element index outside region"`.
   - Negative control 1b: `quant_neg_drop_scale_row_guard` at padded CTA `(2, 0)` with guard-padded
     `SCALE_ROWS = 3` overwrites guard sentinel `OutScale[4] = 77` with `0`.
   - Negative control 2: `quant_neg_no_fp8_max_inv` at CTA `(0, 0)` writes `OutScale[0] = 448 ≠ 1`
     and `Out[1] = -1 ≠ -448`.
4. K9 (`dequant_kernel`):
   - 2×4 (`M = 2`, `N = 4`, `FP8_GSIZE = 2`, `NUM_GROUPS = 2`) reversed-schedule witness in exact
     reals (`RoundingModel.triv`), exact outputs `[[1, -2, 18, 24], [2, 10, -0.5, 1]]` and
     preserved exterior sentinels `Out[8] = 77`, `Other[0] = 42`.
   - Negative control 1: `dequant_neg_wrong_group` at `(0, 2)` writes `6 * 0.5 = 3 ≠ 18`.
   - Negative control 2: `dequant_neg_no_scale` at `(0, 2)` writes `6 ≠ 18`. -/
namespace VeriTile.Bench.TileLang.Tutorials.T04Local.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Tutorials.T04Local

private def noGemm : Ops.GemmSupport := fun _ _ _ _ _ => Bool.false

private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => Bool.false, fun x _ => x, fun x _ => x, id, id, id⟩

private def i32State : DistState :=
  { DistState.single default with cell := fun _ => .of .int (4 : Int) }

private def fp32State : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }

#guard ((k5CeilDivBound 4).evalExprThread ⟨0, [0]⟩ 0 i32State).toOption.isSome
#guard ((k5CeilDivBound 4).evalExprThread ⟨0, [3]⟩ 0 i32State).toOption.isSome
#guard ((k5CeilDivBound 4).evalExprThread ⟨0, [4]⟩ 0 i32State).toOption.isNone
#guard ((k5CeilDivBound 4).evalExprThread ⟨0, [0]⟩ 1 i32State).toOption.isNone
#guard ((k9DequantBound 2 4 2 2).evalExprThread ⟨0, [1, 3]⟩ 0 fp32State (some shapeOnly)).toOption.isSome
#guard ((k9DequantBound 2 4 2 2).evalExprThread ⟨0, [2, 0]⟩ 0 fp32State (some shapeOnly)).toOption.isNone

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

/-! ### K5 concrete witnesses -/

private def k5As : Fin 4 → Nat := ![0, 7, 8, 9]
private def k5Bs : Fin 4 → Nat := ![4, 4, 4, 4]

private def k5State : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `A 0 then .of .int (0 : Int)
      else if a = addr `A 1 then .of .int (7 : Int)
      else if a = addr `A 2 then .of .int (8 : Int)
      else if a = addr `A 3 then .of .int (9 : Int)
      else if a = addr `B 0 then .of .int (4 : Int)
      else if a = addr `B 1 then .of .int (4 : Int)
      else if a = addr `B 2 then .of .int (4 : Int)
      else if a = addr `B 3 then .of .int (4 : Int)
      else if a = addr `Out 4 then .of .int (77 : Int)
      else if a = addr `Other 0 then .of .int (42 : Int)
      else .of .int (0 : Int) }

private theorem k5State_A (j : Fin 4) : k5State.cell (addr `A j.val) = .of .int (k5As j : Int) := by
  fin_cases j <;> simp [k5State, k5As, ne_addr_off]

private theorem k5State_B (j : Fin 4) : k5State.cell (addr `B j.val) = .of .int (k5Bs j : Int) := by
  have hba : ∀ k m, addr `B k ≠ addr `A m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`B).toString ≠ (`A).toString)
  fin_cases j <;> simp [k5State, k5Bs, hba, ne_addr_off]

/-- Closed 4-CTA reversed-schedule witness for K5 `ceil_div_kernel`:
`A = [0, 7, 8, 9]`, `B = [4, 4, 4, 4]` produces `Out = [0, 2, 2, 3]` and preserves
exterior sentinels `Out[4] = 77` and `Other[0] = 42`. -/
theorem witness_k5_ceil_div_reversed :
    let rev : List (Fin 4) := [⟨3, by decide⟩, ⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ sFinal,
      runScheduleExpr (k5CeilDivBound 4) rev k5State = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = .of .int (0 : Int) ∧
      sFinal.cell (addr `Out 1) = .of .int (2 : Int) ∧
      sFinal.cell (addr `Out 2) = .of .int (2 : Int) ∧
      sFinal.cell (addr `Out 3) = .of .int (3 : Int) ∧
      sFinal.cell (addr `Out 4) = k5State.cell (addr `Out 4) ∧
      sFinal.cell (addr `Other 0) = k5State.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ j : Fin 4, j ∈ rev := by intro j; fin_cases j <;> simp [rev]
  obtain ⟨sFinal, hr, ho, hf⟩ := k5_ceil_div_grid 4 (by decide) k5As k5Bs
    (fun i => by fin_cases i <;> decide)
    (fun i => by fin_cases i <;> decide)
    rev hnd hcov k5State (by decide) k5State_A k5State_B
  refine ⟨sFinal, hr, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [k5CeilDivSpec, k5As, k5Bs] using ho 0
  · simpa [k5CeilDivSpec, k5As, k5Bs] using ho 1
  · simpa [k5CeilDivSpec, k5As, k5Bs] using ho 2
  · simpa [k5CeilDivSpec, k5As, k5Bs] using ho 3
  · exact hf (addr `Out 4) (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hf (addr `Other 0) (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))

/-- Closed negative-control witness for K5: `ceil_div_neg_off_by_one` at lane 2 (`8, 4`)
writes `(8 + 4) / 4 = 3 ≠ 2 = ceil_div(8, 4)`. -/
theorem witness_k5_ceil_div_neg_off_by_one :
    ∃ sBad, (k5CeilDivNegOffByOneBound 4).evalExprThread ⟨0, [2]⟩ 0 k5State = .ok sBad ∧
      sBad.cell (addr `Out 2) = .of .int (3 : Int) ∧
      sBad.cell (addr `Out 2) ≠ .of .int (2 : Int) := by
  obtain ⟨sBad, hr, hval, hne⟩ := k5_ceil_div_neg_off_by_one_disagrees 4 (by decide)
    k5State (by decide) 8 4 (by decide) (by decide) (by decide) ⟨2, by decide⟩
    (by simpa [k5As] using k5State_A ⟨2, by decide⟩)
    (by simpa [k5Bs] using k5State_B ⟨2, by decide⟩)
  exact ⟨sBad, hr, by simpa using hval, by simpa [k5CeilDivSpec] using hne⟩

/-! ### K7 concrete witnesses -/

private def k7ToFun : Fin 6 → Fin 6
  | ⟨0, _⟩ => ⟨4, by decide⟩
  | ⟨1, _⟩ => ⟨1, by decide⟩
  | ⟨2, _⟩ => ⟨5, by decide⟩
  | ⟨3, _⟩ => ⟨0, by decide⟩
  | ⟨4, _⟩ => ⟨2, by decide⟩
  | ⟨5, _⟩ => ⟨3, by decide⟩

private def k7InvFun : Fin 6 → Fin 6
  | ⟨0, _⟩ => ⟨3, by decide⟩
  | ⟨1, _⟩ => ⟨1, by decide⟩
  | ⟨2, _⟩ => ⟨4, by decide⟩
  | ⟨3, _⟩ => ⟨5, by decide⟩
  | ⟨4, _⟩ => ⟨0, by decide⟩
  | ⟨5, _⟩ => ⟨2, by decide⟩

private def k7Perm : Equiv.Perm (Fin (3 * 2)) :=
  { toFun := k7ToFun
    invFun := k7InvFun
    left_inv := fun i => by fin_cases i <;> rfl
    right_inv := fun i => by fin_cases i <;> rfl }

private def k7State : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `ScatterIndex 0 then .of .int (3 : Int)
      else if a = addr `ScatterIndex 1 then .of .int (1 : Int)
      else if a = addr `ScatterIndex 2 then .of .int (4 : Int)
      else if a = addr `ScatterIndex 3 then .of .int (5 : Int)
      else if a = addr `ScatterIndex 4 then .of .int (0 : Int)
      else if a = addr `ScatterIndex 5 then .of .int (2 : Int)
      else if a = addr `GatherIndex 0 then .of .int (88 : Int)
      else if a = addr `GatherIndex 3 then .of .int (99 : Int)
      else if a = addr `Other 0 then .of .int (42 : Int)
      else .of .int (0 : Int) }

private theorem k7State_scat (j : Fin (3 * 2)) :
    k7State.cell (addr `ScatterIndex j.val) = .of .int ((k7Perm.symm j).val : Int) := by
  fin_cases j <;> simp [k7State, k7Perm, k7InvFun, ne_addr_off]

/-- Closed 6-CTA (`ntokens = 3`, `topk = 2`, `rowStart = 2`, `rowEnd = 5`, `outLen = 3`)
reversed-schedule witness for K7 `gather_index_kernel`: exact outputs `[2, 0, 1]` and preserved
exterior sentinels `GatherIndex[3] = 99` and `Other[0] = 42`. -/
theorem witness_k7_gather_index_reversed :
    let rev : List (Fin (3 * 2)) :=
      [⟨5, by decide⟩, ⟨4, by decide⟩, ⟨3, by decide⟩, ⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ sFinal,
      runExecSchedule .triv noGemm (k7GatherIndexBound 6 2 2 5 3) rev k7State = .ok sFinal ∧
      sFinal.cell (addr `GatherIndex 0) = .of .int (2 : Int) ∧
      sFinal.cell (addr `GatherIndex 1) = .of .int (0 : Int) ∧
      sFinal.cell (addr `GatherIndex 2) = .of .int (1 : Int) ∧
      sFinal.cell (addr `GatherIndex 3) = k7State.cell (addr `GatherIndex 3) ∧
      sFinal.cell (addr `Other 0) = k7State.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ j : Fin (3 * 2), j ∈ rev := by intro j; fin_cases j <;> simp [rev]
  obtain ⟨sFinal, hr, ho, hf⟩ := k7_gather_index_grid .triv noGemm 3 2 2 5 3
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    k7Perm rev hnd hcov k7State (by decide) k7State_scat
  refine ⟨sFinal, hr, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [k7GatherIndexSpec, k7Perm, k7ToFun] using ho 0
  · simpa [k7GatherIndexSpec, k7Perm, k7ToFun] using ho 1
  · simpa [k7GatherIndexSpec, k7Perm, k7ToFun] using ho 2
  · exact hf (addr `GatherIndex 3) (fun j h => by have := congrArg Addr.offset h; simp [addr] at this; omega)
  · exact hf (addr `Other 0) (fun j => ne_addr_reg 0 j.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`GatherIndex).toString))

/-- Closed negative-control witness 1 for K7: `gather_index_neg_drop_row_start` at `offset = 5`
(`s = 2 = rowStart`, widened buffer `outLen = 5` vs `outLen = 3` in the positive/no-topk-div witnesses) writes `GatherIndex[2] = 2` and leaves `GatherIndex[0] = 88 ≠ 2`. -/
theorem witness_k7_neg_drop_row_start :
    ∃ sBad, (k7GatherIndexNegDropRowStartBound 6 2 2 5 5).execCta .triv noGemm ⟨0, [5]⟩ k7State = .ok sBad ∧
      sBad.cell (addr `GatherIndex 2) = .of .int (2 : Int) ∧
      sBad.cell (addr `GatherIndex 0) ≠ .of .int (2 : Int) := by
  have hgs : ∀ k m, addr `GatherIndex k ≠ addr `ScatterIndex m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`GatherIndex).toString ≠ (`ScatterIndex).toString)
  have hinit0 : k7State.cell (addr `GatherIndex 0) ≠ .of .int ((5 / 2 : Nat) : Int) := by
    simp only [k7State, hgs, ↓reduceIte]
    intro h
    have hv := congrArg (fun c : MemCell => c.readAs .int) h
    simp [MemCell.readAs, MemCell.of] at hv
  obtain ⟨sBad, hr, hval, hne⟩ := k7_gather_index_neg_drop_row_start_disagrees .triv noGemm
    6 2 2 5 5 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) k7State (by decide) ⟨5, by decide⟩ (k7State_scat ⟨5, by decide⟩) hinit0
  exact ⟨sBad, hr, by simpa using hval, by simpa using hne⟩

/-- Closed negative-control witness 2 for K7: `gather_index_neg_no_topk_div` at `offset = 5`
(`s = 2 = rowStart`) writes `GatherIndex[0] = 5 ≠ 2`. -/
theorem witness_k7_neg_no_topk_div :
    ∃ sBad, (k7GatherIndexNegNoTopkDivBound 6 2 5 3).execCta .triv noGemm ⟨0, [5]⟩ k7State = .ok sBad ∧
      sBad.cell (addr `GatherIndex 0) = .of .int (5 : Int) ∧
      sBad.cell (addr `GatherIndex 0) ≠ .of .int (2 : Int) := by
  obtain ⟨sBad, hr, hval, hne⟩ := k7_gather_index_neg_no_topk_div_disagrees .triv noGemm
    6 2 2 5 3 (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    k7State (by decide) ⟨5, by decide⟩ (by decide) 2 (by decide) (by decide)
    (k7State_scat ⟨5, by decide⟩)
  exact ⟨sBad, hr, by simpa using hval, by simpa using hne⟩

/-! ### K8 concrete witnesses -/

private def k8Inp : Fin 2 → Fin 4 → ℝ
  | ⟨0, _⟩, ⟨0, _⟩ => 224
  | ⟨0, _⟩, ⟨1, _⟩ => -448
  | ⟨0, _⟩, ⟨2, _⟩ => 112
  | ⟨0, _⟩, ⟨3, _⟩ => 224
  | ⟨1, _⟩, ⟨0, _⟩ => -448
  | ⟨1, _⟩, ⟨1, _⟩ => 0
  | ⟨1, _⟩, ⟨2, _⟩ => 224
  | ⟨1, _⟩, ⟨3, _⟩ => -896

private noncomputable def k8State : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `Input 0 then .of .bf16 (some 224)
      else if a = addr `Input 1 then .of .bf16 (some (-448))
      else if a = addr `Input 2 then .of .bf16 (some 112)
      else if a = addr `Input 3 then .of .bf16 (some 224)
      else if a = addr `Input 4 then .of .bf16 (some (-448))
      else if a = addr `Input 5 then .of .bf16 (some 0)
      else if a = addr `Input 6 then .of .bf16 (some 224)
      else if a = addr `Input 7 then .of .bf16 (some (-896))
      else if a = addr `OutScale 4 then .of .fp32 (some 77)
      else if a = addr `OutScale 5 then .of .fp32 (some 88)
      else if a = addr `Out 8 then .of .fp32 (some 99)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem k8State_inp (r : Fin 2) (c : Fin 4) :
    k8State.cell (addr `Input (r.val * 4 + c.val)) = .of .bf16 (some (k8Inp r c)) := by
  fin_cases r <;> fin_cases c <;> simp [k8State, k8Inp, ne_addr_off]

private theorem k8_sup2 (a b : ℝ) :
    k8GroupAbsmax (G := 2) (by decide) ![a, b] = max |a| |b| := by
  unfold k8GroupAbsmax
  apply le_antisymm
  · apply Finset.sup'_le
    intro j _
    fin_cases j <;> simp
  · apply max_le
    · exact Finset.le_sup' (f := fun j : Fin 2 => |![a, b] j|) (Finset.mem_univ 0)
    · exact Finset.le_sup' (f := fun j : Fin 2 => |![a, b] j|) (Finset.mem_univ 1)

/-- Closed 2×4 (`M = 2`, `N = 4`, `FP8_GSIZE = 2`, `NUM_GROUPS = 2`) on padded `GRID_M = 3`,
`SCALE_ROWS = 3` reversed-schedule witness for repaired K8 `quant_kernel` in exact reals
(`RoundingModel.triv`; no floating-point or FP8 E4M3 claim):
exact `OutScale = [[1, 1/2], [1, 2]]`, exact `Out = [[224, -448, 224, 448], [-448, 0, 112, -448]]`,
and preserved guard-row sentinels `OutScale[4] = 77`, `OutScale[5] = 88`, `Out[8] = 99`,
`Other[0] = 42`. -/
theorem witness_k8_quant_reversed :
    let rev : List (Fin 3 × Fin 2) :=
      [(2, 1), (2, 0), (1, 1), (1, 0), (0, 1), (0, 0)]
    ∃ sFinal,
      runExecSchedule2D .triv noGemm (k8QuantBound 2 4 2 2 3 3) rev k8State = .ok sFinal ∧
      sFinal.cell (addr `OutScale 0) = .of .fp32 (some 1) ∧
      sFinal.cell (addr `OutScale 1) = .of .fp32 (some (1 / 2)) ∧
      sFinal.cell (addr `OutScale 2) = .of .fp32 (some 1) ∧
      sFinal.cell (addr `OutScale 3) = .of .fp32 (some 2) ∧
      sFinal.cell (addr `Out 0) = .of .fp32 (some 224) ∧
      sFinal.cell (addr `Out 1) = .of .fp32 (some (-448)) ∧
      sFinal.cell (addr `Out 2) = .of .fp32 (some 224) ∧
      sFinal.cell (addr `Out 3) = .of .fp32 (some 448) ∧
      sFinal.cell (addr `Out 4) = .of .fp32 (some (-448)) ∧
      sFinal.cell (addr `Out 5) = .of .fp32 (some 0) ∧
      sFinal.cell (addr `Out 6) = .of .fp32 (some 112) ∧
      sFinal.cell (addr `Out 7) = .of .fp32 (some (-448)) ∧
      sFinal.cell (addr `OutScale 4) = k8State.cell (addr `OutScale 4) ∧
      sFinal.cell (addr `OutScale 5) = k8State.cell (addr `OutScale 5) ∧
      sFinal.cell (addr `Out 8) = k8State.cell (addr `Out 8) ∧
      sFinal.cell (addr `Other 0) = k8State.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ rg : Fin 3 × Fin 2, rg ∈ rev := by
    intro ⟨r, g⟩; fin_cases r <;> fin_cases g <;> simp [rev]
  obtain ⟨sFinal, hr, ho, hs, hf⟩ := k8_quant_grid_triv noGemm 2 4 2 2 3 3
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide)
    k8Inp rev hnd hcov k8State (by decide) k8State_inp
  have hvec00 : (fun j : Fin 2 => k8Inp 0 ⟨j.val, by omega⟩) = ![224, -448] := by
    funext j; fin_cases j <;> rfl
  have hvec01 : (fun j : Fin 2 => k8Inp 0 ⟨2 + j.val, by omega⟩) = ![112, 224] := by
    funext j; fin_cases j <;> rfl
  have hvec10 : (fun j : Fin 2 => k8Inp 1 ⟨j.val, by omega⟩) = ![-448, 0] := by
    funext j; fin_cases j <;> rfl
  have hvec11 : (fun j : Fin 2 => k8Inp 1 ⟨2 + j.val, by omega⟩) = ![224, -896] := by
    funext j; fin_cases j <;> rfl
  have hs00 : k8QuantScaleSpec (G := 2) (by decide) ![224, -448] = 1 := by
    rw [k8QuantScaleSpec, k8_sup2, k8Fp8MaxInv]; norm_num
  have hs01 : k8QuantScaleSpec (G := 2) (by decide) ![112, 224] = 1 / 2 := by
    rw [k8QuantScaleSpec, k8_sup2, k8Fp8MaxInv]; norm_num
  have hs10 : k8QuantScaleSpec (G := 2) (by decide) ![-448, 0] = 1 := by
    rw [k8QuantScaleSpec, k8_sup2, k8Fp8MaxInv]; norm_num
  have hs11 : k8QuantScaleSpec (G := 2) (by decide) ![224, -896] = 2 := by
    rw [k8QuantScaleSpec, k8_sup2, k8Fp8MaxInv]; norm_num
  refine ⟨sFinal, hr, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hs 0 0; simp only [Fin.val_zero, Nat.zero_mul, Nat.zero_add, hvec00, hs00] at h; exact h
  · have h := hs 0 1; simp only [Fin.val_zero, Fin.val_one, Nat.zero_mul, Nat.one_mul, Nat.zero_add, hvec01, hs01] at h; exact h
  · have h := hs 1 0; simp only [Fin.val_zero, Fin.val_one, Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero, hvec10, hs10] at h; exact h
  · have h := hs 1 1; simp only [Fin.val_one, Nat.one_mul, hvec11, hs11] at h; exact h
  · have h := ho 0 0; change sFinal.cell (addr `Out 0) = _ at h; rw [h, k8QuantOutSpec]; simp only [Fin.val_zero, Nat.zero_div, Nat.zero_mul, Nat.zero_add, hvec00, hs00]; norm_num [k8Inp]
  · have h := ho 0 1; change sFinal.cell (addr `Out 1) = _ at h; rw [h, k8QuantOutSpec]; simp only [Fin.val_one, show (1 : Nat) / 2 = 0 from rfl, Nat.zero_mul, Nat.zero_add, hvec00, hs00]; norm_num [k8Inp]
  · have h := ho 0 2; change sFinal.cell (addr `Out 2) = _ at h; rw [h, k8QuantOutSpec]; simp only [show (2 : Fin 4).val = 2 from rfl, show (2 : Nat) / 2 = 1 from rfl, Nat.one_mul, hvec01, hs01]; norm_num [k8Inp]
  · have h := ho 0 3; change sFinal.cell (addr `Out 3) = _ at h; rw [h, k8QuantOutSpec]; simp only [show (3 : Fin 4).val = 3 from rfl, show (3 : Nat) / 2 = 1 from rfl, Nat.one_mul, hvec01, hs01]; norm_num [k8Inp]
  · have h := ho 1 0; change sFinal.cell (addr `Out 4) = _ at h; rw [h, k8QuantOutSpec]; simp only [Fin.val_zero, Nat.zero_div, Nat.zero_mul, Nat.zero_add, hvec10, hs10]; norm_num [k8Inp]
  · have h := ho 1 1; change sFinal.cell (addr `Out 5) = _ at h; rw [h, k8QuantOutSpec]; simp only [Fin.val_one, show (1 : Nat) / 2 = 0 from rfl, Nat.zero_mul, Nat.zero_add, hvec10, hs10]; norm_num [k8Inp]
  · have h := ho 1 2; change sFinal.cell (addr `Out 6) = _ at h; rw [h, k8QuantOutSpec]; simp only [show (2 : Fin 4).val = 2 from rfl, show (2 : Nat) / 2 = 1 from rfl, Nat.one_mul, hvec11, hs11]; norm_num [k8Inp]
  · have h := ho 1 3; change sFinal.cell (addr `Out 7) = _ at h; rw [h, k8QuantOutSpec]; simp only [show (3 : Fin 4).val = 3 from rfl, show (3 : Nat) / 2 = 1 from rfl, Nat.one_mul, hvec11, hs11]; norm_num [k8Inp]
  · exact hf (addr `OutScale 4) rfl
      (fun r c => ne_addr_reg 4 (r.val * 4 + c.val) (DSL.atomicName_toString_ne : (`OutScale).toString ≠ (`Out).toString))
      (fun r g h => by have := congrArg Addr.offset h; simp [addr] at this; fin_cases r <;> fin_cases g <;> omega)
  · exact hf (addr `OutScale 5) rfl
      (fun r c => ne_addr_reg 5 (r.val * 4 + c.val) (DSL.atomicName_toString_ne : (`OutScale).toString ≠ (`Out).toString))
      (fun r g h => by have := congrArg Addr.offset h; simp [addr] at this; fin_cases r <;> fin_cases g <;> omega)
  · exact hf (addr `Out 8) rfl
      (fun r c h => by have := congrArg Addr.offset h; simp [addr] at this; fin_cases r <;> fin_cases c <;> omega)
      (fun r g => ne_addr_reg 8 (r.val * 2 + g.val) (DSL.atomicName_toString_ne : (`Out).toString ≠ (`OutScale).toString))
  · exact hf (addr `Other 0) rfl
      (fun r c => ne_addr_reg 0 (r.val * 4 + c.val) (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))
      (fun r g => ne_addr_reg 0 (r.val * 2 + g.val) (DSL.atomicName_toString_ne : (`Other).toString ≠ (`OutScale).toString))

/-- Closed negative-control witness 1a for K8: `quant_neg_drop_scale_row_guard` at padded CTA
`(2, 0)` with exact `SCALE_ROWS = M = 2` fails with `"element index outside region"`. -/
theorem witness_k8_neg_drop_scale_row_guard_oob :
    (k8QuantNegDropScaleRowGuardBound 2 4 2 2 3 2).execCta .triv noGemm ⟨0, [2, 0]⟩ k8State =
      .error "element index outside region" :=
  k8_quant_neg_drop_scale_row_guard_oob_fails .triv noGemm 2 4 2 2 3
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) k8State (by decide) ⟨2, by decide⟩ (by decide) ⟨0, by decide⟩

/-- Closed negative-control witness 1b for K8: `quant_neg_drop_scale_row_guard` at padded CTA
`(2, 0)` with guard-padded `SCALE_ROWS = 3` clobbers guard sentinel `OutScale[4] = 77` to `0`. -/
theorem witness_k8_neg_drop_scale_row_guard_clobber :
    ∃ sBad, (k8QuantNegDropScaleRowGuardBound 2 4 2 2 3 3).execCta .triv noGemm ⟨0, [2, 0]⟩ k8State = .ok sBad ∧
      sBad.cell (addr `OutScale 4) = .of .fp32 (some 0) ∧
      sBad.cell (addr `OutScale 4) ≠ k8State.cell (addr `OutScale 4) := by
  have hsi : ∀ k m, addr `OutScale k ≠ addr `Input m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`OutScale).toString ≠ (`Input).toString)
  have hguard : k8State.cell (addr `OutScale (2 * 2 + 0)) ≠ .of .fp32 (some 0) := by
    simp only [k8State, hsi, ↓reduceIte]
    intro h
    have hv := congrArg (fun c : MemCell => c.readAs .fp32) h
    simp [MemCell.readAs, MemCell.of] at hv
    have hv' : (77 : ℝ) = 0 := Option.some.inj hv
    norm_num at hv'
  exact k8_quant_neg_drop_scale_row_guard_clobbers_guard noGemm 2 4 2 2 3 3
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) k8State (by decide) ⟨2, by decide⟩ (by decide)
    ⟨0, by decide⟩ hguard

/-- Closed negative-control witness 2 for K8: `quant_neg_no_fp8_max_inv` at CTA `(0, 0)` writes
`OutScale[0] = 448 ≠ 1` and `Out[1] = -1 ≠ -448`. -/
theorem witness_k8_neg_no_fp8_max_inv :
    ∃ sBad, (k8QuantNegNoFp8MaxInvBound 2 4 2 2 3 3).execCta .triv noGemm ⟨0, [0, 0]⟩ k8State = .ok sBad ∧
      sBad.cell (addr `OutScale 0) = .of .fp32 (some 448) ∧
      sBad.cell (addr `OutScale 0) ≠ .of .fp32 (some 1) ∧
      sBad.cell (addr `Out 1) = .of .fp32 (some (-1)) ∧
      sBad.cell (addr `Out 1) ≠ .of .fp32 (some (-448)) := by
  have hIn00 : ∀ j : Fin 2, k8State.cell (addr `Input (0 * 4 + 0 * 2 + j.val)) =
      .of .bf16 (some (k8Inp 0 ⟨0 * 2 + j.val, by omega⟩)) := fun j => by
    simpa [Nat.add_assoc] using k8State_inp 0 ⟨0 * 2 + j.val, by omega⟩
  obtain ⟨sBad, hr, hscEq, hscNe, hoEq, hoNe⟩ :=
    k8_quant_neg_no_fp8_max_inv_disagrees noGemm 2 4 2 2 3 3
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      k8State (by decide) k8Inp 0 0 1 (by norm_num [k8Inp]) hIn00
  have hvec : (fun j : Fin 2 => k8Inp 0 ⟨j.val, by omega⟩) = ![224, -448] := by
    funext j; fin_cases j <;> rfl
  have habs : k8GroupAbsmax (G := 2) (by decide) ![224, -448] = 448 := by
    rw [k8_sup2]; norm_num
  have hsc : k8QuantScaleSpec (G := 2) (by decide) ![224, -448] = 1 := by
    rw [k8QuantScaleSpec, habs, k8Fp8MaxInv]; norm_num
  refine ⟨sBad, hr, ?_, ?_, ?_, ?_⟩
  · change sBad.cell (addr `OutScale 0) = _ at hscEq
    rw [hscEq]; simp only [Fin.val_zero, Nat.zero_mul, Nat.zero_add, hvec, habs]
  · change sBad.cell (addr `OutScale 0) ≠ _ at hscNe
    simp only [Fin.val_zero, Nat.zero_mul, Nat.zero_add, hvec, hsc] at hscNe
    exact hscNe
  · change sBad.cell (addr `Out 1) = _ at hoEq
    rw [hoEq]; simp only [Fin.val_zero, Nat.zero_mul, Nat.zero_add, hvec, habs]; norm_num [k8Inp]
  · change sBad.cell (addr `Out 1) ≠ _ at hoNe
    simp only [k8QuantOutSpec, Fin.val_zero, Nat.zero_mul, Nat.zero_add, hvec, hsc] at hoNe
    simpa using hoNe

/-! ### K9 concrete witnesses -/

private def k9Inp : Fin 2 → Fin 4 → ℝ
  | ⟨0, _⟩, ⟨0, _⟩ => 2
  | ⟨0, _⟩, ⟨1, _⟩ => -4
  | ⟨0, _⟩, ⟨2, _⟩ => 6
  | ⟨0, _⟩, ⟨3, _⟩ => 8
  | ⟨1, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => 5
  | ⟨1, _⟩, ⟨2, _⟩ => -2
  | ⟨1, _⟩, ⟨3, _⟩ => 4

private noncomputable def k9Scales : Fin 2 → Fin 2 → ℝ
  | ⟨0, _⟩, ⟨0, _⟩ => 1 / 2
  | ⟨0, _⟩, ⟨1, _⟩ => 3
  | ⟨1, _⟩, ⟨0, _⟩ => 2
  | ⟨1, _⟩, ⟨1, _⟩ => 1 / 4

private noncomputable def k9State : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `Input 0 then .of .fp32 (some 2)
      else if a = addr `Input 1 then .of .fp32 (some (-4))
      else if a = addr `Input 2 then .of .fp32 (some 6)
      else if a = addr `Input 3 then .of .fp32 (some 8)
      else if a = addr `Input 4 then .of .fp32 (some 1)
      else if a = addr `Input 5 then .of .fp32 (some 5)
      else if a = addr `Input 6 then .of .fp32 (some (-2))
      else if a = addr `Input 7 then .of .fp32 (some 4)
      else if a = addr `Scales 0 then .of .fp32 (some (1 / 2))
      else if a = addr `Scales 1 then .of .fp32 (some 3)
      else if a = addr `Scales 2 then .of .fp32 (some 2)
      else if a = addr `Scales 3 then .of .fp32 (some (1 / 4))
      else if a = addr `Out 8 then .of .bf16 (some 77)
      else if a = addr `Other 0 then .of .bf16 (some 42)
      else .of .bf16 (some 0) }

private theorem k9State_inp (r : Fin 2) (c : Fin 4) :
    k9State.cell (addr `Input (r.val * 4 + c.val)) = .of .fp32 (some (k9Inp r c)) := by
  fin_cases r <;> fin_cases c <;> simp [k9State, k9Inp, ne_addr_off]

private theorem k9State_scales (r : Fin 2) (g : Fin 2) :
    k9State.cell (addr `Scales (r.val * 2 + g.val)) = .of .fp32 (some (k9Scales r g)) := by
  have hsi : ∀ k m, addr `Scales k ≠ addr `Input m := fun k m =>
    ne_addr_reg k m (DSL.atomicName_toString_ne : (`Scales).toString ≠ (`Input).toString)
  fin_cases r <;> fin_cases g <;> simp [k9State, k9Scales, hsi, ne_addr_off]

/-- Closed 2×4 (`FP8_GSIZE = 2`, `NUM_GROUPS = 2`) reversed-schedule witness for K9 `dequant_kernel`
in exact reals (`RoundingModel.triv`; no floating-point claim):
exact outputs `[[1, -2, 18, 24], [2, 10, -0.5, 1]]` and preserved exterior sentinels
`Out[8] = 77`, `Other[0] = 42`. -/
theorem witness_k9_dequant_reversed :
    let rev : List (Fin 2 × Fin 4) :=
      [(1, 3), (1, 2), (1, 1), (1, 0), (0, 3), (0, 2), (0, 1), (0, 0)]
    ∃ sFinal,
      runScheduleFloat2D .triv (k9DequantBound 2 4 2 2) rev k9State = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = .of .bf16 (some 1) ∧
      sFinal.cell (addr `Out 1) = .of .bf16 (some (-2)) ∧
      sFinal.cell (addr `Out 2) = .of .bf16 (some 18) ∧
      sFinal.cell (addr `Out 3) = .of .bf16 (some 24) ∧
      sFinal.cell (addr `Out 4) = .of .bf16 (some 2) ∧
      sFinal.cell (addr `Out 5) = .of .bf16 (some 10) ∧
      sFinal.cell (addr `Out 6) = .of .bf16 (some (-1 / 2)) ∧
      sFinal.cell (addr `Out 7) = .of .bf16 (some 1) ∧
      sFinal.cell (addr `Out 8) = k9State.cell (addr `Out 8) ∧
      sFinal.cell (addr `Other 0) = k9State.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ rc : Fin 2 × Fin 4, rc ∈ rev := by
    intro ⟨r, c⟩; fin_cases r <;> fin_cases c <;> simp [rev]
  have hdivExact : 2 * 2 = 4 := by decide
  obtain ⟨sFinal, hr, ho, hf⟩ := k9_dequant_grid .triv 2 4 2 2
    (by decide) (by decide) (by decide) (by decide) hdivExact k9Inp k9Scales rev hnd hcov
    k9State (by decide) k9State_inp k9State_scales
  have hdiv : ∀ col : Fin 4, col.val / 2 < 2 := fun c => by fin_cases c <;> decide
  have h00 : k9DequantSpec 2 hdiv k9Inp k9Scales 0 0 = 1 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  have h01 : k9DequantSpec 2 hdiv k9Inp k9Scales 0 1 = -2 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  have h02 : k9DequantSpec 2 hdiv k9Inp k9Scales 0 2 = 18 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  have h03 : k9DequantSpec 2 hdiv k9Inp k9Scales 0 3 = 24 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  have h10 : k9DequantSpec 2 hdiv k9Inp k9Scales 1 0 = 2 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  have h11 : k9DequantSpec 2 hdiv k9Inp k9Scales 1 1 = 10 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  have h12 : k9DequantSpec 2 hdiv k9Inp k9Scales 1 2 = -1 / 2 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  have h13 : k9DequantSpec 2 hdiv k9Inp k9Scales 1 3 = 1 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  refine ⟨sFinal, hr, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [h00, Expr.storeCell, RoundingModel.triv] using ho 0 0
  · simpa [h01, Expr.storeCell, RoundingModel.triv] using ho 0 1
  · simpa [h02, Expr.storeCell, RoundingModel.triv] using ho 0 2
  · simpa [h03, Expr.storeCell, RoundingModel.triv] using ho 0 3
  · simpa [h10, Expr.storeCell, RoundingModel.triv] using ho 1 0
  · simpa [h11, Expr.storeCell, RoundingModel.triv] using ho 1 1
  · simpa [h12, Expr.storeCell, RoundingModel.triv] using ho 1 2
  · simpa [h13, Expr.storeCell, RoundingModel.triv] using ho 1 3
  · exact hf (addr `Out 8) (fun r c h => by
      have := congrArg Addr.offset h; simp [addr] at this; fin_cases r <;> fin_cases c <;> omega)
  · exact hf (addr `Other 0) (fun r c => ne_addr_reg 0 (r.val * 4 + c.val)
      (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString))

/-- Closed negative-control witness 1 for K9: `dequant_neg_wrong_group` at `(0, 2)` (group 1)
writes `6 * 0.5 = 3 ≠ 18 = 6 * 3`. -/
theorem witness_k9_neg_wrong_group :
    ∃ sBad, (k9DequantNegWrongGroupBound 2 4 2).evalFloatThread .triv ⟨0, [0, 2]⟩ 0 k9State = .ok sBad ∧
      sBad.cell (addr `Out 2) = .of .bf16 (some 3) ∧
      sBad.cell (addr `Out 2) ≠ .of .bf16 (some 18) := by
  have hdiv : ∀ col : Fin 4, col.val / 2 < 2 := fun c => by fin_cases c <;> decide
  obtain ⟨sBad, hr, hval, hne⟩ := k9_dequant_neg_wrong_group_disagrees 2 4 2 2
    (by decide) (by decide) (by decide) hdiv k9State (by decide) k9Inp k9Scales 0 2
    (by norm_num [k9Inp]) (by norm_num [k9Scales])
    (k9State_inp 0 2) (k9State_scales 0 0)
  have hbad : k9Inp 0 2 * k9Scales 0 0 = 3 := by norm_num [k9Inp, k9Scales]
  have hgood : k9DequantSpec 2 hdiv k9Inp k9Scales 0 2 = 18 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  exact ⟨sBad, hr, by simpa [hbad] using hval, by simpa [hgood] using hne⟩

/-- Closed negative-control witness 2 for K9: `dequant_neg_no_scale` at `(0, 2)` writes
`6 ≠ 18 = 6 * 3`. -/
theorem witness_k9_neg_no_scale :
    ∃ sBad, (k9DequantNegNoScaleBound 2 4 2).evalFloatThread .triv ⟨0, [0, 2]⟩ 0 k9State = .ok sBad ∧
      sBad.cell (addr `Out 2) = .of .bf16 (some 6) ∧
      sBad.cell (addr `Out 2) ≠ .of .bf16 (some 18) := by
  have hdiv : ∀ col : Fin 4, col.val / 2 < 2 := fun c => by fin_cases c <;> decide
  obtain ⟨sBad, hr, hval, hne⟩ := k9_dequant_neg_no_scale_disagrees 2 4 2 2
    (by decide) (by decide) hdiv k9State (by decide) k9Inp k9Scales 0 2
    (by norm_num [k9Inp]) (by norm_num [k9Scales]) (k9State_inp 0 2)
  have hbad : k9Inp 0 2 = 6 := by norm_num [k9Inp]
  have hgood : k9DequantSpec 2 hdiv k9Inp k9Scales 0 2 = 18 := by norm_num [k9DequantSpec, k9Inp, k9Scales]
  exact ⟨sBad, hr, by simpa [hbad] using hval, by simpa [hgood] using hne⟩

/-! ### Axiom and trust-assumption audits -/

#axiomsClean witness_k5_ceil_div_reversed
#axiomsClean witness_k5_ceil_div_neg_off_by_one
#axiomsClean witness_k7_gather_index_reversed
#axiomsClean witness_k7_neg_drop_row_start
#axiomsClean witness_k7_neg_no_topk_div
#axiomsClean witness_k8_quant_reversed
#axiomsClean witness_k8_neg_drop_scale_row_guard_oob
#axiomsClean witness_k8_neg_drop_scale_row_guard_clobber
#axiomsClean witness_k8_neg_no_fp8_max_inv
#axiomsClean witness_k9_dequant_reversed
#axiomsClean witness_k9_neg_wrong_group
#axiomsClean witness_k9_neg_no_scale

/--
info: Trust assumptions used by witness_k5_ceil_div_reversed:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k5_ceil_div_reversed

/--
info: Trust assumptions used by witness_k5_ceil_div_neg_off_by_one:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k5_ceil_div_neg_off_by_one

/--
info: Trust assumptions used by witness_k7_gather_index_reversed:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k7_gather_index_reversed

/--
info: Trust assumptions used by witness_k7_neg_drop_row_start:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k7_neg_drop_row_start

/--
info: Trust assumptions used by witness_k7_neg_no_topk_div:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k7_neg_no_topk_div

/--
info: Trust assumptions used by witness_k8_quant_reversed:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k8_quant_reversed

/--
info: Trust assumptions used by witness_k8_neg_drop_scale_row_guard_oob:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k8_neg_drop_scale_row_guard_oob

/--
info: Trust assumptions used by witness_k8_neg_drop_scale_row_guard_clobber:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k8_neg_drop_scale_row_guard_clobber

/--
info: Trust assumptions used by witness_k8_neg_no_fp8_max_inv:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k8_neg_no_fp8_max_inv

/--
info: Trust assumptions used by witness_k9_dequant_reversed:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k9_dequant_reversed

/--
info: Trust assumptions used by witness_k9_neg_wrong_group:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k9_neg_wrong_group

/--
info: Trust assumptions used by witness_k9_neg_no_scale:
  none
-/
#guard_msgs in #print_trust_assumptions witness_k9_neg_no_scale

/-- `k7GatherIndexSpec` is definitionally identical to the Triton-distributed Tutorial 04
specification `VeriTile.Bench.T04.Proofs.LocalHelpers.gatherIndexSpec`. -/
theorem k7GatherIndexSpec_eq_tritonDist :
    @k7GatherIndexSpec = @VeriTile.Bench.T04.Proofs.LocalHelpers.gatherIndexSpec := rfl

#axiomsClean k7GatherIndexSpec_eq_tritonDist

/--
info: Trust assumptions used by k7GatherIndexSpec_eq_tritonDist:
  none
-/
#guard_msgs in #print_trust_assumptions k7GatherIndexSpec_eq_tritonDist

end VeriTile.Bench.TileLang.Tutorials.T04Local.Tests
