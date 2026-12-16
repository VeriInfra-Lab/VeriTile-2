import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.nanogpt.generate.topk.triton.Grid

/-! Witness and negative example for #224 on the row `[2, 2, 1]` with `k = 1` and
temperature 1. The k-th largest value is 2, so nanoGPT's `<` keeps both tied 2s
and removes the 1. The `≤` filter (`topKFilterLe`) also removes the 2s, and the
kernel's launch does not meet it: `Out[0]` holds 2, not the `≤` filter's value. -/
namespace VeriTile.Bench.NanoGPT.Generate.TopK.Tests

open VeriTile.Triton VeriTile.Bench.NanoGPT.Generate.TopK

private def row : Fin 3 → ℝ := ![2, 2, 1]

private theorem row0 : row 0 = 2 := rfl
private theorem row1 : row 1 = 2 := rfl
private theorem row2 : row 2 = 1 := rfl

private theorem scaled_row : scaleRow 1 row = row := by
  funext i; simp [scaleRow]

private theorem kth_row : kthLargest row 1 = 2 := by
  obtain ⟨i, hi⟩ := kthLargest_mem row (k := 1) le_rfl (by decide)
  have hlt : row 2 < kthLargest row 1 := by
    rw [lt_kthLargest_iff row le_rfl (by decide)]
    unfold countAbove
    exact Finset.card_pos.mpr ⟨0, by simp [row0, row2]⟩
  rw [hi] at hlt ⊢
  fin_cases i <;> simp [row] at hlt ⊢

/-- The specification keeps the ties and removes the smaller entry. -/
theorem witness_spec :
    temperatureTopK 1 1 row 0 = ((2 : ℝ) : WithBot ℝ) ∧
      temperatureTopK 1 1 row 1 = ((2 : ℝ) : WithBot ℝ) ∧
      temperatureTopK 1 1 row 2 = ⊥ := by
  simp only [temperatureTopK, scaled_row, topKFilter, kth_row, row0, row1, row2]
  norm_num

/-- The negative example: with `≤` the tied maximum is removed too. -/
theorem le_filter_differs : topKFilterLe (scaleRow 1 row) 1 0 = ⊥ ∧
    topKFilterLe (scaleRow 1 row) 1 0 ≠ temperatureTopK 1 1 row 0 := by
  have h : topKFilterLe (scaleRow 1 row) 1 0 = ⊥ := by
    simp only [scaled_row, topKFilterLe, kth_row, row0]
    norm_num
  refine ⟨h, ?_⟩
  rw [h, witness_spec.1]
  exact WithBot.bot_ne_coe

private noncomputable def input : BlockState :=
  (((default : BlockState).writeMem "logits" 0 2).writeMem "logits" 1 2).writeMem "logits" 2 1

private theorem input_row : (fun c : Fin 3 => input.readMem "logits" (0 * 3 + c.val)) = row := by
  funext c
  fin_cases c <;> simp [input, row, BlockState.readMem, BlockState.writeMem, MemCell.real,
    MemCell.readAs, MemCell.of]

/-- Non-vacuous launch of the kernel on one row of 3 logits: a launch exists, and
every launch stores `[2, 2, 0]`, the last cell being the model's fallback for `-inf`.
The `≤` filter would have stored 0 in `Out[0]`, so the kernel does not meet it. -/
theorem witness_launch :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (filterAlg "logits" "out" 1 (1 : Nat) 3 4) ⟨[1 * 3]⟩ input final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (filterAlg "logits" "out" 1 (1 : Nat) 3 4) ⟨[1 * 3]⟩ input sFinal →
      sFinal.mem "out" 0 = MemCell.real 2 ∧ sFinal.mem "out" 1 = MemCell.real 2 ∧
      sFinal.mem "out" 2 = MemCell.real 0 ∧
      sFinal.mem "out" 0 ≠ MemCell.real ((topKFilterLe (scaleRow 1 row) 1 0).unbotD 0) := by
  obtain ⟨hex, hall⟩ := filter_grid "logits" "out" 1 (rows := 1) (V := 3) (BLOCK_V := 4) (k := 1)
    (by decide) (by decide) le_rfl (by decide) input
  refine ⟨hex, fun sFinal hL => ?_⟩
  have hcell : ∀ j : Fin 3, sFinal.mem "out" (0 * 3 + j.val) =
      MemCell.real ((temperatureTopK 1 1 row j).unbotD 0) := by
    intro j
    rw [← input_row]
    exact (hall sFinal hL).1 0 j
  obtain ⟨w0, w1, w2⟩ := witness_spec
  have hA : sFinal.mem "out" 0 = MemCell.real 2 := by
    have h := hcell 0
    rw [w0, WithBot.unbotD_coe] at h
    simpa using h
  have hB : sFinal.mem "out" 1 = MemCell.real 2 := by
    have h := hcell 1
    rw [w1, WithBot.unbotD_coe] at h
    simpa using h
  have hC : sFinal.mem "out" 2 = MemCell.real 0 := by
    have h := hcell 2
    rw [w2, WithBot.unbotD_bot] at h
    simpa using h
  refine ⟨hA, hB, hC, ?_⟩
  rw [hA, le_filter_differs.1, WithBot.unbotD_bot]
  simp only [MemCell.real, MemCell.of, ne_eq, Sigma.mk.inj_iff, heq_eq_eq, true_and]
  intro h
  have h2 : (2 : ℝ) = 0 := by
    exact Option.some_injective _ h
  norm_num at h2

#axiomsClean lt_kthLargest_iff
#axiomsClean kthLargest_mem
#axiomsClean topKFilter_eq_count
#axiomsClean filter_exec
#axiomsClean filter_grid
#axiomsClean witness_spec
#axiomsClean le_filter_differs
#axiomsClean witness_launch
#print_trust_assumptions filter_grid

end VeriTile.Bench.NanoGPT.Generate.TopK.Tests
