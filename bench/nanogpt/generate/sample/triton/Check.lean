import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.nanogpt.generate.sample.triton.Grid

/-! Positive witnesses and negative controls for #226 (Triton front end):
1. On `rowFixed = ![0, 1/4, 3/4]`:
   - interval lengths are `0`, `1/4`, `3/4` and Lebesgue measures are
     `0`, `ENNReal.ofReal (1/4)`, `ENNReal.ofReal (3/4)`;
   - `u = 0` skips the zero-probability bin 0 and selects index 1, whereas the
     `<` negative control (`countCdfLt`) wrongly returns 0;
   - `u = 1/4` (exact CDF boundary) selects index 2, whereas `countCdfLt`
     wrongly returns 1.
2. Non-vacuous 2-row Triton `sample_grid` launch (`rows = 2, V = 3, BLOCK_V = 4`,
   `seed = .i32 0`):
   - Row 0 uses `rowBoundary = ![0, u0, 1 - u0]` where `u0 = drawUniform (.i32 0) 0`
     places an exact CDF boundary at `u0`: every ordinary launch stores `Out[0] = 2`,
     strictly disagreeing with the `<` comparator `countCdfLt rowBoundary u0 ≤ 1`.
   - Row 1 uses `rowFixed = ![0, 1/4, 3/4]`: every ordinary launch stores the
     inverse-CDF index in `{1, 2}` and never selects the zero-probability bin 0.
   - Untouched cells outside `Out[0..2)` remain unchanged. -/
namespace VeriTile.Bench.NanoGPT.Generate.Sample.Tests

open VeriTile.Triton VeriTile.Bench.NanoGPT.Generate.Sample

private noncomputable def rowFixed : Fin 3 → ℝ := ![0, (1 : ℝ) / 4, (3 : ℝ) / 4]

private theorem rowFixed_prob : IsProbDist rowFixed := by
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i
    · simp [rowFixed]
    · simp [rowFixed]
    · simp [rowFixed]; norm_num
  · rw [Fin.sum_univ_three]
    simp only [rowFixed, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    norm_num

private theorem cumProb_rowFixed :
    cumProb rowFixed 0 = 0 ∧
    cumProb rowFixed 1 = 0 ∧
    cumProb rowFixed 2 = (1 : ℝ) / 4 ∧
    cumProb rowFixed 3 = 1 := by
  have h0 : cumProb rowFixed 0 = 0 := cumProb_zero rowFixed
  have h1 : cumProb rowFixed 1 = 0 := by
    have := cumProb_succ rowFixed 0
    simp only [Fin.val_zero, zero_add, h0, zero_add] at this
    simpa [rowFixed] using this
  have h2 : cumProb rowFixed 2 = (1 : ℝ) / 4 := by
    have := cumProb_succ rowFixed 1
    simp only [Fin.val_one, h1, zero_add] at this
    simpa [rowFixed] using this
  have h3 : cumProb rowFixed 3 = 1 := cumProb_full_eq_one rowFixed_prob
  exact ⟨h0, h1, h2, h3⟩

/-- Interval lengths and Lebesgue measures of the three bins of `[0, 1/4, 3/4]`. -/
theorem witness_lengths_and_volume :
    (cumProb rowFixed 1 - cumProb rowFixed 0 = 0) ∧
    (cumProb rowFixed 2 - cumProb rowFixed 1 = (1 : ℝ) / 4) ∧
    (cumProb rowFixed 3 - cumProb rowFixed 2 = (3 : ℝ) / 4) ∧
    MeasureTheory.volume (selectingSet rowFixed 0) = 0 ∧
    MeasureTheory.volume (selectingSet rowFixed 1) = ENNReal.ofReal ((1 : ℝ) / 4) ∧
    MeasureTheory.volume (selectingSet rowFixed 2) = ENNReal.ofReal ((3 : ℝ) / 4) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [rowFixed] using selectingInterval_length rowFixed 0
  · simpa [rowFixed] using selectingInterval_length rowFixed 1
  · simpa [rowFixed] using selectingInterval_length rowFixed 2
  · rw [selectingSet_volume rowFixed_prob 0]; simp [rowFixed]
  · rw [selectingSet_volume rowFixed_prob 1]; simp [rowFixed]
  · rw [selectingSet_volume rowFixed_prob 2]; simp [rowFixed]

/-- Specification witnesses on `[0, 1/4, 3/4]`: `u = 0` skips the zero-mass bin 0
and selects bin 1; `u = 1/4` (exact boundary) selects bin 2. -/
theorem witness_spec :
    sampleIndex rowFixed 0 = 1 ∧
    sampleIndex rowFixed ((1 : ℝ) / 4) = 2 := by
  obtain ⟨_, h1, h2, h3⟩ := cumProb_rowFixed
  constructor
  · exact (sampleIndex_eq_iff rowFixed_prob le_rfl zero_lt_one 1).mpr
      ⟨by rw [show (1 : Fin 3).val = 1 from rfl, h1],
       by rw [show (1 : Fin 3).val + 1 = 2 from rfl, h2]; norm_num⟩
  · exact (sampleIndex_eq_iff rowFixed_prob (by norm_num) (by norm_num) 2).mpr
      ⟨by rw [show (2 : Fin 3).val = 2 from rfl, h2],
       by rw [show (2 : Fin 3).val + 1 = 3 from rfl, h3]; norm_num⟩

/-- Negative control: replacing `≤` by `<` (`countCdfLt`) wrongly selects the
zero-probability bin 0 at `u = 0` and stays in bin 1 at the exact boundary `u = 1/4`. -/
theorem lt_comparator_differs :
    countCdfLt rowFixed 0 = 0 ∧
    countCdfLt rowFixed 0 ≠ sampleIndex rowFixed 0 ∧
    countCdfLt rowFixed ((1 : ℝ) / 4) = 1 ∧
    countCdfLt rowFixed ((1 : ℝ) / 4) ≠ sampleIndex rowFixed ((1 : ℝ) / 4) := by
  classical
  obtain ⟨_, h1, h2, h3⟩ := cumProb_rowFixed
  have hlt0 : countCdfLt rowFixed 0 = 0 := by
    unfold countCdfLt
    rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro j _
    fin_cases j <;> simp [h1, h2, h3]
  have hltq : countCdfLt rowFixed ((1 : ℝ) / 4) = 1 := by
    unfold countCdfLt
    have hset : (Finset.univ.filter fun j : Fin 3 =>
        cumProb rowFixed (j.val + 1) < (1 : ℝ) / 4) = {0} := by
      ext j
      fin_cases j
      · simp [h1]
      · simp [h2]
      · simp [h3]; norm_num
    rw [hset, Finset.card_singleton]
  refine ⟨hlt0, ?_, hltq, ?_⟩
  · rw [hlt0, witness_spec.1]; decide
  · rw [hltq, witness_spec.2]; decide

private noncomputable def u0 : ℝ := drawUniform (.i32 0) 0

private noncomputable def rowBoundary : Fin 3 → ℝ := ![0, u0, 1 - u0]

private theorem rowBoundary_prob : IsProbDist rowBoundary := by
  obtain ⟨h0, h1⟩ := drawUniform_range (.i32 0) 0
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i <;> simp [rowBoundary, u0] <;> linarith
  · rw [Fin.sum_univ_three]
    simp only [rowBoundary, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    ring

private theorem cumProb_rowBoundary :
    cumProb rowBoundary 1 = 0 ∧
    cumProb rowBoundary 2 = u0 ∧
    cumProb rowBoundary 3 = 1 := by
  have h0 : cumProb rowBoundary 0 = 0 := cumProb_zero rowBoundary
  have h1 : cumProb rowBoundary 1 = 0 := by
    have := cumProb_succ rowBoundary 0
    simp only [Fin.val_zero, zero_add, h0, zero_add] at this
    simpa [rowBoundary] using this
  have h2 : cumProb rowBoundary 2 = u0 := by
    have := cumProb_succ rowBoundary 1
    simp only [Fin.val_one, h1, zero_add] at this
    simpa [rowBoundary] using this
  have h3 : cumProb rowBoundary 3 = 1 := cumProb_full_eq_one rowBoundary_prob
  exact ⟨h1, h2, h3⟩

private theorem sampleIndex_rowBoundary : sampleIndex rowBoundary u0 = 2 := by
  obtain ⟨h0, h1⟩ := drawUniform_range (.i32 0) 0
  obtain ⟨_, hc2, hc3⟩ := cumProb_rowBoundary
  exact (sampleIndex_eq_iff rowBoundary_prob h0 h1 2).mpr
    ⟨by rw [show (2 : Fin 3).val = 2 from rfl, hc2]; rfl,
     by rw [show (2 : Fin 3).val + 1 = 3 from rfl, hc3]; exact h1⟩

private theorem countCdfLt_rowBoundary_le_one : countCdfLt rowBoundary u0 ≤ 1 := by
  classical
  obtain ⟨_, hc2, hc3⟩ := cumProb_rowBoundary
  obtain ⟨_, h1⟩ := drawUniform_range (.i32 0) 0
  have hu1 : u0 < 1 := h1
  unfold countCdfLt
  have hsub : (Finset.univ.filter fun j : Fin 3 => cumProb rowBoundary (j.val + 1) < u0) ⊆ {0} := by
    intro j hj
    have hlt := (Finset.mem_filter.mp hj).2
    fin_cases j
    · simp
    · simp only [hc2] at hlt
      exact (lt_irrefl u0 hlt).elim
    · simp only [hc3] at hlt
      linarith
  exact (Finset.card_le_card hsub).trans (by simp)

private noncomputable def input : BlockState :=
  ((((((default : BlockState).writeMem "probs" 0 0).writeMem "probs" 1 u0).writeMem
    "probs" 2 (1 - u0)).writeMem "probs" 3 0).writeMem
    "probs" 4 ((1 : ℝ) / 4)).writeMem "probs" 5 ((3 : ℝ) / 4)

private theorem input_row0 :
    (fun c : Fin 3 => input.readMem "probs" (0 * 3 + c.val)) = rowBoundary := by
  funext c
  fin_cases c <;> simp [input, rowBoundary, BlockState.readMem, BlockState.writeMem,
    MemCell.real, MemCell.readAs, MemCell.of]

private theorem input_row1 :
    (fun c : Fin 3 => input.readMem "probs" (1 * 3 + c.val)) = rowFixed := by
  funext c
  fin_cases c <;> simp [input, rowFixed, BlockState.readMem, BlockState.writeMem,
    MemCell.real, MemCell.readAs, MemCell.of]

/-- Non-vacuous 2-row Triton grid launch witness (`rows = 2, V = 3, BLOCK_V = 4`,
`seed = .i32 0`). Row 0 tests an exact CDF boundary at `u0 = tl.rand(0, 0)` and
strictly refutes the `<` comparator (`countCdfLt`). Row 1 tests `[0, 1/4, 3/4]`
and shows the zero-probability bin 0 is never selected. -/
theorem witness_launch :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (sampleAlg "probs" "out" (.i32 0) 3 4) ⟨[2]⟩ input final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (sampleAlg "probs" "out" (.i32 0) 3 4) ⟨[2]⟩ input sFinal →
      sFinal.mem "out" 0 = MemCell.real 2 ∧
      sFinal.mem "out" 0 ≠ MemCell.real (countCdfLt rowBoundary u0 : ℝ) ∧
      sFinal.mem "out" 1 = MemCell.real (sampleIndex rowFixed (drawUniform (.i32 0) 1) : ℝ) ∧
      sFinal.mem "out" 1 ≠ MemCell.real 0 ∧
      sFinal.mem "out" 2 = input.mem "out" 2 := by
  have hseed : seedValid (.i32 0) := by simp [seedValid, Random.IntegerType.inRange]
  have hprobs : ∀ r : Fin 2, IsProbDist (fun c : Fin 3 => input.readMem "probs" (r.val * 3 + c.val)) := by
    intro r
    fin_cases r
    · exact input_row0 ▸ rowBoundary_prob
    · exact input_row1 ▸ rowFixed_prob
  obtain ⟨hex, hall⟩ := sample_grid "probs" "out" (.i32 0) (rows := 2) (V := 3) (BLOCK_V := 4)
    (by decide) (by decide) (by decide) hseed input hprobs
  refine ⟨hex, fun sFinal hL => ?_⟩
  have hr0 := (hall sFinal hL).1 0
  have hr1 := (hall sFinal hL).1 1
  have hframe := (hall sFinal hL).2 "out" 2 (Or.inr le_rfl)
  have hOut0 : sFinal.mem "out" 0 = MemCell.real 2 := by
    have h := hr0.1
    simp only [Fin.val_zero, input_row0] at h
    rw [show drawUniform (.i32 0) 0 = u0 from rfl, sampleIndex_rowBoundary] at h
    simpa using h
  have hOut0_ne : sFinal.mem "out" 0 ≠ MemCell.real (countCdfLt rowBoundary u0 : ℝ) := by
    rw [hOut0]
    simp only [MemCell.real, MemCell.of, ne_eq, Sigma.mk.inj_iff, heq_eq_eq, true_and]
    intro h
    have h2 : (2 : ℝ) = (countCdfLt rowBoundary u0 : ℝ) := Option.some_injective _ h
    have hnat : (2 : Nat) = countCdfLt rowBoundary u0 := by exact_mod_cast h2
    have hle := countCdfLt_rowBoundary_le_one
    omega
  have hOut1 : sFinal.mem "out" 1 = MemCell.real (sampleIndex rowFixed (drawUniform (.i32 0) 1) : ℝ) := by
    have h := hr1.1
    simpa [input_row1] using h
  have hOut1_ne0 : sFinal.mem "out" 1 ≠ MemCell.real 0 := by
    rw [hOut1]
    simp only [MemCell.real, MemCell.of, ne_eq, Sigma.mk.inj_iff, heq_eq_eq, true_and]
    intro h
    have h0 : (sampleIndex rowFixed (drawUniform (.i32 0) 1) : ℝ) = 0 := Option.some_injective _ h
    have hnat : sampleIndex rowFixed (drawUniform (.i32 0) 1) = 0 := by exact_mod_cast h0
    obtain ⟨hu0, hu1⟩ := drawUniform_range (.i32 0) 1
    exact sampleIndex_skips_zero rowFixed_prob hu0 hu1 (i := 0) (by simp [rowFixed]) hnat
  exact ⟨hOut0, hOut0_ne, hOut1, hOut1_ne0, hframe⟩

#axiomsClean sample_exec
#axiomsClean sample_grid
#axiomsClean witness_lengths_and_volume
#axiomsClean witness_spec
#axiomsClean lt_comparator_differs
#axiomsClean witness_launch
#print_trust_assumptions sample_grid

end VeriTile.Bench.NanoGPT.Generate.Sample.Tests
