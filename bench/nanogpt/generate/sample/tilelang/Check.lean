import bench.nanogpt.generate.sample.tilelang.Correct

/-! Concrete positive witnesses and negative controls for #226 (TileLang front end).
Exercises `sample_step` through both `evalExprThread` (executable shape/bounds
check) and `sample_row_iter` / `sample_row_iter_rand` (`Program.evalFloatThread`
iterated across a 3-bin distribution `[0, 1/4, 3/4]` and a boundary distribution
`[0, u0, 1 - u0]` at deterministic `u0 = Random.randReal 0 0 .bits32 10`). -/
namespace VeriTile.Bench.NanoGPT.Generate.Sample.Tile
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton

example : kernel.accepted = true := by with_unfolding_all rfl
example : kernel.fastMath = some false := by with_unfolding_all rfl

-- Only an executable front-end check. The real-number proofs use Floats.real R.
private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => false, fun x _ => x, fun x _ => x, id, id, id⟩
private def baseState : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 0) }
#guard (kernel.evalExprThread ⟨0, [0]⟩ 0 baseState (some shapeOnly)).toOption.isSome
#guard (kernel.evalExprThread ⟨0, [1]⟩ 0 baseState (some shapeOnly)).toOption.isNone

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

/-- Concrete TileLang whole-row execution on `[0, 1/4, 3/4]` at `u = 0`:
skips the zero-probability bin 0 and stores `1`, disagreeing with the `<`
comparator (`countCdfLt rowFixed 0 = 0`). -/
theorem witness_zero_mass_skip (R : RoundingModel) (fast : kernel.fastMath = some false)
    (hIntExact : ∀ n : Nat, n ≤ 3 → R.round .fp32 (n : ℝ) = (n : ℝ)) :
    ∃ sFinal, iterRow R baseState rowFixed 0 3 le_rfl = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = .of .fp32 (some 1) ∧
      sFinal.cell (addr `Out 0) ≠ .of .fp32 (some (countCdfLt rowFixed 0 : ℝ)) := by
  classical
  obtain ⟨_, h1, h2, h3⟩ := cumProb_rowFixed
  obtain ⟨sFinal, hIter, hOut, _⟩ :=
    sample_row_iter R fast baseState (by decide) rowFixed rowFixed_prob zero_lt_one hIntExact
  have hidx : sampleIndex rowFixed 0 = 1 :=
    (sampleIndex_eq_iff rowFixed_prob le_rfl zero_lt_one 1).mpr
      ⟨by rw [show (1 : Fin 3).val = 1 from rfl, h1],
       by rw [show (1 : Fin 3).val + 1 = 2 from rfl, h2]; norm_num⟩
  have hlt0 : countCdfLt rowFixed 0 = 0 := by
    unfold countCdfLt
    rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro j _
    fin_cases j <;> simp [h1, h2, h3]
  refine ⟨sFinal, hIter, ?_, ?_⟩
  · rw [hidx] at hOut
    simpa using hOut
  · rw [hOut, hidx, hlt0]
    simp only [MemCell.of, ne_eq, Sigma.mk.inj_iff, heq_eq_eq, true_and]
    intro h
    have h10 : (1 : ℝ) = 0 := by simpa using Option.some_injective _ h
    norm_num at h10

/-- Concrete TileLang whole-row execution on `[0, 1/4, 3/4]` at exact CDF
boundary `u = 1/4`: advances past bin 1 to select bin `2`, whereas `<`
(`countCdfLt rowFixed (1/4) = 1`) stays in bin 1. -/
theorem witness_exact_boundary (R : RoundingModel) (fast : kernel.fastMath = some false)
    (hIntExact : ∀ n : Nat, n ≤ 3 → R.round .fp32 (n : ℝ) = (n : ℝ)) :
    ∃ sFinal, iterRow R baseState rowFixed ((1 : ℝ) / 4) 3 le_rfl = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = .of .fp32 (some 2) ∧
      sFinal.cell (addr `Out 0) ≠ .of .fp32 (some (countCdfLt rowFixed ((1 : ℝ) / 4) : ℝ)) := by
  classical
  obtain ⟨_, h1, h2, h3⟩ := cumProb_rowFixed
  obtain ⟨sFinal, hIter, hOut, _⟩ :=
    sample_row_iter R fast baseState (by decide) rowFixed rowFixed_prob
      (u := (1 : ℝ) / 4) (by norm_num) hIntExact
  have hidx : sampleIndex rowFixed ((1 : ℝ) / 4) = 2 :=
    (sampleIndex_eq_iff rowFixed_prob (by norm_num) (by norm_num) 2).mpr
      ⟨by rw [show (2 : Fin 3).val = 2 from rfl, h2],
       by rw [show (2 : Fin 3).val + 1 = 3 from rfl, h3]; norm_num⟩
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
  refine ⟨sFinal, hIter, ?_, ?_⟩
  · rw [hidx] at hOut
    simpa using hOut
  · rw [hOut, hidx, hltq]
    simp only [MemCell.of, ne_eq, Sigma.mk.inj_iff, heq_eq_eq, true_and]
    intro h
    have h21 : (2 : ℝ) = 1 := by simpa using Option.some_injective _ h
    norm_num at h21

/-- Concrete TileLang whole-row execution with deterministic Philox `rand`
(`u0 = Random.randReal 0 0 .bits32 10`) on `[0, u0, 1 - u0]` (exact boundary
at `u0`), verifying `Out[0] = 2` and strict disagreement with `countCdfLt`. -/
theorem witness_rand_boundary (R : RoundingModel) (fast : kernel.fastMath = some false)
    (hIntExact : ∀ n : Nat, n ≤ 3 → R.round .fp32 (n : ℝ) = (n : ℝ)) :
    let u0 := Random.randReal 0 0 .bits32 10
    let p : Fin 3 → ℝ := ![0, u0, 1 - u0]
    ∃ sFinal, iterRow R baseState p u0 3 le_rfl = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = .of .fp32 (some 2) ∧
      sFinal.cell (addr `Out 0) ≠ .of .fp32 (some (countCdfLt p u0 : ℝ)) := by
  classical
  intro u0 p
  have hrange := Random.randReal_range 0 0 .bits32 10
  have hu0 : 0 ≤ u0 := hrange.1
  have hu1 : u0 < 1 := hrange.2.2
  have hp : IsProbDist p := by
    refine ⟨fun i => ?_, ?_⟩
    · fin_cases i <;> simp [p] <;> linarith
    · rw [Fin.sum_univ_three]
      simp only [p, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      ring
  have hc0 : cumProb p 0 = 0 := cumProb_zero p
  have hc1 : cumProb p 1 = 0 := by
    have := cumProb_succ p 0
    simp only [Fin.val_zero, zero_add, hc0, zero_add] at this
    simpa [p] using this
  have hc2 : cumProb p 2 = u0 := by
    have := cumProb_succ p 1
    simp only [Fin.val_one, hc1, zero_add] at this
    simpa [p] using this
  have hc3 : cumProb p 3 = 1 := cumProb_full_eq_one hp
  have hidx : sampleIndex p u0 = 2 :=
    (sampleIndex_eq_iff hp hu0 hu1 2).mpr
      ⟨by rw [show (2 : Fin 3).val = 2 from rfl, hc2],
       by rw [show (2 : Fin 3).val + 1 = 3 from rfl, hc3]; exact hu1⟩
  have hlt_le : countCdfLt p u0 ≤ 1 := by
    unfold countCdfLt
    have hsub : (Finset.univ.filter fun j : Fin 3 => cumProb p (j.val + 1) < u0) ⊆ {0} := by
      intro j hj
      have hlt := (Finset.mem_filter.mp hj).2
      fin_cases j
      · simp
      · simp only [hc2] at hlt
        exact (lt_irrefl u0 hlt).elim
      · simp only [hc3] at hlt
        linarith
    exact (Finset.card_le_card hsub).trans (by simp)
  obtain ⟨sFinal, hIter, hOut, _⟩ :=
    sample_row_iter_rand R fast baseState (by decide) p hp hIntExact 0 0
  refine ⟨sFinal, hIter, ?_, ?_⟩
  · rw [hidx] at hOut
    simpa using hOut
  · rw [hOut, hidx]
    simp only [MemCell.of, ne_eq, Sigma.mk.inj_iff, heq_eq_eq, true_and]
    intro h
    have h2 : (2 : ℝ) = (countCdfLt p u0 : ℝ) := by simpa using Option.some_injective _ h
    have hnat : (2 : Nat) = countCdfLt p u0 := by exact_mod_cast h2
    omega

#axiomsClean witness_zero_mass_skip
#axiomsClean witness_exact_boundary
#axiomsClean witness_rand_boundary
#print_trust_assumptions witness_zero_mass_skip
#print_trust_assumptions witness_exact_boundary
#print_trust_assumptions witness_rand_boundary

end VeriTile.Bench.NanoGPT.Generate.Sample.Tile
