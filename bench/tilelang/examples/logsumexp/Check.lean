import bench.tilelang.examples.logsumexp.Correct

/-! Closed zero-binder concrete witnesses and negative controls for K-L.5 (#232):
`StableLogSumExp` in TileLang.

Every region-name distinctness premise is discharged in-kernel via
`VeriTile.TileLang.DSL.atomicName_toString_ne` (zero `open private`,
zero `native_decide`, zero `sorry`, zero new axioms).

Covers:
1. 2-row (`M = 2`, `N = 3`) reversed-schedule `[1, 0]` witness executing all three
   positive TileLang kernels (`direct_logsumexp`, `stable_logsumexp`, `guarded_logsumexp`):
   - Row 0 `[0, 0, 0]` exercises `keep = false, simplify = false` (`fallback` branch)
     and produces `Y[0] = Real.log 3`.
   - Row 1 `[2, 2, 2]` exercises `keep = false, simplify = true` (`simplify` branch)
     and produces `Y[1] = 2 + Real.log 3`.
   - Verifies cell-for-cell agreement of all three variants for arbitrary `RoundingModel R`
     and untouched exterior sentinels `Y[2] = 99` and `Other[0] = 42`.
2. 1-row (`M = 1`, `N = 1`) witness on `[0]` exercising `keep = true` (`direct` branch)
   and producing `Y[0] = 0`, plus untouched exterior sentinels.
3. Shift-invariance witness: shifting `[0, 0, 0]` by `+5` to `[5, 5, 5]` adds `5` to the
   output (`5 + Real.log 3`).
4. Reversed `T.Parallel(3)` iteration-order witness (`[[2], [1], [0]]`) across 2 threads
   via `stable_logsumexp_parallel_perm`.
5. Concrete AST-driven negative-control witnesses:
   - `logsumexp_missing_max` on `[2, 2, 2]` writes `Real.log 3 ≠ 2 + Real.log 3`.
   - `logsumexp_wrong_reduce` on `[2, 2, 2]` writes `2 ≠ 2 + Real.log 3`.
   - `stableLogSumExpFastMathBound 2 3` has `fastMath = some true ≠ some false`. -/
namespace VeriTile.Bench.TileLang.Examples.LogSumExp.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.LogSumExp

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

/-! ### 1. 2-row reversed-schedule (`M = 2`, `N = 3`) witness -/

private def lseRows : Fin 2 → Fin 3 → ℝ :=
  fun r _ => if r.val = 0 then 0 else 2

private noncomputable def lseState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 0)
      else if a = addr `X 1 then .of .fp32 (some 0)
      else if a = addr `X 2 then .of .fp32 (some 0)
      else if a = addr `X 3 then .of .fp32 (some 2)
      else if a = addr `X 4 then .of .fp32 (some 2)
      else if a = addr `X 5 then .of .fp32 (some 2)
      else if a = addr `Consts 0 then .of .fp32 (some log2e)
      else if a = addr `Consts 1 then .of .fp32 (some ln2)
      else if a = addr `Y 2 then .of .bf16 (some 99)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .bf16 (some 0) }

private theorem lseState_x (r : Fin 2) (j : Fin 3) :
    lseState.cell (addr `X (r.val * 3 + j.val)) = .of .fp32 (some (lseRows r j)) := by
  fin_cases r <;> fin_cases j
  · simp [lseState, lseRows]
  · simp [lseState, lseRows, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [lseState, lseRows, ne_addr_off `X (by decide : 2 ≠ 0), ne_addr_off `X (by decide : 2 ≠ 1)]
  · simp [lseState, lseRows, ne_addr_off `X (by decide : 3 ≠ 0), ne_addr_off `X (by decide : 3 ≠ 1),
      ne_addr_off `X (by decide : 3 ≠ 2)]
  · simp [lseState, lseRows, ne_addr_off `X (by decide : 4 ≠ 0), ne_addr_off `X (by decide : 4 ≠ 1),
      ne_addr_off `X (by decide : 4 ≠ 2), ne_addr_off `X (by decide : 4 ≠ 3)]
  · simp [lseState, lseRows, ne_addr_off `X (by decide : 5 ≠ 0), ne_addr_off `X (by decide : 5 ≠ 1),
      ne_addr_off `X (by decide : 5 ≠ 2), ne_addr_off `X (by decide : 5 ≠ 3),
      ne_addr_off `X (by decide : 5 ≠ 4)]

private theorem lseState_c0 : lseState.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
  have hcx : ∀ m, addr `Consts 0 ≠ addr `X m := fun m =>
    ne_addr_reg 0 m (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString)
  simp [lseState, hcx]

private theorem lseState_c1 : lseState.cell (addr `Consts 1) = .of .fp32 (some ln2) := by
  have hcx : ∀ m, addr `Consts 1 ≠ addr `X m := fun m =>
    ne_addr_reg 1 m (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString)
  simp [lseState, hcx, ne_addr_off `Consts (by decide : 1 ≠ 0)]

private theorem lseRow0_spec : logSumExpSpec (lseRows ⟨0, by decide⟩) = Real.log 3 := by
  simp [logSumExpSpec, lseRows]

private theorem lseRow1_spec : logSumExpSpec (lseRows ⟨1, by decide⟩) = 2 + Real.log 3 := by
  have hshift := logSumExpSpec_shift (by decide : 0 < 3) (fun _ : Fin 3 => (0 : ℝ)) 2
  have hrow : lseRows ⟨1, by decide⟩ = fun _ : Fin 3 => (0 : ℝ) + 2 := by
    funext j; simp [lseRows]
  rw [hrow, hshift]
  simp [logSumExpSpec]
  ring

/-- Closed 2-row reversed-schedule (`[1, 0]`) witness for ALL THREE positive TileLang
LogSumExp variants (`direct_logsumexp`, `stable_logsumexp`, `guarded_logsumexp`) for
every `RoundingModel R`:
- Row 0 `[0, 0, 0]` produces `Real.log 3` (exercises `keep = false, simplify = false` fallback).
- Row 1 `[2, 2, 2]` produces `2 + Real.log 3` (exercises `keep = false, simplify = true`).
- All three variants agree cell-for-cell on `Y[0]` and `Y[1]` and preserve sentinels
  `Y[2] = 99` and `Other[0] = 42`. -/
theorem witness_logsumexp_reversed (R : RoundingModel) :
    let rev : List (Fin 2) := [⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ sD sS sG,
      runSchedule R (directLogSumExpBound 2 3) rev lseState = .ok sD ∧
      runSchedule R (stableLogSumExpBound 2 3) rev lseState = .ok sS ∧
      runSchedule R (guardedLogSumExpBound 2 3) rev lseState = .ok sG ∧
      sS.cell (addr `Y 0) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (Real.log 3)) ∧
      sS.cell (addr `Y 1) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (2 + Real.log 3)) ∧
      sD.cell (addr `Y 0) = sS.cell (addr `Y 0) ∧
      sD.cell (addr `Y 1) = sS.cell (addr `Y 1) ∧
      sG.cell (addr `Y 0) = sS.cell (addr `Y 0) ∧
      sG.cell (addr `Y 1) = sS.cell (addr `Y 1) ∧
      sD.cell (addr `Y 2) = lseState.cell (addr `Y 2) ∧
      sS.cell (addr `Y 2) = lseState.cell (addr `Y 2) ∧
      sG.cell (addr `Y 2) = lseState.cell (addr `Y 2) ∧
      sD.cell (addr `Other 0) = lseState.cell (addr `Other 0) ∧
      sS.cell (addr `Other 0) = lseState.cell (addr `Other 0) ∧
      sG.cell (addr `Other 0) = lseState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ r : Fin 2, r ∈ rev := by intro r; fin_cases r <;> simp [rev]
  obtain ⟨sD, hrD, hoD, hfD⟩ := direct_logsumexp_grid R 2 3 (by decide) (by decide) (by decide)
    lseRows rev hnd hcov lseState (by decide) lseState_x lseState_c0 lseState_c1
  obtain ⟨sS, hrS, hoS, hfS⟩ := stable_logsumexp_grid R 2 3 (by decide) (by decide) (by decide)
    lseRows rev hnd hcov lseState (by decide) lseState_x lseState_c0 lseState_c1
  obtain ⟨sG, hrG, hoG, hfG⟩ := guarded_logsumexp_grid R 2 3 (by decide) (by decide) (by decide)
    lseRows rev hnd hcov lseState (by decide) lseState_x lseState_c0 lseState_c1
  have hY2 : ∀ r : Fin 2, addr `Y 2 ≠ addr `Y r.val := fun r h => by
    have := congrArg Addr.offset h; simp [addr] at this; omega
  have hOth : ∀ r : Fin 2, addr `Other 0 ≠ addr `Y r.val := fun r =>
    ne_addr_reg 0 r.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Y).toString)
  refine ⟨sD, sS, sG, hrD, hrS, hrG,
    by rw [← lseRow0_spec]; exact hoS ⟨0, by decide⟩,
    by rw [← lseRow1_spec]; exact hoS ⟨1, by decide⟩,
    (hoD ⟨0, by decide⟩).trans (hoS ⟨0, by decide⟩).symm,
    (hoD ⟨1, by decide⟩).trans (hoS ⟨1, by decide⟩).symm,
    (hoG ⟨0, by decide⟩).trans (hoS ⟨0, by decide⟩).symm,
    (hoG ⟨1, by decide⟩).trans (hoS ⟨1, by decide⟩).symm,
    hfD (addr `Y 2) rfl hY2, hfS (addr `Y 2) rfl hY2, hfG (addr `Y 2) rfl hY2,
    hfD (addr `Other 0) rfl hOth, hfS (addr `Other 0) rfl hOth, hfG (addr `Other 0) rfl hOth⟩

/-! ### 2. 1-row (`M = 1`, `N = 1`) `keep = true` branch witness -/

private def keepRow : Fin 1 → Fin 1 → ℝ := fun _ _ => 0

private noncomputable def keepState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 0)
      else if a = addr `Consts 0 then .of .fp32 (some log2e)
      else if a = addr `Consts 1 then .of .fp32 (some ln2)
      else if a = addr `Y 1 then .of .bf16 (some 77)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .bf16 (some 0) }

private theorem keepState_x (r : Fin 1) (j : Fin 1) :
    keepState.cell (addr `X (r.val * 1 + j.val)) = .of .fp32 (some (keepRow r j)) := by
  fin_cases r; fin_cases j; simp [keepState, keepRow]

private theorem keepState_c0 : keepState.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
  have hcx : addr `Consts 0 ≠ addr `X 0 :=
    ne_addr_reg 0 0 (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString)
  simp [keepState, hcx]

private theorem keepState_c1 : keepState.cell (addr `Consts 1) = .of .fp32 (some ln2) := by
  have hcx : addr `Consts 1 ≠ addr `X 0 :=
    ne_addr_reg 1 0 (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString)
  simp [keepState, hcx, ne_addr_off `Consts (by decide : 1 ≠ 0)]

/-- Closed 1-row (`M = 1`, `N = 1`) witness on `[0]` exercising the `keep = true` (`direct`)
branch of `guarded_logsumexp` (`p = exp(0) = 1 ∈ [0.5, 2.0]`), returning `Y[0] = 0` and
preserving untouched exterior sentinels `Y[1] = 77` and `Other[0] = 42`. -/
theorem witness_guarded_keep_branch (R : RoundingModel) :
    let sched : List (Fin 1) := [⟨0, by decide⟩]
    ∃ sG,
      runSchedule R (guardedLogSumExpBound 1 1) sched keepState = .ok sG ∧
      sG.cell (addr `Y 0) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 0) ∧
      sG.cell (addr `Y 1) = keepState.cell (addr `Y 1) ∧
      sG.cell (addr `Other 0) = keepState.cell (addr `Other 0) := by
  intro sched
  have hnd : sched.Nodup := by decide
  have hcov : ∀ r : Fin 1, r ∈ sched := by intro r; fin_cases r; simp [sched]
  obtain ⟨sG, hrG, hoG, hfG⟩ := guarded_logsumexp_grid R 1 1 (by decide) (by decide) (by decide)
    keepRow sched hnd hcov keepState (by decide) keepState_x keepState_c0 keepState_c1
  have h0 : logSumExpSpec (keepRow ⟨0, by decide⟩) = 0 := by
    simp [logSumExpSpec, keepRow]
  refine ⟨sG, hrG, by rw [← h0]; exact hoG ⟨0, by decide⟩,
    hfG (addr `Y 1) rfl (fun r h => by have := congrArg Addr.offset h; simp [addr] at this),
    hfG (addr `Other 0) rfl (fun r =>
      ne_addr_reg 0 r.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Y).toString))⟩

/-! ### 3. Shift-invariance concrete witness -/

/-- Closed shift-invariance witness: shifting `[0, 0, 0]` by `+5` yields `5 + Real.log 3`. -/
theorem witness_shift_invariance :
    logSumExpSpec (fun _ : Fin 3 => (5 : ℝ)) = 5 + Real.log 3 := by
  have hshift := logSumExpSpec_shift (by decide : 0 < 3) (fun _ : Fin 3 => (0 : ℝ)) 5
  have h5 : (fun _ : Fin 3 => (5 : ℝ)) = fun _ : Fin 3 => (0 : ℝ) + 5 := by funext _; ring
  rw [h5, hshift]
  simp [logSumExpSpec]
  ring

/-! ### 4. Reversed `T.Parallel(3)` iteration-order witness -/

/-- Closed signed A5.7 `Parallel.runAll_perm` witness: running `T.Parallel(3)` in reversed
iteration order `[2, 1, 0]` across 2 threads produces the exact same state as canonical
`[0, 1, 2]`. -/
theorem witness_parallel_reversed_perm :
    let cta : Cta := ⟨0, [0]⟩
    let assign : Nat → Agent := fun j => .thread cta 0 (j % 2)
    let rev : List Nat := [2, 1, 0]
    Parallel.runAll (rev.map (shiftedExpSeg cta assign)) lseState =
      Parallel.runAll ((List.range 3).map (shiftedExpSeg cta assign)) lseState := by
  intro cta assign rev
  have hperm : rev.Perm (List.range 3) := by decide
  exact stable_logsumexp_parallel_perm cta 3 assign (fun _ => rfl) rev hperm lseState

/-! ### 5. Concrete negative-control witnesses -/

private theorem rowMax_lseRow1 : rowMax (by decide : 0 < 3) (lseRows ⟨1, by decide⟩) = 2 := by
  have hle : rowMax (by decide : 0 < 3) (lseRows ⟨1, by decide⟩) ≤ 2 := by
    unfold rowMax
    exact Finset.sup'_le _ _ (fun j _ => by simp [lseRows])
  have hge : 2 ≤ rowMax (by decide : 0 < 3) (lseRows ⟨1, by decide⟩) := by
    have := le_rowMax (by decide : 0 < 3) (lseRows ⟨1, by decide⟩) ⟨0, by decide⟩
    simpa [lseRows] using this
  linarith

/-- Closed negative-control witness: `logsumexp_missing_max` on Row 1 `[2, 2, 2]` writes
`Real.log 3 ≠ 2 + Real.log 3`. -/
theorem witness_missing_max_negative :
    ∃ sBad,
      execTileLangCta .triv (logSumExpMissingMaxBound 2 3) ⟨0, [1]⟩ lseState = .ok sBad ∧
      sBad.cell (addr `Y 1) = .of .bf16 (some (Real.log 3)) ∧
      sBad.cell (addr `Y 1) ≠ .of .bf16 (some (2 + Real.log 3)) := by
  have hm_ne : rowMax (by decide : 0 < 3) (lseRows ⟨1, by decide⟩) ≠ 0 := by
    rw [rowMax_lseRow1]; norm_num
  obtain ⟨sBad, hr, hval, hne⟩ := logsumexp_missing_max_disagrees 2 3 (by decide) (by decide) (by decide)
    ⟨1, by decide⟩ (lseRows ⟨1, by decide⟩) hm_ne lseState (by decide)
    (lseState_x ⟨1, by decide⟩) lseState_c0 lseState_c1
  rw [lseRow1_spec, rowMax_lseRow1] at hval
  have hsub : (2 : ℝ) + Real.log 3 - 2 = Real.log 3 := by ring
  rw [hsub] at hval
  rw [lseRow1_spec] at hne
  exact ⟨sBad, hr, hval, hne⟩

/-- Closed negative-control witness: `logsumexp_wrong_reduce` on Row 1 `[2, 2, 2]` uses
`T.reduce_max` instead of `T.reduce_sum`, writing `2 ≠ 2 + Real.log 3`. -/
theorem witness_wrong_reduce_negative :
    ∃ sBad,
      execTileLangCta .triv (logSumExpWrongReduceBound 2 3) ⟨0, [1]⟩ lseState = .ok sBad ∧
      sBad.cell (addr `Y 1) = .of .bf16 (some 2) ∧
      sBad.cell (addr `Y 1) ≠ .of .bf16 (some (2 + Real.log 3)) := by
  obtain ⟨sBad, hr, hval, hne⟩ := logsumexp_wrong_reduce_disagrees 2 3 (by decide) (by decide) (by decide)
    ⟨1, by decide⟩ (lseRows ⟨1, by decide⟩) lseState (by decide)
    (lseState_x ⟨1, by decide⟩) lseState_c0 lseState_c1
  rw [rowMax_lseRow1] at hval
  rw [lseRow1_spec] at hne
  exact ⟨sBad, hr, hval, hne⟩

/-- Closed negative-control witness: `TL_ENABLE_FAST_MATH: True` is rejected by the
exact-math admission gate. -/
theorem witness_fast_math_rejected :
    stableLogSumExpFastMathKernel.fastMath ≠ some Bool.false :=
  stable_logsumexp_fast_math_rejected

/-! ### Axiom and Trust Audits -/

#axiomsClean witness_logsumexp_reversed
#axiomsClean witness_guarded_keep_branch
#axiomsClean witness_shift_invariance
#axiomsClean witness_parallel_reversed_perm
#axiomsClean witness_missing_max_negative
#axiomsClean witness_wrong_reduce_negative
#axiomsClean witness_fast_math_rejected

#print_trust_assumptions witness_logsumexp_reversed
#print_trust_assumptions witness_guarded_keep_branch
#print_trust_assumptions witness_shift_invariance
#print_trust_assumptions witness_parallel_reversed_perm
#print_trust_assumptions witness_missing_max_negative
#print_trust_assumptions witness_wrong_reduce_negative
#print_trust_assumptions witness_fast_math_rejected

end VeriTile.Bench.TileLang.Examples.LogSumExp.Tests
