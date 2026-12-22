import bench.tilelang.examples.float_dtype_softmax.Correct
import Mathlib.Tactic.FinCases

/-! Closed zero-binder concrete witnesses and negative controls for List 71 (#2585):
`FloatDTypeSoftmax` in TileLang.

Every witness is completely closed (zero region-name hypotheses, zero unverified
premises, no unproven obligations) and audited with `#axiomsClean` and `#print_trust_assumptions`.

Concrete 2×2 inputs (`M = 2`, `B = 2`, reversed schedule `[1, 0]`):
- Row 0: `[0, 0]` → `softmax = [1/2, 1/2]`
- Row 1: `[0, Real.log 3]` → `softmax = [1/4, 3/4]`
- Both `stable_softmax_fp32` and `reciprocal_softmax_fp32` agree cell-for-cell and
  preserve exterior sentinel `Other[0] = 42`.
- Negative control `unnormalized_softmax_fp32` on Row 0 writes `[1, 1] ≠ [1/2, 1/2]`. -/
namespace VeriTile.Bench.TileLang.Examples.FloatDTypeSoftmax.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.FloatDTypeSoftmax

noncomputable section

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

private def smRow0 : Fin 2 → ℝ := ![0, 0]
private def smRow1 : Fin 2 → ℝ := ![0, Real.log 3]

private def smRows : Fin 2 → Fin 2 → ℝ :=
  fun r j => if r.val = 0 then smRow0 j else smRow1 j

private def smState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 0)
      else if a = addr `X 1 then .of .fp32 (some 0)
      else if a = addr `X 2 then .of .fp32 (some 0)
      else if a = addr `X 3 then .of .fp32 (some (Real.log 3))
      else if a = addr `Consts 0 then .of .fp32 (some log2e)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem smState_x (r : Fin 2) (j : Fin 2) :
    smState.cell (addr `X (r.val * 2 + j.val)) = .of .fp32 (some (smRows r j)) := by
  fin_cases r <;> fin_cases j
  · simp [smState, smRows, smRow0]
  · simp [smState, smRows, smRow0, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [smState, smRows, smRow1, ne_addr_off `X (by decide : 2 ≠ 0), ne_addr_off `X (by decide : 2 ≠ 1)]
  · simp [smState, smRows, smRow1, ne_addr_off `X (by decide : 3 ≠ 0), ne_addr_off `X (by decide : 3 ≠ 1),
      ne_addr_off `X (by decide : 3 ≠ 2)]

private theorem smState_consts :
    smState.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
  simp [smState,
    ne_addr_reg 0 0 (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString),
    ne_addr_reg 0 1 (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString),
    ne_addr_reg 0 2 (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString),
    ne_addr_reg 0 3 (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`X).toString)]

private theorem smRow0_spec :
    softmaxSpec (smRows 0) 0 = 1 / 2 ∧ softmaxSpec (smRows 0) 1 = 1 / 2 := by
  constructor <;> simp [softmaxSpec, smRows, smRow0, Fin.sum_univ_two] <;> norm_num

private theorem smRow1_spec :
    softmaxSpec (smRows 1) 0 = 1 / 4 ∧ softmaxSpec (smRows 1) 1 = 3 / 4 := by
  have hexp3 : Real.exp (Real.log 3) = 3 := Real.exp_log (by norm_num)
  constructor <;> simp [softmaxSpec, smRows, smRow1, Fin.sum_univ_two, hexp3] <;> norm_num

/-- Closed 2×2 reversed-schedule (`[1, 0]`) witness for BOTH `stable_softmax_fp32`
and `reciprocal_softmax_fp32` for EVERY `RoundingModel R`:
- Row 0 `[0, 0]` → `[1/2, 1/2]`
- Row 1 `[0, log 3]` → `[1/4, 3/4]`
- Cell-for-cell agreement and untouched sentinel `Other[0] = 42`. -/
theorem witness_float_dtype_softmax_reversed (R : RoundingModel) :
    let rev : List (Fin 2) := [⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ sS sR,
      runSchedule R (stableSoftmaxBound 2 2) rev smState = .ok sS ∧
      runSchedule R (reciprocalSoftmaxBound 2 2) rev smState = .ok sR ∧
      sS.cell (addr `Out 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (1 / 2)) ∧
      sS.cell (addr `Out 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (1 / 2)) ∧
      sS.cell (addr `Out 2) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (1 / 4)) ∧
      sS.cell (addr `Out 3) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (3 / 4)) ∧
      (∀ a : Addr, a.space = .global 0 → sS.cell a = sR.cell a) ∧
      sS.cell (addr `Other 0) = smState.cell (addr `Other 0) ∧
      sR.cell (addr `Other 0) = smState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ r : Fin 2, r ∈ rev := by intro r; fin_cases r <;> simp [rev]
  obtain ⟨sS, hrS, hoS, hfS⟩ := stable_softmax_grid R 2 2 (by decide) (by decide)
    smRows rev hnd hcov smState (by decide) smState_x smState_consts
  obtain ⟨sS', sR, hrS', hrR, heq⟩ := stable_eq_reciprocal_grid R 2 2 (by decide) (by decide)
    smRows rev hnd hcov smState (by decide) smState_x smState_consts
  have hss : sS' = sS := Option.some.inj (by
    have h1 : (runSchedule R (stableSoftmaxBound 2 2) rev smState).toOption = some sS := by rw [hrS]; rfl
    have h2 : (runSchedule R (stableSoftmaxBound 2 2) rev smState).toOption = some sS' := by rw [hrS']; rfl
    exact h2.symm.trans h1)
  subst sS'
  have hoth : ∀ (r j : Fin 2), addr `Other 0 ≠ addr `Out (r.val * 2 + j.val) :=
    fun r j => ne_addr_reg 0 (r.val * 2 + j.val) (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Out).toString)
  refine ⟨sS, sR, hrS, hrR, ?_, ?_, ?_, ?_, heq, hfS _ rfl hoth, ?_⟩
  · simpa [smRow0_spec.1] using hoS 0 0
  · simpa [smRow0_spec.2] using hoS 0 1
  · simpa [smRow1_spec.1] using hoS 1 0
  · simpa [smRow1_spec.2] using hoS 1 1
  · rw [← heq _ rfl]; exact hfS _ rfl hoth

/-- Closed negative-control witness: `unnormalized_softmax_fp32` on Row 0 `[0, 0]`
writes `1` instead of `1 / 2` at `Out[0, 0]` and strictly fails `softmaxSpec`. -/
theorem witness_unnormalized_negative :
    ∃ σ', execTileLangCta .triv (unnormalizedSoftmaxBound 2 2) ⟨0, [0]⟩ smState = .ok σ' ∧
      σ'.cell (addr `Out 0) = Expr.storeCell .triv (.global 0) .fp32 .fp32 (some 1) ∧
      σ'.cell (addr `Out 0) ≠ Expr.storeCell .triv (.global 0) .fp32 .fp32 (some (1 / 2)) := by
  obtain ⟨σ', hrun, _, hout, _⟩ := unnormalized_softmax_cta .triv 2 2 (by decide) (by decide)
    0 (smRows 0) smState (by decide) (smState_x 0) smState_consts
  obtain ⟨σ'', hrun', hne⟩ := unnormalized_softmax_fails_spec 2 2 (by decide) (by decide)
    0 (smRows 0) smState (by decide) (smState_x 0) smState_consts
  have hEq : σ'' = σ' := by rw [hrun] at hrun'; exact Option.some.inj (congrArg Except.toOption hrun').symm
  subst σ''
  have hm0 : VeriTile.Triton.TiledSoftmax.tileMax (by decide : 0 < 2) (smRows 0) = 0 := by
    apply le_antisymm
    · refine Finset.sup'_le _ _ (fun j _ => ?_)
      fin_cases j <;> simp [smRows, smRow0]
    · calc (0 : ℝ) = smRows 0 0 := by simp [smRows, smRow0]
        _ ≤ _ := Finset.le_sup' (smRows 0) (Finset.mem_univ (0 : Fin 2))
  refine ⟨σ', hrun, ?_, ?_⟩
  · simpa [smRows, smRow0, hm0] using hout 0
  · simpa [smRow0_spec.1] using hne 0

/-- Closed fast-math negative control: `stableSoftmaxFastMathBound` carries `fastMath = some true`. -/
theorem witness_fast_math_rejected :
    (stableSoftmaxFastMathBound 2 2).fastMath = some Bool.true ∧
    (stableSoftmaxFastMathBound 2 2).fastMath ≠ some Bool.false := by
  decide

/-! ## Axiom and trust-assumption audits -/

#axiomsClean stable_softmax_cta
#axiomsClean reciprocal_softmax_cta
#axiomsClean stable_softmax_grid
#axiomsClean reciprocal_softmax_grid
#axiomsClean stable_eq_reciprocal_grid
#axiomsClean output_parallel_perm
#axiomsClean unnormalized_softmax_cta
#axiomsClean unnormalized_softmax_fails_spec
#axiomsClean witness_float_dtype_softmax_reversed
#axiomsClean witness_unnormalized_negative
#axiomsClean witness_fast_math_rejected

/--
info: Trust assumptions used by stable_softmax_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions stable_softmax_grid

/--
info: Trust assumptions used by reciprocal_softmax_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions reciprocal_softmax_grid

/--
info: Trust assumptions used by stable_eq_reciprocal_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions stable_eq_reciprocal_grid

/--
info: Trust assumptions used by output_parallel_perm:
  none
-/
#guard_msgs in
#print_trust_assumptions output_parallel_perm

/--
info: Trust assumptions used by unnormalized_softmax_fails_spec:
  none
-/
#guard_msgs in
#print_trust_assumptions unnormalized_softmax_fails_spec

/--
info: Trust assumptions used by witness_float_dtype_softmax_reversed:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_float_dtype_softmax_reversed

end
end VeriTile.Bench.TileLang.Examples.FloatDTypeSoftmax.Tests
