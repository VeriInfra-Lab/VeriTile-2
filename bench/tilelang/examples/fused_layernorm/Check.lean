import bench.tilelang.examples.fused_layernorm.Correct
import Mathlib.Tactic.FinCases

/-! Closed zero-binder concrete witnesses and negative controls for List 71 (#2585):
`FusedLayerNorm` in TileLang.

Concrete 2×2 non-contiguous strided inputs (`M = 2`, `N = 2`, stride `S = 4`, `eps = 3`,
reversed schedule `[1, 0]`):
- `Gamma = [2, 4]`, `Beta = [5, -1]`
- Row 0 (offsets `0, 1`): `[-1, 1]` → `μ = 0, var = 1, sqrt(1 + 3) = 2` → `Y = [4, 1]`
- Row 1 (offsets `4, 5`): `[3, 1]`  → `μ = 2, var = 1, sqrt(1 + 3) = 2` → `Y = [6, -3]`
- Padding cells (`Y[2], Y[3], Y[6], Y[7]`) and `Other[0] = 42` remain untouched.
- Both `two_pass_layernorm` and `fused_layernorm` agree cell-for-cell.
- Negative control `layernorm_no_beta` writes `[-1, 2]` on Row 0 instead of `[4, 1]`. -/
namespace VeriTile.Bench.TileLang.Examples.FusedLayerNorm.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.FusedLayerNorm

noncomputable section

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

private def lnRow0 : Fin 2 → ℝ := ![-1, 1]
private def lnRow1 : Fin 2 → ℝ := ![3, 1]

private def lnRows : Fin 2 → Fin 2 → ℝ :=
  fun r j => if r.val = 0 then lnRow0 j else lnRow1 j

private def lnGamma : Fin 2 → ℝ := ![2, 4]
private def lnBeta : Fin 2 → ℝ := ![5, -1]

private def lnState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some (-1))
      else if a = addr `X 1 then .of .fp32 (some 1)
      else if a = addr `X 4 then .of .fp32 (some 3)
      else if a = addr `X 5 then .of .fp32 (some 1)
      else if a = addr `Gamma 0 then .of .fp32 (some 2)
      else if a = addr `Gamma 1 then .of .fp32 (some 4)
      else if a = addr `Beta 0 then .of .fp32 (some 5)
      else if a = addr `Beta 1 then .of .fp32 (some (-1))
      else if a = addr `Eps 0 then .of .fp32 (some 3)
      else if a = addr `Y 2 then .of .bf16 (some 99)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem lnState_x (r : Fin 2) (j : Fin 2) :
    lnState.cell (addr `X (r.val * 4 + j.val)) = .of .fp32 (some (lnRows r j)) := by
  fin_cases r <;> fin_cases j
  · simp [lnState, lnRows, lnRow0]
  · simp [lnState, lnRows, lnRow0, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [lnState, lnRows, lnRow1, ne_addr_off `X (by decide : 4 ≠ 0), ne_addr_off `X (by decide : 4 ≠ 1)]
  · simp [lnState, lnRows, lnRow1, ne_addr_off `X (by decide : 5 ≠ 0), ne_addr_off `X (by decide : 5 ≠ 1),
      ne_addr_off `X (by decide : 5 ≠ 4)]

private theorem lnState_gamma (j : Fin 2) :
    lnState.cell (addr `Gamma j.val) = .of .fp32 (some (lnGamma j)) := by
  fin_cases j
  · simp [lnState, lnGamma,
      ne_addr_reg 0 0 (DSL.atomicName_toString_ne : (`Gamma).toString ≠ (`X).toString),
      ne_addr_reg 0 1 (DSL.atomicName_toString_ne : (`Gamma).toString ≠ (`X).toString),
      ne_addr_reg 0 4 (DSL.atomicName_toString_ne : (`Gamma).toString ≠ (`X).toString),
      ne_addr_reg 0 5 (DSL.atomicName_toString_ne : (`Gamma).toString ≠ (`X).toString)]
  · simp [lnState, lnGamma,
      ne_addr_reg 1 0 (DSL.atomicName_toString_ne : (`Gamma).toString ≠ (`X).toString),
      ne_addr_reg 1 1 (DSL.atomicName_toString_ne : (`Gamma).toString ≠ (`X).toString),
      ne_addr_reg 1 4 (DSL.atomicName_toString_ne : (`Gamma).toString ≠ (`X).toString),
      ne_addr_reg 1 5 (DSL.atomicName_toString_ne : (`Gamma).toString ≠ (`X).toString),
      ne_addr_off `Gamma (by decide : 1 ≠ 0)]

private theorem lnState_beta (j : Fin 2) :
    lnState.cell (addr `Beta j.val) = .of .fp32 (some (lnBeta j)) := by
  fin_cases j
  · simp [lnState, lnBeta,
      ne_addr_reg 0 0 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`X).toString),
      ne_addr_reg 0 1 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`X).toString),
      ne_addr_reg 0 4 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`X).toString),
      ne_addr_reg 0 5 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`X).toString),
      ne_addr_reg 0 0 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`Gamma).toString),
      ne_addr_reg 0 1 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`Gamma).toString)]
  · simp [lnState, lnBeta,
      ne_addr_reg 1 0 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`X).toString),
      ne_addr_reg 1 1 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`X).toString),
      ne_addr_reg 1 4 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`X).toString),
      ne_addr_reg 1 5 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`X).toString),
      ne_addr_reg 1 0 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`Gamma).toString),
      ne_addr_reg 1 1 (DSL.atomicName_toString_ne : (`Beta).toString ≠ (`Gamma).toString),
      ne_addr_off `Beta (by decide : 1 ≠ 0)]

private theorem lnState_eps :
    lnState.cell (addr `Eps 0) = .of .fp32 (some 3) := by
  simp [lnState,
    ne_addr_reg 0 0 (DSL.atomicName_toString_ne : (`Eps).toString ≠ (`X).toString),
    ne_addr_reg 0 1 (DSL.atomicName_toString_ne : (`Eps).toString ≠ (`X).toString),
    ne_addr_reg 0 4 (DSL.atomicName_toString_ne : (`Eps).toString ≠ (`X).toString),
    ne_addr_reg 0 5 (DSL.atomicName_toString_ne : (`Eps).toString ≠ (`X).toString),
    ne_addr_reg 0 0 (DSL.atomicName_toString_ne : (`Eps).toString ≠ (`Gamma).toString),
    ne_addr_reg 0 1 (DSL.atomicName_toString_ne : (`Eps).toString ≠ (`Gamma).toString),
    ne_addr_reg 0 0 (DSL.atomicName_toString_ne : (`Eps).toString ≠ (`Beta).toString),
    ne_addr_reg 0 1 (DSL.atomicName_toString_ne : (`Eps).toString ≠ (`Beta).toString)]

private theorem lnRow0_spec :
    layerNormSpec (lnRows 0) lnGamma lnBeta 3 0 = 4 ∧
    layerNormSpec (lnRows 0) lnGamma lnBeta 3 1 = 1 := by
  have hmu : lnMean (lnRows 0) = 0 := by simp [lnMean, lnRows, lnRow0, Fin.sum_univ_two]
  have hvar : lnVar (lnRows 0) = 1 := by
    simp [lnVar, lnM2, hmu, lnRows, lnRow0, Fin.sum_univ_two]
  have hsq : Real.sqrt (1 + 3) = 2 := by rw [show (1 : ℝ) + 3 = 2 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)
  constructor <;> simp [layerNormSpec, hmu, hvar, hsq, lnRows, lnRow0, lnGamma, lnBeta] <;> norm_num

private theorem lnRow1_spec :
    layerNormSpec (lnRows 1) lnGamma lnBeta 3 0 = 6 ∧
    layerNormSpec (lnRows 1) lnGamma lnBeta 3 1 = -3 := by
  have hmu : lnMean (lnRows 1) = 2 := by simp [lnMean, lnRows, lnRow1, Fin.sum_univ_two]; norm_num
  have hvar : lnVar (lnRows 1) = 1 := by
    simp [lnVar, lnM2, hmu, lnRows, lnRow1, Fin.sum_univ_two]; norm_num
  have hsq : Real.sqrt (1 + 3) = 2 := by rw [show (1 : ℝ) + 3 = 2 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)
  constructor <;> simp [layerNormSpec, hmu, hvar, hsq, lnRows, lnRow1, lnGamma, lnBeta] <;> norm_num

/-- Closed 2×2 strided (`S = 4`, `eps = 3`, reversed schedule `[1, 0]`) witness for BOTH
`two_pass_layernorm` and `fused_layernorm` for EVERY `RoundingModel R`:
- Row 0 `[-1, 1]` → `Y[0] = 4`, `Y[1] = 1`
- Row 1 `[3, 1]`  → `Y[4] = 6`, `Y[5] = -3`
- Stride-padding sentinel `Y[2] = 99` and exterior sentinel `Other[0] = 42` untouched. -/
theorem witness_fused_layernorm_reversed (R : RoundingModel)
    (hNExact : R.round .fp32 (2 : ℝ) = (2 : ℝ)) :
    let rev : List (Fin 2) := [⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ sT sF,
      runSchedule R (twoPassLayerNormBound 2 2 4) rev lnState = .ok sT ∧
      runSchedule R (fusedLayerNormBound 2 2 4) rev lnState = .ok sF ∧
      sT.cell (addr `Y 0) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 4) ∧
      sT.cell (addr `Y 1) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 1) ∧
      sT.cell (addr `Y 4) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 6) ∧
      sT.cell (addr `Y 5) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (-3)) ∧
      (∀ a : Addr, a.space = .global 0 → sT.cell a = sF.cell a) ∧
      sT.cell (addr `Y 2) = lnState.cell (addr `Y 2) ∧
      sT.cell (addr `Other 0) = lnState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ r : Fin 2, r ∈ rev := by intro r; fin_cases r <;> simp [rev]
  obtain ⟨sT, hrT, hoT, hfT⟩ := two_pass_layernorm_grid R 2 2 4 (by decide) (by decide) (by decide) hNExact
    lnRows lnGamma lnBeta 3 rev hnd hcov lnState (by decide) lnState_x lnState_gamma lnState_beta lnState_eps
  obtain ⟨sT', sF, hrT', hrF, heq⟩ := two_pass_eq_fused_grid R 2 2 4 (by decide) (by decide) (by decide) hNExact
    lnRows lnGamma lnBeta 3 rev hnd hcov lnState (by decide) lnState_x lnState_gamma lnState_beta lnState_eps
  have hEq : sT' = sT := Option.some.inj (by
    have h1 : (runSchedule R (twoPassLayerNormBound 2 2 4) rev lnState).toOption = some sT := by rw [hrT]; rfl
    have h2 : (runSchedule R (twoPassLayerNormBound 2 2 4) rev lnState).toOption = some sT' := by rw [hrT']; rfl
    exact h2.symm.trans h1)
  subst sT'
  have hpad : ∀ (r j : Fin 2), addr `Y 2 ≠ addr `Y (r.val * 4 + j.val) := by
    intro r j; fin_cases r <;> fin_cases j <;> exact ne_addr_off `Y (by decide)
  have hoth : ∀ (r j : Fin 2), addr `Other 0 ≠ addr `Y (r.val * 4 + j.val) :=
    fun r j => ne_addr_reg 0 (r.val * 4 + j.val) (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Y).toString)
  refine ⟨sT, sF, hrT, hrF, ?_, ?_, ?_, ?_, heq, hfT _ rfl hpad, hfT _ rfl hoth⟩
  · simpa [lnRow0_spec.1] using hoT 0 0
  · simpa [lnRow0_spec.2] using hoT 0 1
  · simpa [lnRow1_spec.1] using hoT 1 0
  · simpa [lnRow1_spec.2] using hoT 1 1

/-- Closed negative-control witness: `layernorm_no_beta` on Row 0 writes `-1` instead of `4`
at `Y[0]` and strictly fails `layerNormSpec`. -/
theorem witness_no_beta_negative :
    ∃ σ', execTileLangCta .triv (layerNormNoBetaBound 2 2 4) ⟨0, [0]⟩ lnState = .ok σ' ∧
      σ'.cell (addr `Y 0) = Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (-1)) ∧
      σ'.cell (addr `Y 0) ≠ Expr.storeCell .triv (.global 0) .bf16 .fp32 (some 4) := by
  obtain ⟨σ', hrun, _, hout, _⟩ := layernorm_no_beta_cta .triv 2 2 4 (by decide) (by decide) (by decide) rfl
    0 (lnRows 0) lnGamma 3 lnState (by decide) (lnState_x 0) lnState_gamma lnState_eps
  obtain ⟨σ'', hrun', hne⟩ := layernorm_no_beta_fails_spec 2 2 4 (by decide) (by decide) (by decide)
    0 (lnRows 0) lnGamma lnBeta 3 lnState (by decide) (lnState_x 0) lnState_gamma lnState_eps 0
    (by simp [lnBeta])
  have hEq : σ'' = σ' := by rw [hrun] at hrun'; exact Option.some.inj (congrArg Except.toOption hrun').symm
  subst σ''
  have hmu : lnMean (lnRows 0) = 0 := by simp [lnMean, lnRows, lnRow0, Fin.sum_univ_two]
  have hvar : lnVar (lnRows 0) = 1 := by
    simp [lnVar, lnM2, hmu, lnRows, lnRow0, Fin.sum_univ_two]
  have hsq : Real.sqrt (1 + 3) = 2 := by rw [show (1 : ℝ) + 3 = 2 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)
  refine ⟨σ', hrun, ?_, ?_⟩
  · have hval : (lnRows 0 0 - lnMean (lnRows 0)) / Real.sqrt (lnVar (lnRows 0) + 3) * lnGamma 0 = -1 := by
      simp [hmu, hvar, hsq, lnRows, lnRow0, lnGamma]
    simpa [hval] using hout 0
  · simpa [lnRow0_spec.1] using hne

/-- Closed fast-math negative control: `twoPassFastMathBound` carries `fastMath = some true`. -/
theorem witness_fast_math_rejected :
    (twoPassFastMathBound 2 2 4).fastMath = some Bool.true ∧
    (twoPassFastMathBound 2 2 4).fastMath ≠ some Bool.false := by
  decide

/-- `T.rsqrt` form (#2782) of `witness_fused_layernorm_reversed`, the same closed witness. -/
theorem witness_fused_layernorm_rsqrt_reversed (R : RoundingModel)
    (hNExact : R.round .fp32 (2 : ℝ) = (2 : ℝ)) :
    let rev : List (Fin 2) := [⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ sT sF,
      runSchedule R (twoPassLayerNormRsqrtBound 2 2 4) rev lnState = .ok sT ∧
      runSchedule R (fusedLayerNormRsqrtBound 2 2 4) rev lnState = .ok sF ∧
      sT.cell (addr `Y 0) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 4) ∧
      sT.cell (addr `Y 1) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 1) ∧
      sT.cell (addr `Y 4) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 6) ∧
      sT.cell (addr `Y 5) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (-3)) ∧
      (∀ a : Addr, a.space = .global 0 → sT.cell a = sF.cell a) ∧
      sT.cell (addr `Y 2) = lnState.cell (addr `Y 2) ∧
      sT.cell (addr `Other 0) = lnState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ r : Fin 2, r ∈ rev := by intro r; fin_cases r <;> simp [rev]
  obtain ⟨sT, hrT, hoT, hfT⟩ := two_pass_layernorm_rsqrt_grid R 2 2 4 (by decide) (by decide) (by decide) hNExact
    lnRows lnGamma lnBeta 3 rev hnd hcov lnState (by decide) lnState_x lnState_gamma lnState_beta lnState_eps
  obtain ⟨sT', sF, hrT', hrF, heq⟩ := two_pass_eq_fused_rsqrt_grid R 2 2 4 (by decide) (by decide) (by decide) hNExact
    lnRows lnGamma lnBeta 3 rev hnd hcov lnState (by decide) lnState_x lnState_gamma lnState_beta lnState_eps
  have hEq : sT' = sT := Option.some.inj (by
    have h1 : (runSchedule R (twoPassLayerNormRsqrtBound 2 2 4) rev lnState).toOption = some sT := by rw [hrT]; rfl
    have h2 : (runSchedule R (twoPassLayerNormRsqrtBound 2 2 4) rev lnState).toOption = some sT' := by rw [hrT']; rfl
    exact h2.symm.trans h1)
  subst sT'
  have hpad : ∀ (r j : Fin 2), addr `Y 2 ≠ addr `Y (r.val * 4 + j.val) := by
    intro r j; fin_cases r <;> fin_cases j <;> exact ne_addr_off `Y (by decide)
  have hoth : ∀ (r j : Fin 2), addr `Other 0 ≠ addr `Y (r.val * 4 + j.val) :=
    fun r j => ne_addr_reg 0 (r.val * 4 + j.val) (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Y).toString)
  refine ⟨sT, sF, hrT, hrF, ?_, ?_, ?_, ?_, heq, hfT _ rfl hpad, hfT _ rfl hoth⟩
  · simpa [lnRow0_spec.1] using hoT 0 0
  · simpa [lnRow0_spec.2] using hoT 0 1
  · simpa [lnRow1_spec.1] using hoT 1 0
  · simpa [lnRow1_spec.2] using hoT 1 1

/-- `T.rsqrt` form (#2782) of `witness_no_beta_negative`, the same closed witness. -/
theorem witness_no_beta_rsqrt_negative :
    ∃ σ', execTileLangCta .triv (layerNormNoBetaRsqrtBound 2 2 4) ⟨0, [0]⟩ lnState = .ok σ' ∧
      σ'.cell (addr `Y 0) = Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (-1)) ∧
      σ'.cell (addr `Y 0) ≠ Expr.storeCell .triv (.global 0) .bf16 .fp32 (some 4) := by
  obtain ⟨σ', hrun, _, hout, _⟩ := layernorm_no_beta_rsqrt_cta .triv 2 2 4 (by decide) (by decide) (by decide) rfl
    0 (lnRows 0) lnGamma 3 lnState (by decide) (lnState_x 0) lnState_gamma lnState_eps
  obtain ⟨σ'', hrun', hne⟩ := layernorm_no_beta_rsqrt_fails_spec 2 2 4 (by decide) (by decide) (by decide)
    0 (lnRows 0) lnGamma lnBeta 3 lnState (by decide) (lnState_x 0) lnState_gamma lnState_eps 0
    (by simp [lnBeta])
  have hEq : σ'' = σ' := by rw [hrun] at hrun'; exact Option.some.inj (congrArg Except.toOption hrun').symm
  subst σ''
  have hmu : lnMean (lnRows 0) = 0 := by simp [lnMean, lnRows, lnRow0, Fin.sum_univ_two]
  have hvar : lnVar (lnRows 0) = 1 := by
    simp [lnVar, lnM2, hmu, lnRows, lnRow0, Fin.sum_univ_two]
  have hsq : Real.sqrt (1 + 3) = 2 := by rw [show (1 : ℝ) + 3 = 2 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)
  refine ⟨σ', hrun, ?_, ?_⟩
  · have hval : (lnRows 0 0 - lnMean (lnRows 0)) / Real.sqrt (lnVar (lnRows 0) + 3) * lnGamma 0 = -1 := by
      simp [hmu, hvar, hsq, lnRows, lnRow0, lnGamma]
    simpa [hval] using hout 0
  · simpa [lnRow0_spec.1] using hne

/-! ## Axiom and trust-assumption audits -/

#axiomsClean two_pass_layernorm_cta
#axiomsClean fused_layernorm_cta
#axiomsClean two_pass_layernorm_grid
#axiomsClean fused_layernorm_grid
#axiomsClean two_pass_eq_fused_grid
#axiomsClean affine_parallel_perm
#axiomsClean layernorm_no_beta_cta
#axiomsClean layernorm_no_beta_fails_spec
#axiomsClean witness_fused_layernorm_reversed
#axiomsClean witness_no_beta_negative
#axiomsClean witness_fast_math_rejected
#axiomsClean two_pass_layernorm_rsqrt_cta
#axiomsClean fused_layernorm_rsqrt_cta
#axiomsClean two_pass_layernorm_rsqrt_grid
#axiomsClean fused_layernorm_rsqrt_grid
#axiomsClean two_pass_eq_fused_rsqrt_grid
#axiomsClean layernorm_no_beta_rsqrt_cta
#axiomsClean layernorm_no_beta_rsqrt_fails_spec
#axiomsClean witness_fused_layernorm_rsqrt_reversed
#axiomsClean witness_no_beta_rsqrt_negative

/--
info: Trust assumptions used by two_pass_layernorm_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions two_pass_layernorm_grid

/--
info: Trust assumptions used by fused_layernorm_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions fused_layernorm_grid

/--
info: Trust assumptions used by two_pass_eq_fused_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions two_pass_eq_fused_grid

/--
info: Trust assumptions used by affine_parallel_perm:
  none
-/
#guard_msgs in
#print_trust_assumptions affine_parallel_perm

/--
info: Trust assumptions used by layernorm_no_beta_fails_spec:
  none
-/
#guard_msgs in
#print_trust_assumptions layernorm_no_beta_fails_spec

/--
info: Trust assumptions used by witness_fused_layernorm_reversed:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_fused_layernorm_reversed


/--
info: Trust assumptions used by two_pass_layernorm_rsqrt_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions two_pass_layernorm_rsqrt_grid

/--
info: Trust assumptions used by fused_layernorm_rsqrt_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions fused_layernorm_rsqrt_grid

/--
info: Trust assumptions used by two_pass_eq_fused_rsqrt_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions two_pass_eq_fused_rsqrt_grid

/--
info: Trust assumptions used by layernorm_no_beta_rsqrt_fails_spec:
  none
-/
#guard_msgs in
#print_trust_assumptions layernorm_no_beta_rsqrt_fails_spec

/--
info: Trust assumptions used by witness_fused_layernorm_rsqrt_reversed:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_fused_layernorm_rsqrt_reversed

end
end VeriTile.Bench.TileLang.Examples.FusedLayerNorm.Tests
