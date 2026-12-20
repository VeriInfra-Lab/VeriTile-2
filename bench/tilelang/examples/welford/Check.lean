import bench.tilelang.examples.welford.Correct

/-! Closed zero-binder concrete witnesses and negative controls for K-L.5 (#232):
`Welford` (with loop-carried fragment buffers across `T.Serial`) in TileLang.

Every region-name distinctness premise is discharged in-kernel via
`VeriTile.TileLang.DSL.atomicName_toString_ne` (zero `open private`,
zero `native_decide`, zero `sorry`, zero new axioms).

Covers:
1. 2-row (`M = 2`, `N = 4`) reversed-schedule `[1, 0]` witness running BOTH
   `welford_online` (loop-carried fragment buffers `cnt_f`, `mean_f`, `m2_f` across
   `T.Serial(4)`) AND `welford_twopass`:
   - Row 0 `[1, 3, 5, 7]` → `Mean[0] = 4`, `M2[0] = 20`, `Var[0] = 5`.
   - Row 1 `[2, 2, 6, 10]` → `Mean[1] = 5`, `M2[1] = 44`, `Var[1] = 11`.
   - Verifies cell-for-cell agreement across `Mean`, `M2`, `Var` for EVERY `RoundingModel R`
     and untouched exterior sentinels `Mean[2] = 99`, `M2[2] = 88`, `Var[2] = 77`,
     `Other[0] = 42`.
2. Single-row (`M = 1`, `N = 4`) address-`0` per-program witness agreeing with
   `bench/examples/Welford/RealCorrect.lean` on `[1, 3, 5, 7]`.
3. Reversed `T.Parallel(4)` iteration-order witness (`[[3], [2], [1], [0]]`) across 2 threads
   via `welford_twopass_parallel_perm`.
4. Concrete AST-driven negative-control witnesses:
   - `welford_online_sq_delta` on `[1, 3, 5, 7]` writes `M2 = 30 ≠ 20`, `Var = 15 / 2 ≠ 5`.
   - `welford_online_reset_in_loop` on `[1, 3, 5, 7]` writes `M2 = 12 ≠ 20`, `Var = 3 ≠ 5`.
   - `welfordOnlineFastMathBound 2 4` has `fastMath = some true ≠ some false`. -/
namespace VeriTile.Bench.TileLang.Examples.Welford.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.Welford

private theorem ne_addr_reg {s₁ s₂ : String} (k m : Nat)
    (h : (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString) :
    addr (Lean.Name.str .anonymous s₁) k ≠ addr (Lean.Name.str .anonymous s₂) m := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem ne_addr_off (r : Lean.Name) {k m : Nat} (h : k ≠ m) :
    addr r k ≠ addr r m := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

/-! ### 1. 2-row (`M = 2`, `N = 4`) reversed-schedule `[1, 0]` witness -/

private def wfRow0 : Fin 4 → ℝ := ![1, 3, 5, 7]
private def wfRow1 : Fin 4 → ℝ := ![2, 2, 6, 10]

private def wfRows : Fin 2 → Fin 4 → ℝ :=
  fun r j => if r.val = 0 then wfRow0 j else wfRow1 j

private noncomputable def wfState : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some 1)
      else if a = addr `X 1 then .of .fp32 (some 3)
      else if a = addr `X 2 then .of .fp32 (some 5)
      else if a = addr `X 3 then .of .fp32 (some 7)
      else if a = addr `X 4 then .of .fp32 (some 2)
      else if a = addr `X 5 then .of .fp32 (some 2)
      else if a = addr `X 6 then .of .fp32 (some 6)
      else if a = addr `X 7 then .of .fp32 (some 10)
      else if a = addr `Mean 2 then .of .bf16 (some 99)
      else if a = addr `M2 2 then .of .fp32 (some 88)
      else if a = addr `Var 2 then .of .bf16 (some 77)
      else if a = addr `Other 0 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem wfState_x (r : Fin 2) (j : Fin 4) :
    wfState.cell (addr `X (r.val * 4 + j.val)) = .of .fp32 (some (wfRows r j)) := by
  fin_cases r <;> fin_cases j
  · simp [wfState, wfRows, wfRow0]
  · simp [wfState, wfRows, wfRow0, ne_addr_off `X (by decide : 1 ≠ 0)]
  · simp [wfState, wfRows, wfRow0, ne_addr_off `X (by decide : 2 ≠ 0), ne_addr_off `X (by decide : 2 ≠ 1)]
  · simp [wfState, wfRows, wfRow0, ne_addr_off `X (by decide : 3 ≠ 0), ne_addr_off `X (by decide : 3 ≠ 1),
      ne_addr_off `X (by decide : 3 ≠ 2)]
  · simp [wfState, wfRows, wfRow1, ne_addr_off `X (by decide : 4 ≠ 0), ne_addr_off `X (by decide : 4 ≠ 1),
      ne_addr_off `X (by decide : 4 ≠ 2), ne_addr_off `X (by decide : 4 ≠ 3)]
  · simp [wfState, wfRows, wfRow1, ne_addr_off `X (by decide : 5 ≠ 0), ne_addr_off `X (by decide : 5 ≠ 1),
      ne_addr_off `X (by decide : 5 ≠ 2), ne_addr_off `X (by decide : 5 ≠ 3),
      ne_addr_off `X (by decide : 5 ≠ 4)]
  · simp [wfState, wfRows, wfRow1, ne_addr_off `X (by decide : 6 ≠ 0), ne_addr_off `X (by decide : 6 ≠ 1),
      ne_addr_off `X (by decide : 6 ≠ 2), ne_addr_off `X (by decide : 6 ≠ 3),
      ne_addr_off `X (by decide : 6 ≠ 4), ne_addr_off `X (by decide : 6 ≠ 5)]
  · simp [wfState, wfRows, wfRow1, ne_addr_off `X (by decide : 7 ≠ 0), ne_addr_off `X (by decide : 7 ≠ 1),
      ne_addr_off `X (by decide : 7 ≠ 2), ne_addr_off `X (by decide : 7 ≠ 3),
      ne_addr_off `X (by decide : 7 ≠ 4), ne_addr_off `X (by decide : 7 ≠ 5),
      ne_addr_off `X (by decide : 7 ≠ 6)]

private theorem wfRow0_mean : welfordMean (wfRows 0) = 4 := by
  simp [welfordMean, wfRows, wfRow0, Fin.sum_univ_four]; norm_num

private theorem wfRow0_m2 : welfordM2 (wfRows 0) = 20 := by
  rw [welfordM2, wfRow0_mean]
  simp [wfRows, wfRow0, Fin.sum_univ_four]; norm_num

private theorem wfRow0_var : welfordVar (wfRows 0) = 5 := by
  rw [welfordVar, wfRow0_m2]; norm_num

private theorem wfRow1_mean : welfordMean (wfRows 1) = 5 := by
  simp [welfordMean, wfRows, wfRow1, Fin.sum_univ_four]; norm_num

private theorem wfRow1_m2 : welfordM2 (wfRows 1) = 44 := by
  rw [welfordM2, wfRow1_mean]
  simp [wfRows, wfRow1, Fin.sum_univ_four]; norm_num

private theorem wfRow1_var : welfordVar (wfRows 1) = 11 := by
  rw [welfordVar, wfRow1_m2]; norm_num

/-- Closed 2-row reversed-schedule (`[1, 0]`) witness for BOTH `welford_online`
(loop-carried fragment buffers across `T.Serial(4)`) AND `welford_twopass` for EVERY
`RoundingModel R`:
- Row 0 `[1, 3, 5, 7]` → `Mean = 4`, `M2 = 20`, `Var = 5`.
- Row 1 `[2, 2, 6, 10]` → `Mean = 5`, `M2 = 44`, `Var = 11`.
- Both variants agree cell-for-cell and preserve sentinels `Mean[2] = 99`, `M2[2] = 88`,
  `Var[2] = 77`, and `Other[0] = 42`. -/
theorem witness_welford_reversed (R : RoundingModel) :
    let rev : List (Fin 2) := [⟨1, by decide⟩, ⟨0, by decide⟩]
    ∃ sOn sTp,
      runSchedule R (welfordOnlineBound 2 4) rev wfState = .ok sOn ∧
      runSchedule R (welfordTwoPassBound 2 4) rev wfState = .ok sTp ∧
      sOn.cell (addr `Mean 0) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 4) ∧
      sOn.cell (addr `M2 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 20) ∧
      sOn.cell (addr `Var 0) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 5) ∧
      sOn.cell (addr `Mean 1) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 5) ∧
      sOn.cell (addr `M2 1) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 44) ∧
      sOn.cell (addr `Var 1) = Expr.storeCell R (.global 0) .bf16 .fp32 (some 11) ∧
      sTp.cell (addr `Mean 0) = sOn.cell (addr `Mean 0) ∧
      sTp.cell (addr `M2 0) = sOn.cell (addr `M2 0) ∧
      sTp.cell (addr `Var 0) = sOn.cell (addr `Var 0) ∧
      sTp.cell (addr `Mean 1) = sOn.cell (addr `Mean 1) ∧
      sTp.cell (addr `M2 1) = sOn.cell (addr `M2 1) ∧
      sTp.cell (addr `Var 1) = sOn.cell (addr `Var 1) ∧
      sOn.cell (addr `Mean 2) = wfState.cell (addr `Mean 2) ∧
      sOn.cell (addr `M2 2) = wfState.cell (addr `M2 2) ∧
      sOn.cell (addr `Var 2) = wfState.cell (addr `Var 2) ∧
      sOn.cell (addr `Other 0) = wfState.cell (addr `Other 0) ∧
      sTp.cell (addr `Mean 2) = wfState.cell (addr `Mean 2) ∧
      sTp.cell (addr `M2 2) = wfState.cell (addr `M2 2) ∧
      sTp.cell (addr `Var 2) = wfState.cell (addr `Var 2) ∧
      sTp.cell (addr `Other 0) = wfState.cell (addr `Other 0) := by
  intro rev
  have hnd : rev.Nodup := by decide
  have hcov : ∀ r : Fin 2, r ∈ rev := by intro r; fin_cases r <;> simp [rev]
  obtain ⟨sOn, hrOn, hoOn, hfOn⟩ := welford_online_grid R 2 4 (by decide) (by decide)
    wfRows rev hnd hcov wfState (by decide) wfState_x
  obtain ⟨sTp, hrTp, hoTp, hfTp⟩ := welford_twopass_grid R 2 4 (by decide) (by decide)
    wfRows rev hnd hcov wfState (by decide) wfState_x
  have hM2 : ∀ r : Fin 2, addr `Mean 2 ≠ addr `Mean r.val ∧ addr `Mean 2 ≠ addr `M2 r.val ∧ addr `Mean 2 ≠ addr `Var r.val :=
    fun r => ⟨fun h => by have := congrArg Addr.offset h; simp [addr] at this; omega,
      ne_addr_reg 2 r.val (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`M2).toString),
      ne_addr_reg 2 r.val (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`Var).toString)⟩
  have hM2_2 : ∀ r : Fin 2, addr `M2 2 ≠ addr `Mean r.val ∧ addr `M2 2 ≠ addr `M2 r.val ∧ addr `M2 2 ≠ addr `Var r.val :=
    fun r => ⟨ne_addr_reg 2 r.val (DSL.atomicName_toString_ne : (`M2).toString ≠ (`Mean).toString),
      fun h => by have := congrArg Addr.offset h; simp [addr] at this; omega,
      ne_addr_reg 2 r.val (DSL.atomicName_toString_ne : (`M2).toString ≠ (`Var).toString)⟩
  have hV2 : ∀ r : Fin 2, addr `Var 2 ≠ addr `Mean r.val ∧ addr `Var 2 ≠ addr `M2 r.val ∧ addr `Var 2 ≠ addr `Var r.val :=
    fun r => ⟨ne_addr_reg 2 r.val (DSL.atomicName_toString_ne : (`Var).toString ≠ (`Mean).toString),
      ne_addr_reg 2 r.val (DSL.atomicName_toString_ne : (`Var).toString ≠ (`M2).toString),
      fun h => by have := congrArg Addr.offset h; simp [addr] at this; omega⟩
  have hOth : ∀ r : Fin 2, addr `Other 0 ≠ addr `Mean r.val ∧ addr `Other 0 ≠ addr `M2 r.val ∧ addr `Other 0 ≠ addr `Var r.val :=
    fun r => ⟨ne_addr_reg 0 r.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Mean).toString),
      ne_addr_reg 0 r.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`M2).toString),
      ne_addr_reg 0 r.val (DSL.atomicName_toString_ne : (`Other).toString ≠ (`Var).toString)⟩
  refine ⟨sOn, sTp, hrOn, hrTp,
    by simpa [wfRow0_mean] using (hoOn ⟨0, by decide⟩).1,
    by simpa [wfRow0_m2] using (hoOn ⟨0, by decide⟩).2.1,
    by simpa [wfRow0_var] using (hoOn ⟨0, by decide⟩).2.2,
    by simpa [wfRow1_mean] using (hoOn ⟨1, by decide⟩).1,
    by simpa [wfRow1_m2] using (hoOn ⟨1, by decide⟩).2.1,
    by simpa [wfRow1_var] using (hoOn ⟨1, by decide⟩).2.2,
    (hoTp ⟨0, by decide⟩).1.trans (hoOn ⟨0, by decide⟩).1.symm,
    (hoTp ⟨0, by decide⟩).2.1.trans (hoOn ⟨0, by decide⟩).2.1.symm,
    (hoTp ⟨0, by decide⟩).2.2.trans (hoOn ⟨0, by decide⟩).2.2.symm,
    (hoTp ⟨1, by decide⟩).1.trans (hoOn ⟨1, by decide⟩).1.symm,
    (hoTp ⟨1, by decide⟩).2.1.trans (hoOn ⟨1, by decide⟩).2.1.symm,
    (hoTp ⟨1, by decide⟩).2.2.trans (hoOn ⟨1, by decide⟩).2.2.symm,
    hfOn _ rfl hM2, hfOn _ rfl hM2_2, hfOn _ rfl hV2, hfOn _ rfl hOth,
    hfTp _ rfl hM2, hfTp _ rfl hM2_2, hfTp _ rfl hV2, hfTp _ rfl hOth⟩

/-! ### 2. Single-row (`M = 1`) address-`0` cross-frontend witness -/

/-- Closed single-row (`M = 1`, `N = 4`) per-program witness matching
`bench/examples/Welford/RealCorrect.lean` at address `0`: `[1, 3, 5, 7]` → `Mean[0] = 4`, `Var[0] = 5`. -/
theorem witness_welford_single_row_triton_spec :
    ∃ sOn sTp,
      execTileLangCta .triv (welfordOnlineBound 1 4) ⟨0, [0]⟩ wfState = .ok sOn ∧
      execTileLangCta .triv (welfordTwoPassBound 1 4) ⟨0, [0]⟩ wfState = .ok sTp ∧
      sOn.cell (addr `Mean 0) = .of .bf16 (some 4) ∧
      sOn.cell (addr `Var 0) = .of .bf16 (some 5) ∧
      sTp.cell (addr `Mean 0) = sOn.cell (addr `Mean 0) ∧
      sTp.cell (addr `Var 0) = sOn.cell (addr `Var 0) := by
  have hx : ∀ j : Fin 4, wfState.cell (addr `X j.val) = .of .fp32 (some (wfRow0 j)) := fun j => by
    simpa [wfRows] using wfState_x ⟨0, by decide⟩ j
  obtain ⟨sOn, sTp, hrOn, hrTp, hmOn, hvOn, hmEq, hvEq⟩ :=
    welford_agrees_with_triton_spec 4 (by decide) (by decide) wfRow0 wfState (by decide) hx
  have hm : (∑ i : Fin 4, wfRow0 i) / (4 : ℝ) = 4 := by
    simp [wfRow0, Fin.sum_univ_four]; norm_num
  have hv : (∑ i : Fin 4, (wfRow0 i - (∑ j : Fin 4, wfRow0 j) / (4 : ℝ)) ^ 2) / (4 : ℝ) = 5 := by
    rw [hm]; simp [wfRow0, Fin.sum_univ_four]; norm_num
  exact ⟨sOn, sTp, hrOn, hrTp, by simpa [hm] using hmOn, by simpa [hv] using hvOn, hmEq, hvEq⟩

/-! ### 3. Reversed `T.Parallel(4)` iteration-order witness -/

/-- Closed signed A5.7 `Parallel.runAll_perm` witness: running `welford_twopass`'s `T.Parallel(4)`
loop in reversed iteration order `[3, 2, 1, 0]` across 2 threads produces the exact same
state as canonical `[0, 1, 2, 3]`. -/
theorem witness_twopass_parallel_reversed_perm :
    let cta : Cta := ⟨0, [0]⟩
    let assign : Nat → Agent := fun j => .thread cta 0 (j % 2)
    let rev : List Nat := [3, 2, 1, 0]
    Parallel.runAll (rev.map (sqDevSeg cta assign 4)) wfState =
      Parallel.runAll ((List.range 4).map (sqDevSeg cta assign 4)) wfState := by
  intro cta assign rev
  have hperm : rev.Perm (List.range 4) := by decide
  exact welford_twopass_parallel_perm cta 4 assign 4 (fun _ => rfl) rev hperm wfState

/-! ### 4. Concrete AST-driven negative-control witnesses -/

private theorem wfRow0_prefixMean_0 : prefixMean (wfRows 0) 0 = 0 := prefixMean_zero _

private theorem wfRow0_prefixMean_1 : prefixMean (wfRows 0) 1 = 1 := by
  simp [prefixMean, prefixSum, wfRows, wfRow0]

private theorem wfRow0_prefixMean_2 : prefixMean (wfRows 0) 2 = 2 := by
  simp [prefixMean, prefixSum, wfRows, wfRow0, Fin.sum_univ_four]; norm_num

private theorem wfRow0_prefixMean_3 : prefixMean (wfRows 0) 3 = 3 := by
  simp [prefixMean, prefixSum, wfRows, wfRow0, Fin.sum_univ_four]; norm_num

private theorem wfRow0_prefixMean_4 : prefixMean (wfRows 0) 4 = 4 := by
  rw [prefixMean_full (by decide)]; exact wfRow0_mean

/-- Closed negative-control witness 1: `welford_online_sq_delta` (`delta * delta`) on `[1, 3, 5, 7]`
accumulates `1^2 + 2^2 + 3^2 + 4^2 = 30 ≠ 20` and `Var = 15 / 2 ≠ 5`. -/
theorem witness_sq_delta_negative :
    ∃ sBad,
      execTileLangCta .triv (welfordOnlineSqDeltaBound 2 4) ⟨0, [0]⟩ wfState = .ok sBad ∧
      sBad.cell (addr `M2 0) = .of .fp32 (some 30) ∧
      sBad.cell (addr `M2 0) ≠ .of .fp32 (some 20) ∧
      sBad.cell (addr `Var 0) = .of .bf16 (some (15 / 2)) ∧
      sBad.cell (addr `Var 0) ≠ .of .bf16 (some 5) := by
  have hne0 : wfRows 0 ⟨0, by decide⟩ ≠ prefixMean (wfRows 0) 0 := by
    rw [wfRow0_prefixMean_0]; simp [wfRows, wfRow0]
  obtain ⟨sBad, hr, hm2, hm2ne, hv, hvne⟩ :=
    welford_online_sq_delta_disagrees 2 4 (by decide) (by decide) 0
      (wfRows 0) ⟨0, by decide⟩ hne0 wfState (by decide) (wfState_x 0)
  have hsq30 : sqDeltaM2 (wfRows 0) 4 = 30 := by
    simp only [sqDeltaM2, show (3 : Nat) < 4 by decide, show (2 : Nat) < 4 by decide,
      show (1 : Nat) < 4 by decide, show (0 : Nat) < 4 by decide, ↓reduceDIte,
      wfRow0_prefixMean_0, wfRow0_prefixMean_1, wfRow0_prefixMean_2, wfRow0_prefixMean_3]
    simp [wfRows, wfRow0]; norm_num
  have hdiv : (30 : ℝ) / (4 : ℝ) = 15 / 2 := by norm_num
  exact ⟨sBad, hr,
    by simpa [hsq30] using hm2,
    by simpa [wfRow0_m2] using hm2ne,
    by simpa [hsq30, hdiv] using hv,
    by simpa [wfRow0_var] using hvne⟩

/-- Closed negative-control witness 2: `welford_online_reset_in_loop` (`T.clear(m2_f)` inside
`T.Serial(4)`) on `[1, 3, 5, 7]` retains only the last step `(7 - 3) * (7 - 4) = 12 ≠ 20` and
`Var = 3 ≠ 5`. -/
theorem witness_reset_in_loop_negative :
    ∃ sBad,
      execTileLangCta .triv (welfordOnlineResetInLoopBound 2 4) ⟨0, [0]⟩ wfState = .ok sBad ∧
      sBad.cell (addr `M2 0) = .of .fp32 (some 12) ∧
      sBad.cell (addr `M2 0) ≠ .of .fp32 (some 20) ∧
      sBad.cell (addr `Var 0) = .of .bf16 (some 3) ∧
      sBad.cell (addr `Var 0) ≠ .of .bf16 (some 5) := by
  have hprev_pos : 0 < prefixM2 (wfRows 0) (4 - 1) := by
    change 0 < prefixM2 (wfRows 0) 3
    rw [prefixM2, wfRow0_prefixMean_3]
    simp [wfRows, wfRow0, Fin.sum_univ_four]; norm_num
  obtain ⟨sBad, hr, hm2, hm2ne, hv, hvne⟩ :=
    welford_online_reset_in_loop_disagrees 2 4 (by decide) (by decide) 0
      (wfRows 0) hprev_pos wfState (by decide) (wfState_x 0)
  have hrst12 : resetLastStepM2 (wfRows 0) 4 = 12 := by
    simp only [resetLastStepM2, show (3 : Nat) < 4 by decide, ↓reduceDIte, wfRow0_prefixMean_3]
    change (wfRows 0 ⟨3, by decide⟩ - 3) * (wfRows 0 ⟨3, by decide⟩ - prefixMean (wfRows 0) 4) = 12
    rw [wfRow0_prefixMean_4]
    simp [wfRows, wfRow0]; norm_num
  have hdiv : (12 : ℝ) / (4 : ℝ) = 3 := by norm_num
  exact ⟨sBad, hr,
    by simpa [hrst12] using hm2,
    by simpa [wfRow0_m2] using hm2ne,
    by simpa [hrst12, hdiv] using hv,
    by simpa [wfRow0_var] using hvne⟩

/-- Closed negative-control witness 3: `TL_ENABLE_FAST_MATH: True` is rejected by the
exact-math admission gate. -/
theorem witness_fast_math_rejected :
    (welfordOnlineFastMathBound 2 4).fastMath ≠ some Bool.false :=
  welford_online_fast_math_rejected 2 4

/-! ### Axiom and Trust Audits -/

#axiomsClean witness_welford_reversed
#axiomsClean witness_welford_single_row_triton_spec
#axiomsClean witness_twopass_parallel_reversed_perm
#axiomsClean witness_sq_delta_negative
#axiomsClean witness_reset_in_loop_negative
#axiomsClean witness_fast_math_rejected

#print_trust_assumptions witness_welford_reversed
#print_trust_assumptions witness_welford_single_row_triton_spec
#print_trust_assumptions witness_twopass_parallel_reversed_perm
#print_trust_assumptions witness_sq_delta_negative
#print_trust_assumptions witness_reset_in_loop_negative
#print_trust_assumptions witness_fast_math_rejected

end VeriTile.Bench.TileLang.Examples.Welford.Tests
