import bench.equiv.examples.LogSumExp
import bench.equiv.examples.Welford
import bench.equiv.examples.KL5Negative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Closed Concrete Witnesses for K-L.7 (`#234`): K-L.5 Pairs (`StableLogSumExp` & `Welford`)

Public client (zero `open private`, zero `native_decide`, zero `sorry`) verifying closed,
zero-binder witnesses for the two K-L.5 Triton ≡ TileLang pairs (Pairs 8 & 9), their
same-state passing positives, and all 8 universal (`∀ P₂`) negative controls:

1. **Pair 8 (`StableLogSumExp`) — `fallback` and `simplify` branches
   (`client_pair8_logSumExp_fallback_and_simplify`):**
   2×3 matrix with row 0 `[0, 0, 0]` (`fallback` branch → `y[0] = Real.log 3`, sentinel
   `y[1] = 99`) and row 1 `[2, 2, 2]` (`simplify` branch → `y[1] = 2 + Real.log 3`,
   sentinel `y[0] = 99`), exercising all 6 positive `CrossFrontendEquiv` pairings across
   Triton `directIO` / `optimizedIO` and TileLang `directLogSumExpKernel` /
   `stableLogSumExpKernel` / `guardedLogSumExpKernel`.
2. **Pair 8 (`StableLogSumExp`) — `keep` branch (`client_pair8_logSumExp_keep_branch`):**
   1×1 matrix `[0]` (`p = 1 ∈ [0.5, 2.0]` → `keep = true` branch, `y[0] = 0`, sentinel
   `y[1] = 77` untouched on both sides).
3. **Pair 9 (`Welford`) — online (`T.Serial` loop-carried fragments) & two-pass
   (`client_pair9_welford_all_variants`):**
   Single-row domain (`M = 1, N = 4, pid = 0, stride = 4`, row `[1, 3, 5, 7]`), proving all
   4 positive `CrossFrontendEquiv` pairings (`online`, `twopass`, `online_vs_twopass`,
   `twopass_vs_online`) with concrete readbacks `mean[0] = 4`, `var[0] = 5`, and untouched
   exterior sentinels `mean[1] = 99`, `var[1] = 77`, `"sentinel"[0] = 42`.
4. **Same-State Passing Positives & All 8 Universal (`∀ P₂`) Negative Controls
   (`client_kl5_same_state_positives_and_negatives`):**
   - `StableLogSumExp`: same-state passing positive + `logsumexp_missing_max` (same `tileOps`,
     outputs `Real.log 3 ≠ 2 + Real.log 3`), `logsumexp_wrong_reduce` (`2 ≠ 2 + Real.log 3`),
     changed block size bound (`N = 2` vs `3`), and `TL_ENABLE_FAST_MATH: True` (`run = none`).
   - `Welford`: same-state passing positive + `welford_online_sq_delta` (same `tileOps`,
     outputs `Var = 15 / 2 ≠ 5`), `welford_online_reset_in_loop` (`Var = 3 ≠ 5`),
     changed block size bound (`N = 2` vs `4`), and `TL_ENABLE_FAST_MATH: True` (`run = none`).

Every client theorem passes `#axiomsClean` and `#guard_msgs in #print_trust_assumptions`
(`none`). -/

namespace VeriTile.Bench.Equiv.Examples.KL5Client

open VeriTile.Triton
open VeriTile.TileLang
open VeriTile.Equiv
open VeriTile.Equiv.CrossFrontend
open VeriTile.Bench.Equiv.Examples.LogSumExp
open VeriTile.Bench.Equiv.Examples.Welford
open VeriTile.Bench.Equiv.Examples.KL5Negative
open VeriTile.Bench.TileLang.Examples.LogSumExp
open VeriTile.Bench.TileLang.Examples.Welford

noncomputable section

/-! ## Pair 8: `StableLogSumExp` (`fallback`, `simplify`, and `keep` branch regimes) -/

/-- Concrete 2×3 `StableLogSumExp` state at row `pid = 0`:
row 0 = `[0, 0, 0]` (`guarded_logsumexp` `fallback` branch → `Real.log 3`),
row 1 = `[2, 2, 2]`, exterior output sentinel `y[1] = 99`. -/
def clientLseFallbackState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real (if o < 3 then 0 else 2)
      else if r = ⟨"y"⟩ ∧ o = 1 then MemCell.real 99
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 2 }

/-- Concrete 2×3 `StableLogSumExp` state at row `pid = 1`:
row 0 = `[0, 0, 0]`, row 1 = `[2, 2, 2]` (`guarded_logsumexp` `simplify` branch → `2 + Real.log 3`),
exterior output sentinel `y[0] = 99`. -/
def clientLseSimplifyState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real (if o < 3 then 0 else 2)
      else if r = ⟨"y"⟩ ∧ o = 0 then MemCell.real 99
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 1
    undef := fun _ _ => 0
    numPids := fun _ => 2 }

/-- Concrete 1×1 `StableLogSumExp` state at row `pid = 0`:
row 0 = `[0]` (`p = 1 ∈ [0.5, 2.0]`, `guarded_logsumexp` `keep` branch → `0`),
exterior output sentinel `y[1] = 77`. -/
def clientLseKeepState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real 0
      else if r = ⟨"y"⟩ ∧ o = 1 then MemCell.real 77
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

private theorem clientLseFallback_spec :
    logSumExpSpec (fun j : Fin 3 => clientLseFallbackState.readMem ⟨"x"⟩ (0 * 3 + j.val)) =
      Real.log 3 := by
  have hrow : (fun j : Fin 3 => clientLseFallbackState.readMem ⟨"x"⟩ (0 * 3 + j.val)) =
      fun _ : Fin 3 => (0 : ℝ) := by
    funext j
    have hj : j.val < 3 := j.isLt
    simp [clientLseFallbackState, hj, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  rw [hrow]
  simp [logSumExpSpec]

private theorem clientLseSimplify_spec :
    logSumExpSpec (fun j : Fin 3 => clientLseSimplifyState.readMem ⟨"x"⟩ (1 * 3 + j.val)) =
      2 + Real.log 3 := by
  have hshift := logSumExpSpec_shift (by decide : 0 < 3) (fun _ : Fin 3 => (0 : ℝ)) 2
  have hrow : (fun j : Fin 3 => clientLseSimplifyState.readMem ⟨"x"⟩ (1 * 3 + j.val)) =
      fun _ : Fin 3 => (0 : ℝ) + 2 := by
    funext j
    have hj : ¬ 1 * 3 + j.val < 3 := by omega
    simp [clientLseSimplifyState, hj, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  rw [hrow, hshift]
  simp [logSumExpSpec]
  ring

private theorem clientLseFallback_pid0 : clientLseFallbackState.pids 0 = 0 := rfl
private theorem clientLseSimplify_pid0 : clientLseSimplifyState.pids 0 = 1 := rfl
private theorem clientLseKeep_pid0 : clientLseKeepState.pids 0 = 0 := rfl

private theorem clientLseKeep_spec :
    logSumExpSpec (fun j : Fin 1 => clientLseKeepState.readMem ⟨"x"⟩ (0 * 1 + j.val)) = 0 := by
  have hrow : (fun j : Fin 1 => clientLseKeepState.readMem ⟨"x"⟩ (0 * 1 + j.val)) =
      fun _ : Fin 1 => (0 : ℝ) := by
    funext j
    simp [clientLseKeepState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  rw [hrow]
  simp [logSumExpSpec]

theorem client_pair8_logSumExp_fallback_and_simplify :
    let P := tilelangLogSumExpProjection 2 3 (by omega) (by omega) (by omega)
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
      directLogSumExpKernel .triv clientLseFallbackState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
      stableLogSumExpKernel .triv clientLseFallbackState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 3).kernel
      guardedLogSumExpKernel .triv clientLseFallbackState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
      guardedLogSumExpKernel .triv clientLseSimplifyState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 3).kernel
      stableLogSumExpKernel .triv clientLseSimplifyState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 3).kernel
      directLogSumExpKernel .triv clientLseSimplifyState ∧
    (∃ fT0 fL0,
      tritonFrontend.run (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 3).kernel
        .triv clientLseFallbackState = some fT0 ∧
      (tilelangLogSumExpFrontend 2 3).run guardedLogSumExpKernel
        .triv clientLseFallbackState = some fL0 ∧
      fT0.mem ⟨"y"⟩ 0 = MemCell.real (Real.log 3) ∧
      fL0.mem ⟨"y"⟩ 0 = MemCell.real (Real.log 3) ∧
      fT0.mem ⟨"y"⟩ 1 = MemCell.real 99 ∧
      fL0.mem ⟨"y"⟩ 1 = MemCell.real 99) ∧
    (∃ fT1 fL1,
      tritonFrontend.run (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 3).kernel
        .triv clientLseSimplifyState = some fT1 ∧
      (tilelangLogSumExpFrontend 2 3).run guardedLogSumExpKernel
        .triv clientLseSimplifyState = some fL1 ∧
      fT1.mem ⟨"y"⟩ 1 = MemCell.real (2 + Real.log 3) ∧
      fL1.mem ⟨"y"⟩ 1 = MemCell.real (2 + Real.log 3) ∧
      fT1.mem ⟨"y"⟩ 0 = MemCell.real 99 ∧
      fL1.mem ⟨"y"⟩ 0 = MemCell.real 99) := by
  dsimp only
  have hD0 := directLogSumExp_crossFrontend_equiv 2 3 (by omega) (by omega) (by omega) clientLseFallbackState (by decide)
  have hS0 := stableLogSumExp_crossFrontend_equiv 2 3 (by omega) (by omega) (by omega) clientLseFallbackState (by decide)
  have hG0 := guardedLogSumExp_crossFrontend_equiv 2 3 (by omega) (by omega) (by omega) clientLseFallbackState (by decide)
  have hDG1 := direct_vs_guarded_logSumExp_crossFrontend_equiv 2 3 (by omega) (by omega) (by omega) clientLseSimplifyState (by decide)
  have hOS1 := optimized_vs_stable_logSumExp_crossFrontend_equiv 2 3 (by omega) (by omega) (by omega) clientLseSimplifyState (by decide)
  have hOD1 := optimized_vs_direct_logSumExp_crossFrontend_equiv 2 3 (by omega) (by omega) (by omega) clientLseSimplifyState (by decide)
  have hG1 := guardedLogSumExp_crossFrontend_equiv 2 3 (by omega) (by omega) (by omega) clientLseSimplifyState (by decide)
  refine ⟨hD0, hS0, hG0, hDG1, hOS1, hOD1, ?_, ?_⟩
  · obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := hG0
    have hkT : kT = (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 3).kernel.toAlgKernel := by
      rw [triton_optimizedLogSumExp_lower] at hT_low
      exact (Option.some.inj hT_low).symm
    subst hkT
    have hkL : kL = tilelangLogSumExpAlg 2 3 := by
      simp [tilelangLogSumExpProjection] at hL_low
      exact hL_low.symm
    subst hkL
    obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_optimizedLogSumExp_execR 3 (by omega) clientLseFallbackState
    obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangLogSumExpAlg_execR_inBounds .triv 2 3 clientLseFallbackState (by decide)
    have hadT := tritonProjection.adequate _ _ hT_low .triv clientLseFallbackState
    have hadL := (tilelangLogSumExpProjection 2 3 (by omega) (by omega) (by omega)).adequate _ _ hL_low .triv clientLseFallbackState
    rw [hfTA, hfT_run] at hadT; simp only [Option.map_some, Option.some.injEq] at hadT
    rw [hfLA, hfL_run] at hadL; simp only [Option.map_some, Option.some.injEq] at hadL
    refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_⟩
    · rw [← hadT, hfTA_mem]; simp only [clientLseFallback_pid0, and_self, ↓reduceIte, clientLseFallback_spec]
    · rw [← hadL, hfLA_mem]; simp only [clientLseFallback_pid0, and_self, ↓reduceIte, clientLseFallback_spec]
    · rw [← hadT, hfTA_mem]; simp [clientLseFallbackState]
    · rw [← hadL, hfLA_mem]; simp [clientLseFallbackState]
  · obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := hG1
    have hkT : kT = (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 3).kernel.toAlgKernel := by
      rw [triton_optimizedLogSumExp_lower] at hT_low
      exact (Option.some.inj hT_low).symm
    subst hkT
    have hkL : kL = tilelangLogSumExpAlg 2 3 := by
      simp [tilelangLogSumExpProjection] at hL_low
      exact hL_low.symm
    subst hkL
    obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_optimizedLogSumExp_execR 3 (by omega) clientLseSimplifyState
    obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangLogSumExpAlg_execR_inBounds .triv 2 3 clientLseSimplifyState (by decide)
    have hadT := tritonProjection.adequate _ _ hT_low .triv clientLseSimplifyState
    have hadL := (tilelangLogSumExpProjection 2 3 (by omega) (by omega) (by omega)).adequate _ _ hL_low .triv clientLseSimplifyState
    rw [hfTA, hfT_run] at hadT; simp only [Option.map_some, Option.some.injEq] at hadT
    rw [hfLA, hfL_run] at hadL; simp only [Option.map_some, Option.some.injEq] at hadL
    refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_⟩
    · rw [← hadT, hfTA_mem]; simp only [clientLseSimplify_pid0, and_self, ↓reduceIte, clientLseSimplify_spec]
    · rw [← hadL, hfLA_mem]; simp only [clientLseSimplify_pid0, and_self, ↓reduceIte, clientLseSimplify_spec]
    · rw [← hadT, hfTA_mem]; simp [clientLseSimplifyState]
    · rw [← hadL, hfLA_mem]; simp [clientLseSimplifyState]

theorem client_pair8_logSumExp_keep_branch :
    let P := tilelangLogSumExpProjection 1 1 (by omega) (by omega) (by omega)
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 1).kernel
      guardedLogSumExpKernel .triv clientLseKeepState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 1).kernel
        .triv clientLseKeepState = some fT ∧
      (tilelangLogSumExpFrontend 1 1).run guardedLogSumExpKernel
        .triv clientLseKeepState = some fL ∧
      fT.mem ⟨"y"⟩ 0 = MemCell.real 0 ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real 0 ∧
      fT.mem ⟨"y"⟩ 1 = MemCell.real 77 ∧
      fL.mem ⟨"y"⟩ 1 = MemCell.real 77) := by
  dsimp only
  have hK := guardedLogSumExp_crossFrontend_equiv 1 1 (by omega) (by omega) (by omega) clientLseKeepState (by decide)
  refine ⟨hK, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := hK
  have hkT : kT = (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 1).kernel.toAlgKernel := by
    rw [triton_optimizedLogSumExp_lower] at hT_low
    exact (Option.some.inj hT_low).symm
  subst hkT
  have hkL : kL = tilelangLogSumExpAlg 1 1 := by
    simp [tilelangLogSumExpProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_optimizedLogSumExp_execR 1 (by omega) clientLseKeepState
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangLogSumExpAlg_execR_inBounds .triv 1 1 clientLseKeepState (by decide)
  have hadT := tritonProjection.adequate _ _ hT_low .triv clientLseKeepState
  have hadL := (tilelangLogSumExpProjection 1 1 (by omega) (by omega) (by omega)).adequate _ _ hL_low .triv clientLseKeepState
  rw [hfTA, hfT_run] at hadT; simp only [Option.map_some, Option.some.injEq] at hadT
  rw [hfLA, hfL_run] at hadL; simp only [Option.map_some, Option.some.injEq] at hadL
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]; simp only [clientLseKeep_pid0, and_self, ↓reduceIte, clientLseKeep_spec]
  · rw [← hadL, hfLA_mem]; simp only [clientLseKeep_pid0, and_self, ↓reduceIte, clientLseKeep_spec]
  · rw [← hadT, hfTA_mem]; simp [clientLseKeepState]
  · rw [← hadL, hfLA_mem]; simp [clientLseKeepState]

/-! ## Pair 9: `Welford` (Online `T.Serial` loop-carried fragments & Two-Pass) -/

/-- Concrete single-row (`M = 1, N = 4, pid = 0`) `Welford` state:
row 0 = `[1, 3, 5, 7]` (`mean = 4, var = 5`), exterior sentinels `mean[1] = 99`,
`var[1] = 77`, `"sentinel"[0] = 42`. -/
def clientWelfordState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then
        MemCell.real (if o = 0 then 1 else if o = 1 then 3 else if o = 2 then 5 else 7)
      else if r = ⟨"mean"⟩ ∧ o = 1 then MemCell.real 99
      else if r = ⟨"var"⟩ ∧ o = 1 then MemCell.real 77
      else if r = ⟨"sentinel"⟩ then MemCell.real 42
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

private theorem clientWelford_pid0 : clientWelfordState.pids 0 = 0 := rfl

private theorem clientWelford_mean :
    welfordMean (fun j : Fin 4 => clientWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) = 4 := by
  simp [welfordMean, Fin.sum_univ_four, clientWelfordState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  norm_num

private theorem clientWelford_var :
    welfordVar (fun j : Fin 4 => clientWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) = 5 := by
  rw [welfordVar, welfordM2, clientWelford_mean]
  simp [Fin.sum_univ_four, clientWelfordState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  norm_num

theorem client_pair9_welford_all_variants :
    let P := tilelangWelfordProjection 1 4 (by omega) (by omega)
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
      welfordOnlineKernel .triv clientWelfordState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.WelfordCorrect.twopassIO 4 4).kernel
      welfordTwoPassKernel .triv clientWelfordState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
      welfordTwoPassKernel .triv clientWelfordState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.WelfordCorrect.twopassIO 4 4).kernel
      welfordOnlineKernel .triv clientWelfordState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
        .triv clientWelfordState = some fT ∧
      (tilelangWelfordFrontend 1 4).run welfordOnlineKernel
        .triv clientWelfordState = some fL ∧
      fT.mem ⟨"mean"⟩ 0 = MemCell.real 4 ∧
      fL.mem ⟨"mean"⟩ 0 = MemCell.real 4 ∧
      fT.mem ⟨"var"⟩ 0 = MemCell.real 5 ∧
      fL.mem ⟨"var"⟩ 0 = MemCell.real 5 ∧
      fT.mem ⟨"mean"⟩ 1 = MemCell.real 99 ∧
      fL.mem ⟨"mean"⟩ 1 = MemCell.real 99 ∧
      fT.mem ⟨"var"⟩ 1 = MemCell.real 77 ∧
      fL.mem ⟨"var"⟩ 1 = MemCell.real 77 ∧
      fT.mem ⟨"sentinel"⟩ 0 = MemCell.real 42 ∧
      fL.mem ⟨"sentinel"⟩ 0 = MemCell.real 42) := by
  dsimp only
  have h1 := welfordOnline_crossFrontend_equiv 1 4 4 (by omega) (by omega) (by omega) clientWelfordState rfl
  have h2 := welfordTwoPass_crossFrontend_equiv 1 4 4 (by omega) (by omega) (by omega) clientWelfordState rfl
  have h3 := welfordOnline_vs_twoPass_crossFrontend_equiv 1 4 4 (by omega) (by omega) (by omega) clientWelfordState rfl
  have h4 := welfordTwoPass_vs_online_crossFrontend_equiv 1 4 4 (by omega) (by omega) (by omega) clientWelfordState rfl
  refine ⟨h1, h2, h3, h4, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := h1
  have hkT : kT = (VeriTile.Bench.Examples.WelfordCorrect.onlineMathKernel "x" "mean" "var" 4 4).toAlgKernel := by
    rw [triton_onlineWelford_lower] at hT_low
    exact (Option.some.inj hT_low).symm
  subst hkT
  have hkL : kL = tilelangWelfordAlg 1 4 := by
    simp [tilelangWelfordProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_onlineWelford_execR 4 4 (by omega) clientWelfordState
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangWelfordAlg_execR_inBounds .triv 1 4 clientWelfordState (by decide)
  have hadT := tritonProjection.adequate _ _ hT_low .triv clientWelfordState
  have hadL := (tilelangWelfordProjection 1 4 (by omega) (by omega)).adequate _ _ hL_low .triv clientWelfordState
  rw [hfTA, hfT_run] at hadT; simp only [Option.map_some, Option.some.injEq] at hadT
  rw [hfLA, hfL_run] at hadL; simp only [Option.map_some, Option.some.injEq] at hadL
  have hmv : (⟨"mean"⟩ : RegionName) ≠ ⟨"var"⟩ := by decide
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]; simp only [clientWelford_pid0, hmv, false_and, and_self, ↓reduceIte, clientWelford_mean]
  · rw [← hadL, hfLA_mem]; simp only [clientWelford_pid0, hmv, false_and, and_self, ↓reduceIte, clientWelford_mean]
  · rw [← hadT, hfTA_mem]; simp only [clientWelford_pid0, and_self, ↓reduceIte, clientWelford_var]
  · rw [← hadL, hfLA_mem]; simp only [clientWelford_pid0, and_self, ↓reduceIte, clientWelford_var]
  · rw [← hadT, hfTA_mem]; simp [clientWelfordState]
  · rw [← hadL, hfLA_mem]; simp [clientWelfordState]
  · rw [← hadT, hfTA_mem]; simp [clientWelfordState]
  · rw [← hadL, hfLA_mem]; simp [clientWelfordState]
  · rw [← hadT, hfTA_mem]; simp [clientWelfordState]
  · rw [← hadL, hfLA_mem]; simp [clientWelfordState]

/-! ## Same-State Passing Positives & All 8 Universal (`∀ P₂`) Negative Controls -/

theorem client_kl5_same_state_positives_and_negatives :
    let PL := tilelangLogSumExpProjection 1 3 (by omega) (by omega) (by omega)
    let PW := tilelangWelfordProjection 1 4 (by omega) (by omega)
    -- Same-state passing positive for StableLogSumExp on negLseState
    CrossFrontendEquiv tritonProjection PL
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
      stableLogSumExpKernel .triv negLseState ∧
    -- StableLogSumExp universal negatives (all 4)
    (logSumExpMissingMaxKernel.accepted = Bool.true ∧
     logSumExpMissingMaxKernel.tileOps = stableLogSumExpKernel.tileOps ∧
     PL.lower logSumExpMissingMaxKernel = none ∧
     ∀ P₂ : Projection (tilelangLogSumExpFrontend 1 3),
       ¬ CrossFrontendEquiv tritonProjection P₂
           (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
           logSumExpMissingMaxKernel .triv negLseState) ∧
    (∀ P₂ : Projection (tilelangLogSumExpFrontend 1 3),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
          logSumExpWrongReduceKernel .triv negLseState) ∧
    (∀ P₂ : Projection (tilelangLogSumExpFrontend 1 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
          stableLogSumExpKernel .triv negLseState) ∧
    (∀ P₂ : Projection (tilelangLogSumExpFrontend 1 3),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
          stableLogSumExpFastMathKernel .triv negLseState) ∧
    -- Same-state passing positive for Welford on negWelfordState
    CrossFrontendEquiv tritonProjection PW
      (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
      welfordOnlineKernel .triv negWelfordState ∧
    -- Welford universal negatives (all 4)
    (welfordOnlineSqDeltaKernel.accepted = Bool.true ∧
     welfordOnlineSqDeltaKernel.tileOps = welfordOnlineKernel.tileOps ∧
     PW.lower welfordOnlineSqDeltaKernel = none ∧
     ∀ P₂ : Projection (tilelangWelfordFrontend 1 4),
       ¬ CrossFrontendEquiv tritonProjection P₂
           (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
           welfordOnlineSqDeltaKernel .triv negWelfordState) ∧
    (∀ P₂ : Projection (tilelangWelfordFrontend 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
          welfordOnlineResetInLoopKernel .triv negWelfordState) ∧
    (∀ P₂ : Projection (tilelangWelfordFrontend 1 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
          welfordOnlineKernel .triv negWelfordState) ∧
    (∀ P₂ : Projection (tilelangWelfordFrontend 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
          welfordOnlineFastMathKernel .triv negWelfordState) :=
  ⟨pos_logsumexp_same_state.1,
   ⟨neg_logsumexp_missing_max.1, neg_logsumexp_missing_max.2.1,
    neg_logsumexp_missing_max.2.2.1, neg_logsumexp_missing_max.2.2.2.2⟩,
   neg_logsumexp_wrong_reduce.2.2.2,
   neg_logsumexp_changed_block_size_bound,
   neg_logsumexp_fast_math_rejected.2.2.2,
   pos_welford_same_state.1,
   ⟨neg_welford_sq_delta.1, neg_welford_sq_delta.2.1,
    neg_welford_sq_delta.2.2.1, neg_welford_sq_delta.2.2.2.2⟩,
   neg_welford_reset_in_loop.2.2.2,
   neg_welford_changed_block_size_bound,
   neg_welford_fast_math_rejected.2.2.2⟩

/-! ## Axiom and Trust-Assumption Audits -/

#axiomsClean client_pair8_logSumExp_fallback_and_simplify
#axiomsClean client_pair8_logSumExp_keep_branch
#axiomsClean client_pair9_welford_all_variants
#axiomsClean client_kl5_same_state_positives_and_negatives

/--
info: Trust assumptions used by client_pair8_logSumExp_fallback_and_simplify:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair8_logSumExp_fallback_and_simplify

/--
info: Trust assumptions used by client_pair8_logSumExp_keep_branch:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair8_logSumExp_keep_branch

/--
info: Trust assumptions used by client_pair9_welford_all_variants:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair9_welford_all_variants

/--
info: Trust assumptions used by client_kl5_same_state_positives_and_negatives:
  none
-/
#guard_msgs in
#print_trust_assumptions client_kl5_same_state_positives_and_negatives

end
end VeriTile.Bench.Equiv.Examples.KL5Client
