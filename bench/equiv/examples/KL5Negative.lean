import bench.equiv.examples.LogSumExp
import bench.equiv.examples.Welford
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K-L.7 Negative Controls (`#234`): K-L.5 `StableLogSumExp` and `Welford`

Every negative theorem in this module is proved **universally over every `Projection P₂`**
(`∀ P₂ : Projection F, ¬ CrossFrontendEquiv tritonProjection P₂ pT pL .triv s`): no
choice of lowering `P₂` can reconcile a Triton kernel with an inequivalent TileLang kernel,
because `Projection.adequate` forces `P₂` to preserve the TileLang interpreter's final
memory state.

Each family is paired with a **same-state passing positive** witness with concrete output
readbacks on the exact witness state (`negLseState` / `negWelfordState`), proving that the
negative controls fail for semantic reasons rather than a vacuous or malformed state.

Because both K-L.5 TileLang frontends (`tilelangLogSumExpFrontend` and
`tilelangWelfordFrontend`) are **direct AST-driven** via K-L.5's `execTileLangCta` (no
bound-form pin check in `FrontendSemantics.run`), mutated quotations that pass the exact-math
gate (`logSumExpMissingMaxKernel`, `logSumExpWrongReduceKernel`, `welfordOnlineSqDeltaKernel`,
`welfordOnlineResetInLoopKernel`) are **actually executed on their AST** to concrete wrong
outputs; we additionally verify that same-`tileOps` mutated quotations
(`logSumExpMissingMaxKernel`, `welfordOnlineSqDeltaKernel`) are admitted (`accepted = true`),
preserve `tileOps`, and are rejected (`= none`) by our positive `Projection.lower`, and that
`TL_ENABLE_FAST_MATH: True` quotations (`stableLogSumExpFastMathKernel`,
`welfordOnlineFastMathKernel`) are rejected (`run = none`) by the exact-math admission gate.

## Coverage
### Pair 8 (`StableLogSumExp` on `negLseState`, row `[2, 2, 2]`, expected `2 + ln 3`)
- Same-state passing positive: `pos_logsumexp_same_state` (`2 + ln 3` on both sides)
- Negative 1: `neg_logsumexp_missing_max` (`logSumExpMissingMaxKernel`, same `tileOps`,
  outputs `ln 3 ≠ 2 + ln 3`, universal `∀ P₂`)
- Negative 2: `neg_logsumexp_wrong_reduce` (`logSumExpWrongReduceKernel`, outputs
  `2 ≠ 2 + ln 3`, universal `∀ P₂`)
- Negative 3: `neg_logsumexp_changed_block_size_bound` (`stableLogSumExpKernel` bound to
  `N = 2` vs Triton `directIO 3`, outputs `2 + ln 2 ≠ 2 + ln 3`, universal `∀ P₂`)
- Negative 4: `neg_logsumexp_fast_math_rejected` (`stableLogSumExpFastMathKernel`,
  `TL_ENABLE_FAST_MATH: True`, `run = none`, universal `∀ P₂`)

### Pair 9 (`Welford` on `negWelfordState`, row `[1, 3, 5, 7]`, expected `mean = 4, var = 5`)
- Same-state passing positive: `pos_welford_same_state` (`mean = 4, var = 5` on both sides)
- Negative 5: `neg_welford_sq_delta` (`welfordOnlineSqDeltaKernel`, same `tileOps`,
  outputs `var = 15 / 2 ≠ 5`, universal `∀ P₂`)
- Negative 6: `neg_welford_reset_in_loop` (`welfordOnlineResetInLoopKernel`, outputs
  `var = 3 ≠ 5`, universal `∀ P₂`)
- Negative 7: `neg_welford_changed_block_size_bound` (`welfordOnlineKernel` bound to
  `N = 2` vs Triton `onlineIO 4 4`, outputs `mean = 2 ≠ 4`, universal `∀ P₂`)
- Negative 8: `neg_welford_fast_math_rejected` (`welfordOnlineFastMathKernel`,
  `TL_ENABLE_FAST_MATH: True`, `run = none`, universal `∀ P₂`) -/

namespace VeriTile.Bench.Equiv.Examples.KL5Negative

open VeriTile.Triton
open VeriTile.TileLang
open VeriTile.Equiv
open VeriTile.Equiv.CrossFrontend
open VeriTile.Bench.Equiv.Examples.LogSumExp
open VeriTile.Bench.Equiv.Examples.Welford
open VeriTile.Bench.TileLang.Examples.LogSumExp
open VeriTile.Bench.TileLang.Examples.Welford

noncomputable section

/-! ## Section 1: Universal Refutation Lemmas -/

/-- Universal refutation when Triton lowers and executes to `fT`, TileLang's real frontend
produces memory `memL`, and the two disagree on a Triton-declared output cell. -/
theorem not_crossFrontend_of_output_ne
    {F₂ : FrontendSemantics Program} {pT : ComputeKernel} {pL : Program}
    {kT : AlgKernel} {s fT : BlockState} {memL : RegionName → Nat → MemCell} {i o : Nat}
    (hT_low : tritonProjection.lower pT = some kT)
    (hT_exec : execR .triv kT s = some fT)
    (hL_mem : (F₂.run pL .triv s).map BlockState.mem = some memL)
    (hi : i < (tritonFrontend.outputs pT).length)
    (hne : fT.mem ((tritonFrontend.outputs pT).get ⟨i, hi⟩) o ≠
           memL ((tritonFrontend.outputs pT).get ⟨i, hi⟩) o) :
    ∀ P₂ : Projection F₂, ¬ CrossFrontendEquiv tritonProjection P₂ pT pL .triv s := by
  intro P₂ ⟨k₁, k₂, hlow₁, hlow₂, _, _, _, _, hobs⟩
  rw [hT_low] at hlow₁
  cases hlow₁
  let obsT : Fin (tritonFrontend.outputs pT).length → Nat → MemCell :=
    fun j n => fT.mem ((tritonFrontend.outputs pT).get j) n
  have h1 : GridOutput .triv kT .single s
      (fun m j n => m ((tritonFrontend.outputs pT).get j) n) obsT := by
    rw [ambientOutput, hT_exec]
    exact ⟨fT, rfl, rfl⟩
  have h2 := (hobs obsT).mp h1
  rw [ambientOutput] at h2
  obtain ⟨f₂, hf₂, hobs₂⟩ := h2
  have had := P₂.adequate pL k₂ hlow₂ .triv s
  rw [hf₂] at had
  have hmem : f₂.mem = memL := by
    have hEq := had.trans hL_mem
    simpa only [Option.map_some, Option.some.injEq] using hEq
  have hcell := congrFun (congrFun hobs₂ ⟨i, hi⟩) o
  dsimp only [obsT] at hcell
  rw [hmem] at hcell
  exact hne hcell.symm

/-- Universal refutation when TileLang's real frontend rejects `pL` (`F₂.run pL .triv s = none`). -/
theorem not_crossFrontend_of_right_none
    {F₂ : FrontendSemantics Program} {pT : ComputeKernel} {pL : Program} {s : BlockState}
    (hL_none : F₂.run pL .triv s = none) :
    ∀ P₂ : Projection F₂, ¬ CrossFrontendEquiv tritonProjection P₂ pT pL .triv s := by
  intro P₂ ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩
  rw [hL_none] at hv
  cases hv

private theorem memCell_real_ne {a b : ℝ} (h : a ≠ b) :
    MemCell.real a ≠ MemCell.real b := by
  intro heq
  have := congrArg (fun c : MemCell => c.readAs .real) heq
  simp [MemCell.real, MemCell.of, MemCell.readAs] at this
  exact h (Option.some.inj this)

private theorem regName_ne (a b : Lean.Name) (h : a.toString ≠ b.toString) :
    (⟨a.toString⟩ : RegionName) ≠ ⟨b.toString⟩ :=
  fun heq => h (congrArg (fun r : RegionName => r.1) heq)

private theorem prog_ne_of_direct_name {p₁ p₂ : Program}
    (h : (match p₁.definition with | .direct f => f.name | _ => .anonymous) ≠
         (match p₂.definition with | .direct f => f.name | _ => .anonymous)) :
    p₁ ≠ p₂ :=
  fun heq => h (congrArg (fun p : Program => match p.definition with | .direct f => f.name | _ => .anonymous) heq)

/-! ## Section 2: Pair 8 (`StableLogSumExp`) Same-State Positive & Universal Negatives -/

/-- Concrete single-row (`M = 1, N = 3, pid = 0`) witness state for `StableLogSumExp`:
row `0` is `[2, 2, 2]` (exact `logSumExp = 2 + Real.log 3`), exterior sentinel `y[1] = 99`. -/
def negLseState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real 2
      else if r = ⟨"y"⟩ ∧ o = 1 then MemCell.real 99
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

private theorem negLseState_row_spec :
    logSumExpSpec (fun j : Fin 3 => negLseState.readMem ⟨"x"⟩ (0 * 3 + j.val)) = 2 + Real.log 3 := by
  have hshift := logSumExpSpec_shift (by decide : 0 < 3) (fun _ : Fin 3 => (0 : ℝ)) 2
  have hrow : (fun j : Fin 3 => negLseState.readMem ⟨"x"⟩ (0 * 3 + j.val)) =
      fun _ : Fin 3 => (0 : ℝ) + 2 := by
    funext j
    simp [negLseState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  rw [hrow, hshift]
  simp [logSumExpSpec]
  ring

private theorem negLseState_row2_spec :
    logSumExpSpec (fun j : Fin 2 => negLseState.readMem ⟨"x"⟩ (0 * 2 + j.val)) = 2 + Real.log 2 := by
  have hshift := logSumExpSpec_shift (by decide : 0 < 2) (fun _ : Fin 2 => (0 : ℝ)) 2
  have hrow : (fun j : Fin 2 => negLseState.readMem ⟨"x"⟩ (0 * 2 + j.val)) =
      fun _ : Fin 2 => (0 : ℝ) + 2 := by
    funext j
    simp [negLseState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  rw [hrow, hshift]
  simp [logSumExpSpec]
  ring

private theorem negLseState_rowMax :
    rowMax (by decide : 0 < 3) (fun j : Fin 3 => negLseState.readMem ⟨"x"⟩ (0 * 3 + j.val)) = 2 := by
  have hle : rowMax (by decide : 0 < 3) (fun j : Fin 3 => negLseState.readMem ⟨"x"⟩ (0 * 3 + j.val)) ≤ 2 := by
    unfold rowMax
    exact Finset.sup'_le _ _ (fun j _ => by
      simp [negLseState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of])
  have hge : 2 ≤ rowMax (by decide : 0 < 3) (fun j : Fin 3 => negLseState.readMem ⟨"x"⟩ (0 * 3 + j.val)) := by
    have := le_rowMax (by decide : 0 < 3)
      (fun j : Fin 3 => negLseState.readMem ⟨"x"⟩ (0 * 3 + j.val)) ⟨0, by decide⟩
    simpa [negLseState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of] using this
  linarith

private theorem triton_directLse_outputs (N : Nat) (hN : 0 < N) (hN31 : N < 2 ^ 31) :
    tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO N).kernel = [⟨"y"⟩] := by
  obtain ⟨_, _, _, _, _, hout, _⟩ := directLogSumExp_crossFrontend_equiv 1 N hN (by omega) hN31 negLseState (by decide)
  exact hout

private theorem negLseState_pid0 : negLseState.pids 0 = 0 := rfl

/-- **Same-state passing positive for `StableLogSumExp` (`negLseState`, `[2, 2, 2]`):**
on the exact same state used by all four `StableLogSumExp` negative controls below,
Triton `directIO 3` and `optimizedIO 3` satisfy `CrossFrontendEquiv` with all three
positive TileLang kernels (`directLogSumExpKernel`, `stableLogSumExpKernel`,
`guardedLogSumExpKernel`), reading back `y[0] = 2 + Real.log 3` and preserving sentinel
`y[1] = 99` on both sides. -/
theorem pos_logsumexp_same_state :
    let P := tilelangLogSumExpProjection 1 3 (by omega) (by omega) (by omega)
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
      stableLogSumExpKernel .triv negLseState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
      directLogSumExpKernel .triv negLseState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 3).kernel
      guardedLogSumExpKernel .triv negLseState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel .triv negLseState = some fT ∧
      (tilelangLogSumExpFrontend 1 3).run stableLogSumExpKernel .triv negLseState = some fL ∧
      fT.mem ⟨"y"⟩ 0 = MemCell.real (2 + Real.log 3) ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real (2 + Real.log 3) ∧
      fT.mem ⟨"y"⟩ 1 = MemCell.real 99 ∧
      fL.mem ⟨"y"⟩ 1 = MemCell.real 99) := by
  dsimp only
  have hS := stableLogSumExp_crossFrontend_equiv 1 3 (by omega) (by omega) (by omega) negLseState (by decide)
  have hD := directLogSumExp_crossFrontend_equiv 1 3 (by omega) (by omega) (by omega) negLseState (by decide)
  have hG := guardedLogSumExp_crossFrontend_equiv 1 3 (by omega) (by omega) (by omega) negLseState (by decide)
  refine ⟨hS, hD, hG, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := hS
  have hkT : kT = (VeriTile.Bench.Examples.StableLogSumExpCorrect.directMathKernel "x" "y" 3).toAlgKernel := by
    rw [triton_directLogSumExp_lower] at hT_low
    exact (Option.some.inj hT_low).symm
  subst hkT
  have hkL : kL = tilelangLogSumExpAlg 1 3 := by
    simp [tilelangLogSumExpProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_directLogSumExp_execR 3 (by omega) negLseState
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangLogSumExpAlg_execR_inBounds .triv 1 3 negLseState (by decide)
  have hadT := tritonProjection.adequate _ _ hT_low .triv negLseState
  have hadL := (tilelangLogSumExpProjection 1 3 (by omega) (by omega) (by omega)).adequate _ _ hL_low .triv negLseState
  rw [hfTA, hfT_run] at hadT; simp only [Option.map_some, Option.some.injEq] at hadT
  rw [hfLA, hfL_run] at hadL; simp only [Option.map_some, Option.some.injEq] at hadL
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]; simp only [negLseState_pid0, and_self, ↓reduceIte, negLseState_row_spec]
  · rw [← hadL, hfLA_mem]; simp only [negLseState_pid0, and_self, ↓reduceIte, negLseState_row_spec]
  · rw [← hadT, hfTA_mem]; simp [negLseState]
  · rw [← hadL, hfLA_mem]; simp [negLseState]

/-- **Negative Control 1 (`logsumexp_missing_max`, same-`tileOps` mutated quotation):**
dropping `+ m_f[0]` produces an admitted quotation with identical `tileOps` to
`stableLogSumExpKernel`, rejected (`= none`) by `tilelangLogSumExpProjection.lower`, and
directly executed by the AST-driven `tilelangLogSumExpFrontend 1 3` on `negLseState`
(`[2, 2, 2]`) to `y[0] = Real.log 3 ≠ 2 + Real.log 3`, refuting `CrossFrontendEquiv` for
**every** `Projection P₂`. -/
theorem neg_logsumexp_missing_max :
    logSumExpMissingMaxKernel.accepted = Bool.true ∧
    logSumExpMissingMaxKernel.tileOps = stableLogSumExpKernel.tileOps ∧
    (tilelangLogSumExpProjection 1 3 (by omega) (by omega) (by omega)).lower
      logSumExpMissingMaxKernel = none ∧
    (∃ fL, (tilelangLogSumExpFrontend 1 3).run logSumExpMissingMaxKernel .triv negLseState = some fL ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real (Real.log 3)) ∧
    (∀ P₂ : Projection (tilelangLogSumExpFrontend 1 3),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
          logSumExpMissingMaxKernel .triv negLseState) := by
  have ha : logSumExpMissingMaxKernel.accepted = Bool.true := by decide +kernel
  have hst_a : stableLogSumExpKernel.accepted = Bool.true := by decide +kernel
  have hto : logSumExpMissingMaxKernel.tileOps = stableLogSumExpKernel.tileOps := by
    unfold Program.tileOps
    rw [ha, hst_a]
    simp [logSumExpMissingMaxKernel, stableLogSumExpKernel, Statement.tileOps, tileSignature?]
  have hneD : logSumExpMissingMaxKernel ≠ directLogSumExpKernel :=
    prog_ne_of_direct_name (by decide)
  have hneS : logSumExpMissingMaxKernel ≠ stableLogSumExpKernel :=
    prog_ne_of_direct_name (by decide)
  have hneG : logSumExpMissingMaxKernel ≠ guardedLogSumExpKernel :=
    prog_ne_of_direct_name (by decide)
  have hlow_none : (tilelangLogSumExpProjection 1 3 (by omega) (by omega) (by omega)).lower
      logSumExpMissingMaxKernel = none := by
    simp [tilelangLogSumExpProjection, hneD, hneS, hneG]
  let xs : Fin 3 → ℝ := fun j => negLseState.readMem ⟨"x"⟩ (0 * 3 + j.val)
  have hmax_ne : rowMax (by decide : 0 < 3) xs ≠ 0 := by
    rw [negLseState_rowMax]; norm_num
  have hx : ∀ j : Fin 3, (liftLogSumExpDist negLseState).cell
      (VeriTile.Bench.TileLang.Examples.LogSumExp.addr `X (0 * 3 + j.val)) =
      .of .fp32 (some (xs j)) := fun j => by
    simp [liftLogSumExpDist, VeriTile.Bench.TileLang.Examples.LogSumExp.addr, xs]
  have hc0 : (liftLogSumExpDist negLseState).cell
      (VeriTile.Bench.TileLang.Examples.LogSumExp.addr `Consts 0) = .of .fp32 (some log2e) := by
    simp [liftLogSumExpDist, VeriTile.Bench.TileLang.Examples.LogSumExp.addr,
      regName_ne `Consts `X DSL.atomicName_toString_ne]
  have hc1 : (liftLogSumExpDist negLseState).cell
      (VeriTile.Bench.TileLang.Examples.LogSumExp.addr `Consts 1) = .of .fp32 (some ln2) := by
    simp [liftLogSumExpDist, VeriTile.Bench.TileLang.Examples.LogSumExp.addr,
      regName_ne `Consts `X DSL.atomicName_toString_ne]
  obtain ⟨σBad, hrunBad, hcellBad, _⟩ := logsumexp_missing_max_disagrees 1 3 (by decide) (by decide) (by decide)
    ⟨0, by decide⟩ xs hmax_ne (liftLogSumExpDist negLseState)
    (by simp [liftLogSumExpDist, Dist.DistState.single]) hx hc0 hc1
  have hL_run : (tilelangLogSumExpFrontend 1 3).run logSumExpMissingMaxKernel .triv negLseState =
      some (projectLogSumExpDist negLseState σBad) := by
    simp only [tilelangLogSumExpFrontend, logSumExpMissingMaxKernel_fastMath, beq_self_eq_true,
      ↓reduceIte, logSumExpMissingMaxKernel_bind, Except.toOption, Option.bind_some]
    change Option.map (projectLogSumExpDist negLseState)
      (VeriTile.Bench.TileLang.Examples.LogSumExp.execTileLangCta .triv
        (logSumExpMissingMaxBound 1 3) ⟨0, [0]⟩ (liftLogSumExpDist negLseState)).toOption = _
    rw [hrunBad]; rfl
  have hL_y0 : (projectLogSumExpDist negLseState σBad).mem ⟨"y"⟩ 0 = MemCell.real (Real.log 3) := by
    simp only [projectLogSumExpDist, ↓reduceIte, hcellBad]
    dsimp only [xs]
    rw [negLseState_row_spec, negLseState_rowMax]
    have hsub : (2 : ℝ) + Real.log 3 - 2 = Real.log 3 := by ring
    rw [hsub]; rfl
  have hT_low := triton_directLogSumExp_lower 3
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_directLogSumExp_execR 3 (by omega) negLseState
  have hout := triton_directLse_outputs 3 (by omega) (by omega)
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  have hL_mem : ((tilelangLogSumExpFrontend 1 3).run logSumExpMissingMaxKernel .triv negLseState).map
      BlockState.mem = some (projectLogSumExpDist negLseState σBad).mem := by
    rw [hL_run]; rfl
  refine ⟨ha, hto, hlow_none, ⟨projectLogSumExpDist negLseState σBad, hL_run, hL_y0⟩, ?_⟩
  refine not_crossFrontend_of_output_ne (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel).get ⟨0, hi⟩ =
      ⟨"y"⟩ := by simp [hout]
  rw [hreg, hfT_mem, hL_y0]
  simp only [negLseState_pid0, and_self, ↓reduceIte, negLseState_row_spec]
  exact memCell_real_ne (by linarith)

/-- **Negative Control 2 (`logsumexp_wrong_reduce`):** replacing `T.reduce_sum` with
`T.reduce_max` on `e_f` executes directly via `tilelangLogSumExpFrontend 1 3` on
`negLseState` (`[2, 2, 2]`) to `y[0] = 2 ≠ 2 + Real.log 3`, refuting `CrossFrontendEquiv`
for **every** `Projection P₂`. -/
theorem neg_logsumexp_wrong_reduce :
    logSumExpWrongReduceKernel.accepted = Bool.true ∧
    (tilelangLogSumExpProjection 1 3 (by omega) (by omega) (by omega)).lower
      logSumExpWrongReduceKernel = none ∧
    (∃ fL, (tilelangLogSumExpFrontend 1 3).run logSumExpWrongReduceKernel .triv negLseState = some fL ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real 2) ∧
    (∀ P₂ : Projection (tilelangLogSumExpFrontend 1 3),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
          logSumExpWrongReduceKernel .triv negLseState) := by
  have ha : logSumExpWrongReduceKernel.accepted = Bool.true := by decide +kernel
  have hneD : logSumExpWrongReduceKernel ≠ directLogSumExpKernel := prog_ne_of_direct_name (by decide)
  have hneS : logSumExpWrongReduceKernel ≠ stableLogSumExpKernel := prog_ne_of_direct_name (by decide)
  have hneG : logSumExpWrongReduceKernel ≠ guardedLogSumExpKernel := prog_ne_of_direct_name (by decide)
  have hlow_none : (tilelangLogSumExpProjection 1 3 (by omega) (by omega) (by omega)).lower
      logSumExpWrongReduceKernel = none := by
    simp [tilelangLogSumExpProjection, hneD, hneS, hneG]
  let xs : Fin 3 → ℝ := fun j => negLseState.readMem ⟨"x"⟩ (0 * 3 + j.val)
  have hx : ∀ j : Fin 3, (liftLogSumExpDist negLseState).cell
      (VeriTile.Bench.TileLang.Examples.LogSumExp.addr `X (0 * 3 + j.val)) =
      .of .fp32 (some (xs j)) := fun j => by
    simp [liftLogSumExpDist, VeriTile.Bench.TileLang.Examples.LogSumExp.addr, xs]
  have hc0 : (liftLogSumExpDist negLseState).cell
      (VeriTile.Bench.TileLang.Examples.LogSumExp.addr `Consts 0) = .of .fp32 (some log2e) := by
    simp [liftLogSumExpDist, VeriTile.Bench.TileLang.Examples.LogSumExp.addr,
      regName_ne `Consts `X DSL.atomicName_toString_ne]
  have hc1 : (liftLogSumExpDist negLseState).cell
      (VeriTile.Bench.TileLang.Examples.LogSumExp.addr `Consts 1) = .of .fp32 (some ln2) := by
    simp [liftLogSumExpDist, VeriTile.Bench.TileLang.Examples.LogSumExp.addr,
      regName_ne `Consts `X DSL.atomicName_toString_ne]
  obtain ⟨σBad, hrunBad, hcellBad, _⟩ := logsumexp_wrong_reduce_disagrees 1 3 (by decide) (by decide) (by decide)
    ⟨0, by decide⟩ xs (liftLogSumExpDist negLseState)
    (by simp [liftLogSumExpDist, Dist.DistState.single]) hx hc0 hc1
  have hL_run : (tilelangLogSumExpFrontend 1 3).run logSumExpWrongReduceKernel .triv negLseState =
      some (projectLogSumExpDist negLseState σBad) := by
    simp only [tilelangLogSumExpFrontend, logSumExpWrongReduceKernel_fastMath, beq_self_eq_true,
      ↓reduceIte, logSumExpWrongReduceKernel_bind, Except.toOption, Option.bind_some]
    change Option.map (projectLogSumExpDist negLseState)
      (VeriTile.Bench.TileLang.Examples.LogSumExp.execTileLangCta .triv
        (logSumExpWrongReduceBound 1 3) ⟨0, [0]⟩ (liftLogSumExpDist negLseState)).toOption = _
    rw [hrunBad]; rfl
  have hL_y0 : (projectLogSumExpDist negLseState σBad).mem ⟨"y"⟩ 0 = MemCell.real 2 := by
    simp only [projectLogSumExpDist, ↓reduceIte, hcellBad]
    dsimp only [xs]
    rw [negLseState_rowMax]; rfl
  have hT_low := triton_directLogSumExp_lower 3
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_directLogSumExp_execR 3 (by omega) negLseState
  have hout := triton_directLse_outputs 3 (by omega) (by omega)
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  have hL_mem : ((tilelangLogSumExpFrontend 1 3).run logSumExpWrongReduceKernel .triv negLseState).map
      BlockState.mem = some (projectLogSumExpDist negLseState σBad).mem := by
    rw [hL_run]; rfl
  refine ⟨ha, hlow_none, ⟨projectLogSumExpDist negLseState σBad, hL_run, hL_y0⟩, ?_⟩
  refine not_crossFrontend_of_output_ne (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel).get ⟨0, hi⟩ =
      ⟨"y"⟩ := by simp [hout]
  rw [hreg, hfT_mem, hL_y0]
  simp only [negLseState_pid0, and_self, ↓reduceIte, negLseState_row_spec]
  have hlog_pos : (0 : ℝ) < Real.log 3 := Real.log_pos (by norm_num)
  exact memCell_real_ne (by linarith)

/-- **Negative Control 3 (`#234` changed block size bound — `StableLogSumExp`):**
binding `stableLogSumExpKernel` to `N = 2` instead of `3` produces `2 + Real.log 2` while
Triton `directIO 3` produces `2 + Real.log 3` (`2 + Real.log 3 ≠ 2 + Real.log 2`),
refuting `CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_logsumexp_changed_block_size_bound :
    ∀ P₂ : Projection (tilelangLogSumExpFrontend 1 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
          stableLogSumExpKernel .triv negLseState := by
  have hT_low := triton_directLogSumExp_lower 3
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_directLogSumExp_execR 3 (by omega) negLseState
  have hL_low : (tilelangLogSumExpProjection 1 2 (by omega) (by omega) (by omega)).lower
      stableLogSumExpKernel = some (tilelangLogSumExpAlg 1 2) := by
    simp [tilelangLogSumExpProjection]
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangLogSumExpAlg_execR_inBounds .triv 1 2 negLseState (by decide)
  have hL_mem : ((tilelangLogSumExpFrontend 1 2).run stableLogSumExpKernel .triv negLseState).map
      BlockState.mem = some fL.mem := by
    have had := (tilelangLogSumExpProjection 1 2 (by omega) (by omega) (by omega)).adequate
      _ _ hL_low .triv negLseState
    rw [hfL] at had
    exact had.symm
  have hout := triton_directLse_outputs 3 (by omega) (by omega)
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  refine not_crossFrontend_of_output_ne (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel).get ⟨0, hi⟩ =
      ⟨"y"⟩ := by simp [hout]
  rw [hreg, hfT_mem, hfL_mem]
  simp only [negLseState_pid0, and_self, ↓reduceIte, negLseState_row_spec, negLseState_row2_spec]
  have hlt : Real.log 2 < Real.log 3 := Real.log_lt_log (by norm_num) (by norm_num)
  exact memCell_real_ne (by linarith)

/-- **Negative Control 4 (`StableLogSumExp` fast-math admission gate):**
`stableLogSumExpFastMathKernel` (`TL_ENABLE_FAST_MATH: True`) is admitted and preserves
`tileOps`, yet is rejected (`run = none`) by `tilelangLogSumExpFrontend 1 3`, refuting
`CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_logsumexp_fast_math_rejected :
    stableLogSumExpFastMathKernel.accepted = Bool.true ∧
    stableLogSumExpFastMathKernel.tileOps = stableLogSumExpKernel.tileOps ∧
    (tilelangLogSumExpFrontend 1 3).run stableLogSumExpFastMathKernel .triv negLseState = none ∧
    (∀ P₂ : Projection (tilelangLogSumExpFrontend 1 3),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 3).kernel
          stableLogSumExpFastMathKernel .triv negLseState) := by
  have ha : stableLogSumExpFastMathKernel.accepted = Bool.true := by decide +kernel
  have hst_a : stableLogSumExpKernel.accepted = Bool.true := by decide +kernel
  have hto : stableLogSumExpFastMathKernel.tileOps = stableLogSumExpKernel.tileOps := by
    unfold Program.tileOps
    rw [ha, hst_a]
    simp [stableLogSumExpFastMathKernel, stableLogSumExpKernel, Statement.tileOps, tileSignature?]
  have hnone : (tilelangLogSumExpFrontend 1 3).run stableLogSumExpFastMathKernel .triv negLseState = none := by
    simp [tilelangLogSumExpFrontend, stableLogSumExpFastMathKernel_fastMath]
  exact ⟨ha, hto, hnone, not_crossFrontend_of_right_none hnone⟩

/-! ## Section 3: Pair 9 (`Welford`) Same-State Positive & Universal Negatives -/

/-- Concrete single-row (`M = 1, N = 4, pid = 0`) witness state for `Welford`:
row `0` is `[1, 3, 5, 7]` (exact `mean = 4`, `m2 = 20`, `var = 5`), exterior sentinels
`mean[1] = 99`, `var[1] = 77`. -/
def negWelfordState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then
        MemCell.real (if o = 0 then 1 else if o = 1 then 3 else if o = 2 then 5 else 7)
      else if r = ⟨"mean"⟩ ∧ o = 1 then MemCell.real 99
      else if r = ⟨"var"⟩ ∧ o = 1 then MemCell.real 77
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

private theorem negWelfordState_mean :
    welfordMean (fun j : Fin 4 => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) = 4 := by
  simp [welfordMean, Fin.sum_univ_four, negWelfordState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  norm_num

private theorem negWelfordState_m2 :
    welfordM2 (fun j : Fin 4 => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) = 20 := by
  rw [welfordM2, negWelfordState_mean]
  simp [Fin.sum_univ_four, negWelfordState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  norm_num

private theorem negWelfordState_var :
    welfordVar (fun j : Fin 4 => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) = 5 := by
  rw [welfordVar, negWelfordState_m2]; norm_num

private theorem negWelfordState_mean2 :
    welfordMean (fun j : Fin 2 => negWelfordState.readMem ⟨"x"⟩ (0 * 2 + j.val)) = 2 := by
  simp [welfordMean, Fin.sum_univ_two, negWelfordState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  norm_num

private theorem negWelfordState_prefixMean_0 :
    prefixMean (fun j : Fin 4 => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) 0 = 0 :=
  prefixMean_zero _

private theorem negWelfordState_prefixMean_1 :
    prefixMean (fun j : Fin 4 => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) 1 = 1 := by
  simp [prefixMean, prefixSum, negWelfordState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]

private theorem negWelfordState_prefixMean_2 :
    prefixMean (fun j : Fin 4 => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) 2 = 2 := by
  simp [prefixMean, prefixSum, Fin.sum_univ_four, negWelfordState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  norm_num

private theorem negWelfordState_prefixMean_3 :
    prefixMean (fun j : Fin 4 => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) 3 = 3 := by
  simp [prefixMean, prefixSum, Fin.sum_univ_four, negWelfordState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  norm_num

private theorem negWelfordState_prefixMean_4 :
    prefixMean (fun j : Fin 4 => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)) 4 = 4 := by
  rw [prefixMean_full (by decide)]; exact negWelfordState_mean

private theorem negWelfordState_pid0 : negWelfordState.pids 0 = 0 := rfl

private theorem triton_onlineWelford_outputs (N stride : Nat) :
    tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO N stride).kernel =
      [⟨"mean"⟩, ⟨"var"⟩] := by
  have hl := triton_onlineWelford_lower N stride
  have hp := tritonProjection.ports _ _ hl
  rw [VeriTile.Bench.Examples.WelfordCorrect.online_algorithm] at hp
  exact hp.2.symm

/-- **Same-state passing positive for `Welford` (`negWelfordState`, `[1, 3, 5, 7]`):**
on the exact same state used by all four `Welford` negative controls below, Triton
`onlineIO 4 4` and `twopassIO 4 4` satisfy `CrossFrontendEquiv` with TileLang
`welfordOnlineKernel` and `welfordTwoPassKernel`, reading back `mean[0] = 4`, `var[0] = 5`
and preserving sentinels `mean[1] = 99`, `var[1] = 77` on both sides. -/
theorem pos_welford_same_state :
    let P := tilelangWelfordProjection 1 4 (by omega) (by omega)
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
      welfordOnlineKernel .triv negWelfordState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.WelfordCorrect.twopassIO 4 4).kernel
      welfordTwoPassKernel .triv negWelfordState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel .triv negWelfordState = some fT ∧
      (tilelangWelfordFrontend 1 4).run welfordOnlineKernel .triv negWelfordState = some fL ∧
      fT.mem ⟨"mean"⟩ 0 = MemCell.real 4 ∧
      fL.mem ⟨"mean"⟩ 0 = MemCell.real 4 ∧
      fT.mem ⟨"var"⟩ 0 = MemCell.real 5 ∧
      fL.mem ⟨"var"⟩ 0 = MemCell.real 5 ∧
      fT.mem ⟨"mean"⟩ 1 = MemCell.real 99 ∧
      fL.mem ⟨"mean"⟩ 1 = MemCell.real 99 ∧
      fT.mem ⟨"var"⟩ 1 = MemCell.real 77 ∧
      fL.mem ⟨"var"⟩ 1 = MemCell.real 77) := by
  dsimp only
  have hOn := welfordOnline_crossFrontend_equiv 1 4 4 (by omega) (by omega) (by omega) negWelfordState rfl
  have hTp := welfordTwoPass_crossFrontend_equiv 1 4 4 (by omega) (by omega) (by omega) negWelfordState rfl
  refine ⟨hOn, hTp, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := hOn
  have hkT : kT = (VeriTile.Bench.Examples.WelfordCorrect.onlineMathKernel "x" "mean" "var" 4 4).toAlgKernel := by
    rw [triton_onlineWelford_lower] at hT_low
    exact (Option.some.inj hT_low).symm
  subst hkT
  have hkL : kL = tilelangWelfordAlg 1 4 := by
    simp [tilelangWelfordProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_onlineWelford_execR 4 4 (by omega) negWelfordState
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangWelfordAlg_execR_inBounds .triv 1 4 negWelfordState (by decide)
  have hadT := tritonProjection.adequate _ _ hT_low .triv negWelfordState
  have hadL := (tilelangWelfordProjection 1 4 (by omega) (by omega)).adequate _ _ hL_low .triv negWelfordState
  rw [hfTA, hfT_run] at hadT; simp only [Option.map_some, Option.some.injEq] at hadT
  rw [hfLA, hfL_run] at hadL; simp only [Option.map_some, Option.some.injEq] at hadL
  have hmv : (⟨"mean"⟩ : RegionName) ≠ ⟨"var"⟩ := by decide
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]; simp only [negWelfordState_pid0, hmv, false_and, and_self, ↓reduceIte, negWelfordState_mean]
  · rw [← hadL, hfLA_mem]; simp only [negWelfordState_pid0, hmv, false_and, and_self, ↓reduceIte, negWelfordState_mean]
  · rw [← hadT, hfTA_mem]; simp only [negWelfordState_pid0, and_self, ↓reduceIte, negWelfordState_var]
  · rw [← hadL, hfLA_mem]; simp only [negWelfordState_pid0, and_self, ↓reduceIte, negWelfordState_var]
  · rw [← hadT, hfTA_mem]; simp [negWelfordState]
  · rw [← hadL, hfLA_mem]; simp [negWelfordState]
  · rw [← hadT, hfTA_mem]; simp [negWelfordState]
  · rw [← hadL, hfLA_mem]; simp [negWelfordState]

/-- **Negative Control 5 (`welford_online_sq_delta`, same-`tileOps` mutated quotation):**
mutating `delta * delta2` to `delta * delta` produces an admitted quotation with identical
`tileOps` to `welfordOnlineKernel`, rejected (`= none`) by `tilelangWelfordProjection.lower`,
and directly executed by `tilelangWelfordFrontend 1 4` on `negWelfordState` (`[1, 3, 5, 7]`)
to `var[0] = 15 / 2 ≠ 5`, refuting `CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_welford_sq_delta :
    welfordOnlineSqDeltaKernel.accepted = Bool.true ∧
    welfordOnlineSqDeltaKernel.tileOps = welfordOnlineKernel.tileOps ∧
    (tilelangWelfordProjection 1 4 (by omega) (by omega)).lower welfordOnlineSqDeltaKernel = none ∧
    (∃ fL, (tilelangWelfordFrontend 1 4).run welfordOnlineSqDeltaKernel .triv negWelfordState = some fL ∧
      fL.mem ⟨"var"⟩ 0 = MemCell.real (15 / 2)) ∧
    (∀ P₂ : Projection (tilelangWelfordFrontend 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
          welfordOnlineSqDeltaKernel .triv negWelfordState) := by
  have ha : welfordOnlineSqDeltaKernel.accepted = Bool.true := by decide +kernel
  have hon_a : welfordOnlineKernel.accepted = Bool.true := by decide +kernel
  have hto : welfordOnlineSqDeltaKernel.tileOps = welfordOnlineKernel.tileOps := by
    unfold Program.tileOps
    rw [ha, hon_a]
    simp [welfordOnlineSqDeltaKernel, welfordOnlineKernel, Statement.tileOps, tileSignature?]
  have hneOn : welfordOnlineSqDeltaKernel ≠ welfordOnlineKernel := prog_ne_of_direct_name (by decide)
  have hneTp : welfordOnlineSqDeltaKernel ≠ welfordTwoPassKernel := prog_ne_of_direct_name (by decide)
  have hlow_none : (tilelangWelfordProjection 1 4 (by omega) (by omega)).lower
      welfordOnlineSqDeltaKernel = none := by
    simp [tilelangWelfordProjection, hneOn, hneTp]
  let xs : Fin 4 → ℝ := fun j => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)
  have hne0 : xs ⟨0, by decide⟩ ≠ prefixMean xs 0 := by
    rw [negWelfordState_prefixMean_0]
    simp [xs, negWelfordState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  have hx : ∀ j : Fin 4, (liftWelfordDist negWelfordState).cell
      (VeriTile.Bench.TileLang.Examples.Welford.addr `X (0 * 4 + j.val)) =
      .of .fp32 (some (xs j)) := fun j => by
    simp [liftWelfordDist, VeriTile.Bench.TileLang.Examples.Welford.addr, xs]
  obtain ⟨σBad, hrunBad, _, _, hvarBad, _⟩ := welford_online_sq_delta_disagrees 1 4 (by decide) (by decide)
    ⟨0, by decide⟩ xs ⟨0, by decide⟩ hne0 (liftWelfordDist negWelfordState)
    (by simp [liftWelfordDist, Dist.DistState.single]) hx
  have hsq30 : sqDeltaM2 xs 4 = 30 := by
    simp only [sqDeltaM2, show (3 : Nat) < 4 by decide, show (2 : Nat) < 4 by decide,
      show (1 : Nat) < 4 by decide, show (0 : Nat) < 4 by decide, ↓reduceDIte]
    dsimp only [xs]
    rw [negWelfordState_prefixMean_0, negWelfordState_prefixMean_1,
      negWelfordState_prefixMean_2, negWelfordState_prefixMean_3]
    simp [negWelfordState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  have hL_run : (tilelangWelfordFrontend 1 4).run welfordOnlineSqDeltaKernel .triv negWelfordState =
      some (projectWelfordDist negWelfordState σBad) := by
    simp only [tilelangWelfordFrontend,
      show welfordOnlineSqDeltaKernel.fastMath = some Bool.false by decide,
      beq_self_eq_true, ↓reduceIte, welfordOnlineSqDeltaKernel_bind,
      Except.toOption, Option.bind_some]
    change Option.map (projectWelfordDist negWelfordState)
      (VeriTile.Bench.TileLang.Examples.Welford.execTileLangCta .triv
        (welfordOnlineSqDeltaBound 1 4) ⟨0, [0]⟩ (liftWelfordDist negWelfordState)).toOption = _
    rw [hrunBad]; rfl
  have hmv : (⟨"var"⟩ : RegionName) ≠ ⟨"mean"⟩ := by decide
  have hL_v0 : (projectWelfordDist negWelfordState σBad).mem ⟨"var"⟩ 0 = MemCell.real (15 / 2) := by
    simp only [projectWelfordDist, hmv, ↓reduceIte, hvarBad, hsq30]
    have hdiv : (30 : ℝ) / ((4 : Nat) : ℝ) = 15 / 2 := by norm_num
    rw [hdiv]; rfl
  have hT_low := triton_onlineWelford_lower 4 4
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_onlineWelford_execR 4 4 (by omega) negWelfordState
  have hout := triton_onlineWelford_outputs 4 4
  have hi : 1 < (tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel).length := by
    rw [hout]; decide
  have hL_mem : ((tilelangWelfordFrontend 1 4).run welfordOnlineSqDeltaKernel .triv negWelfordState).map
      BlockState.mem = some (projectWelfordDist negWelfordState σBad).mem := by
    rw [hL_run]; rfl
  refine ⟨ha, hto, hlow_none, ⟨projectWelfordDist negWelfordState σBad, hL_run, hL_v0⟩, ?_⟩
  refine not_crossFrontend_of_output_ne (i := 1) (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel).get ⟨1, hi⟩ =
      ⟨"var"⟩ := by simp [hout]
  rw [hreg, hfT_mem, hL_v0]
  simp only [negWelfordState_pid0, and_self, ↓reduceIte, negWelfordState_var]
  exact memCell_real_ne (by norm_num)

/-- **Negative Control 6 (`welford_online_reset_in_loop`):** calling `T.clear(m2_f)` inside
`T.Serial(N)` executes directly via `tilelangWelfordFrontend 1 4` on `negWelfordState`
(`[1, 3, 5, 7]`) to `var[0] = 3 ≠ 5`, refuting `CrossFrontendEquiv` for **every**
`Projection P₂`. -/
theorem neg_welford_reset_in_loop :
    welfordOnlineResetInLoopKernel.accepted = Bool.true ∧
    (tilelangWelfordProjection 1 4 (by omega) (by omega)).lower welfordOnlineResetInLoopKernel = none ∧
    (∃ fL, (tilelangWelfordFrontend 1 4).run welfordOnlineResetInLoopKernel .triv negWelfordState = some fL ∧
      fL.mem ⟨"var"⟩ 0 = MemCell.real 3) ∧
    (∀ P₂ : Projection (tilelangWelfordFrontend 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
          welfordOnlineResetInLoopKernel .triv negWelfordState) := by
  have ha : welfordOnlineResetInLoopKernel.accepted = Bool.true := by decide +kernel
  have hneOn : welfordOnlineResetInLoopKernel ≠ welfordOnlineKernel := prog_ne_of_direct_name (by decide)
  have hneTp : welfordOnlineResetInLoopKernel ≠ welfordTwoPassKernel := prog_ne_of_direct_name (by decide)
  have hlow_none : (tilelangWelfordProjection 1 4 (by omega) (by omega)).lower
      welfordOnlineResetInLoopKernel = none := by
    simp [tilelangWelfordProjection, hneOn, hneTp]
  let xs : Fin 4 → ℝ := fun j => negWelfordState.readMem ⟨"x"⟩ (0 * 4 + j.val)
  have hprev_pos : 0 < prefixM2 xs (4 - 1) := by
    change 0 < prefixM2 xs 3
    rw [prefixM2, negWelfordState_prefixMean_3]
    simp [xs, Fin.sum_univ_four, negWelfordState,
      BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  have hx : ∀ j : Fin 4, (liftWelfordDist negWelfordState).cell
      (VeriTile.Bench.TileLang.Examples.Welford.addr `X (0 * 4 + j.val)) =
      .of .fp32 (some (xs j)) := fun j => by
    simp [liftWelfordDist, VeriTile.Bench.TileLang.Examples.Welford.addr, xs]
  obtain ⟨σBad, hrunBad, _, _, hvarBad, _⟩ := welford_online_reset_in_loop_disagrees 1 4 (by decide) (by decide)
    ⟨0, by decide⟩ xs hprev_pos (liftWelfordDist negWelfordState)
    (by simp [liftWelfordDist, Dist.DistState.single]) hx
  have hrst12 : resetLastStepM2 xs 4 = 12 := by
    simp only [resetLastStepM2, show (3 : Nat) < 4 by decide, ↓reduceDIte]
    dsimp only [xs]
    rw [negWelfordState_prefixMean_3, negWelfordState_prefixMean_4]
    simp [negWelfordState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  have hL_run : (tilelangWelfordFrontend 1 4).run welfordOnlineResetInLoopKernel .triv negWelfordState =
      some (projectWelfordDist negWelfordState σBad) := by
    simp only [tilelangWelfordFrontend,
      show welfordOnlineResetInLoopKernel.fastMath = some Bool.false by decide,
      beq_self_eq_true, ↓reduceIte, welfordOnlineResetInLoopKernel_bind,
      Except.toOption, Option.bind_some]
    change Option.map (projectWelfordDist negWelfordState)
      (VeriTile.Bench.TileLang.Examples.Welford.execTileLangCta .triv
        (welfordOnlineResetInLoopBound 1 4) ⟨0, [0]⟩ (liftWelfordDist negWelfordState)).toOption = _
    rw [hrunBad]; rfl
  have hmv : (⟨"var"⟩ : RegionName) ≠ ⟨"mean"⟩ := by decide
  have hL_v0 : (projectWelfordDist negWelfordState σBad).mem ⟨"var"⟩ 0 = MemCell.real 3 := by
    simp only [projectWelfordDist, hmv, ↓reduceIte, hvarBad, hrst12]
    have hdiv : (12 : ℝ) / ((4 : Nat) : ℝ) = 3 := by norm_num
    rw [hdiv]; rfl
  have hT_low := triton_onlineWelford_lower 4 4
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_onlineWelford_execR 4 4 (by omega) negWelfordState
  have hout := triton_onlineWelford_outputs 4 4
  have hi : 1 < (tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel).length := by
    rw [hout]; decide
  have hL_mem : ((tilelangWelfordFrontend 1 4).run welfordOnlineResetInLoopKernel .triv negWelfordState).map
      BlockState.mem = some (projectWelfordDist negWelfordState σBad).mem := by
    rw [hL_run]; rfl
  refine ⟨ha, hlow_none, ⟨projectWelfordDist negWelfordState σBad, hL_run, hL_v0⟩, ?_⟩
  refine not_crossFrontend_of_output_ne (i := 1) (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel).get ⟨1, hi⟩ =
      ⟨"var"⟩ := by simp [hout]
  rw [hreg, hfT_mem, hL_v0]
  simp only [negWelfordState_pid0, and_self, ↓reduceIte, negWelfordState_var]
  exact memCell_real_ne (by norm_num)

/-- **Negative Control 7 (`#234` changed block size bound — `Welford`):**
binding `welfordOnlineKernel` to `N = 2` instead of `4` produces `mean[0] = 2` on `[1, 3]`
while Triton `onlineIO 4 4` produces `mean[0] = 4` on `[1, 3, 5, 7]` (`4 ≠ 2`), refuting
`CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_welford_changed_block_size_bound :
    ∀ P₂ : Projection (tilelangWelfordFrontend 1 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
          welfordOnlineKernel .triv negWelfordState := by
  have hT_low := triton_onlineWelford_lower 4 4
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_onlineWelford_execR 4 4 (by omega) negWelfordState
  have hL_low : (tilelangWelfordProjection 1 2 (by omega) (by omega)).lower
      welfordOnlineKernel = some (tilelangWelfordAlg 1 2) := by
    simp [tilelangWelfordProjection]
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangWelfordAlg_execR_inBounds .triv 1 2 negWelfordState (by decide)
  have hL_mem : ((tilelangWelfordFrontend 1 2).run welfordOnlineKernel .triv negWelfordState).map
      BlockState.mem = some fL.mem := by
    have had := (tilelangWelfordProjection 1 2 (by omega) (by omega)).adequate
      _ _ hL_low .triv negWelfordState
    rw [hfL] at had
    exact had.symm
  have hout := triton_onlineWelford_outputs 4 4
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel).length := by
    rw [hout]; decide
  refine not_crossFrontend_of_output_ne (i := 0) (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel).get ⟨0, hi⟩ =
      ⟨"mean"⟩ := by simp [hout]
  have hmv : (⟨"mean"⟩ : RegionName) ≠ ⟨"var"⟩ := by decide
  rw [hreg, hfT_mem, hfL_mem]
  simp only [negWelfordState_pid0, hmv, false_and, and_self, ↓reduceIte,
    negWelfordState_mean, negWelfordState_mean2]
  exact memCell_real_ne (by norm_num)

/-- **Negative Control 8 (`Welford` fast-math admission gate):**
`welfordOnlineFastMathKernel` (`TL_ENABLE_FAST_MATH: True`) is admitted and preserves
`tileOps`, yet is rejected (`run = none`) by `tilelangWelfordFrontend 1 4`, refuting
`CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_welford_fast_math_rejected :
    welfordOnlineFastMathKernel.accepted = Bool.true ∧
    welfordOnlineFastMathKernel.tileOps = welfordOnlineKernel.tileOps ∧
    (tilelangWelfordFrontend 1 4).run welfordOnlineFastMathKernel .triv negWelfordState = none ∧
    (∀ P₂ : Projection (tilelangWelfordFrontend 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 4 4).kernel
          welfordOnlineFastMathKernel .triv negWelfordState) := by
  have ha : welfordOnlineFastMathKernel.accepted = Bool.true := by decide +kernel
  have hon_a : welfordOnlineKernel.accepted = Bool.true := by decide +kernel
  have hto : welfordOnlineFastMathKernel.tileOps = welfordOnlineKernel.tileOps := by
    unfold Program.tileOps
    rw [ha, hon_a]
    simp [welfordOnlineFastMathKernel, welfordOnlineKernel, Statement.tileOps, tileSignature?]
  have hnone : (tilelangWelfordFrontend 1 4).run welfordOnlineFastMathKernel .triv negWelfordState = none := by
    simp [tilelangWelfordFrontend, show welfordOnlineFastMathKernel.fastMath = some Bool.true by decide]
  exact ⟨ha, hto, hnone, not_crossFrontend_of_right_none hnone⟩

/-! ## Section 4: Axiom and Trust-Assumption Audits -/

#axiomsClean not_crossFrontend_of_output_ne
#axiomsClean not_crossFrontend_of_right_none
#axiomsClean pos_logsumexp_same_state
#axiomsClean neg_logsumexp_missing_max
#axiomsClean neg_logsumexp_wrong_reduce
#axiomsClean neg_logsumexp_changed_block_size_bound
#axiomsClean neg_logsumexp_fast_math_rejected
#axiomsClean pos_welford_same_state
#axiomsClean neg_welford_sq_delta
#axiomsClean neg_welford_reset_in_loop
#axiomsClean neg_welford_changed_block_size_bound
#axiomsClean neg_welford_fast_math_rejected

/--
info: Trust assumptions used by pos_logsumexp_same_state:
  none
-/
#guard_msgs in
#print_trust_assumptions pos_logsumexp_same_state

/--
info: Trust assumptions used by neg_logsumexp_missing_max:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_logsumexp_missing_max

/--
info: Trust assumptions used by neg_logsumexp_wrong_reduce:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_logsumexp_wrong_reduce

/--
info: Trust assumptions used by neg_logsumexp_changed_block_size_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_logsumexp_changed_block_size_bound

/--
info: Trust assumptions used by neg_logsumexp_fast_math_rejected:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_logsumexp_fast_math_rejected

/--
info: Trust assumptions used by pos_welford_same_state:
  none
-/
#guard_msgs in
#print_trust_assumptions pos_welford_same_state

/--
info: Trust assumptions used by neg_welford_sq_delta:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_welford_sq_delta

/--
info: Trust assumptions used by neg_welford_reset_in_loop:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_welford_reset_in_loop

/--
info: Trust assumptions used by neg_welford_changed_block_size_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_welford_changed_block_size_bound

/--
info: Trust assumptions used by neg_welford_fast_math_rejected:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_welford_fast_math_rejected

end
end VeriTile.Bench.Equiv.Examples.KL5Negative
