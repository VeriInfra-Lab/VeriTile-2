import bench.equiv.gemm_warp_specialized.Sequential
import bench.equiv.gemm_warp_specialized.WarpSpecializedSafety

/-! # V3.5 (`#253`): Headline All-Schedules Equivalence (`seqGemmLaunch ≡ wsGemmLaunch`)

Combines `Sequential` (census root 8 `example_gemm.py`) and `WarpSpecialized` /
`WarpSpecializedSafety` (census root 9 `example_warp_specialize_gemm_barrierpipe_stage2.py`
with `% 2` parity) to prove:
- `gemm_warp_specialized_equiv`: for **all `num_stages ≥ 1`**, **all `numK`**, arbitrary CTA
  grid `(numM, numN)` and tile shape `(BM, BN, BK)`, and **every schedule** (with zero C3
  dependence and zero `CountingEdge` constructions), `wsGemmLaunch cfg r` and `seqGemmLaunch cfg`
  are safe, data-race-free, deadlock-free, complete, and observationally equivalent (`DistEquiv`)
  on `observeC` and on every frame-respecting `GlobalObserver`, agreeing cell-for-cell with exact
  `matmulSpec A B`.
- `ws_allows_producer_ahead`: genuine producer-consumer warp-specialization overlap contrast
  showing that when `2 ≤ stages` and `2 ≤ numK`, producer warpgroup `T.ws(1)` can advance into
  slot 1 (`ko = 1`) before consumer warpgroup `T.ws(0)` executes `T.gemm` for `ko = 0`. -/

namespace VeriTile.Bench.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Equiv
open VeriTile.Triton (MemCell)
open VeriTile.Bench.Equiv.GemmWarpSpecialized.Sequential
open VeriTile.Bench.Equiv.GemmWarpSpecialized.WarpSpecialized

/-! ## 1. Headline Parametric All-Schedules Equivalence Theorem (`#253`, V3.5) -/

/-- **Headline Theorem (`#253`, V3.5): TileLang sequential GEMM ≡ warp-specialized barrier-pipe
GEMM with `% 2` parity, for all `num_stages ≥ 1`, all `numK`, arbitrary `(numM, numN, BM, BN, BK)`,
and every schedule, without C3.** -/
theorem gemm_warp_specialized_equiv (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (A B : Nat → Nat → ℝ) (init : DistState)
    (hinit : cfg.ValidGemmInit A B init) :
    let ws := wsGemmLaunch cfg r
    let seq := seqGemmLaunch cfg
    (SoundLaunch ws ∧ DRF ws init ∧ Safe ws init ∧
      CanCompleteFromEveryPrefix ws init ∧ Completes ws init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ws seq init cfg.observeC ∧
    (∀ {O : Type} (observe : (Addr → MemCell) → O),
      (∀ m₁ m₂,
        (∀ (i : Fin cfg.M) (j : Fin cfg.N), m₁ (cfg.cGlobalAddr i.val j.val) = m₂ (cfg.cGlobalAddr i.val j.val)) →
        (∀ p, ¬ cfg.WrittenByGemm p → m₁ p = m₂ p) →
        observe m₁ = observe m₂) →
      DistEquiv ws seq init observe) ∧
    (∀ sched₁ f₁ sched₂ f₂,
      Run ws (ws.initial init) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial init) sched₂ f₂ → Complete f₂ →
      (∀ (i : Fin cfg.M) (j : Fin cfg.N),
        f₁.mem.cell (cfg.cGlobalAddr i.val j.val) = f₂.mem.cell (cfg.cGlobalAddr i.val j.val) ∧
        f₁.mem.cell (cfg.cGlobalAddr i.val j.val) =
          .of .fp16 (some (cfg.matmulSpec A B i.val j.val))) ∧
      (∀ p, ¬ cfg.WrittenByGemm p → f₁.mem.cell p = f₂.mem.cell p)) := by
  intro ws seq
  have hWsComp : Completes ws init := wsGemmLaunch_completes hinit
  have hSeqComp : Completes seq init := seqGemmLaunch_completes cfg hinit
  have hAllEq : ∀ sched₁ f₁ sched₂ f₂,
      Run ws (ws.initial init) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial init) sched₂ f₂ → Complete f₂ →
      (∀ (i : Fin cfg.M) (j : Fin cfg.N),
        f₁.mem.cell (cfg.cGlobalAddr i.val j.val) = f₂.mem.cell (cfg.cGlobalAddr i.val j.val) ∧
        f₁.mem.cell (cfg.cGlobalAddr i.val j.val) =
          .of .fp16 (some (cfg.matmulSpec A B i.val j.val))) ∧
      (∀ p, ¬ cfg.WrittenByGemm p → f₁.mem.cell p = f₂.mem.cell p) := by
    intro s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂
    obtain ⟨hOut1, hFr1⟩ := wsGemmLaunch_post hinit r₁ d₁
    obtain ⟨hOut2, hFr2⟩ := seqGemmLaunch_post cfg hinit r₂ d₂
    exact ⟨fun i j => ⟨(hOut1 i j).trans (hOut2 i j).symm, hOut1 i j⟩,
      fun p hp => (hFr1 p hp).trans (hFr2 p hp).symm⟩
  have hDistGen : ∀ {O : Type} (observe : (Addr → MemCell) → O),
      (∀ m₁ m₂,
        (∀ (i : Fin cfg.M) (j : Fin cfg.N), m₁ (cfg.cGlobalAddr i.val j.val) = m₂ (cfg.cGlobalAddr i.val j.val)) →
        (∀ p, ¬ cfg.WrittenByGemm p → m₁ p = m₂ p) →
        observe m₁ = observe m₂) →
      DistEquiv ws seq init observe := by
    intro O observe hobs out
    constructor
    · rintro ⟨s₁, f₁, r₁, d₁, ho₁⟩
      obtain ⟨s₂, f₂, r₂, d₂, _⟩ := hSeqComp
      obtain ⟨hEqOut, hEqFr⟩ := hAllEq s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂
      exact ⟨s₂, f₂, r₂, d₂,
        (hobs f₁.mem.cell f₂.mem.cell (fun i j => (hEqOut i j).1) hEqFr).symm.trans ho₁⟩
    · rintro ⟨s₂, f₂, r₂, d₂, ho₂⟩
      obtain ⟨s₁, f₁, r₁, d₁, _⟩ := hWsComp
      obtain ⟨hEqOut, hEqFr⟩ := hAllEq s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂
      exact ⟨s₁, f₁, r₁, d₁,
        (hobs f₁.mem.cell f₂.mem.cell (fun i j => (hEqOut i j).1) hEqFr).trans ho₂⟩
  refine ⟨
    ⟨wsGemmLaunch_soundLaunch cfg r, wsGemmLaunch_drf hinit, wsGemmLaunch_safe hinit,
      wsGemmLaunch_canCompleteFromEveryPrefix hinit, hWsComp⟩,
    ⟨seqGemmLaunch_soundLaunch cfg, seqGemmLaunch_drf cfg hinit, seqGemmLaunch_safe cfg hinit,
      seqGemmLaunch_canCompleteFromEveryPrefix cfg init, hSeqComp⟩,
    hDistGen cfg.observeC (fun m₁ m₂ hm _ => funext fun i => funext fun j => hm i j),
    @hDistGen, hAllEq⟩

/-! ## 2. Genuine Warp-Specialization Overlap Contrast -/

/-- Genuine overlap witness: when `2 ≤ cfg.stages` and `2 ≤ cfg.numK`, `wsGemmLaunch cfg r`
admits a reachable prefix where producer warpgroup `(0, 0)` has already completed all of `ko = 0`
and passed its empty-barrier wait for `ko = 1` (slot 1), while consumer warpgroup `(0, 0)` is
still at its initial `consWait 0` (has executed zero GEMM iterations). -/
theorem ws_allows_producer_ahead (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (A B : Nat → Nat → ℝ) (init : DistState) (hinit : cfg.ValidGemmInit A B init)
    (hstages : 2 ≤ cfg.stages) (hnumK : 2 ≤ cfg.numK) :
    ∃ sched final,
      Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched final ∧
      pIter cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 1 ∧
      pPastWait cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = Bool.true ∧
      cIter cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 0 ∧
      cGemmDone cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 0 := by
  let by0 : Fin cfg.numM := ⟨0, cfg.numM_pos⟩
  let bx0 : Fin cfg.numN := ⟨0, cfg.numN_pos⟩
  let pAct := cfg.prodActor by0 bx0
  let s0 := (wsGemmLaunch cfg r).initial init
  have hrun0 : Run (wsGemmLaunch cfg r) s0 [] s0 := .nil _
  -- Helper: step producer once from any state where producer is ready or enabled waiting
  have stepProd : ∀ {cs : Schedule} {s : Config WsPC},
      Run (wsGemmLaunch cfg r) s0 cs s →
      (∃ pc, s.pc pAct = some (.ready pc)) ∨
      (∃ h tl cont, s.pc pAct = some (.waiting h tl cont) ∧
        ∀ ko, h = cfg.prodEmptyWaitEmission r by0 bx0 ko → ko / cfg.stages = 0) →
      ∃ next, step (wsGemmLaunch cfg r) s (.agent pAct) next := by
    intro cs s hr hcond
    have inv := wsInv_run hinit hr
    rcases hcond with ⟨pc, hpc⟩ | ⟨h, tl, cont, hpc, hko0⟩
    · exact ⟨_, step.segment (seg := MbarrierRingS2.emptySegment pAct) hpc
        (by simp [wsGemmLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram]) rfl
        (fun _ hp => by simp [MbarrierRingS2.emptySegment] at hp) rfl⟩
    · -- Since ko / stages = 0, prodEmptyWait (or any other prod emission) is enabled!
      have hcur := inv.cursor.2.1 by0 bx0; rw [hpc] at hcur
      obtain ⟨rfl, hcases⟩ := hcur
      have hnoFault := wsGemmLaunch_no_fault hinit hr
      by_contra hno
      apply hnoFault
      left
      refine ⟨pAct, .waiting h [] cont, hpc, hno, ?_⟩
      rintro ⟨_, ⟨pre, x, post, mid, vs, heq, fg, hblk⟩⟩
      cases pre with
      | cons _ _ => simp at heq
      | nil =>
        cases heq; cases fg
        rcases hblk.2.2 with hpf | ⟨c, cmp, n, m, actual, _, hev, hread, hnot⟩
        · -- PendingFence impossible
          rcases hpf with ⟨old, hold, _, _, _, _, _, hnbi, _, _, _, _, _, _, _, _, _⟩ | ⟨⟨_, _, he⟩, _⟩
          · obtain ⟨_, _, _, _, _, _, _, htr⟩ := inv.pendValid old hold
            rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ <;> rw [h1] at hnbi <;> simp [GemmConfig.tmaATransfer, GemmConfig.tmaBTransfer] at hnbi
          · rcases hcases with ⟨ko, _, rfl, _⟩ | ⟨ko, _, rfl, _⟩ | ⟨ko, _, rfl, _⟩ | ⟨ko, _, rfl, _⟩
            · rw [cfg.prodEmptyWaitEmission_event] at he; cases he
            · rw [cfg.prodTmaAEmission_event] at he; cases he
            · rw [cfg.prodTmaBEmission_event] at he; cases he
            · rw [cfg.prodFullArriveEmission_event] at he; simp [GemmConfig.prodFullArriveEvent] at he
        · rcases hcases with ⟨ko, _, rfl, _⟩ | ⟨ko, _, rfl, _⟩ | ⟨ko, _, rfl, _⟩ | ⟨ko, _, rfl, _⟩
          · rw [cfg.prodEmptyWaitEmission_event] at hev
            unfold GemmConfig.prodEmptyWaitEvent at hev
            injection hev with _ hcmp hn _
            subst hcmp; subst hn
            have hdiv0 := hko0 ko rfl
            rw [hdiv0, Nat.zero_mul] at hnot
            exact hnot (Nat.zero_le actual)
          · rw [cfg.prodTmaAEmission_event] at hev; cases hev
          · rw [cfg.prodTmaBEmission_event] at hev; cases hev
          · rw [cfg.prodFullArriveEmission_event] at hev; cases hev
  -- Step 1: ready (prodWait 0) -> waiting (prodEmptyWait 0)
  have hpc0 : s0.pc pAct = some (.ready (.prodWait 0)) := by
    simp [s0, Launch.initial, wsGemmLaunch, pAct, GemmConfig.prodActor]
  obtain ⟨s1, st1⟩ := stepProd hrun0 (Or.inl ⟨.prodWait 0, hpc0⟩)
  have hr1 : Run (wsGemmLaunch cfg r) s0 [.agent pAct] s1 := .cons st1 (.nil _)
  have hpc1 : s1.pc pAct = some (.waiting (cfg.prodEmptyWaitEmission r by0 bx0 0) [] (fun _ => .prodIssueA 0)) := by
    cases st1 with
    | segment atPC _ _ _ _ =>
      rw [hpc0] at atPC; injection atPC with h; injection h with h; subst h
      simp [wsGemmLaunch, pAct, GemmConfig.prodActor, wsProdProgram, Next.cursor, (by omega : 0 < cfg.numK)]
    | fire atPC _ _ => rw [hpc0] at atPC; cases atPC
  -- Step 2: fire prodEmptyWait 0 -> ready (prodIssueA 0)
  obtain ⟨s2, st2⟩ := stepProd hr1 (Or.inr ⟨_, _, _, hpc1, fun ko he => by
    have hev := congrArg Emission.event he
    rw [cfg.prodEmptyWaitEmission_event, cfg.prodEmptyWaitEmission_event] at hev
    unfold GemmConfig.prodEmptyWaitEvent at hev
    injection hev with _ _ hthr _
    have : 0 / cfg.stages = ko / cfg.stages := by simpa [GemmConfig.emptyWeight] using hthr
    rw [Nat.zero_div] at this; exact this.symm⟩)
  have hr2 : Run (wsGemmLaunch cfg r) s0 [.agent pAct, .agent pAct] s2 :=
    .cons st1 (.cons st2 (.nil _))
  have hpc2 : s2.pc pAct = some (.ready (.prodIssueA 0)) := by
    cases st2 with
    | segment atPC _ _ _ _ => rw [hpc1] at atPC; cases atPC
    | fire atPC _ _ =>
      rw [hpc1] at atPC; injection atPC with h; injection h with _ _ hc; subst hc; simp
  -- Step 3: ready (prodIssueA 0) -> waiting (prodTmaA 0)
  obtain ⟨s3, st3⟩ := stepProd hr2 (Or.inl ⟨.prodIssueA 0, hpc2⟩)
  have hr3 := Run.cons st1 (.cons st2 (.cons st3 (.nil _)))
  have hpc3 : s3.pc pAct = some (.waiting (cfg.prodTmaAEmission r by0 bx0 0) [] (fun _ => .prodIssueB 0)) := by
    cases st3 with
    | segment atPC _ _ _ _ =>
      rw [hpc2] at atPC; injection atPC with h; injection h with h; subst h
      simp [wsGemmLaunch, pAct, GemmConfig.prodActor, wsProdProgram, Next.cursor]
    | fire atPC _ _ => rw [hpc2] at atPC; cases atPC
  -- Step 4: fire prodTmaA 0 -> ready (prodIssueB 0)
  obtain ⟨s4, st4⟩ := stepProd hr3 (Or.inr ⟨_, _, _, hpc3, fun ko he => by
    exfalso; have := congrArg Emission.event he
    rw [cfg.prodTmaAEmission_event, cfg.prodEmptyWaitEmission_event] at this; cases this⟩)
  have hr4 := Run.cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _))))
  have hpc4 : s4.pc pAct = some (.ready (.prodIssueB 0)) := by
    cases st4 with
    | segment atPC _ _ _ _ => rw [hpc3] at atPC; cases atPC
    | fire atPC _ _ =>
      rw [hpc3] at atPC; injection atPC with h; injection h with _ _ hc; subst hc; simp
  -- Step 5: ready (prodIssueB 0) -> waiting (prodTmaB 0)
  obtain ⟨s5, st5⟩ := stepProd hr4 (Or.inl ⟨.prodIssueB 0, hpc4⟩)
  have hr5 := Run.cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.nil _)))))
  have hpc5 : s5.pc pAct = some (.waiting (cfg.prodTmaBEmission r by0 bx0 0) [] (fun _ => .prodArrive 0)) := by
    cases st5 with
    | segment atPC _ _ _ _ =>
      rw [hpc4] at atPC; injection atPC with h; injection h with h; subst h
      simp [wsGemmLaunch, pAct, GemmConfig.prodActor, wsProdProgram, Next.cursor]
    | fire atPC _ _ => rw [hpc4] at atPC; cases atPC
  -- Step 6: fire prodTmaB 0 -> ready (prodArrive 0)
  obtain ⟨s6, st6⟩ := stepProd hr5 (Or.inr ⟨_, _, _, hpc5, fun ko he => by
    exfalso; have := congrArg Emission.event he
    rw [cfg.prodTmaBEmission_event, cfg.prodEmptyWaitEmission_event] at this; cases this⟩)
  have hr6 := Run.cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.nil _))))))
  have hpc6 : s6.pc pAct = some (.ready (.prodArrive 0)) := by
    cases st6 with
    | segment atPC _ _ _ _ => rw [hpc5] at atPC; cases atPC
    | fire atPC _ _ =>
      rw [hpc5] at atPC; injection atPC with h; injection h with _ _ hc; subst hc; simp
  -- Step 7: ready (prodArrive 0) -> waiting (prodFullArrive 0)
  obtain ⟨s7, st7⟩ := stepProd hr6 (Or.inl ⟨.prodArrive 0, hpc6⟩)
  have hr7 := Run.cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.nil _)))))))
  have hpc7 : s7.pc pAct = some (.waiting (cfg.prodFullArriveEmission r by0 bx0 0) [] (fun _ => .prodWait 1)) := by
    cases st7 with
    | segment atPC _ _ _ _ =>
      rw [hpc6] at atPC; injection atPC with h; injection h with h; subst h
      simp [wsGemmLaunch, pAct, GemmConfig.prodActor, wsProdProgram, Next.cursor]
    | fire atPC _ _ => rw [hpc6] at atPC; cases atPC
  -- Step 8: fire prodFullArrive 0 -> ready (prodWait 1)
  obtain ⟨s8, st8⟩ := stepProd hr7 (Or.inr ⟨_, _, _, hpc7, fun ko he => by
    exfalso; have := congrArg Emission.event he
    rw [cfg.prodFullArriveEmission_event, cfg.prodEmptyWaitEmission_event] at this; cases this⟩)
  have hr8 := Run.cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.cons st8 (.nil _))))))))
  have hpc8 : s8.pc pAct = some (.ready (.prodWait 1)) := by
    cases st8 with
    | segment atPC _ _ _ _ => rw [hpc7] at atPC; cases atPC
    | fire atPC _ _ =>
      rw [hpc7] at atPC; injection atPC with h; injection h with _ _ hc; subst hc; simp
  -- Step 9: ready (prodWait 1) -> waiting (prodEmptyWait 1)
  obtain ⟨s9, st9⟩ := stepProd hr8 (Or.inl ⟨.prodWait 1, hpc8⟩)
  have hr9 := Run.cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.cons st8 (.cons st9 (.nil _)))))))))
  have hpc9 : s9.pc pAct = some (.waiting (cfg.prodEmptyWaitEmission r by0 bx0 1) [] (fun _ => .prodIssueA 1)) := by
    cases st9 with
    | segment atPC _ _ _ _ =>
      rw [hpc8] at atPC; injection atPC with h; injection h with h; subst h
      simp [wsGemmLaunch, pAct, GemmConfig.prodActor, wsProdProgram, Next.cursor, (by omega : 1 < cfg.numK)]
    | fire atPC _ _ => rw [hpc8] at atPC; cases atPC
  -- Step 10: fire prodEmptyWait 1 -> ready (prodIssueA 1) (enabled because 1 / stages = 0 since stages ≥ 2!)
  obtain ⟨s10, st10⟩ := stepProd hr9 (Or.inr ⟨_, _, _, hpc9, fun ko he => by
    have hev := congrArg Emission.event he
    rw [cfg.prodEmptyWaitEmission_event, cfg.prodEmptyWaitEmission_event] at hev
    unfold GemmConfig.prodEmptyWaitEvent at hev
    injection hev with _ _ hthr _
    have : 1 / cfg.stages = ko / cfg.stages := by simpa [GemmConfig.emptyWeight] using hthr
    rw [← this]; exact Nat.div_eq_of_lt (by omega)⟩)
  have hr10 := Run.cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.cons st8 (.cons st9 (.cons st10 (.nil _))))))))))
  have hpc10 : s10.pc pAct = some (.ready (.prodIssueA 1)) := by
    cases st10 with
    | segment atPC _ _ _ _ => rw [hpc9] at atPC; cases atPC
    | fire atPC _ _ =>
      rw [hpc9] at atPC; injection atPC with h; injection h with _ _ hc; subst hc; simp
  -- Consumer PC never changed across all 10 producer steps!
  have cons_unch : ∀ {s s' : Config WsPC}, step (wsGemmLaunch cfg r) s (.agent pAct) s' →
      s'.pc (cfg.consActor by0 bx0) = s.pc (cfg.consActor by0 bx0) := fun st => by
    cases st with
    | segment _ _ _ _ _ => simp [pAct, Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0).symm]
    | fire _ _ _ => simp [pAct, Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0).symm]
  have hcons10 : s10.pc (cfg.consActor by0 bx0) = some (.ready (.consWait 0)) := by
    rw [cons_unch st10, cons_unch st9, cons_unch st8, cons_unch st7, cons_unch st6,
        cons_unch st5, cons_unch st4, cons_unch st3, cons_unch st2, cons_unch st1]
    simp [s0, Launch.initial, wsGemmLaunch, GemmConfig.consActor]
  dsimp only [pAct] at hpc10
  refine ⟨_, s10, hr10, ?_, ?_, ?_, ?_⟩
  · change pIter cfg s10 by0 bx0 = 1; simp [pIter, hpc10]
  · change pPastWait cfg s10 by0 bx0 = Bool.true; simp [pPastWait, hpc10]
  · change cIter cfg s10 by0 bx0 = 0; simp [cIter, hcons10]
  · change cGemmDone cfg s10 by0 bx0 = 0; simp [cGemmDone, cIter, cPastGemm, hcons10]

end VeriTile.Bench.Equiv.GemmWarpSpecialized
