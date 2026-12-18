import bench.equiv.gemm_warp_specialized.WarpSpecialized

/-! # V3.5 (`#253`): `WsInv` Preservation (`step.fire`, `step.deliver`) & Exact Postcondition

Completes the inductive invariant proof (`wsInv_step`, `wsInv_run`) for `wsGemmLaunch cfg r`
and derives the universal postcondition `wsGemmLaunch_post`: every complete schedule from
`ValidGemmInit cfg A B init` produces exact `matmulSpec A B` on every `(i, j)` of `C` and
preserves every exterior cell outside `WrittenByGemm cfg`. -/

namespace VeriTile.Bench.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Dist.MbarrierRing (uses uses_slot uses_succ uses_mono slot_add_div xor_one_mod_two)
open VeriTile.Dist.MbarrierRingS2 (emptySegment)
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel)
open VeriTile.TileLang.Expr
open VeriTile.TileLang.Ops

namespace WarpSpecialized

/-! ## 1. Helper: Extracting `Fire` Parameters for Each of the 6 Signed Emissions -/

private theorem fire_wait_inv {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Machine} {a : Agent} {bar : Addr} {thr : Nat} {ord : MemOrder}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (wsGemmLaunch cfg r) s ⟨a, .wait (.word bar) .ge thr (.atomic .cta ord), .noValue⟩ mem pend v) :
    mem = s.mem ∧ pend = s.pending ∧
      ∃ old, (s.mem.cell bar).readAs .nat = some old ∧ thr ≤ old := by
  cases hf with
  | wait _ _ _ _ _ old hread hen =>
    exact ⟨rfl, rfl, old, hread, hen⟩

private theorem fire_bump_inv {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Machine} {a : Agent} {bar : Addr} {amt : Nat} {ord : MemOrder}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (wsGemmLaunch cfg r) s ⟨a, .bump ⟨.word bar, .add, amt, .atomic .cta ord⟩, .noValue⟩ mem pend v) :
    pend = s.pending ∧
      ∃ old, (s.mem.cell bar).readAs .nat = some old ∧
        mem = cfg.cells.put s.mem bar (.of .nat (old + amt)) := by
  cases hf with
  | bump _ _ old hread =>
    exact ⟨rfl, old, hread rfl, rfl⟩

private theorem fire_initiate_inv {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Machine} {a : Agent} {tr : Transfer} (hnbi : tr.nbi = Bool.true)
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (wsGemmLaunch cfg r) s ⟨a, .initiate tr, .noValue⟩ mem pend v) :
    mem = s.mem ∧ pend = ⟨a, tr, s.history.length, none⟩ :: s.pending := by
  cases hf with
  | initiate _ _ _ =>
    exact ⟨rfl, by simp [hnbi]⟩

private theorem step_or_inr {P Q : Prop} (h : Q) : P ∨ Q := Or.inr h

private theorem wsBasicInv_of_wsInv {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC}
    (inv : WsInv cfg r A B init s) : WsBasicInv cfg r s :=
  ⟨inv.cursor, fun x hx => by
    rcases inv.histShape x hx with h | h | h | h | h | h | h | h | h
    · exact Or.inl h
    · obtain ⟨by_, bx, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
    · obtain ⟨by_, bx, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
    · obtain ⟨by_, bx, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
    · obtain ⟨by_, bx, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
    · obtain ⟨by_, bx, sl, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
    · exact Or.inr (Or.inr (Or.inl h))
    · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
    · exact step_or_inr (step_or_inr (step_or_inr (step_or_inr h))),
    fun o ho => by
      obtain ⟨by_, bx, ko, hlt, hown, hval, _, htr⟩ := inv.pendValid o ho
      exact ⟨by_, bx, ko, hlt, hown, htr.elim (Or.inl ·.1) (Or.inr ·.1), hval⟩⟩

private theorem bar_ne_other {p bar : Addr}
    (hbar : ∃ c, bar.space = .barrier c) (hp : ∀ c, p.space ≠ .barrier c) : p ≠ bar := by
  intro heq; subst heq; obtain ⟨c, hc⟩ := hbar; exact hp c hc

private theorem uses_succ_eq {cfg : GemmConfig} (ko : Nat) (sl : Fin cfg.stages) :
    uses cfg.stages (ko + 1) sl = uses cfg.stages ko sl + if cfg.slot ko = sl then 1 else 0 := by
  rw [uses_succ cfg.stages_pos ko sl]
  by_cases h : cfg.slot ko = sl
  · have hv : ko % cfg.stages = sl.val := by rw [← h]; rfl
    simp [h, hv]
  · have hv : ¬ ko % cfg.stages = sl.val := fun e => h (Fin.ext e)
    simp [h, hv]

/-! ## 2. `WsInv` Preservation under `step.fire` -/

theorem wsInv_step_fire {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC}
    (inv : WsInv cfg r A B init s)
    {a : Agent} {h : Emission} {tl : List Emission} {cont : List (Option MemCell) → WsPC}
    {final : Machine} {vals : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h tl cont))
    (owned : ∀ x ∈ h :: tl, x.actor.within a)
    (events : FireGroup (wsGemmLaunch cfg r) a s.toMachine (h :: tl) final vals) :
    WsInv cfg r A B init { final with pc := Function.update s.pc a (some (.ready (cont vals))) } := by
  let t : Config WsPC := { final with pc := Function.update s.pc a (some (.ready (cont vals))) }
  change WsInv cfg r A B init t
  have hst : step (wsGemmLaunch cfg r) s (.agent a) t := step.fire atPC owned events
  have hcur' : WsCursorShape cfg r t := (wsBasicInv_step (wsBasicInv_of_wsInv inv) hst).cursor
  have ha : (∃ by_ bx, a = cfg.prodActor by_ bx) ∨ (∃ by_ bx, a = cfg.consActor by_ bx) := by
    by_contra h'; push Not at h'
    rw [inv.cursor.1 a (fun by_ bx => ⟨h'.1 by_ bx, h'.2 by_ bx⟩)] at atPC; cases atPC
  rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
  · -- Producer fire (4 cases)
    have hcur := inv.cursor.2.1 by_ bx; rw [atPC] at hcur
    obtain ⟨rfl, hcases⟩ := hcur
    obtain ⟨mem, pend, v, hfire, hfin, _⟩ := fireGroup_singleton events
    have ht_eq : t =
        { mem := mem
          history := s.history ++ [.issued (cfg.prodActor by_ bx) h]
          pending := pend
          pc := Function.update s.pc (cfg.prodActor by_ bx) (some (.ready (cont vals))) } := by
      simp [t, hfin]
    have hdelivA_eq : ∀ by' bx' sl, tmaADeliv cfg t by' bx' sl = tmaADeliv cfg s by' bx' sl := fun _ _ _ => by
      rw [ht_eq]; simp [tmaADeliv, List.countP_append, isDelivA]
    have hdelivB_eq : ∀ by' bx' sl, tmaBDeliv cfg t by' bx' sl = tmaBDeliv cfg s by' bx' sl := fun _ _ _ => by
      rw [ht_eq]; simp [tmaBDeliv, List.countP_append, isDelivB]
    have hconsArr_eq : ∀ by' bx' sl,
        t.history.countP (isConsArr cfg r by' bx' sl) = s.history.countP (isConsArr cfg r by' bx' sl) := fun _ _ _ => by
      rw [ht_eq]; simp [List.countP_append, isConsArr_prod]
    have hc_unch : ∀ by' bx', t.pc (cfg.consActor by' bx') = s.pc (cfg.consActor by' bx') := fun by' bx' => by
      rw [ht_eq]; exact Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm _ s.pc
    have hcIter_eq : ∀ by' bx', cIter cfg t by' bx' = cIter cfg s by' bx' := fun by' bx' => by
      simp [cIter, hc_unch]
    have hcWait_eq : ∀ by' bx', cPastWait cfg t by' bx' = cPastWait cfg s by' bx' := fun by' bx' => by
      simp [cPastWait, hc_unch]
    have hcGemm_eq : ∀ by' bx', cPastGemm cfg t by' bx' = cPastGemm cfg s by' bx' := fun by' bx' => by
      simp [cPastGemm, hc_unch]
    have hcClr_eq : ∀ by' bx', cCleared cfg t by' bx' = cCleared cfg s by' bx' := fun by' bx' => by
      simp [cCleared, hc_unch]
    have hcArr_eq : ∀ by' bx' sl, cArr cfg t by' bx' sl = cArr cfg s by' bx' sl := fun by' bx' sl => by
      unfold cArr; rw [hcIter_eq]
    have hcW_eq : ∀ by' bx' sl, cWait cfg t by' bx' sl = cWait cfg s by' bx' sl := fun by' bx' sl => by
      unfold cWait; rw [hcIter_eq, hcWait_eq]
    rcases hcases with ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩
    · -- Case 1a: prodEmptyWaitEmission
      have hev : cfg.prodEmptyWaitEmission r by_ bx ko =
          ⟨cfg.prodWaitThread by_ bx, .wait (.word (cfg.emptyBar by_ bx (cfg.slot ko))) .ge
            ((ko / cfg.stages) * cfg.emptyWeight) (.atomic .cta .acquire), .noValue⟩ := by
        cases h0 : cfg.prodEmptyWaitEmission r by_ bx ko
        have he := cfg.prodEmptyWaitEmission_event r by_ bx ko
        rw [h0] at he; dsimp at he
        have ha' : (cfg.prodEmptyWaitEmission r by_ bx ko).actor = cfg.prodWaitThread by_ bx := rfl
        have hd' : (cfg.prodEmptyWaitEmission r by_ bx ko).data = .noValue := rfl
        rw [h0] at ha' hd'; dsimp at ha' hd'; subst ha' hd' he; rfl
      rw [hev] at hfire
      obtain ⟨rfl, rfl, old, hread, hen⟩ := fire_wait_inv hfire
      rw [inv.emptyBarMem by_ bx (cfg.slot ko)] at hread
      simp [MemCell.readAs, MemCell.of] at hread
      subst hread
      have hle_cArr : ko / cfg.stages ≤ cArr cfg s by_ bx (cfg.slot ko) := by
        simpa [valEmpty, GemmConfig.emptyWeight] using hen
      have hpIter_eq : ∀ by' bx', pIter cfg t by' bx' = pIter cfg s by' bx' := fun by' bx' => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pIter, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pIter, Function.update_of_ne hne]
      have hpArr_eq : ∀ by' bx' sl, pArr cfg t by' bx' sl = pArr cfg s by' bx' sl := fun _ _ _ => by
        unfold pArr; rw [hpIter_eq]
      have htA_eq : ∀ by' bx' sl, tmaAIssued cfg t by' bx' sl = tmaAIssued cfg s by' bx' sl := fun by' bx' sl => by
        unfold tmaAIssued; rw [hpIter_eq]
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pPastIssueA, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pPastIssueA, Function.update_of_ne hne]
      have htB_eq : ∀ by' bx' sl, tmaBIssued cfg t by' bx' sl = tmaBIssued cfg s by' bx' sl := fun by' bx' sl => by
        unfold tmaBIssued; rw [hpIter_eq]
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pPastIssueB, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pPastIssueB, Function.update_of_ne hne]
      have hmem_eq : t.mem = s.mem := by rw [ht_eq]
      have hpend_eq : t.pending = s.pending := by rw [ht_eq]
      refine {
        cursor := hcur'
        histShape := fun x hx => by
          rw [ht_eq] at hx; rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact inv.histShape x hx
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inl rfl⟩))))))
        fullBarMem := fun by' bx' sl => by
          rw [hmem_eq]; unfold valFull; rw [hpArr_eq, hdelivA_eq, hdelivB_eq]; exact inv.fullBarMem by' bx' sl
        emptyBarMem := fun by' bx' sl => by
          rw [hmem_eq]; unfold valEmpty; rw [hcArr_eq]; exact inv.emptyBarMem by' bx' sl
        pendACount := fun by' bx' sl => by rw [hdelivA_eq, hpend_eq, htA_eq]; exact inv.pendACount by' bx' sl
        pendBCount := fun by' bx' sl => by rw [hdelivB_eq, hpend_eq, htB_eq]; exact inv.pendBCount by' bx' sl
        cArr_le_pArr := fun by' bx' sl => by rw [hcArr_eq, hpArr_eq]; exact inv.cArr_le_pArr by' bx' sl
        cArr_le_delivA := fun by' bx' sl => by rw [hcArr_eq, hdelivA_eq]; exact inv.cArr_le_delivA by' bx' sl
        cArr_le_delivB := fun by' bx' sl => by rw [hcArr_eq, hdelivB_eq]; exact inv.cArr_le_delivB by' bx' sl
        pWait_le_cArr := fun by' bx' sl => by
          rw [hcArr_eq]
          by_cases heq : by' = by_ ∧ bx' = bx
          · obtain ⟨rfl, rfl⟩ := heq
            unfold pWait; rw [ht_eq]; simp only [pIter, pPastWait, Function.update_self]
            by_cases hsl : cfg.slot ko = sl
            · subst hsl; simp [uses_slot ko (cfg.slot ko) rfl]; omega
            · rw [if_neg (by simp [hsl]), Nat.add_zero]
              have h1 := inv.pWait_le_cArr by' bx' sl
              unfold pWait at h1; simp only [pIter, atPC] at h1; omega
          · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
              have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
            have : pWait cfg t by' bx' sl = pWait cfg s by' bx' sl := by
              rw [ht_eq]; simp [pWait, pIter, pPastWait, Function.update_of_ne hne]
            rw [this]; exact inv.pWait_le_cArr by' bx' sl
        cWait_le_pArr := fun by' bx' sl => by rw [hcW_eq, hpArr_eq]; exact inv.cWait_le_pArr by' bx' sl
        cWait_le_delivA := fun by' bx' sl => by rw [hcW_eq, hdelivA_eq]; exact inv.cWait_le_delivA by' bx' sl
        cWait_le_delivB := fun by' bx' sl => by rw [hcW_eq, hdelivB_eq]; exact inv.cWait_le_delivB by' bx' sl
        pendValid := fun o ho => by
          rw [hpend_eq] at ho
          obtain ⟨by', bx', ko', hlt', hown, hval, hstlt, htr⟩ := inv.pendValid o ho
          refine ⟨by', bx', ko', hlt', hown, hval, by rw [ht_eq]; simp; omega, ?_⟩
          rcases htr with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
          · exact Or.inl ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htA_eq]; exact h3⟩
          · exact Or.inr ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htB_eq]; exact h3⟩
        a_const := by rw [hmem_eq]; exact inv.a_const
        b_const := by rw [hmem_eq]; exact inv.b_const
        frame := by rw [hmem_eq]; exact inv.frame
        aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
          rw [hmem_eq]; rw [hdelivA_eq] at hpos ⊢; rw [hpend_eq] at hp0
          exact inv.aSharedVal by' bx' sl hpos hp0 m hm k hk
        bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
          rw [hmem_eq]; rw [hdelivB_eq] at hpos ⊢; rw [hpend_eq] at hp0
          exact inv.bSharedVal by' bx' sl hpos hp0 k hk n hn
        cLocalVal := fun by' bx' hclr m hm n hn => by
          rw [hmem_eq]; rw [hcClr_eq] at hclr
          have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
            unfold cGemmDone; rw [hcIter_eq, hcGemm_eq]
          rw [hgd]; exact inv.cLocalVal by' bx' hclr m hm n hn
        cGlobalDone := fun by' bx' hdone m hm n hn => by
          rw [hmem_eq]; rw [hc_unch] at hdone; exact inv.cGlobalDone by' bx' hdone m hm n hn
        consArrCount := fun by' bx' sl => by rw [hconsArr_eq, hcArr_eq]; exact inv.consArrCount by' bx' sl
        delivAValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivAValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivBValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivBValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivAUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivAUnique i j by' bx' ko' st₁ st₂ hi hj
        delivBUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivBUnique i j by' bx' ko' st₁ st₂ hi hj
        delivA_not_pend := fun i by' bx' ko' st hi => by
          rw [hpend_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_not_pend i by' bx' ko' st hi; cases hEq]
        delivB_not_pend := fun i by' bx' ko' st hi => by
          rw [hpend_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_not_pend i by' bx' ko' st hi; cases hEq]
        initAfterProdWait := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢
          rcases hi with hi | hi <;> (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩)
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inl hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with _ hem
            have := congrArg Emission.event hem
            rw [cfg.prodEmptyWaitEmission_event, cfg.prodTmaAEmission_event] at this; cases this
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inr hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with _ hem
            have := congrArg Emission.event hem
            rw [cfg.prodEmptyWaitEmission_event, cfg.prodTmaBEmission_event] at this; cases this
        prodWaitDone := fun by' bx' hp => by
          by_cases heq : by' = by_ ∧ bx' = bx
          · obtain ⟨rfl, rfl⟩ := heq
            refine ⟨s.history.length, by rw [ht_eq]; simp, ?_⟩
            rw [ht_eq]; simp [pIter]
          · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
              have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
            have hp' : pPastWait cfg s by' bx' = Bool.true := by
              rw [ht_eq] at hp; simpa [pPastWait, Function.update_of_ne hne] using hp
            obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by' bx' hp'
            rw [hpIter_eq]
            exact ⟨pw, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hpw]; exact hg⟩
        prodWaitConsArrCount := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨rfl, hEq⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
            exact inv.prodWaitConsArrCount i by' bx' ko' hi
          · injection hEq with ha_eq hem
            have ⟨rfl, rfl⟩ := group_cta_inj ha_eq
            have hev' := congrArg Emission.event hem
            rw [cfg.prodEmptyWaitEmission_event, cfg.prodEmptyWaitEmission_event] at hev'
            unfold GemmConfig.prodEmptyWaitEvent at hev'
            injection hev' with hcnt _ hthr _
            injection hcnt with hbar
            have ⟨_, _, hsl⟩ := cfg.emptyBar_inj hbar
            have hdiv : ko / cfg.stages = ko' / cfg.stages := by
              simpa [GemmConfig.emptyWeight] using hthr
            rw [take_snoc_of_le (Nat.le_refl _), List.take_length, inv.consArrCount, ← hsl, ← hdiv]
            exact hle_cArr
        consWaitAfterDeliv := fun i by' bx' ko' hi e he => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · obtain ⟨⟨dA, stA, h1, h2⟩, ⟨dB, stB, h3, h4⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko' hi e he
            exact ⟨⟨dA, stA, h1, by rw [getElem?_snoc_lt (Nat.lt_trans h1 hlti)]; exact h2⟩,
                   ⟨dB, stB, h3, by rw [getElem?_snoc_lt (Nat.lt_trans h3 hlti)]; exact h4⟩⟩
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq
        consWaitDone := fun by' bx' hc => by
          rw [hcWait_eq] at hc; rw [hcIter_eq]
          obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' hc
          exact ⟨w, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hw]; exact hg⟩
        gemmAfterConsWait := fun i by' bx' sl hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          obtain ⟨w, hw, hg⟩ := inv.gemmAfterConsWait i by' bx' sl hi
          exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
        consArrAfterConsWait := fun i by' bx' sl x hi his => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
            obtain ⟨w, hw, hg⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
            exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
          · simp [isConsArr_prod] at his
        gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
          rw [ht_eq] at hi hca hcnt; dsimp at hi hca hcnt
          rw [getElem?_snoc_iff] at hi hca
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hca with ⟨hltca, hca⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti), take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
            exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
          · simp [isConsArr_prod] at his
        delivA_present := fun by' bx' sl e he => by
          rw [hdelivA_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivA_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivB_present := fun by' bx' sl e he => by
          rw [hdelivB_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivB_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivA_lt := fun i by' bx' ko' st hi => by
          rw [hdelivA_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_lt i by' bx' ko' st hi; cases hEq]
        delivB_lt := fun i by' bx' ko' st hi => by
          rw [hdelivB_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_lt i by' bx' ko' st hi; cases hEq]
        noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
          rw [hcArr_eq]; rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          rw [hcGemm_eq, hcIter_eq] at hcond
          exact inv.noGemmAtCurrentEpoch by' bx' sl hcond i hi
      }
    · -- Case 1b: prodTmaAEmission
      have hev : cfg.prodTmaAEmission r by_ bx ko =
          ⟨cfg.prodActor by_ bx, .initiate (cfg.tmaATransfer by_ bx ko), .noValue⟩ := by
        cases h0 : cfg.prodTmaAEmission r by_ bx ko
        have he := cfg.prodTmaAEmission_event r by_ bx ko
        have ha' : (cfg.prodTmaAEmission r by_ bx ko).actor = cfg.prodActor by_ bx := rfl
        have hd' : (cfg.prodTmaAEmission r by_ bx ko).data = .noValue := rfl
        rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
      rw [hev] at hfire
      obtain ⟨rfl, rfl⟩ := fire_initiate_inv (by rfl) hfire
      have hpIter_eq : ∀ by' bx', pIter cfg t by' bx' = pIter cfg s by' bx' := fun by' bx' => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pIter, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pIter, Function.update_of_ne hne]
      have hpWait_eq : ∀ by' bx', pPastWait cfg t by' bx' = pPastWait cfg s by' bx' := fun by' bx' => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pPastWait, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pPastWait, Function.update_of_ne hne]
      have hpArr_eq : ∀ by' bx' sl, pArr cfg t by' bx' sl = pArr cfg s by' bx' sl := fun _ _ _ => by
        unfold pArr; rw [hpIter_eq]
      have hpW_eq : ∀ by' bx' sl, pWait cfg t by' bx' sl = pWait cfg s by' bx' sl := fun _ _ _ => by
        unfold pWait; rw [hpIter_eq, hpWait_eq]
      have htB_eq : ∀ by' bx' sl, tmaBIssued cfg t by' bx' sl = tmaBIssued cfg s by' bx' sl := fun by' bx' sl => by
        unfold tmaBIssued; rw [hpIter_eq]
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pPastIssueB, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pPastIssueB, Function.update_of_ne hne]
      have htA_eq : ∀ by' bx' sl, tmaAIssued cfg t by' bx' sl =
          tmaAIssued cfg s by' bx' sl + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold tmaAIssued; rw [ht_eq]; simp only [pIter, pPastIssueA, Function.update_self, atPC]
          by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          have : ¬ (by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl) := fun h => heq ⟨h.1, h.2.1⟩
          rw [if_neg this, Nat.add_zero]
          unfold tmaAIssued; rw [ht_eq]; simp [pIter, pPastIssueA, Function.update_of_ne hne]
      have hpendA_eq : ∀ by' bx' sl, t.pending.countP (isPendA cfg by' bx' sl) =
          s.pending.countP (isPendA cfg by' bx' sl) + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
        rw [ht_eq]; dsimp; rw [List.countP_cons, isPendA_tmaA]
        by_cases h' : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl <;> simp [h']
      have hpendB_eq : ∀ by' bx' sl, t.pending.countP (isPendB cfg by' bx' sl) =
          s.pending.countP (isPendB cfg by' bx' sl) := fun by' bx' sl => by
        rw [ht_eq]; dsimp; rw [List.countP_cons, isPendB_tmaA]; simp
      have hmem_eq : t.mem = s.mem := by rw [ht_eq]
      have hAI_old : tmaAIssued cfg s by_ bx (cfg.slot ko) = ko / cfg.stages := by
        unfold tmaAIssued; simp [pIter, pPastIssueA, atPC, uses_slot ko (cfg.slot ko) rfl]
      have hdelivA_le_ko : tmaADeliv cfg s by_ bx (cfg.slot ko) ≤ ko / cfg.stages := by
        have := inv.pendACount by_ bx (cfg.slot ko); omega
      refine {
        cursor := hcur'
        histShape := fun x hx => by
          rw [ht_eq] at hx; rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact inv.histShape x hx
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inr (Or.inl rfl)⟩))))))
        fullBarMem := fun by' bx' sl => by
          rw [hmem_eq]; unfold valFull; rw [hpArr_eq, hdelivA_eq, hdelivB_eq]; exact inv.fullBarMem by' bx' sl
        emptyBarMem := fun by' bx' sl => by
          rw [hmem_eq]; unfold valEmpty; rw [hcArr_eq]; exact inv.emptyBarMem by' bx' sl
        pendACount := fun by' bx' sl => by
          rw [hdelivA_eq, hpendA_eq, htA_eq]; have := inv.pendACount by' bx' sl; omega
        pendBCount := fun by' bx' sl => by
          rw [hdelivB_eq, hpendB_eq, htB_eq]; exact inv.pendBCount by' bx' sl
        cArr_le_pArr := fun by' bx' sl => by rw [hcArr_eq, hpArr_eq]; exact inv.cArr_le_pArr by' bx' sl
        cArr_le_delivA := fun by' bx' sl => by rw [hcArr_eq, hdelivA_eq]; exact inv.cArr_le_delivA by' bx' sl
        cArr_le_delivB := fun by' bx' sl => by rw [hcArr_eq, hdelivB_eq]; exact inv.cArr_le_delivB by' bx' sl
        pWait_le_cArr := fun by' bx' sl => by rw [hpW_eq, hcArr_eq]; exact inv.pWait_le_cArr by' bx' sl
        cWait_le_pArr := fun by' bx' sl => by rw [hcW_eq, hpArr_eq]; exact inv.cWait_le_pArr by' bx' sl
        cWait_le_delivA := fun by' bx' sl => by rw [hcW_eq, hdelivA_eq]; exact inv.cWait_le_delivA by' bx' sl
        cWait_le_delivB := fun by' bx' sl => by rw [hcW_eq, hdelivB_eq]; exact inv.cWait_le_delivB by' bx' sl
        pendValid := fun o ho => by
          rw [ht_eq] at ho; dsimp at ho; rcases List.mem_cons.1 ho with rfl | ho'
          · refine ⟨by_, bx, ko, hlt, rfl, rfl, by rw [ht_eq]; simp, Or.inl ⟨rfl, ?_, ?_⟩⟩
            · rw [ht_eq]; simp
            · rw [htA_eq, if_pos ⟨rfl, rfl, rfl⟩, hAI_old]
          · obtain ⟨by', bx', ko', hlt', hown, hval, hstlt, htr⟩ := inv.pendValid o ho'
            refine ⟨by', bx', ko', hlt', hown, hval, by rw [ht_eq]; simp; omega, ?_⟩
            rcases htr with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
            · left
              refine ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, ?_⟩
              -- Show (by', bx', slot ko') ≠ (by_, bx, slot ko) because pendA of (by_, bx, slot ko) was 0!
              by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = cfg.slot ko'
              · exfalso
                obtain ⟨rfl, rfl, hsl⟩ := hs
                have hpos : 0 < s.pending.countP (isPendA cfg by' bx' (cfg.slot ko)) := by
                  rw [List.countP_pos_iff]
                  exact ⟨o, ho', by cases o; dsimp at hown h1; subst hown h1; rw [isPendA_tmaA]; simp [hsl]⟩
                have hpW := inv.pWait_le_cArr by' bx' (cfg.slot ko)
                have hcA := inv.cArr_le_delivA by' bx' (cfg.slot ko)
                have hpa := inv.pendACount by' bx' (cfg.slot ko)
                have hpW_val : pWait cfg s by' bx' (cfg.slot ko) = ko / cfg.stages + 1 := by
                  unfold pWait; simp [pIter, pPastWait, atPC, uses_slot ko (cfg.slot ko) rfl]
                omega
              · rw [htA_eq, if_neg hs, Nat.add_zero]; exact h3
            · exact Or.inr ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htB_eq]; exact h3⟩
        a_const := by rw [hmem_eq]; exact inv.a_const
        b_const := by rw [hmem_eq]; exact inv.b_const
        frame := by rw [hmem_eq]; exact inv.frame
        aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
          rw [hmem_eq]; rw [hdelivA_eq] at hpos ⊢; rw [hpendA_eq] at hp0
          exact inv.aSharedVal by' bx' sl hpos (by omega) m hm k hk
        bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
          rw [hmem_eq]; rw [hdelivB_eq] at hpos ⊢; rw [hpendB_eq] at hp0
          exact inv.bSharedVal by' bx' sl hpos hp0 k hk n hn
        cLocalVal := fun by' bx' hclr m hm n hn => by
          rw [hmem_eq]; rw [hcClr_eq] at hclr
          have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
            unfold cGemmDone; rw [hcIter_eq, hcGemm_eq]
          rw [hgd]; exact inv.cLocalVal by' bx' hclr m hm n hn
        cGlobalDone := fun by' bx' hdone m hm n hn => by
          rw [hmem_eq]; rw [hc_unch] at hdone; exact inv.cGlobalDone by' bx' hdone m hm n hn
        consArrCount := fun by' bx' sl => by rw [hconsArr_eq, hcArr_eq]; exact inv.consArrCount by' bx' sl
        delivAValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivAValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivBValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivBValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivAUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivAUnique i j by' bx' ko' st₁ st₂ hi hj
        delivBUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivBUnique i j by' bx' ko' st₁ st₂ hi hj
        delivA_not_pend := fun i by' bx' ko' st hi o ho hown => by
          rw [ht_eq] at hi ho; dsimp at hi ho; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases List.mem_cons.1 ho with rfl | ho'
          · intro htr
            obtain ⟨rfl, rfl, rfl⟩ := tmaATransfer_inj htr
            have := inv.delivA_lt i by_ bx ko st hi; omega
          · exact inv.delivA_not_pend i by' bx' ko' st hi o ho' hown
        delivB_not_pend := fun i by' bx' ko' st hi o ho hown => by
          rw [ht_eq] at hi ho; dsimp at hi ho; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases List.mem_cons.1 ho with rfl | ho'
          · exact tmaATransfer_ne_tmaBTransfer
          · exact inv.delivB_not_pend i by' bx' ko' st hi o ho' hown
        initAfterProdWait := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢
          rcases hi with hi | hi <;> (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlti, hi⟩ | ⟨rfl, hEq⟩)
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inl hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · injection hEq with ha_eq hem
            have ⟨rfl, rfl⟩ := group_cta_inj ha_eq
            have hev' := congrArg Emission.event hem
            rw [cfg.prodTmaAEmission_event, cfg.prodTmaAEmission_event] at hev'
            injection hev' with htr
            have ⟨_, _, hko⟩ := tmaATransfer_inj htr; subst hko
            obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by_ bx (by simp [pPastWait, atPC])
            simp only [pIter, atPC] at hg
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt hpw]; exact hg⟩
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inr hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with _ hem
            have hev' := congrArg Emission.event hem
            rw [cfg.prodTmaAEmission_event, cfg.prodTmaBEmission_event] at hev'
            injection hev' with htr; exact tmaATransfer_ne_tmaBTransfer htr
        prodWaitDone := fun by' bx' hp => by
          rw [hpWait_eq] at hp; rw [hpIter_eq]
          obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by' bx' hp
          exact ⟨pw, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hpw]; exact hg⟩
        prodWaitConsArrCount := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]; exact inv.prodWaitConsArrCount i by' bx' ko' hi
          · exfalso; injection hEq with _ hem
            have := congrArg Emission.event hem
            rw [cfg.prodTmaAEmission_event, cfg.prodEmptyWaitEmission_event] at this; cases this
        consWaitAfterDeliv := fun i by' bx' ko' hi e he => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · obtain ⟨⟨dA, stA, h1, h2⟩, ⟨dB, stB, h3, h4⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko' hi e he
            exact ⟨⟨dA, stA, h1, by rw [getElem?_snoc_lt (Nat.lt_trans h1 hlti)]; exact h2⟩,
                   ⟨dB, stB, h3, by rw [getElem?_snoc_lt (Nat.lt_trans h3 hlti)]; exact h4⟩⟩
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq
        consWaitDone := fun by' bx' hc => by
          rw [hcWait_eq] at hc; rw [hcIter_eq]
          obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' hc
          exact ⟨w, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hw]; exact hg⟩
        gemmAfterConsWait := fun i by' bx' sl hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          obtain ⟨w, hw, hg⟩ := inv.gemmAfterConsWait i by' bx' sl hi
          exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
        consArrAfterConsWait := fun i by' bx' sl x hi his => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
            obtain ⟨w, hw, hg⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
            exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
          · simp [isConsArr_prod] at his
        gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
          rw [ht_eq] at hi hca hcnt; dsimp at hi hca hcnt
          rw [getElem?_snoc_iff] at hi hca
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hca with ⟨hltca, hca⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti), take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
            exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
          · simp [isConsArr_prod] at his
        delivA_present := fun by' bx' sl e he => by
          rw [hdelivA_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivA_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivB_present := fun by' bx' sl e he => by
          rw [hdelivB_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivB_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivA_lt := fun i by' bx' ko' st hi => by
          rw [hdelivA_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_lt i by' bx' ko' st hi; cases hEq]
        delivB_lt := fun i by' bx' ko' st hi => by
          rw [hdelivB_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_lt i by' bx' ko' st hi; cases hEq]
        noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
          rw [hcArr_eq]; rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          rw [hcGemm_eq, hcIter_eq] at hcond
          exact inv.noGemmAtCurrentEpoch by' bx' sl hcond i hi
      }
    · -- Case 1c: prodTmaBEmission (symmetric to 1b)
      have hev : cfg.prodTmaBEmission r by_ bx ko =
          ⟨cfg.prodActor by_ bx, .initiate (cfg.tmaBTransfer by_ bx ko), .noValue⟩ := by
        cases h0 : cfg.prodTmaBEmission r by_ bx ko
        have he := cfg.prodTmaBEmission_event r by_ bx ko
        have ha' : (cfg.prodTmaBEmission r by_ bx ko).actor = cfg.prodActor by_ bx := rfl
        have hd' : (cfg.prodTmaBEmission r by_ bx ko).data = .noValue := rfl
        rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
      rw [hev] at hfire
      obtain ⟨rfl, rfl⟩ := fire_initiate_inv (by rfl) hfire
      have hpIter_eq : ∀ by' bx', pIter cfg t by' bx' = pIter cfg s by' bx' := fun by' bx' => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pIter, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pIter, Function.update_of_ne hne]
      have hpWait_eq : ∀ by' bx', pPastWait cfg t by' bx' = pPastWait cfg s by' bx' := fun by' bx' => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pPastWait, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pPastWait, Function.update_of_ne hne]
      have hpArr_eq : ∀ by' bx' sl, pArr cfg t by' bx' sl = pArr cfg s by' bx' sl := fun _ _ _ => by
        unfold pArr; rw [hpIter_eq]
      have hpW_eq : ∀ by' bx' sl, pWait cfg t by' bx' sl = pWait cfg s by' bx' sl := fun _ _ _ => by
        unfold pWait; rw [hpIter_eq, hpWait_eq]
      have htA_eq : ∀ by' bx' sl, tmaAIssued cfg t by' bx' sl = tmaAIssued cfg s by' bx' sl := fun by' bx' sl => by
        unfold tmaAIssued; rw [hpIter_eq]
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [pPastIssueA, atPC]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [pPastIssueA, Function.update_of_ne hne]
      have htB_eq : ∀ by' bx' sl, tmaBIssued cfg t by' bx' sl =
          tmaBIssued cfg s by' bx' sl + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold tmaBIssued; rw [ht_eq]; simp only [pIter, pPastIssueB, Function.update_self, atPC]
          by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          have : ¬ (by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl) := fun h => heq ⟨h.1, h.2.1⟩
          rw [if_neg this, Nat.add_zero]
          unfold tmaBIssued; rw [ht_eq]; simp [pIter, pPastIssueB, Function.update_of_ne hne]
      have hpendA_eq : ∀ by' bx' sl, t.pending.countP (isPendA cfg by' bx' sl) =
          s.pending.countP (isPendA cfg by' bx' sl) := fun by' bx' sl => by
        rw [ht_eq]; dsimp; rw [List.countP_cons, isPendA_tmaB]; simp
      have hpendB_eq : ∀ by' bx' sl, t.pending.countP (isPendB cfg by' bx' sl) =
          s.pending.countP (isPendB cfg by' bx' sl) + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
        rw [ht_eq]; dsimp; rw [List.countP_cons, isPendB_tmaB]
        by_cases h' : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl <;> simp [h']
      have hmem_eq : t.mem = s.mem := by rw [ht_eq]
      have hBI_old : tmaBIssued cfg s by_ bx (cfg.slot ko) = ko / cfg.stages := by
        unfold tmaBIssued; simp [pIter, pPastIssueB, atPC, uses_slot ko (cfg.slot ko) rfl]
      have hdelivB_le_ko : tmaBDeliv cfg s by_ bx (cfg.slot ko) ≤ ko / cfg.stages := by
        have := inv.pendBCount by_ bx (cfg.slot ko); omega
      refine {
        cursor := hcur'
        histShape := fun x hx => by
          rw [ht_eq] at hx; rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact inv.histShape x hx
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inr (Or.inr (Or.inl rfl))⟩))))))
        fullBarMem := fun by' bx' sl => by
          rw [hmem_eq]; unfold valFull; rw [hpArr_eq, hdelivA_eq, hdelivB_eq]; exact inv.fullBarMem by' bx' sl
        emptyBarMem := fun by' bx' sl => by
          rw [hmem_eq]; unfold valEmpty; rw [hcArr_eq]; exact inv.emptyBarMem by' bx' sl
        pendACount := fun by' bx' sl => by
          rw [hdelivA_eq, hpendA_eq, htA_eq]; exact inv.pendACount by' bx' sl
        pendBCount := fun by' bx' sl => by
          rw [hdelivB_eq, hpendB_eq, htB_eq]; have := inv.pendBCount by' bx' sl; omega
        cArr_le_pArr := fun by' bx' sl => by rw [hcArr_eq, hpArr_eq]; exact inv.cArr_le_pArr by' bx' sl
        cArr_le_delivA := fun by' bx' sl => by rw [hcArr_eq, hdelivA_eq]; exact inv.cArr_le_delivA by' bx' sl
        cArr_le_delivB := fun by' bx' sl => by rw [hcArr_eq, hdelivB_eq]; exact inv.cArr_le_delivB by' bx' sl
        pWait_le_cArr := fun by' bx' sl => by rw [hpW_eq, hcArr_eq]; exact inv.pWait_le_cArr by' bx' sl
        cWait_le_pArr := fun by' bx' sl => by rw [hcW_eq, hpArr_eq]; exact inv.cWait_le_pArr by' bx' sl
        cWait_le_delivA := fun by' bx' sl => by rw [hcW_eq, hdelivA_eq]; exact inv.cWait_le_delivA by' bx' sl
        cWait_le_delivB := fun by' bx' sl => by rw [hcW_eq, hdelivB_eq]; exact inv.cWait_le_delivB by' bx' sl
        pendValid := fun o ho => by
          rw [ht_eq] at ho; dsimp at ho; rcases List.mem_cons.1 ho with rfl | ho'
          · refine ⟨by_, bx, ko, hlt, rfl, rfl, by rw [ht_eq]; simp, Or.inr ⟨rfl, ?_, ?_⟩⟩
            · rw [ht_eq]; simp
            · rw [htB_eq, if_pos ⟨rfl, rfl, rfl⟩, hBI_old]
          · obtain ⟨by', bx', ko', hlt', hown, hval, hstlt, htr⟩ := inv.pendValid o ho'
            refine ⟨by', bx', ko', hlt', hown, hval, by rw [ht_eq]; simp; omega, ?_⟩
            rcases htr with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
            · exact Or.inl ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htA_eq]; exact h3⟩
            · right
              refine ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, ?_⟩
              by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = cfg.slot ko'
              · exfalso
                obtain ⟨rfl, rfl, hsl⟩ := hs
                have hpos : 0 < s.pending.countP (isPendB cfg by' bx' (cfg.slot ko)) := by
                  rw [List.countP_pos_iff]
                  exact ⟨o, ho', by cases o; dsimp at hown h1; subst hown h1; rw [isPendB_tmaB]; simp [hsl]⟩
                have hpW := inv.pWait_le_cArr by' bx' (cfg.slot ko)
                have hcB := inv.cArr_le_delivB by' bx' (cfg.slot ko)
                have hpb := inv.pendBCount by' bx' (cfg.slot ko)
                have hpW_val : pWait cfg s by' bx' (cfg.slot ko) = ko / cfg.stages + 1 := by
                  unfold pWait; simp [pIter, pPastWait, atPC, uses_slot ko (cfg.slot ko) rfl]
                omega
              · rw [htB_eq, if_neg hs, Nat.add_zero]; exact h3
        a_const := by rw [hmem_eq]; exact inv.a_const
        b_const := by rw [hmem_eq]; exact inv.b_const
        frame := by rw [hmem_eq]; exact inv.frame
        aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
          rw [hmem_eq]; rw [hdelivA_eq] at hpos ⊢; rw [hpendA_eq] at hp0
          exact inv.aSharedVal by' bx' sl hpos hp0 m hm k hk
        bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
          rw [hmem_eq]; rw [hdelivB_eq] at hpos ⊢; rw [hpendB_eq] at hp0
          exact inv.bSharedVal by' bx' sl hpos (by omega) k hk n hn
        cLocalVal := fun by' bx' hclr m hm n hn => by
          rw [hmem_eq]; rw [hcClr_eq] at hclr
          have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
            unfold cGemmDone; rw [hcIter_eq, hcGemm_eq]
          rw [hgd]; exact inv.cLocalVal by' bx' hclr m hm n hn
        cGlobalDone := fun by' bx' hdone m hm n hn => by
          rw [hmem_eq]; rw [hc_unch] at hdone; exact inv.cGlobalDone by' bx' hdone m hm n hn
        consArrCount := fun by' bx' sl => by rw [hconsArr_eq, hcArr_eq]; exact inv.consArrCount by' bx' sl
        delivAValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivAValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivBValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivBValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivAUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivAUnique i j by' bx' ko' st₁ st₂ hi hj
        delivBUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivBUnique i j by' bx' ko' st₁ st₂ hi hj
        delivA_not_pend := fun i by' bx' ko' st hi o ho hown => by
          rw [ht_eq] at hi ho; dsimp at hi ho; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases List.mem_cons.1 ho with rfl | ho'
          · exact tmaATransfer_ne_tmaBTransfer.symm
          · exact inv.delivA_not_pend i by' bx' ko' st hi o ho' hown
        delivB_not_pend := fun i by' bx' ko' st hi o ho hown => by
          rw [ht_eq] at hi ho; dsimp at hi ho; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases List.mem_cons.1 ho with rfl | ho'
          · intro htr
            obtain ⟨rfl, rfl, rfl⟩ := tmaBTransfer_inj htr
            have := inv.delivB_lt i by_ bx ko st hi; omega
          · exact inv.delivB_not_pend i by' bx' ko' st hi o ho' hown
        initAfterProdWait := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢
          rcases hi with hi | hi <;> (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlti, hi⟩ | ⟨rfl, hEq⟩)
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inl hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with _ hem
            have hev' := congrArg Emission.event hem
            rw [cfg.prodTmaBEmission_event, cfg.prodTmaAEmission_event] at hev'
            injection hev' with htr; exact tmaATransfer_ne_tmaBTransfer.symm htr
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inr hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · injection hEq with ha_eq hem
            have ⟨rfl, rfl⟩ := group_cta_inj ha_eq
            have hev' := congrArg Emission.event hem
            rw [cfg.prodTmaBEmission_event, cfg.prodTmaBEmission_event] at hev'
            injection hev' with htr
            have ⟨_, _, hko⟩ := tmaBTransfer_inj htr; subst hko
            obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by_ bx (by simp [pPastWait, atPC])
            simp only [pIter, atPC] at hg
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt hpw]; exact hg⟩
        prodWaitDone := fun by' bx' hp => by
          rw [hpWait_eq] at hp; rw [hpIter_eq]
          obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by' bx' hp
          exact ⟨pw, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hpw]; exact hg⟩
        prodWaitConsArrCount := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]; exact inv.prodWaitConsArrCount i by' bx' ko' hi
          · exfalso; injection hEq with _ hem
            have := congrArg Emission.event hem
            rw [cfg.prodTmaBEmission_event, cfg.prodEmptyWaitEmission_event] at this; cases this
        consWaitAfterDeliv := fun i by' bx' ko' hi e he => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · obtain ⟨⟨dA, stA, h1, h2⟩, ⟨dB, stB, h3, h4⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko' hi e he
            exact ⟨⟨dA, stA, h1, by rw [getElem?_snoc_lt (Nat.lt_trans h1 hlti)]; exact h2⟩,
                   ⟨dB, stB, h3, by rw [getElem?_snoc_lt (Nat.lt_trans h3 hlti)]; exact h4⟩⟩
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq
        consWaitDone := fun by' bx' hc => by
          rw [hcWait_eq] at hc; rw [hcIter_eq]
          obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' hc
          exact ⟨w, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hw]; exact hg⟩
        gemmAfterConsWait := fun i by' bx' sl hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          obtain ⟨w, hw, hg⟩ := inv.gemmAfterConsWait i by' bx' sl hi
          exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
        consArrAfterConsWait := fun i by' bx' sl x hi his => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
            obtain ⟨w, hw, hg⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
            exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
          · simp [isConsArr_prod] at his
        gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
          rw [ht_eq] at hi hca hcnt; dsimp at hi hca hcnt
          rw [getElem?_snoc_iff] at hi hca
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hca with ⟨hltca, hca⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti), take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
            exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
          · simp [isConsArr_prod] at his
        delivA_present := fun by' bx' sl e he => by
          rw [hdelivA_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivA_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivB_present := fun by' bx' sl e he => by
          rw [hdelivB_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivB_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivA_lt := fun i by' bx' ko' st hi => by
          rw [hdelivA_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_lt i by' bx' ko' st hi; cases hEq]
        delivB_lt := fun i by' bx' ko' st hi => by
          rw [hdelivB_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_lt i by' bx' ko' st hi; cases hEq]
        noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
          rw [hcArr_eq]; rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          rw [hcGemm_eq, hcIter_eq] at hcond
          exact inv.noGemmAtCurrentEpoch by' bx' sl hcond i hi
      }
    · -- Case 1d: prodFullArriveEmission
      have hev : cfg.prodFullArriveEmission r by_ bx ko =
          ⟨cfg.prodWaitThread by_ bx, .bump ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
        cases h0 : cfg.prodFullArriveEmission r by_ bx ko
        have he := cfg.prodFullArriveEmission_event r by_ bx ko
        have ha' : (cfg.prodFullArriveEmission r by_ bx ko).actor = cfg.prodWaitThread by_ bx := rfl
        have hd' : (cfg.prodFullArriveEmission r by_ bx ko).data = .noValue := rfl
        rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
      rw [hev] at hfire
      obtain ⟨rfl, old, hread, rfl⟩ := fire_bump_inv hfire
      rw [inv.fullBarMem by_ bx (cfg.slot ko)] at hread
      simp [MemCell.readAs, MemCell.of] at hread
      subst hread
      have hpend_eq : t.pending = s.pending := by rw [ht_eq]
      have hpArr_eq : ∀ by' bx' sl, pArr cfg t by' bx' sl =
          pArr cfg s by' bx' sl + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold pArr; rw [ht_eq]; simp only [pIter, Function.update_self, atPC, Nat.add_sub_cancel]
          rw [uses_succ_eq ko sl]; by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          have : ¬ (by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl) := fun h => heq ⟨h.1, h.2.1⟩
          rw [if_neg this, Nat.add_zero]
          unfold pArr; rw [ht_eq]; simp [pIter, Function.update_of_ne hne]
      have hpW_eq : ∀ by' bx' sl, pWait cfg t by' bx' sl = pWait cfg s by' bx' sl := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold pWait; rw [ht_eq]; simp only [pIter, pPastWait, Function.update_self, atPC, Nat.add_sub_cancel]
          rw [uses_succ_eq ko sl]; by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          unfold pWait; rw [ht_eq]; simp [pIter, pPastWait, Function.update_of_ne hne]
      have htA_eq : ∀ by' bx' sl, tmaAIssued cfg t by' bx' sl = tmaAIssued cfg s by' bx' sl := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold tmaAIssued; rw [ht_eq]; simp only [pIter, pPastIssueA, Function.update_self, atPC, Nat.add_sub_cancel]
          rw [uses_succ_eq ko sl]; by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          unfold tmaAIssued; rw [ht_eq]; simp [pIter, pPastIssueA, Function.update_of_ne hne]
      have htB_eq : ∀ by' bx' sl, tmaBIssued cfg t by' bx' sl = tmaBIssued cfg s by' bx' sl := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold tmaBIssued; rw [ht_eq]; simp only [pIter, pPastIssueB, Function.update_self, atPC, Nat.add_sub_cancel]
          rw [uses_succ_eq ko sl]; by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          unfold tmaBIssued; rw [ht_eq]; simp [pIter, pPastIssueB, Function.update_of_ne hne]
      have hmem_other : ∀ p, p ≠ cfg.fullBar by_ bx (cfg.slot ko) → t.mem.cell p = s.mem.cell p := fun p hp => by
        rw [ht_eq]; exact cfg.cells.read_other s.mem _ p _ hp
      refine {
        cursor := hcur'
        histShape := fun x hx => by
          rw [ht_eq] at hx; rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact inv.histShape x hx
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inr (Or.inr (Or.inr rfl))⟩))))))
        fullBarMem := fun by' bx' sl => by
          by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl
          · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
            have hcell : t.mem.cell (cfg.fullBar by' bx' (cfg.slot ko)) =
                .of .nat (valFull cfg s by' bx' (cfg.slot ko) + 1) := by
              rw [ht_eq]; dsimp; exact cfg.cells.read_same _ _ _
            rw [hcell]; congr 1
            unfold valFull; rw [hpArr_eq, if_pos ⟨rfl, rfl, rfl⟩, hdelivA_eq, hdelivB_eq]; ring
          · have hne : cfg.fullBar by' bx' sl ≠ cfg.fullBar by_ bx (cfg.slot ko) := fun h => by
              have ⟨h1, h2, h3⟩ := cfg.fullBar_inj h; exact hs ⟨h1, h2, h3.symm⟩
            rw [hmem_other _ hne, inv.fullBarMem by' bx' sl]
            congr 1; unfold valFull; rw [hpArr_eq, if_neg hs, hdelivA_eq, hdelivB_eq]; ring
        emptyBarMem := fun by' bx' sl => by
          rw [hmem_other _ (cfg.fullBar_ne_emptyBar by_ by' bx bx' (cfg.slot ko) sl).symm]
          unfold valEmpty; rw [hcArr_eq]; exact inv.emptyBarMem by' bx' sl
        pendACount := fun by' bx' sl => by rw [hdelivA_eq, hpend_eq, htA_eq]; exact inv.pendACount by' bx' sl
        pendBCount := fun by' bx' sl => by rw [hdelivB_eq, hpend_eq, htB_eq]; exact inv.pendBCount by' bx' sl
        cArr_le_pArr := fun by' bx' sl => by
          rw [hcArr_eq, hpArr_eq]; have := inv.cArr_le_pArr by' bx' sl; omega
        cArr_le_delivA := fun by' bx' sl => by rw [hcArr_eq, hdelivA_eq]; exact inv.cArr_le_delivA by' bx' sl
        cArr_le_delivB := fun by' bx' sl => by rw [hcArr_eq, hdelivB_eq]; exact inv.cArr_le_delivB by' bx' sl
        pWait_le_cArr := fun by' bx' sl => by rw [hpW_eq, hcArr_eq]; exact inv.pWait_le_cArr by' bx' sl
        cWait_le_pArr := fun by' bx' sl => by
          rw [hcW_eq, hpArr_eq]; have := inv.cWait_le_pArr by' bx' sl; omega
        cWait_le_delivA := fun by' bx' sl => by rw [hcW_eq, hdelivA_eq]; exact inv.cWait_le_delivA by' bx' sl
        cWait_le_delivB := fun by' bx' sl => by rw [hcW_eq, hdelivB_eq]; exact inv.cWait_le_delivB by' bx' sl
        pendValid := fun o ho => by
          rw [hpend_eq] at ho
          obtain ⟨by', bx', ko', hlt', hown, hval, hstlt, htr⟩ := inv.pendValid o ho
          refine ⟨by', bx', ko', hlt', hown, hval, by rw [ht_eq]; simp; omega, ?_⟩
          rcases htr with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
          · exact Or.inl ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htA_eq]; exact h3⟩
          · exact Or.inr ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htB_eq]; exact h3⟩
        a_const := fun i hi j hj => by
          rw [hmem_other _ (by intro h; cases h)]; exact inv.a_const i hi j hj
        b_const := fun i hi j hj => by
          rw [hmem_other _ (by intro h; cases h)]; exact inv.b_const i hi j hj
        frame := fun p hp => by
          rw [hmem_other p (fun h => hp (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, cfg.slot ko, Or.inl h⟩)))))]; exact inv.frame p hp
        aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
          rw [hmem_other _ (by intro h; have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.fullBar] at this)]
          rw [hdelivA_eq] at hpos ⊢; rw [hpend_eq] at hp0
          exact inv.aSharedVal by' bx' sl hpos hp0 m hm k hk
        bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
          rw [hmem_other _ (by intro h; have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.fullBar] at this)]
          rw [hdelivB_eq] at hpos ⊢; rw [hpend_eq] at hp0
          exact inv.bSharedVal by' bx' sl hpos hp0 k hk n hn
        cLocalVal := fun by' bx' hclr m hm n hn => by
          rw [hmem_other _ (by intro h; have := congrArg Addr.space h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.fullBar] at this)]
          rw [hcClr_eq] at hclr
          have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
            unfold cGemmDone; rw [hcIter_eq, hcGemm_eq]
          rw [hgd]; exact inv.cLocalVal by' bx' hclr m hm n hn
        cGlobalDone := fun by' bx' hdone m hm n hn => by
          rw [hmem_other _ (by intro h; cases h)]
          rw [hc_unch] at hdone; exact inv.cGlobalDone by' bx' hdone m hm n hn
        consArrCount := fun by' bx' sl => by rw [hconsArr_eq, hcArr_eq]; exact inv.consArrCount by' bx' sl
        delivAValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivAValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivBValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivBValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivAUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivAUnique i j by' bx' ko' st₁ st₂ hi hj
        delivBUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivBUnique i j by' bx' ko' st₁ st₂ hi hj
        delivA_not_pend := fun i by' bx' ko' st hi => by
          rw [hpend_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_not_pend i by' bx' ko' st hi; cases hEq]
        delivB_not_pend := fun i by' bx' ko' st hi => by
          rw [hpend_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_not_pend i by' bx' ko' st hi; cases hEq]
        initAfterProdWait := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢
          rcases hi with hi | hi <;> (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩)
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inl hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with _ hem; have := congrArg Emission.event hem
            rw [cfg.prodFullArriveEmission_event, cfg.prodTmaAEmission_event] at this; cases this
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inr hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with _ hem; have := congrArg Emission.event hem
            rw [cfg.prodFullArriveEmission_event, cfg.prodTmaBEmission_event] at this; cases this
        prodWaitDone := fun by' bx' hp => by
          by_cases heq : by' = by_ ∧ bx' = bx
          · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq] at hp; simp [pPastWait] at hp
          · have hne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
              have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
            have hp' : pPastWait cfg s by' bx' = Bool.true := by
              rw [ht_eq] at hp; simpa [pPastWait, Function.update_of_ne hne] using hp
            have hpi : pIter cfg t by' bx' = pIter cfg s by' bx' := by
              rw [ht_eq]; simp [pIter, Function.update_of_ne hne]
            rw [hpi]
            obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by' bx' hp'
            exact ⟨pw, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hpw]; exact hg⟩
        prodWaitConsArrCount := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]; exact inv.prodWaitConsArrCount i by' bx' ko' hi
          · exfalso; injection hEq with _ hem; have := congrArg Emission.event hem
            rw [cfg.prodFullArriveEmission_event, cfg.prodEmptyWaitEmission_event] at this; cases this
        consWaitAfterDeliv := fun i by' bx' ko' hi e he => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · obtain ⟨⟨dA, stA, h1, h2⟩, ⟨dB, stB, h3, h4⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko' hi e he
            exact ⟨⟨dA, stA, h1, by rw [getElem?_snoc_lt (Nat.lt_trans h1 hlti)]; exact h2⟩,
                   ⟨dB, stB, h3, by rw [getElem?_snoc_lt (Nat.lt_trans h3 hlti)]; exact h4⟩⟩
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq
        consWaitDone := fun by' bx' hc => by
          rw [hcWait_eq] at hc; rw [hcIter_eq]
          obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' hc
          exact ⟨w, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hw]; exact hg⟩
        gemmAfterConsWait := fun i by' bx' sl hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          obtain ⟨w, hw, hg⟩ := inv.gemmAfterConsWait i by' bx' sl hi
          exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
        consArrAfterConsWait := fun i by' bx' sl x hi his => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
            obtain ⟨w, hw, hg⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
            exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
          · simp [isConsArr_prod] at his
        gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
          rw [ht_eq] at hi hca hcnt; dsimp at hi hca hcnt
          rw [getElem?_snoc_iff] at hi hca
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hca with ⟨hltca, hca⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti), take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
            exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
          · simp [isConsArr_prod] at his
        delivA_present := fun by' bx' sl e he => by
          rw [hdelivA_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivA_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivB_present := fun by' bx' sl e he => by
          rw [hdelivB_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivB_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivA_lt := fun i by' bx' ko' st hi => by
          rw [hdelivA_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_lt i by' bx' ko' st hi; cases hEq]
        delivB_lt := fun i by' bx' ko' st hi => by
          rw [hdelivB_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_lt i by' bx' ko' st hi; cases hEq]
        noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
          rw [hcArr_eq]; rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          rw [hcGemm_eq, hcIter_eq] at hcond
          exact inv.noGemmAtCurrentEpoch by' bx' sl hcond i hi
      }
  · -- Consumer fire (2 cases)
    have hcur := inv.cursor.2.2 by_ bx; rw [atPC] at hcur
    obtain ⟨rfl, hcases⟩ := hcur
    obtain ⟨mem, pend, v, hfire, hfin, _⟩ := fireGroup_singleton events
    have ht_eq : t =
        { mem := mem
          history := s.history ++ [.issued (cfg.consActor by_ bx) h]
          pending := pend
          pc := Function.update s.pc (cfg.consActor by_ bx) (some (.ready (cont vals))) } := by
      simp [t, hfin]
    have hdelivA_eq : ∀ by' bx' sl, tmaADeliv cfg t by' bx' sl = tmaADeliv cfg s by' bx' sl := fun _ _ _ => by
      rw [ht_eq]; simp [tmaADeliv, List.countP_append, isDelivA]
    have hdelivB_eq : ∀ by' bx' sl, tmaBDeliv cfg t by' bx' sl = tmaBDeliv cfg s by' bx' sl := fun _ _ _ => by
      rw [ht_eq]; simp [tmaBDeliv, List.countP_append, isDelivB]
    have hp_unch : ∀ by' bx', t.pc (cfg.prodActor by' bx') = s.pc (cfg.prodActor by' bx') := fun by' bx' => by
      rw [ht_eq]; exact Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx) _ s.pc
    have hpIter_eq : ∀ by' bx', pIter cfg t by' bx' = pIter cfg s by' bx' := fun by' bx' => by simp [pIter, hp_unch]
    have hpWait_eq : ∀ by' bx', pPastWait cfg t by' bx' = pPastWait cfg s by' bx' := fun by' bx' => by simp [pPastWait, hp_unch]
    have hpIssA_eq : ∀ by' bx', pPastIssueA cfg t by' bx' = pPastIssueA cfg s by' bx' := fun by' bx' => by simp [pPastIssueA, hp_unch]
    have hpIssB_eq : ∀ by' bx', pPastIssueB cfg t by' bx' = pPastIssueB cfg s by' bx' := fun by' bx' => by simp [pPastIssueB, hp_unch]
    have hpArr_eq : ∀ by' bx' sl, pArr cfg t by' bx' sl = pArr cfg s by' bx' sl := fun _ _ _ => by unfold pArr; rw [hpIter_eq]
    have hpW_eq : ∀ by' bx' sl, pWait cfg t by' bx' sl = pWait cfg s by' bx' sl := fun _ _ _ => by unfold pWait; rw [hpIter_eq, hpWait_eq]
    have htA_eq : ∀ by' bx' sl, tmaAIssued cfg t by' bx' sl = tmaAIssued cfg s by' bx' sl := fun _ _ _ => by unfold tmaAIssued; rw [hpIter_eq, hpIssA_eq]
    have htB_eq : ∀ by' bx' sl, tmaBIssued cfg t by' bx' sl = tmaBIssued cfg s by' bx' sl := fun _ _ _ => by unfold tmaBIssued; rw [hpIter_eq, hpIssB_eq]
    rcases hcases with ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩
    · -- Case 2a: consFullWaitEmission
      have hev : cfg.consFullWaitEmission r by_ bx ko =
          ⟨cfg.consWaitThread by_ bx, .wait (.word (cfg.fullBar by_ bx (cfg.slot ko))) .ge
            ((ko / cfg.stages + 1) * cfg.fullWeight) (.atomic .cta .acquire), .noValue⟩ := by
        cases h0 : cfg.consFullWaitEmission r by_ bx ko
        have he := cfg.consFullWaitEmission_event r by_ bx ko
        have ha' : (cfg.consFullWaitEmission r by_ bx ko).actor = cfg.consWaitThread by_ bx := rfl
        have hd' : (cfg.consFullWaitEmission r by_ bx ko).data = .noValue := rfl
        rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
      rw [hev] at hfire
      obtain ⟨rfl, rfl, old, hread, hen⟩ := fire_wait_inv hfire
      rw [inv.fullBarMem by_ bx (cfg.slot ko)] at hread
      simp [MemCell.readAs, MemCell.of] at hread
      subst hread
      have hlock := fullWait_lockstep inv by_ bx ko (by simp [cIter, atPC]) hen
      have hconsArr_eq : ∀ by' bx' sl,
          t.history.countP (isConsArr cfg r by' bx' sl) = s.history.countP (isConsArr cfg r by' bx' sl) := fun _ _ _ => by
        rw [ht_eq]; simp [List.countP_append, isConsArr_consWait]
      have hcIter_eq : ∀ by' bx', cIter cfg t by' bx' = cIter cfg s by' bx' := fun by' bx' => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [cIter, atPC]
        · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [cIter, Function.update_of_ne hne]
      have hcArr_eq : ∀ by' bx' sl, cArr cfg t by' bx' sl = cArr cfg s by' bx' sl := fun _ _ _ => by
        unfold cArr; rw [hcIter_eq]
      have hcGemm_eq : ∀ by' bx', cPastGemm cfg t by' bx' = cPastGemm cfg s by' bx' := fun by' bx' => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [cPastGemm, atPC]
        · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [cPastGemm, Function.update_of_ne hne]
      have hcClr_eq : ∀ by' bx', cCleared cfg t by' bx' = cCleared cfg s by' bx' := fun by' bx' => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq]; simp [cCleared, atPC]
        · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          rw [ht_eq]; simp [cCleared, Function.update_of_ne hne]
      have hmem_eq : t.mem = s.mem := by rw [ht_eq]
      have hpend_eq : t.pending = s.pending := by rw [ht_eq]
      have hcW_eq : ∀ by' bx' sl, cWait cfg t by' bx' sl =
          cWait cfg s by' bx' sl + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold cWait; rw [ht_eq]; simp only [cIter, cPastWait, Function.update_self, atPC]
          by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          have : ¬ (by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl) := fun h => heq ⟨h.1, h.2.1⟩
          rw [if_neg this, Nat.add_zero]
          unfold cWait; rw [ht_eq]; simp [cIter, cPastWait, Function.update_of_ne hne]
      have hcW_old : cWait cfg s by_ bx (cfg.slot ko) = ko / cfg.stages := by
        unfold cWait; simp [cIter, cPastWait, atPC, uses_slot ko (cfg.slot ko) rfl]
      refine {
        cursor := hcur'
        histShape := fun x hx => by
          rw [ht_eq] at hx; rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact inv.histShape x hx
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inl rfl⟩)))))))
        fullBarMem := fun by' bx' sl => by
          rw [hmem_eq]; unfold valFull; rw [hpArr_eq, hdelivA_eq, hdelivB_eq]; exact inv.fullBarMem by' bx' sl
        emptyBarMem := fun by' bx' sl => by
          rw [hmem_eq]; unfold valEmpty; rw [hcArr_eq]; exact inv.emptyBarMem by' bx' sl
        pendACount := fun by' bx' sl => by rw [hdelivA_eq, hpend_eq, htA_eq]; exact inv.pendACount by' bx' sl
        pendBCount := fun by' bx' sl => by rw [hdelivB_eq, hpend_eq, htB_eq]; exact inv.pendBCount by' bx' sl
        cArr_le_pArr := fun by' bx' sl => by rw [hcArr_eq, hpArr_eq]; exact inv.cArr_le_pArr by' bx' sl
        cArr_le_delivA := fun by' bx' sl => by rw [hcArr_eq, hdelivA_eq]; exact inv.cArr_le_delivA by' bx' sl
        cArr_le_delivB := fun by' bx' sl => by rw [hcArr_eq, hdelivB_eq]; exact inv.cArr_le_delivB by' bx' sl
        pWait_le_cArr := fun by' bx' sl => by rw [hpW_eq, hcArr_eq]; exact inv.pWait_le_cArr by' bx' sl
        cWait_le_pArr := fun by' bx' sl => by
          rw [hcW_eq, hpArr_eq]
          split_ifs with hs
          · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl; omega
          · have := inv.cWait_le_pArr by' bx' sl; omega
        cWait_le_delivA := fun by' bx' sl => by
          rw [hcW_eq, hdelivA_eq]
          split_ifs with hs
          · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl; omega
          · have := inv.cWait_le_delivA by' bx' sl; omega
        cWait_le_delivB := fun by' bx' sl => by
          rw [hcW_eq, hdelivB_eq]
          split_ifs with hs
          · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl; omega
          · have := inv.cWait_le_delivB by' bx' sl; omega
        pendValid := fun o ho => by
          rw [hpend_eq] at ho
          obtain ⟨by', bx', ko', hlt', hown, hval, hstlt, htr⟩ := inv.pendValid o ho
          refine ⟨by', bx', ko', hlt', hown, hval, by rw [ht_eq]; simp; omega, ?_⟩
          rcases htr with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
          · exact Or.inl ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htA_eq]; exact h3⟩
          · exact Or.inr ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htB_eq]; exact h3⟩
        a_const := by rw [hmem_eq]; exact inv.a_const
        b_const := by rw [hmem_eq]; exact inv.b_const
        frame := by rw [hmem_eq]; exact inv.frame
        aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
          rw [hmem_eq]; rw [hdelivA_eq] at hpos ⊢; rw [hpend_eq] at hp0
          exact inv.aSharedVal by' bx' sl hpos hp0 m hm k hk
        bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
          rw [hmem_eq]; rw [hdelivB_eq] at hpos ⊢; rw [hpend_eq] at hp0
          exact inv.bSharedVal by' bx' sl hpos hp0 k hk n hn
        cLocalVal := fun by' bx' hclr m hm n hn => by
          rw [hmem_eq]; rw [hcClr_eq] at hclr
          have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
            unfold cGemmDone; rw [hcIter_eq, hcGemm_eq]
          rw [hgd]; exact inv.cLocalVal by' bx' hclr m hm n hn
        cGlobalDone := fun by' bx' hdone m hm n hn => by
          rw [hmem_eq]
          by_cases heq : by' = by_ ∧ bx' = bx
          · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq] at hdone; simp at hdone
          · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
              have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
            rw [ht_eq] at hdone; simp [Function.update_of_ne hne] at hdone
            exact inv.cGlobalDone by' bx' hdone m hm n hn
        consArrCount := fun by' bx' sl => by rw [hconsArr_eq, hcArr_eq]; exact inv.consArrCount by' bx' sl
        delivAValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivAValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivBValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivBValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivAUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivAUnique i j by' bx' ko' st₁ st₂ hi hj
        delivBUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivBUnique i j by' bx' ko' st₁ st₂ hi hj
        delivA_not_pend := fun i by' bx' ko' st hi => by
          rw [hpend_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_not_pend i by' bx' ko' st hi; cases hEq]
        delivB_not_pend := fun i by' bx' ko' st hi => by
          rw [hpend_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_not_pend i by' bx' ko' st hi; cases hEq]
        initAfterProdWait := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢
          rcases hi with hi | hi <;> (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩)
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inl hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq.symm
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inr hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq.symm
        prodWaitDone := fun by' bx' hp => by
          rw [hpWait_eq] at hp; rw [hpIter_eq]
          obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by' bx' hp
          exact ⟨pw, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hpw]; exact hg⟩
        prodWaitConsArrCount := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]; exact inv.prodWaitConsArrCount i by' bx' ko' hi
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq.symm
        consWaitAfterDeliv := fun i by' bx' ko' hi e he => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨rfl, hEq⟩
          · obtain ⟨⟨dA, stA, h1, h2⟩, ⟨dB, stB, h3, h4⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko' hi e he
            exact ⟨⟨dA, stA, h1, by rw [getElem?_snoc_lt (Nat.lt_trans h1 hlti)]; exact h2⟩,
                   ⟨dB, stB, h3, by rw [getElem?_snoc_lt (Nat.lt_trans h3 hlti)]; exact h4⟩⟩
          · injection hEq with ha_eq hem
            have ⟨rfl, rfl⟩ := group_cta_inj ha_eq
            have hev' := congrArg Emission.event hem
            rw [cfg.consFullWaitEmission_event, cfg.consFullWaitEmission_event] at hev'
            unfold GemmConfig.consFullWaitEvent at hev'
            injection hev' with hcnt _ hthr _
            injection hcnt with hbar
            have ⟨_, _, hsl⟩ := cfg.fullBar_inj hbar
            have hdiv : ko / cfg.stages = ko' / cfg.stages := by
              have := Nat.eq_of_mul_eq_mul_right cfg.fullWeight_pos hthr; omega
            have heA : e < tmaADeliv cfg s by_ bx (cfg.slot ko) := by omega
            have heB : e < tmaBDeliv cfg s by_ bx (cfg.slot ko) := by omega
            obtain ⟨dA, stA, hdA_lt, hdA⟩ := inv.delivA_present by_ bx (cfg.slot ko) e heA
            obtain ⟨dB, stB, hdB_lt, hdB⟩ := inv.delivB_present by_ bx (cfg.slot ko) e heB
            rw [← hsl]
            exact ⟨⟨dA, stA, hdA_lt, by rw [getElem?_snoc_lt hdA_lt]; exact hdA⟩,
                   ⟨dB, stB, hdB_lt, by rw [getElem?_snoc_lt hdB_lt]; exact hdB⟩⟩
        consWaitDone := fun by' bx' hc => by
          by_cases heq : by' = by_ ∧ bx' = bx
          · obtain ⟨rfl, rfl⟩ := heq
            refine ⟨s.history.length, by rw [ht_eq]; simp, ?_⟩
            rw [ht_eq]; simp [cIter]
          · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
              have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
            have hc' : cPastWait cfg s by' bx' = Bool.true := by
              rw [ht_eq] at hc; simpa [cPastWait, Function.update_of_ne hne] using hc
            rw [hcIter_eq]
            obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' hc'
            exact ⟨w, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hw]; exact hg⟩
        gemmAfterConsWait := fun i by' bx' sl hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          obtain ⟨w, hw, hg⟩ := inv.gemmAfterConsWait i by' bx' sl hi
          exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
        consArrAfterConsWait := fun i by' bx' sl x hi his => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
            obtain ⟨w, hw, hg⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
            exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
          · simp [isConsArr_consWait] at his
        gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
          rw [ht_eq] at hi hca hcnt; dsimp at hi hca hcnt
          rw [getElem?_snoc_iff] at hi hca
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hca with ⟨hltca, hca⟩ | ⟨_, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti), take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
            exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
          · simp [isConsArr_consWait] at his
        delivA_present := fun by' bx' sl e he => by
          rw [hdelivA_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivA_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivB_present := fun by' bx' sl e he => by
          rw [hdelivB_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivB_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivA_lt := fun i by' bx' ko' st hi => by
          rw [hdelivA_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_lt i by' bx' ko' st hi; cases hEq]
        delivB_lt := fun i by' bx' ko' st hi => by
          rw [hdelivB_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_lt i by' bx' ko' st hi; cases hEq]
        noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
          rw [hcArr_eq]; rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          rw [hcGemm_eq, hcIter_eq] at hcond
          exact inv.noGemmAtCurrentEpoch by' bx' sl hcond i hi
      }
    · -- Case 2b: consEmptyArriveEmission
      have hev : cfg.consEmptyArriveEmission r by_ bx ko =
          ⟨cfg.consWaitThread by_ bx, .bump ⟨.word (cfg.emptyBar by_ bx (cfg.slot ko)), .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
        cases h0 : cfg.consEmptyArriveEmission r by_ bx ko
        have he := cfg.consEmptyArriveEmission_event r by_ bx ko
        have ha' : (cfg.consEmptyArriveEmission r by_ bx ko).actor = cfg.consWaitThread by_ bx := rfl
        have hd' : (cfg.consEmptyArriveEmission r by_ bx ko).data = .noValue := rfl
        rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
      rw [hev] at hfire
      obtain ⟨rfl, old, hread, rfl⟩ := fire_bump_inv hfire
      rw [inv.emptyBarMem by_ bx (cfg.slot ko)] at hread
      simp [MemCell.readAs, MemCell.of] at hread
      subst hread
      have hpend_eq : t.pending = s.pending := by rw [ht_eq]
      have hconsArr_eq : ∀ by' bx' sl,
          t.history.countP (isConsArr cfg r by' bx' sl) =
            s.history.countP (isConsArr cfg r by' bx' sl) +
              if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
        rw [ht_eq]; dsimp; rw [List.countP_append, List.countP_singleton, isConsArr_consArr]
        by_cases h' : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl <;> simp [h']
      have hcArr_eq : ∀ by' bx' sl, cArr cfg t by' bx' sl =
          cArr cfg s by' bx' sl + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold cArr; rw [ht_eq]; simp only [cIter, Function.update_self, atPC, Nat.add_sub_cancel]
          rw [uses_succ_eq ko sl]; by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          have : ¬ (by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl) := fun h => heq ⟨h.1, h.2.1⟩
          rw [if_neg this, Nat.add_zero]
          unfold cArr; rw [ht_eq]; simp [cIter, Function.update_of_ne hne]
      have hcW_eq : ∀ by' bx' sl, cWait cfg t by' bx' sl = cWait cfg s by' bx' sl := fun by' bx' sl => by
        by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          unfold cWait; rw [ht_eq]; simp only [cIter, cPastWait, Function.update_self, atPC, Nat.add_sub_cancel]
          rw [uses_succ_eq ko sl]; by_cases hsl : cfg.slot ko = sl <;> simp [hsl]
        · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          unfold cWait; rw [ht_eq]; simp [cIter, cPastWait, Function.update_of_ne hne]
      have hmem_other : ∀ p, p ≠ cfg.emptyBar by_ bx (cfg.slot ko) → t.mem.cell p = s.mem.cell p := fun p hp => by
        rw [ht_eq]; exact cfg.cells.read_other s.mem _ p _ hp
      refine {
        cursor := hcur'
        histShape := fun x hx => by
          rw [ht_eq] at hx; rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact inv.histShape x hx
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inr rfl⟩)))))))
        fullBarMem := fun by' bx' sl => by
          rw [hmem_other _ (cfg.fullBar_ne_emptyBar by' by_ bx' bx sl (cfg.slot ko))]
          unfold valFull; rw [hpArr_eq, hdelivA_eq, hdelivB_eq]; exact inv.fullBarMem by' bx' sl
        emptyBarMem := fun by' bx' sl => by
          by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl
          · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
            have hcell : t.mem.cell (cfg.emptyBar by' bx' (cfg.slot ko)) =
                .of .nat (valEmpty cfg s by' bx' (cfg.slot ko) + 1) := by
              rw [ht_eq]; dsimp; exact cfg.cells.read_same _ _ _
            rw [hcell]; congr 1
            unfold valEmpty; rw [hcArr_eq, if_pos ⟨rfl, rfl, rfl⟩]
          · have hne : cfg.emptyBar by' bx' sl ≠ cfg.emptyBar by_ bx (cfg.slot ko) := fun h => by
              have ⟨h1, h2, h3⟩ := cfg.emptyBar_inj h; exact hs ⟨h1, h2, h3.symm⟩
            rw [hmem_other _ hne, inv.emptyBarMem by' bx' sl]
            congr 1; unfold valEmpty; rw [hcArr_eq, if_neg hs, Nat.add_zero]
        pendACount := fun by' bx' sl => by rw [hdelivA_eq, hpend_eq, htA_eq]; exact inv.pendACount by' bx' sl
        pendBCount := fun by' bx' sl => by rw [hdelivB_eq, hpend_eq, htB_eq]; exact inv.pendBCount by' bx' sl
        cArr_le_pArr := fun by' bx' sl => by
          have := cArr_le_cWait t by' bx' sl
          have h2 := inv.cWait_le_pArr by' bx' sl
          rw [hcW_eq] at this; rw [hpArr_eq]; omega
        cArr_le_delivA := fun by' bx' sl => by
          have := cArr_le_cWait t by' bx' sl
          have h2 := inv.cWait_le_delivA by' bx' sl
          rw [hcW_eq] at this; rw [hdelivA_eq]; omega
        cArr_le_delivB := fun by' bx' sl => by
          have := cArr_le_cWait t by' bx' sl
          have h2 := inv.cWait_le_delivB by' bx' sl
          rw [hcW_eq] at this; rw [hdelivB_eq]; omega
        pWait_le_cArr := fun by' bx' sl => by
          rw [hpW_eq, hcArr_eq]; have := inv.pWait_le_cArr by' bx' sl; omega
        cWait_le_pArr := fun by' bx' sl => by rw [hcW_eq, hpArr_eq]; exact inv.cWait_le_pArr by' bx' sl
        cWait_le_delivA := fun by' bx' sl => by rw [hcW_eq, hdelivA_eq]; exact inv.cWait_le_delivA by' bx' sl
        cWait_le_delivB := fun by' bx' sl => by rw [hcW_eq, hdelivB_eq]; exact inv.cWait_le_delivB by' bx' sl
        pendValid := fun o ho => by
          rw [hpend_eq] at ho
          obtain ⟨by', bx', ko', hlt', hown, hval, hstlt, htr⟩ := inv.pendValid o ho
          refine ⟨by', bx', ko', hlt', hown, hval, by rw [ht_eq]; simp; omega, ?_⟩
          rcases htr with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
          · exact Or.inl ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htA_eq]; exact h3⟩
          · exact Or.inr ⟨h1, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htB_eq]; exact h3⟩
        a_const := fun i hi j hj => by
          rw [hmem_other _ (by intro h; cases h)]; exact inv.a_const i hi j hj
        b_const := fun i hi j hj => by
          rw [hmem_other _ (by intro h; cases h)]; exact inv.b_const i hi j hj
        frame := fun p hp => by
          rw [hmem_other p (fun h => hp (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, cfg.slot ko, Or.inr h⟩)))))]; exact inv.frame p hp
        aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
          rw [hmem_other _ (by intro h; have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.emptyBar] at this)]
          rw [hdelivA_eq] at hpos ⊢; rw [hpend_eq] at hp0
          exact inv.aSharedVal by' bx' sl hpos hp0 m hm k hk
        bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
          rw [hmem_other _ (by intro h; have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.emptyBar] at this)]
          rw [hdelivB_eq] at hpos ⊢; rw [hpend_eq] at hp0
          exact inv.bSharedVal by' bx' sl hpos hp0 k hk n hn
        cLocalVal := fun by' bx' hclr m hm n hn => by
          rw [hmem_other _ (by intro h; have := congrArg Addr.space h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.emptyBar] at this)]
          by_cases heq : by' = by_ ∧ bx' = bx
          · obtain ⟨rfl, rfl⟩ := heq
            have hclrS : cCleared cfg s by' bx' = Bool.true := by simp [cCleared, atPC]
            have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
              rw [ht_eq]; simp [cGemmDone, cIter, cPastGemm, atPC]
            rw [hgd]; exact inv.cLocalVal by' bx' hclrS m hm n hn
          · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
              have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
            have hpc_eq : t.pc (cfg.consActor by' bx') = s.pc (cfg.consActor by' bx') := by
              rw [ht_eq]; exact Function.update_of_ne hne _ s.pc
            have hclrS : cCleared cfg s by' bx' = Bool.true := by simpa [cCleared, hpc_eq] using hclr
            have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
              simp [cGemmDone, cIter, cPastGemm, hpc_eq]
            rw [hgd]; exact inv.cLocalVal by' bx' hclrS m hm n hn
        cGlobalDone := fun by' bx' hdone m hm n hn => by
          rw [hmem_other _ (by intro h; cases h)]
          by_cases heq : by' = by_ ∧ bx' = bx
          · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq] at hdone; simp at hdone
          · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
              have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
            rw [ht_eq] at hdone; simp [Function.update_of_ne hne] at hdone
            exact inv.cGlobalDone by' bx' hdone m hm n hn
        consArrCount := fun by' bx' sl => by
          rw [hconsArr_eq, hcArr_eq, inv.consArrCount]
        delivAValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivAValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivBValid := fun i by' bx' ko' st hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          obtain ⟨hst, hko, hg⟩ := inv.delivBValid i by' bx' ko' st hi
          exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlti)]; exact hg⟩
        delivAUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivAUnique i j by' bx' ko' st₁ st₂ hi hj
        delivBUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
          rw [ht_eq] at hi hj; dsimp at hi hj; rw [getElem?_snoc_iff] at hi hj
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          exact inv.delivBUnique i j by' bx' ko' st₁ st₂ hi hj
        delivA_not_pend := fun i by' bx' ko' st hi => by
          rw [hpend_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_not_pend i by' bx' ko' st hi; cases hEq]
        delivB_not_pend := fun i by' bx' ko' st hi => by
          rw [hpend_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_not_pend i by' bx' ko' st hi; cases hEq]
        initAfterProdWait := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢
          rcases hi with hi | hi <;> (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩)
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inl hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq.symm
          · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inr hi)
            exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq.symm
        prodWaitDone := fun by' bx' hp => by
          rw [hpWait_eq] at hp; rw [hpIter_eq]
          obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by' bx' hp
          exact ⟨pw, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hpw]; exact hg⟩
        prodWaitConsArrCount := fun i by' bx' ko' hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]; exact inv.prodWaitConsArrCount i by' bx' ko' hi
          · exfalso; injection hEq with ha_eq _; exact cfg.prodActor_ne_consActor _ _ _ _ ha_eq.symm
        consWaitAfterDeliv := fun i by' bx' ko' hi e he => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
          · obtain ⟨⟨dA, stA, h1, h2⟩, ⟨dB, stB, h3, h4⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko' hi e he
            exact ⟨⟨dA, stA, h1, by rw [getElem?_snoc_lt (Nat.lt_trans h1 hlti)]; exact h2⟩,
                   ⟨dB, stB, h3, by rw [getElem?_snoc_lt (Nat.lt_trans h3 hlti)]; exact h4⟩⟩
          · exfalso; injection hEq with _ hem; have := congrArg Emission.event hem
            rw [cfg.consEmptyArriveEmission_event, cfg.consFullWaitEmission_event] at this; cases this
        consWaitDone := fun by' bx' hc => by
          by_cases heq : by' = by_ ∧ bx' = bx
          · obtain ⟨rfl, rfl⟩ := heq; rw [ht_eq] at hc; simp [cPastWait] at hc
          · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
              have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
            have hc' : cPastWait cfg s by' bx' = Bool.true := by
              rw [ht_eq] at hc; simpa [cPastWait, Function.update_of_ne hne] using hc
            have hci : cIter cfg t by' bx' = cIter cfg s by' bx' := by
              rw [ht_eq]; simp [cIter, Function.update_of_ne hne]
            rw [hci]
            obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' hc'
            exact ⟨w, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hw]; exact hg⟩
        gemmAfterConsWait := fun i by' bx' sl hi => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          obtain ⟨w, hw, hg⟩ := inv.gemmAfterConsWait i by' bx' sl hi
          exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
        consArrAfterConsWait := fun i by' bx' sl x hi his => by
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨rfl, rfl⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
            obtain ⟨w, hw, hg⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
            exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
          · rw [isConsArr_consArr, decide_eq_true_eq] at his
            obtain ⟨rfl, rfl, hsl⟩ := his; subst hsl
            rw [take_snoc_of_le (Nat.le_refl _), List.take_length, inv.consArrCount]
            obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' (by simp [cPastWait, atPC])
            simp only [cIter, atPC] at hg
            have hcA : cArr cfg s by' bx' (cfg.slot ko) = ko / cfg.stages := by
              unfold cArr; simp [cIter, atPC, uses_slot ko (cfg.slot ko) rfl]
            rw [hcA, slot_mul_eq ko]
            exact ⟨w, hw, by rw [getElem?_snoc_lt hw]; exact hg⟩
        gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
          rw [ht_eq] at hi hca hcnt; dsimp at hi hca hcnt
          rw [getElem?_snoc_iff] at hi hca
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rcases hca with ⟨hltca, hca⟩ | ⟨rfl, _⟩
          · rw [take_snoc_of_le (Nat.le_of_lt hlti), take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
            exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
          · exact hlti
        delivA_present := fun by' bx' sl e he => by
          rw [hdelivA_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivA_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivB_present := fun by' bx' sl e he => by
          rw [hdelivB_eq] at he
          obtain ⟨d, st, hlt', hg⟩ := inv.delivB_present by' bx' sl e he
          exact ⟨d, st, by rw [ht_eq]; simp; omega, by rw [ht_eq]; dsimp; rw [getElem?_snoc_lt hlt']; exact hg⟩
        delivA_lt := fun i by' bx' ko' st hi => by
          rw [hdelivA_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivA_lt i by' bx' ko' st hi; cases hEq]
        delivB_lt := fun i by' bx' ko' st hi => by
          rw [hdelivB_eq]; rw [ht_eq] at hi; dsimp at hi; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [exact inv.delivB_lt i by' bx' ko' st hi; cases hEq]
        noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
          rw [hcArr_eq]
          rw [ht_eq] at hi ⊢; dsimp at hi ⊢; rw [getElem?_snoc_iff] at hi
          rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
          rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl
          · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
            rw [if_pos ⟨rfl, rfl, rfl⟩]
            have hle := countP_take_mono (isConsArr cfg r by' bx' (cfg.slot ko)) s.history (Nat.le_of_lt hlti)
            rw [List.take_length, inv.consArrCount] at hle
            omega
          · rw [if_neg hs, Nat.add_zero]
            apply inv.noGemmAtCurrentEpoch by' bx' sl ?_ i hi
            by_cases heq : by' = by_ ∧ bx' = bx
            · obtain ⟨rfl, rfl⟩ := heq
              right; simp [cIter, atPC]; intro h; exact hs ⟨rfl, rfl, h⟩
            · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
                have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
              have hpc_eq : t.pc (cfg.consActor by' bx') = s.pc (cfg.consActor by' bx') := by
                rw [ht_eq]; exact Function.update_of_ne hne _ s.pc
              simpa [cPastGemm, cIter, hpc_eq] using hcond
      }

/-! ## 3. `WsInv` Preservation under `step.deliver` -/

theorem wsInv_step_deliver {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC}
    (inv : WsInv cfg r A B init s)
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b)
    (counter : b.op = .add → s.count? (wsGemmLaunch cfg r).initialCount b.counter = some old)
    (ordered : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o)
    (disjointSignal : ∀ p, b.counter = .word p → p ∉ o.transfer.dst)
    (access : (Event.complete o.transfer).AccessibleBy (wsGemmLaunch cfg r).symm o.owner)
    (free : ∀ k p m, (k, p, m) ∈ (Event.complete o.transfer).accesses →
      ∀ other ∈ pre ++ post, p ∉ other.transfer.dst) :
    WsInv cfg r A B init { s with
      mem :=
        let data := o.values.getD (o.transfer.src.map s.mem.cell)
        let copied := (o.transfer.dst.zip data).foldl (fun acc x => cfg.cells.put acc x.1 x.2) s.mem
        match b.counter with
        | .word p => cfg.cells.put copied p (.of .nat (b.op.apply old b.amount))
        | _ => copied
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hst := step.deliver (l := wsGemmLaunch cfg r) (s := s)
    outstanding bound counter ordered disjointSignal access free
  have ho_mem : o ∈ s.pending := by rw [outstanding]; exact List.mem_append_right _ List.mem_cons_self
  obtain ⟨by_, bx, ko, hlt, hown, hval, hstlt, htr⟩ := inv.pendValid o ho_mem
  have hconsArr_eq : ∀ by' bx' sl,
      (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isConsArr cfg r by' bx' sl) =
        s.history.countP (isConsArr cfg r by' bx' sl) := fun _ _ _ => by
    simp [List.countP_append, isConsArr_delivered]
  rcases htr with ⟨htrA, hstA, hAI⟩ | ⟨htrB, hstB, hBI⟩
  · -- TMA A delivery
    have hb : b = ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩ := by
      rw [htrA] at bound; simp [GemmConfig.tmaATransfer] at bound; exact bound.symm
    subst hb
    have hread := counter rfl
    rw [Machine.count?, inv.fullBarMem by_ bx (cfg.slot ko)] at hread
    simp [MemCell.readAs, MemCell.of] at hread
    subst hread
    have hpendA_pos : 0 < s.pending.countP (isPendA cfg by_ bx (cfg.slot ko)) := by
      rw [List.countP_pos_iff]
      exact ⟨o, ho_mem, by cases o; dsimp at hown htrA; subst hown htrA; rw [isPendA_tmaA]; simp⟩
    have hpW := inv.pWait_le_cArr by_ bx (cfg.slot ko)
    have hAI_le := tmaAIssued_le_pWait inv.cursor by_ bx (cfg.slot ko)
    have hcA := inv.cArr_le_delivA by_ bx (cfg.slot ko)
    have hpa := inv.pendACount by_ bx (cfg.slot ko)
    have hdA_eq : tmaADeliv cfg s by_ bx (cfg.slot ko) = ko / cfg.stages := by omega
    have hpendA_eq : ∀ by' bx' sl,
        (pre ++ post).countP (isPendA cfg by' bx' sl) +
          (if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0) =
        s.pending.countP (isPendA cfg by' bx' sl) := fun by' bx' sl => by
      rw [outstanding, List.countP_append, List.countP_append, List.countP_cons]
      have hio : isPendA cfg by' bx' sl o = decide (by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl) := by
        cases o; dsimp at hown htrA; subst hown htrA; exact isPendA_tmaA by' by_ bx' bx sl ko _ _
      rw [hio]; by_cases h' : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl <;> (simp [h']; try omega)
    have hpendB_eq : ∀ by' bx' sl,
        (pre ++ post).countP (isPendB cfg by' bx' sl) = s.pending.countP (isPendB cfg by' bx' sl) := fun by' bx' sl => by
      rw [outstanding, List.countP_append, List.countP_append, List.countP_cons]
      have hio : isPendB cfg by' bx' sl o = Bool.false := by
        cases o; dsimp at hown htrA; subst hown htrA; exact isPendB_tmaA by' by_ bx' bx sl ko _ _
      rw [hio]; simp
    have hdelivA_eq : ∀ by' bx' sl,
        (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivA cfg by' bx' sl) =
          tmaADeliv cfg s by' bx' sl + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
      unfold tmaADeliv; rw [List.countP_append, List.countP_singleton, hown, htrA, isDelivA_tmaA]
      by_cases h' : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl <;> simp [h']
    have hdelivB_eq : ∀ by' bx' sl,
        (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivB cfg by' bx' sl) =
          tmaBDeliv cfg s by' bx' sl := fun by' bx' sl => by
      unfold tmaBDeliv; rw [List.countP_append, List.countP_singleton, hown, htrA, isDelivB_tmaA]; simp
    have hmem_other : ∀ p, p ∉ (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs →
        p ≠ cfg.fullBar by_ bx (cfg.slot ko) →
        (cfg.cells.put ((o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))).foldl
          (fun acc x => cfg.cells.put acc x.1 x.2) s.mem)
          (cfg.fullBar by_ bx (cfg.slot ko))
          (.of .nat (valFull cfg s by_ bx (cfg.slot ko) + cfg.bytesA))).cell p = s.mem.cell p := by
      intro p hna hnb
      rw [hval]; dsimp only [Option.getD]
      exact deliver_other_cell (by rw [htrA]; exact hna) hnb
    refine {
      cursor := inv.cursor
      histShape := fun x hx => by
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.histShape x hx
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
            ⟨by_, bx, ko, o.start, hlt, Or.inl (by rw [hown, htrA])⟩)))))))
      fullBarMem := fun by' bx' sl => by
        dsimp only [SignalOp.apply]
        by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl
        · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
          rw [cfg.cells.read_same]
          congr 1
          unfold valFull tmaADeliv tmaBDeliv
          dsimp only
          rw [hdelivA_eq, if_pos ⟨rfl, rfl, rfl⟩, hdelivB_eq]
          unfold tmaADeliv tmaBDeliv pArr pIter; dsimp only; ring
        · have hne : cfg.fullBar by' bx' sl ≠ cfg.fullBar by_ bx (cfg.slot ko) := fun h => by
            have ⟨h1, h2, h3⟩ := cfg.fullBar_inj h; exact hs ⟨h1, h2, h3.symm⟩
          have hna : cfg.fullBar by' bx' sl ∉ (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs := fun hm => by
            have := space_of_mem_addrs hm; simp [GemmConfig.fullBar, GemmConfig.aSharedRegion] at this
          rw [hmem_other _ hna hne, inv.fullBarMem by' bx' sl]
          congr 1
          unfold valFull tmaADeliv tmaBDeliv
          dsimp only
          rw [hdelivA_eq, if_neg hs, Nat.add_zero, hdelivB_eq]; rfl
      emptyBarMem := fun by' bx' sl => by
        dsimp only [SignalOp.apply, valEmpty]
        have hna : cfg.emptyBar by' bx' sl ∉ (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs := fun hm => by
          have := space_of_mem_addrs hm; simp [GemmConfig.emptyBar, GemmConfig.aSharedRegion] at this
        rw [hmem_other _ hna (cfg.fullBar_ne_emptyBar by_ by' bx bx' (cfg.slot ko) sl).symm]
        exact inv.emptyBarMem by' bx' sl
      pendACount := fun by' bx' sl => by
        change (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivA cfg by' bx' sl) +
          (pre ++ post).countP (isPendA cfg by' bx' sl) = tmaAIssued cfg s by' bx' sl
        have h1 := hdelivA_eq by' bx' sl
        have h2 := hpendA_eq by' bx' sl
        have h3 := inv.pendACount by' bx' sl
        omega
      pendBCount := fun by' bx' sl => by
        change (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivB cfg by' bx' sl) +
          (pre ++ post).countP (isPendB cfg by' bx' sl) = tmaBIssued cfg s by' bx' sl
        rw [hdelivB_eq, hpendB_eq]; exact inv.pendBCount by' bx' sl
      cArr_le_pArr := inv.cArr_le_pArr
      cArr_le_delivA := fun by' bx' sl => by
        change cArr cfg s by' bx' sl ≤ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivA cfg by' bx' sl)
        rw [hdelivA_eq]; have := inv.cArr_le_delivA by' bx' sl; omega
      cArr_le_delivB := fun by' bx' sl => by
        change cArr cfg s by' bx' sl ≤ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivB cfg by' bx' sl)
        rw [hdelivB_eq]; exact inv.cArr_le_delivB by' bx' sl
      pWait_le_cArr := inv.pWait_le_cArr
      cWait_le_pArr := inv.cWait_le_pArr
      cWait_le_delivA := fun by' bx' sl => by
        change cWait cfg s by' bx' sl ≤ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivA cfg by' bx' sl)
        rw [hdelivA_eq]; have := inv.cWait_le_delivA by' bx' sl; omega
      cWait_le_delivB := fun by' bx' sl => by
        change cWait cfg s by' bx' sl ≤ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivB cfg by' bx' sl)
        rw [hdelivB_eq]; exact inv.cWait_le_delivB by' bx' sl
      pendValid := fun o' ho' => by
        have hoS : o' ∈ s.pending := by
          rw [outstanding]
          rcases List.mem_append.1 ho' with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        obtain ⟨by', bx', ko', hlt', hown', hval', hstlt', htr'⟩ := inv.pendValid o' hoS
        refine ⟨by', bx', ko', hlt', hown', hval', by simp; omega, ?_⟩
        rcases htr' with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
        · exact Or.inl ⟨h1, by rw [getElem?_snoc_lt hstlt']; exact h2, h3⟩
        · exact Or.inr ⟨h1, by rw [getElem?_snoc_lt hstlt']; exact h2, h3⟩
      a_const := fun i hi j hj => by
        dsimp only [SignalOp.apply]
        rw [hmem_other _ (fun h => cfg.aGlobalAddr_not_written i j (Or.inl ⟨by_, bx, cfg.slot ko, h⟩))
          (by intro h; cases h)]
        exact inv.a_const i hi j hj
      b_const := fun i hi j hj => by
        dsimp only [SignalOp.apply]
        rw [hmem_other _ (fun h => cfg.bGlobalAddr_not_written i j (Or.inl ⟨by_, bx, cfg.slot ko, h⟩))
          (by intro h; cases h)]
        exact inv.b_const i hi j hj
      frame := fun p hp => by
        dsimp only [SignalOp.apply]
        rw [hmem_other p (fun h => hp (Or.inl ⟨by_, bx, cfg.slot ko, h⟩))
          (fun h => hp (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, cfg.slot ko, Or.inl h⟩)))))]
        exact inv.frame p hp
      aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
        dsimp only [SignalOp.apply, tmaADeliv] at hpos ⊢
        by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl
        · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
          have hdel : (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP
              (isDelivA cfg by' bx' (cfg.slot ko)) = ko / cfg.stages + 1 := by
            rw [hdelivA_eq, if_pos ⟨rfl, rfl, rfl⟩, hdA_eq]
          rw [hdel, Nat.add_sub_cancel, slot_mul_eq ko]
          rw [hval, htrA]; dsimp only [Option.getD]
          exact deliver_tmaA_shared (st := o.start) hlt inv.a_const hm hk
        · have hna : (cfg.aSharedRegion by' bx' sl).addrAt [m, k] ∉
              (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs := by
            intro h
            have h1 : (cfg.aSharedRegion by' bx' sl).addrAt [m, k] ∈ (cfg.aSharedRegion by' bx' sl).addrs :=
              cfg.mem_aSharedRegion_addrs.2 ⟨m, k, hm, hk, rfl⟩
            have ⟨e1, e2, e3⟩ := cfg.aSharedRegion_disjoint h1 h
            exact hs ⟨e1, e2, e3.symm⟩
          have hnb : (cfg.aSharedRegion by' bx' sl).addrAt [m, k] ≠ cfg.fullBar by_ bx (cfg.slot ko) := by
            intro h; have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.fullBar] at this
          rw [hmem_other _ hna hnb]
          have hdel := hdelivA_eq by' bx' sl; rw [if_neg hs, Nat.add_zero] at hdel
          have hpe := hpendA_eq by' bx' sl; rw [if_neg hs, Nat.add_zero] at hpe
          dsimp only at hp0
          rw [hdel] at hpos ⊢
          exact inv.aSharedVal by' bx' sl hpos (by omega) m hm k hk
      bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
        dsimp only [SignalOp.apply, tmaBDeliv] at hpos ⊢
        have hna : (cfg.bSharedRegion by' bx' sl).addrAt [k, n] ∉
            (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs := by
          intro h
          obtain ⟨_, _, _, _, heq⟩ := cfg.mem_aSharedRegion_addrs.1 h
          rw [cfg.bSharedRegion_addrAt, cfg.aSharedRegion_addrAt] at heq
          exact aShared_reg_ne_bShared_reg (congrArg Addr.region heq).symm
        have hnb : (cfg.bSharedRegion by' bx' sl).addrAt [k, n] ≠ cfg.fullBar by_ bx (cfg.slot ko) := by
          intro h; have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.fullBar] at this
        rw [hmem_other _ hna hnb, hdelivB_eq]
        rw [hdelivB_eq] at hpos; rw [hpendB_eq] at hp0
        exact inv.bSharedVal by' bx' sl hpos hp0 k hk n hn
      cLocalVal := fun by' bx' hclr m hm n hn => by
        dsimp only [SignalOp.apply]
        have hna : (cfg.cLocalRegion by' bx').addrAt [m, n] ∉
            (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs := by
          intro h; have := space_of_mem_addrs h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.aSharedRegion] at this
        have hnb : (cfg.cLocalRegion by' bx').addrAt [m, n] ≠ cfg.fullBar by_ bx (cfg.slot ko) := by
          intro h; have := congrArg Addr.space h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.fullBar] at this
        rw [hmem_other _ hna hnb]
        exact inv.cLocalVal by' bx' hclr m hm n hn
      cGlobalDone := fun by' bx' hdone m hm n hn => by
        dsimp only [SignalOp.apply]
        have hna : cfg.cGlobalAddr (by'.val * cfg.BM + m) (bx'.val * cfg.BN + n) ∉
            (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs := by
          intro h; have := space_of_mem_addrs h; simp [GemmConfig.cGlobalAddr, GemmConfig.aSharedRegion] at this
        rw [hmem_other _ hna (by intro h; cases h)]
        exact inv.cGlobalDone by' bx' hdone m hm n hn
      consArrCount := fun by' bx' sl => by rw [hconsArr_eq]; exact inv.consArrCount by' bx' sl
      delivAValid := fun i by' bx' ko' st hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨rfl, hEq⟩
        · obtain ⟨hst', hko', hg⟩ := inv.delivAValid i by' bx' ko' st hi
          exact ⟨hst', hko', by rw [getElem?_snoc_lt (Nat.lt_trans hst' hlti)]; exact hg⟩
        · injection hEq with h1 h2 h3
          rw [hown] at h1; rw [htrA] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaATransfer_inj h2
          subst h3
          exact ⟨hstlt, hlt, by rw [getElem?_snoc_lt hstlt]; exact hstA⟩
      delivBValid := fun i by' bx' ko' st hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
        · obtain ⟨hst', hko', hg⟩ := inv.delivBValid i by' bx' ko' st hi
          exact ⟨hst', hko', by rw [getElem?_snoc_lt (Nat.lt_trans hst' hlti)]; exact hg⟩
        · exfalso; injection hEq with _ h2 _; rw [htrA] at h2; exact tmaATransfer_ne_tmaBTransfer h2
      delivAUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
        rw [getElem?_snoc_iff] at hi hj
        rcases hi with ⟨_, hi⟩ | ⟨rfl, hEq1⟩ <;> rcases hj with ⟨_, hj⟩ | ⟨rfl, hEq2⟩
        · exact inv.delivAUnique i j by' bx' ko' st₁ st₂ hi hj
        · exfalso; injection hEq2 with _ h2 _; rw [htrA] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaATransfer_inj h2
          have := inv.delivA_lt i by_ bx ko st₁ hi; omega
        · exfalso; injection hEq1 with _ h2 _; rw [htrA] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaATransfer_inj h2
          have := inv.delivA_lt j by_ bx ko st₂ hj; omega
        · rfl
      delivBUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
        rw [getElem?_snoc_iff] at hi hj
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; (exfalso; injection hEq with _ h2 _; rw [htrA] at h2; exact tmaATransfer_ne_tmaBTransfer h2)]
        rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; (exfalso; injection hEq with _ h2 _; rw [htrA] at h2; exact tmaATransfer_ne_tmaBTransfer h2)]
        exact inv.delivBUnique i j by' bx' ko' st₁ st₂ hi hj
      delivA_not_pend := fun i by' bx' ko' st hi o' ho' hown' => by
        have hoS : o' ∈ s.pending := by
          rw [outstanding]
          rcases List.mem_append.1 ho' with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
        · exact inv.delivA_not_pend i by' bx' ko' st hi o' hoS hown'
        · injection hEq with _ h2 _; rw [htrA] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaATransfer_inj h2
          intro htr'
          have hp0 : (pre ++ post).countP (isPendA cfg by_ bx (cfg.slot ko)) = 0 := by
            have := hpendA_eq by_ bx (cfg.slot ko); rw [if_pos ⟨rfl, rfl, rfl⟩] at this; omega
          have hpos : 0 < (pre ++ post).countP (isPendA cfg by_ bx (cfg.slot ko)) := by
            rw [List.countP_pos_iff]
            exact ⟨o', ho', by cases o'; dsimp at hown' htr'; subst hown' htr'; rw [isPendA_tmaA]; simp⟩
          omega
      delivB_not_pend := fun i by' bx' ko' st hi o' ho' hown' => by
        have hoS : o' ∈ s.pending := by
          rw [outstanding]
          rcases List.mem_append.1 ho' with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
        · exact inv.delivB_not_pend i by' bx' ko' st hi o' hoS hown'
        · exfalso; injection hEq with _ h2 _; rw [htrA] at h2; exact tmaATransfer_ne_tmaBTransfer h2
      initAfterProdWait := fun i by' bx' ko' hi => by
        rcases hi with hi | hi <;> (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq])
        · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inl hi)
          exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
        · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inr hi)
          exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
      prodWaitDone := fun by' bx' hp => by
        obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by' bx' hp
        exact ⟨pw, by simp; omega, by rw [getElem?_snoc_lt hpw]; exact hg⟩
      prodWaitConsArrCount := fun i by' bx' ko' hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        rw [take_snoc_of_le (Nat.le_of_lt hlti)]
        exact inv.prodWaitConsArrCount i by' bx' ko' hi
      consWaitAfterDeliv := fun i by' bx' ko' hi e he => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        obtain ⟨⟨dA, stA, h1, h2⟩, ⟨dB, stB, h3, h4⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko' hi e he
        exact ⟨⟨dA, stA, h1, by rw [getElem?_snoc_lt (Nat.lt_trans h1 hlti)]; exact h2⟩,
               ⟨dB, stB, h3, by rw [getElem?_snoc_lt (Nat.lt_trans h3 hlti)]; exact h4⟩⟩
      consWaitDone := fun by' bx' hc => by
        obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' hc
        exact ⟨w, by simp; omega, by rw [getElem?_snoc_lt hw]; exact hg⟩
      gemmAfterConsWait := fun i by' bx' sl hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        rw [take_snoc_of_le (Nat.le_of_lt hlti)]
        obtain ⟨w, hw, hg⟩ := inv.gemmAfterConsWait i by' bx' sl hi
        exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
      consArrAfterConsWait := fun i by' bx' sl x hi his => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, rfl⟩
        · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          obtain ⟨w, hw, hg⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
          exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
        · simp [isConsArr_delivered] at his
      gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
        rw [getElem?_snoc_iff] at hi hca
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        rcases hca with ⟨hltca, hca⟩ | ⟨_, rfl⟩
        · rw [take_snoc_of_le (Nat.le_of_lt hlti), take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
          exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
        · simp [isConsArr_delivered] at his
      delivA_present := fun by' bx' sl e he => by
        dsimp only [tmaADeliv] at he; rw [hdelivA_eq] at he
        by_cases hlt' : e < tmaADeliv cfg s by' bx' sl
        · obtain ⟨d, st, hdl, hg⟩ := inv.delivA_present by' bx' sl e hlt'
          exact ⟨d, st, by simp; omega, by rw [getElem?_snoc_lt hdl]; exact hg⟩
        · have hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl := by
            by_contra hn; rw [if_neg hn] at he; omega
          obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
          have heq : e = ko / cfg.stages := by rw [if_pos ⟨rfl, rfl, rfl⟩] at he; omega
          subst heq
          refine ⟨s.history.length, o.start, by simp, ?_⟩
          rw [getElem?_snoc_self, slot_mul_eq ko, hown, htrA]
      delivB_present := fun by' bx' sl e he => by
        dsimp only [tmaBDeliv] at he; rw [hdelivB_eq] at he
        obtain ⟨d, st, hdl, hg⟩ := inv.delivB_present by' bx' sl e he
        exact ⟨d, st, by simp; omega, by rw [getElem?_snoc_lt hdl]; exact hg⟩
      delivA_lt := fun i by' bx' ko' st hi => by
        dsimp only [tmaADeliv]; rw [hdelivA_eq]
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
        · have := inv.delivA_lt i by' bx' ko' st hi; omega
        · injection hEq with _ h2 _; rw [htrA] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaATransfer_inj h2
          rw [if_pos ⟨rfl, rfl, rfl⟩, hdA_eq]; omega
      delivB_lt := fun i by' bx' ko' st hi => by
        dsimp only [tmaBDeliv]; rw [hdelivB_eq]
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
        · exact inv.delivB_lt i by' bx' ko' st hi
        · exfalso; injection hEq with _ h2 _; rw [htrA] at h2; exact tmaATransfer_ne_tmaBTransfer h2
      noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        rw [take_snoc_of_le (Nat.le_of_lt hlti)]
        exact inv.noGemmAtCurrentEpoch by' bx' sl hcond i hi
    }
  · -- TMA B delivery (symmetric to TMA A)
    have hb : b = ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩ := by
      rw [htrB] at bound; simp [GemmConfig.tmaBTransfer] at bound; exact bound.symm
    subst hb
    have hread := counter rfl
    rw [Machine.count?, inv.fullBarMem by_ bx (cfg.slot ko)] at hread
    simp [MemCell.readAs, MemCell.of] at hread
    subst hread
    have hpendB_pos : 0 < s.pending.countP (isPendB cfg by_ bx (cfg.slot ko)) := by
      rw [List.countP_pos_iff]
      exact ⟨o, ho_mem, by cases o; dsimp at hown htrB; subst hown htrB; rw [isPendB_tmaB]; simp⟩
    have hpW := inv.pWait_le_cArr by_ bx (cfg.slot ko)
    have hAI_le := tmaAIssued_le_pWait inv.cursor by_ bx (cfg.slot ko)
    have hBI_le := tmaBIssued_le_tmaAIssued inv.cursor by_ bx (cfg.slot ko)
    have hcB := inv.cArr_le_delivB by_ bx (cfg.slot ko)
    have hpb := inv.pendBCount by_ bx (cfg.slot ko)
    have hdB_eq : tmaBDeliv cfg s by_ bx (cfg.slot ko) = ko / cfg.stages := by omega
    have hpendA_eq : ∀ by' bx' sl,
        (pre ++ post).countP (isPendA cfg by' bx' sl) = s.pending.countP (isPendA cfg by' bx' sl) := fun by' bx' sl => by
      rw [outstanding, List.countP_append, List.countP_append, List.countP_cons]
      have hio : isPendA cfg by' bx' sl o = Bool.false := by
        cases o; dsimp at hown htrB; subst hown htrB; exact isPendA_tmaB by' by_ bx' bx sl ko _ _
      rw [hio]; simp
    have hpendB_eq : ∀ by' bx' sl,
        (pre ++ post).countP (isPendB cfg by' bx' sl) +
          (if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0) =
        s.pending.countP (isPendB cfg by' bx' sl) := fun by' bx' sl => by
      rw [outstanding, List.countP_append, List.countP_append, List.countP_cons]
      have hio : isPendB cfg by' bx' sl o = decide (by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl) := by
        cases o; dsimp at hown htrB; subst hown htrB; exact isPendB_tmaB by' by_ bx' bx sl ko _ _
      rw [hio]; by_cases h' : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl <;> (simp [h']; try omega)
    have hdelivA_eq : ∀ by' bx' sl,
        (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivA cfg by' bx' sl) =
          tmaADeliv cfg s by' bx' sl := fun by' bx' sl => by
      unfold tmaADeliv; rw [List.countP_append, List.countP_singleton, hown, htrB, isDelivA_tmaB]; simp
    have hdelivB_eq : ∀ by' bx' sl,
        (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivB cfg by' bx' sl) =
          tmaBDeliv cfg s by' bx' sl + if by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl then 1 else 0 := fun by' bx' sl => by
      unfold tmaBDeliv; rw [List.countP_append, List.countP_singleton, hown, htrB, isDelivB_tmaB]
      by_cases h' : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl <;> simp [h']
    have hmem_other : ∀ p, p ∉ (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs →
        p ≠ cfg.fullBar by_ bx (cfg.slot ko) →
        (cfg.cells.put ((o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))).foldl
          (fun acc x => cfg.cells.put acc x.1 x.2) s.mem)
          (cfg.fullBar by_ bx (cfg.slot ko))
          (.of .nat (valFull cfg s by_ bx (cfg.slot ko) + cfg.bytesB))).cell p = s.mem.cell p := by
      intro p hnb' hnb
      rw [hval]; dsimp only [Option.getD]
      exact deliver_other_cell (by rw [htrB]; exact hnb') hnb
    refine {
      cursor := inv.cursor
      histShape := fun x hx => by
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.histShape x hx
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
            ⟨by_, bx, ko, o.start, hlt, Or.inr (by rw [hown, htrB])⟩)))))))
      fullBarMem := fun by' bx' sl => by
        dsimp only [SignalOp.apply]
        by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl
        · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
          rw [cfg.cells.read_same]
          congr 1
          unfold valFull tmaADeliv tmaBDeliv
          dsimp only
          rw [hdelivA_eq, hdelivB_eq, if_pos ⟨rfl, rfl, rfl⟩]
          unfold tmaADeliv tmaBDeliv pArr pIter; dsimp only; ring
        · have hne : cfg.fullBar by' bx' sl ≠ cfg.fullBar by_ bx (cfg.slot ko) := fun h => by
            have ⟨h1, h2, h3⟩ := cfg.fullBar_inj h; exact hs ⟨h1, h2, h3.symm⟩
          have hnb' : cfg.fullBar by' bx' sl ∉ (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs := fun hm => by
            have := space_of_mem_addrs hm; simp [GemmConfig.fullBar, GemmConfig.bSharedRegion] at this
          rw [hmem_other _ hnb' hne, inv.fullBarMem by' bx' sl]
          congr 1
          unfold valFull tmaADeliv tmaBDeliv
          dsimp only
          rw [hdelivA_eq, hdelivB_eq, if_neg hs, Nat.add_zero]; rfl
      emptyBarMem := fun by' bx' sl => by
        dsimp only [SignalOp.apply, valEmpty]
        have hnb' : cfg.emptyBar by' bx' sl ∉ (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs := fun hm => by
          have := space_of_mem_addrs hm; simp [GemmConfig.emptyBar, GemmConfig.bSharedRegion] at this
        rw [hmem_other _ hnb' (cfg.fullBar_ne_emptyBar by_ by' bx bx' (cfg.slot ko) sl).symm]
        exact inv.emptyBarMem by' bx' sl
      pendACount := fun by' bx' sl => by
        change (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivA cfg by' bx' sl) +
          (pre ++ post).countP (isPendA cfg by' bx' sl) = tmaAIssued cfg s by' bx' sl
        rw [hdelivA_eq, hpendA_eq]; exact inv.pendACount by' bx' sl
      pendBCount := fun by' bx' sl => by
        change (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivB cfg by' bx' sl) +
          (pre ++ post).countP (isPendB cfg by' bx' sl) = tmaBIssued cfg s by' bx' sl
        have h1 := hdelivB_eq by' bx' sl
        have h2 := hpendB_eq by' bx' sl
        have h3 := inv.pendBCount by' bx' sl
        omega
      cArr_le_pArr := inv.cArr_le_pArr
      cArr_le_delivA := fun by' bx' sl => by
        change cArr cfg s by' bx' sl ≤ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivA cfg by' bx' sl)
        rw [hdelivA_eq]; exact inv.cArr_le_delivA by' bx' sl
      cArr_le_delivB := fun by' bx' sl => by
        change cArr cfg s by' bx' sl ≤ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivB cfg by' bx' sl)
        rw [hdelivB_eq]; have := inv.cArr_le_delivB by' bx' sl; omega
      pWait_le_cArr := inv.pWait_le_cArr
      cWait_le_pArr := inv.cWait_le_pArr
      cWait_le_delivA := fun by' bx' sl => by
        change cWait cfg s by' bx' sl ≤ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivA cfg by' bx' sl)
        rw [hdelivA_eq]; exact inv.cWait_le_delivA by' bx' sl
      cWait_le_delivB := fun by' bx' sl => by
        change cWait cfg s by' bx' sl ≤ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP (isDelivB cfg by' bx' sl)
        rw [hdelivB_eq]; have := inv.cWait_le_delivB by' bx' sl; omega
      pendValid := fun o' ho' => by
        have hoS : o' ∈ s.pending := by
          rw [outstanding]
          rcases List.mem_append.1 ho' with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        obtain ⟨by', bx', ko', hlt', hown', hval', hstlt', htr'⟩ := inv.pendValid o' hoS
        refine ⟨by', bx', ko', hlt', hown', hval', by simp; omega, ?_⟩
        rcases htr' with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
        · exact Or.inl ⟨h1, by rw [getElem?_snoc_lt hstlt']; exact h2, h3⟩
        · exact Or.inr ⟨h1, by rw [getElem?_snoc_lt hstlt']; exact h2, h3⟩
      a_const := fun i hi j hj => by
        dsimp only [SignalOp.apply]
        rw [hmem_other _ (fun h => cfg.aGlobalAddr_not_written i j (Or.inr (Or.inl ⟨by_, bx, cfg.slot ko, h⟩)))
          (by intro h; cases h)]
        exact inv.a_const i hi j hj
      b_const := fun i hi j hj => by
        dsimp only [SignalOp.apply]
        rw [hmem_other _ (fun h => cfg.bGlobalAddr_not_written i j (Or.inr (Or.inl ⟨by_, bx, cfg.slot ko, h⟩)))
          (by intro h; cases h)]
        exact inv.b_const i hi j hj
      frame := fun p hp => by
        dsimp only [SignalOp.apply]
        rw [hmem_other p (fun h => hp (Or.inr (Or.inl ⟨by_, bx, cfg.slot ko, h⟩)))
          (fun h => hp (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, cfg.slot ko, Or.inl h⟩)))))]
        exact inv.frame p hp
      aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
        dsimp only [SignalOp.apply, tmaADeliv] at hpos ⊢
        have hnb' : (cfg.aSharedRegion by' bx' sl).addrAt [m, k] ∉
            (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs := by
          intro h
          obtain ⟨_, _, _, _, heq⟩ := cfg.mem_bSharedRegion_addrs.1 h
          rw [cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at heq
          exact aShared_reg_ne_bShared_reg (congrArg Addr.region heq)
        have hnb : (cfg.aSharedRegion by' bx' sl).addrAt [m, k] ≠ cfg.fullBar by_ bx (cfg.slot ko) := by
          intro h; have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.fullBar] at this
        rw [hmem_other _ hnb' hnb, hdelivA_eq]
        rw [hdelivA_eq] at hpos; rw [hpendA_eq] at hp0
        exact inv.aSharedVal by' bx' sl hpos hp0 m hm k hk
      bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
        dsimp only [SignalOp.apply, tmaBDeliv] at hpos ⊢
        by_cases hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl
        · obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
          have hdel : (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).countP
              (isDelivB cfg by' bx' (cfg.slot ko)) = ko / cfg.stages + 1 := by
            rw [hdelivB_eq, if_pos ⟨rfl, rfl, rfl⟩, hdB_eq]
          rw [hdel, Nat.add_sub_cancel, slot_mul_eq ko]
          rw [hval, htrB]; dsimp only [Option.getD]
          exact deliver_tmaB_shared (st := o.start) hlt inv.b_const hk hn
        · have hnb' : (cfg.bSharedRegion by' bx' sl).addrAt [k, n] ∉
              (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs := by
            intro h
            have h1 : (cfg.bSharedRegion by' bx' sl).addrAt [k, n] ∈ (cfg.bSharedRegion by' bx' sl).addrs :=
              cfg.mem_bSharedRegion_addrs.2 ⟨k, n, hk, hn, rfl⟩
            have ⟨e1, e2, e3⟩ := cfg.bSharedRegion_disjoint h1 h
            exact hs ⟨e1, e2, e3.symm⟩
          have hnb : (cfg.bSharedRegion by' bx' sl).addrAt [k, n] ≠ cfg.fullBar by_ bx (cfg.slot ko) := by
            intro h; have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.fullBar] at this
          rw [hmem_other _ hnb' hnb]
          have hdel := hdelivB_eq by' bx' sl; rw [if_neg hs, Nat.add_zero] at hdel
          have hpe := hpendB_eq by' bx' sl; rw [if_neg hs, Nat.add_zero] at hpe
          dsimp only at hp0
          rw [hdel] at hpos ⊢
          exact inv.bSharedVal by' bx' sl hpos (by omega) k hk n hn
      cLocalVal := fun by' bx' hclr m hm n hn => by
        dsimp only [SignalOp.apply]
        have hnb' : (cfg.cLocalRegion by' bx').addrAt [m, n] ∉
            (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs := by
          intro h; have := space_of_mem_addrs h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.bSharedRegion] at this
        have hnb : (cfg.cLocalRegion by' bx').addrAt [m, n] ≠ cfg.fullBar by_ bx (cfg.slot ko) := by
          intro h; have := congrArg Addr.space h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.fullBar] at this
        rw [hmem_other _ hnb' hnb]
        exact inv.cLocalVal by' bx' hclr m hm n hn
      cGlobalDone := fun by' bx' hdone m hm n hn => by
        dsimp only [SignalOp.apply]
        have hnb' : cfg.cGlobalAddr (by'.val * cfg.BM + m) (bx'.val * cfg.BN + n) ∉
            (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs := by
          intro h; have := space_of_mem_addrs h; simp [GemmConfig.cGlobalAddr, GemmConfig.bSharedRegion] at this
        rw [hmem_other _ hnb' (by intro h; cases h)]
        exact inv.cGlobalDone by' bx' hdone m hm n hn
      consArrCount := fun by' bx' sl => by rw [hconsArr_eq]; exact inv.consArrCount by' bx' sl
      delivAValid := fun i by' bx' ko' st hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩
        · obtain ⟨hst', hko', hg⟩ := inv.delivAValid i by' bx' ko' st hi
          exact ⟨hst', hko', by rw [getElem?_snoc_lt (Nat.lt_trans hst' hlti)]; exact hg⟩
        · exfalso; injection hEq with _ h2 _; rw [htrB] at h2; exact tmaATransfer_ne_tmaBTransfer.symm h2
      delivBValid := fun i by' bx' ko' st hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨rfl, hEq⟩
        · obtain ⟨hst', hko', hg⟩ := inv.delivBValid i by' bx' ko' st hi
          exact ⟨hst', hko', by rw [getElem?_snoc_lt (Nat.lt_trans hst' hlti)]; exact hg⟩
        · injection hEq with h1 h2 h3
          rw [hown] at h1; rw [htrB] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaBTransfer_inj h2
          subst h3
          exact ⟨hstlt, hlt, by rw [getElem?_snoc_lt hstlt]; exact hstB⟩
      delivAUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
        rw [getElem?_snoc_iff] at hi hj
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩ <;> [skip; (exfalso; injection hEq with _ h2 _; rw [htrB] at h2; exact tmaATransfer_ne_tmaBTransfer.symm h2)]
        rcases hj with ⟨_, hj⟩ | ⟨_, hEq⟩ <;> [skip; (exfalso; injection hEq with _ h2 _; rw [htrB] at h2; exact tmaATransfer_ne_tmaBTransfer.symm h2)]
        exact inv.delivAUnique i j by' bx' ko' st₁ st₂ hi hj
      delivBUnique := fun i j by' bx' ko' st₁ st₂ hi hj => by
        rw [getElem?_snoc_iff] at hi hj
        rcases hi with ⟨_, hi⟩ | ⟨rfl, hEq1⟩ <;> rcases hj with ⟨_, hj⟩ | ⟨rfl, hEq2⟩
        · exact inv.delivBUnique i j by' bx' ko' st₁ st₂ hi hj
        · exfalso; injection hEq2 with _ h2 _; rw [htrB] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaBTransfer_inj h2
          have := inv.delivB_lt i by_ bx ko st₁ hi; omega
        · exfalso; injection hEq1 with _ h2 _; rw [htrB] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaBTransfer_inj h2
          have := inv.delivB_lt j by_ bx ko st₂ hj; omega
        · rfl
      delivA_not_pend := fun i by' bx' ko' st hi o' ho' hown' => by
        have hoS : o' ∈ s.pending := by
          rw [outstanding]
          rcases List.mem_append.1 ho' with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
        · exact inv.delivA_not_pend i by' bx' ko' st hi o' hoS hown'
        · exfalso; injection hEq with _ h2 _; rw [htrB] at h2; exact tmaATransfer_ne_tmaBTransfer.symm h2
      delivB_not_pend := fun i by' bx' ko' st hi o' ho' hown' => by
        have hoS : o' ∈ s.pending := by
          rw [outstanding]
          rcases List.mem_append.1 ho' with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
        · exact inv.delivB_not_pend i by' bx' ko' st hi o' hoS hown'
        · injection hEq with _ h2 _; rw [htrB] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaBTransfer_inj h2
          intro htr'
          have hp0 : (pre ++ post).countP (isPendB cfg by_ bx (cfg.slot ko)) = 0 := by
            have := hpendB_eq by_ bx (cfg.slot ko); rw [if_pos ⟨rfl, rfl, rfl⟩] at this; omega
          have hpos : 0 < (pre ++ post).countP (isPendB cfg by_ bx (cfg.slot ko)) := by
            rw [List.countP_pos_iff]
            exact ⟨o', ho', by cases o'; dsimp at hown' htr'; subst hown' htr'; rw [isPendB_tmaB]; simp⟩
          omega
      initAfterProdWait := fun i by' bx' ko' hi => by
        rcases hi with hi | hi <;> (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq])
        · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inl hi)
          exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
        · obtain ⟨pw, hpw, hg⟩ := inv.initAfterProdWait i by' bx' ko' (Or.inr hi)
          exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlti)]; exact hg⟩
      prodWaitDone := fun by' bx' hp => by
        obtain ⟨pw, hpw, hg⟩ := inv.prodWaitDone by' bx' hp
        exact ⟨pw, by simp; omega, by rw [getElem?_snoc_lt hpw]; exact hg⟩
      prodWaitConsArrCount := fun i by' bx' ko' hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        rw [take_snoc_of_le (Nat.le_of_lt hlti)]
        exact inv.prodWaitConsArrCount i by' bx' ko' hi
      consWaitAfterDeliv := fun i by' bx' ko' hi e he => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        obtain ⟨⟨dA, stA, h1, h2⟩, ⟨dB, stB, h3, h4⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko' hi e he
        exact ⟨⟨dA, stA, h1, by rw [getElem?_snoc_lt (Nat.lt_trans h1 hlti)]; exact h2⟩,
               ⟨dB, stB, h3, by rw [getElem?_snoc_lt (Nat.lt_trans h3 hlti)]; exact h4⟩⟩
      consWaitDone := fun by' bx' hc => by
        obtain ⟨w, hw, hg⟩ := inv.consWaitDone by' bx' hc
        exact ⟨w, by simp; omega, by rw [getElem?_snoc_lt hw]; exact hg⟩
      gemmAfterConsWait := fun i by' bx' sl hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        rw [take_snoc_of_le (Nat.le_of_lt hlti)]
        obtain ⟨w, hw, hg⟩ := inv.gemmAfterConsWait i by' bx' sl hi
        exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
      consArrAfterConsWait := fun i by' bx' sl x hi his => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, rfl⟩
        · rw [take_snoc_of_le (Nat.le_of_lt hlti)]
          obtain ⟨w, hw, hg⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
          exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlti)]; exact hg⟩
        · simp [isConsArr_delivered] at his
      gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
        rw [getElem?_snoc_iff] at hi hca
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        rcases hca with ⟨hltca, hca⟩ | ⟨_, rfl⟩
        · rw [take_snoc_of_le (Nat.le_of_lt hlti), take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
          exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
        · simp [isConsArr_delivered] at his
      delivA_present := fun by' bx' sl e he => by
        dsimp only [tmaADeliv] at he; rw [hdelivA_eq] at he
        obtain ⟨d, st, hdl, hg⟩ := inv.delivA_present by' bx' sl e he
        exact ⟨d, st, by simp; omega, by rw [getElem?_snoc_lt hdl]; exact hg⟩
      delivB_present := fun by' bx' sl e he => by
        dsimp only [tmaBDeliv] at he; rw [hdelivB_eq] at he
        by_cases hlt' : e < tmaBDeliv cfg s by' bx' sl
        · obtain ⟨d, st, hdl, hg⟩ := inv.delivB_present by' bx' sl e hlt'
          exact ⟨d, st, by simp; omega, by rw [getElem?_snoc_lt hdl]; exact hg⟩
        · have hs : by' = by_ ∧ bx' = bx ∧ cfg.slot ko = sl := by
            by_contra hn; rw [if_neg hn] at he; omega
          obtain ⟨rfl, rfl, hsl⟩ := hs; subst hsl
          have heq : e = ko / cfg.stages := by rw [if_pos ⟨rfl, rfl, rfl⟩] at he; omega
          subst heq
          refine ⟨s.history.length, o.start, by simp, ?_⟩
          rw [getElem?_snoc_self, slot_mul_eq ko, hown, htrB]
      delivA_lt := fun i by' bx' ko' st hi => by
        dsimp only [tmaADeliv]; rw [hdelivA_eq]
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
        · exact inv.delivA_lt i by' bx' ko' st hi
        · exfalso; injection hEq with _ h2 _; rw [htrB] at h2; exact tmaATransfer_ne_tmaBTransfer.symm h2
      delivB_lt := fun i by' bx' ko' st hi => by
        dsimp only [tmaBDeliv]; rw [hdelivB_eq]
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
        · have := inv.delivB_lt i by' bx' ko' st hi; omega
        · injection hEq with _ h2 _; rw [htrB] at h2
          obtain ⟨rfl, rfl, rfl⟩ := tmaBTransfer_inj h2
          rw [if_pos ⟨rfl, rfl, rfl⟩, hdB_eq]; omega
      noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨_, hEq⟩ <;> [skip; cases hEq]
        rw [take_snoc_of_le (Nat.le_of_lt hlti)]
        exact inv.noGemmAtCurrentEpoch by' bx' sl hcond i hi
    }

/-! ## 4. Whole-Run Invariant & Universal Postcondition (`wsGemmLaunch_post`) -/

theorem wsInv_step {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s t : Config WsPC} {ch : Choice}
    (inv : WsInv cfg r A B init s) (st : step (wsGemmLaunch cfg r) s ch t) :
    WsInv cfg r A B init t := by
  cases st with
  | segment atPC code owner access success =>
    exact wsInv_step_segment inv atPC code owner access success
  | fire atPC owned events =>
    exact wsInv_step_fire inv atPC owned events
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact wsInv_step_deliver inv outstanding bound counter ordered disjointSignal access free

theorem wsInv_run {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} (hinit : cfg.ValidGemmInit A B init)
    {sched : Schedule} {f : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched f) :
    WsInv cfg r A B init f := by
  have go : ∀ {s t : Config WsPC} {cs : Schedule},
      WsInv cfg r A B init s → Run (wsGemmLaunch cfg r) s cs t → WsInv cfg r A B init t := by
    intro s t cs hs hr
    induction hr with
    | nil => exact hs
    | cons st _ ih => exact ih (wsInv_step hs st)
  exact go (wsInv_init hinit) hrun

/-- **Universal Postcondition of `wsGemmLaunch` (`#253`, ALL `stages ≥ 1`, ALL schedules):**
On every complete schedule of `wsGemmLaunch cfg r` from `ValidGemmInit cfg A B init`,
every `(i, j)` cell of `C` equals `.of .fp16 (some (matmulSpec A B i j))`, and every
exterior cell outside `WrittenByGemm cfg` is unchanged from `init`. -/
theorem wsGemmLaunch_post {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} (hinit : cfg.ValidGemmInit A B init)
    {sched : Schedule} {final : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched final)
    (hcomp : Complete final) :
    (∀ (i : Fin cfg.M) (j : Fin cfg.N),
      final.mem.cell (cfg.cGlobalAddr i.val j.val) =
        .of .fp16 (some (cfg.matmulSpec A B i.val j.val))) ∧
    (∀ p, ¬ cfg.WrittenByGemm p → final.mem.cell p = init.cell p) := by
  have inv := wsInv_run hinit hrun
  refine ⟨fun i j => ?_, inv.frame⟩
  obtain ⟨by_, bx, m, n, hm, hn, hi, hj⟩ := cfg.decompose_output_idx i j
  rw [← hi, ← hj]
  exact inv.cGlobalDone by_ bx (hcomp.1 (cfg.consActor by_ bx)) m hm n hn

end WarpSpecialized
end VeriTile.Bench.Equiv.GemmWarpSpecialized
