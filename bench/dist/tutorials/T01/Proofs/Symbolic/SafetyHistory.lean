import bench.dist.tutorials.T01.Proofs.Symbolic.SafetyGrid
import bench.dist.tutorials.T01.Proofs.Symbolic.State

/-! The symbolic history invariant joins the compiled source state and the
program-order / release-acquire history for each queue cell. Its induction
considers every segment and fire, including all barriers and fences. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open ConsumerOutput (physicalWriter)
open SlotProtocol (Cursors Ordered)
open private T01HB T01NoRace t01HB_to_hb hb_append hb_program_order
  t01HB_of_readsFrom slotTotal_of_ordered from bench.dist.tutorials.T01.Proofs.WholeJudgment

variable {g : Cfg}

structure HistInv (rd : DL.WaitReading) (initial : DistState) (s : Config Cursor)
    (ph : CTA g → Phase) : Prop where
  state : StateInv (g := g) rd initial s ph
  accessClass : ∀ (i : Nat) x p ak am, s.history[i]? = some x → x.access p ak am →
    (p.region = "input" ∧ ak.writes = Bool.false) ∨
    (p.region = "signal" ∧ ∃ ord, am = .atomic .sys ord) ∨
    (∃ (d : Fin g.n) (item : Item g) (lane : Fin tileWidth),
      p = ⟨.global d.val, "output", item.val * tileWidth + lane.val⟩ ∧ OutputPast ph d item) ∨
    (∃ (d : Fin g.n) (sl : Fin slots) (lane : Fin tileWidth),
      p = queueCell d sl lane)
  slotHB : ∀ (d : Fin g.n) (sl : Fin slots),
    SlotHB rd s.history d sl (slotTotal ph d sl / 3) (slotTotal ph d sl % 3)
  noRace : T01NoRace (hostLaunch g rd physicalWriter) s.history

theorem step_actor_eq {rd initial s t ph ph'} {q q0 : CTA g}
    (inv : StateInv (g := g) rd initial s ph) (inv' : StateInv (g := g) rd initial t ph')
    (hpcOther : ∀ a ≠ ctaAgent q, t.pc a = s.pc a)
    (hdec : remaining q0 (ph' q0) + 1 = remaining q0 (ph q0)) : q0 = q := by
  by_contra hne
  have ha : ctaAgent q0 ≠ ctaAgent q := fun h => hne (ctaAgent_injective h)
  have heq := hpcOther (ctaAgent q0) ha
  rw [(inv.ctas q0).2.1, (inv'.ctas q0).2.1] at heq
  exact expectedPC_ne_of_remaining_dec hdec heq

theorem ordered_wait_match {rd initial s ph} (hinit : HostInit g initial)
    (inv : StateInv (g := g) rd initial s ph) (q : CTA g) (j : Nat) (hph : ph q = .iter j .waitWait)
    {wPhys : Nat} (hread : (s.mem.cell (sig (destRank q) (itemOf q j % slots))).readAs .nat = some wPhys)
    (hen : (waitCmp rd).holds wPhys (if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1)) :
    let d := destRank q
    let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    let word := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
    slotTotal ph d sl / 3 = word ∧ slotTotal ph d sl % 3 = 0 ∧ turnActor d sl word = ctaAgent q := by
  let d := destRank q
  let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
  obtain ⟨w0, hw0, ho⟩ := stateInv_represented hinit inv d sl
  change (s.mem.cell (sig d sl.val)).readAs .nat = some w0 at hw0
  rw [hread] at hw0; cases hw0
  have hge : (if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1) ≤ wPhys := by
    cases rd <;> simp [waitCmp, Cmp.holds] at hen <;> omega
  obtain ⟨hw, hr⟩ := slotTotal_of_ordered ho
  change slotTotal ph d sl / 3 = wPhys at hw
  change slotTotal ph d sl % 3 = (if wPhys % 2 = 0 then (gridOf ph (d, sl.val)).producer % 3 else (gridOf ph (d, sl.val)).consumer % 3) at hr
  by_cases hp : isProd q = Bool.true
  · have hpc : prodCTA d sl = q := prodCTA_of_cta hp j
    have hcur : (gridOf ph (d, sl.val)).producer = 3 * (itemOf q j / slots) := by
      have hsl : sl.val < slots := sl.isLt
      simp only [gridOf, hsl, dite_true]
      have hpc' : prodCTA d ⟨sl.val, hsl⟩ = q := hpc
      rw [hpc', hph]; simp [slotCursor, sl, slots]
    simp only [hp, ite_true] at hge ⊢
    dsimp only at ho
    rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
    · have hweq' : wPhys = 2 * (itemOf q j / slots) := by omega
      subst hweq'
      refine ⟨hw, ?_, by simp only [turnActor]; rw [if_pos (by omega)]; exact congrArg ctaAgent hpc⟩
      rw [hr]; simp [hcur]
    · omega
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hcc : consCTA d sl = q := consCTA_of_cta hhp j
    have hcur : (gridOf ph (d, sl.val)).consumer = 3 * (itemOf q j / slots) := by
      have hsl : sl.val < slots := sl.isLt
      simp only [gridOf, hsl, dite_true]
      have hcc' : consCTA d ⟨sl.val, hsl⟩ = q := hcc
      rw [hcc', hph]; simp [slotCursor, sl, slots]
    simp only [hhp, Bool.false_eq_true, ite_false] at hge ⊢
    dsimp only at ho
    rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
    · omega
    · have hweq' : wPhys = 2 * (itemOf q j / slots) + 1 := by omega
      subst hweq'
      refine ⟨hw, ?_, by simp only [turnActor]; rw [if_neg (by omega)]; exact congrArg ctaAgent hcc⟩
      rw [hr]; simp [hcur]

theorem ordered_active_match {rd initial s ph} (hinit : HostInit g initial)
    (inv : StateInv (g := g) rd initial s ph) (q : CTA g) (j : Nat) (k : StepKind)
    (hph : ph q = .iter j k) (hk : k = .waitReady ∨ k = .setWait) :
    let d := destRank q
    let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    let word := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
    let r := match k with | .waitReady => 1 | _ => 2
    slotTotal ph d sl / 3 = word ∧ slotTotal ph d sl % 3 = r ∧ turnActor d sl word = ctaAgent q := by
  let d := destRank q
  let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
  obtain ⟨w0, _, ho⟩ := stateInv_represented hinit inv d sl
  dsimp only at ho
  obtain ⟨hw, hr⟩ := slotTotal_of_ordered ho
  change slotTotal ph d sl / 3 = w0 at hw
  change slotTotal ph d sl % 3 = (if w0 % 2 = 0 then (gridOf ph (d, sl.val)).producer % 3 else (gridOf ph (d, sl.val)).consumer % 3) at hr
  by_cases hp : isProd q = Bool.true
  · have hpc : prodCTA d sl = q := prodCTA_of_cta hp j
    rcases hk with rfl | rfl
    · have hcur : (gridOf ph (d, sl.val)).producer = 3 * (itemOf q j / slots) + 1 := by
        have hsl : sl.val < slots := sl.isLt
        simp only [gridOf, hsl, dite_true]
        have hpc' : prodCTA d ⟨sl.val, hsl⟩ = q := hpc
        rw [hpc', hph]; simp [slotCursor, sl, slots]
      rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
      · have hwEq : w0 = 2 * (itemOf q j / slots) := by rw [hweq, ← hdiv, hcur, Nat.mul_add_div (by decide : 0 < 3)]; rfl
        subst hwEq; simp only [hp, ite_true]
        refine ⟨hw, by rw [hr]; simp [hcur], by simp only [turnActor]; rw [if_pos (by omega)]; exact congrArg ctaAgent hpc⟩
      · rw [hcur] at hpm; omega
    · have hcur : (gridOf ph (d, sl.val)).producer = 3 * (itemOf q j / slots) + 2 := by
        have hsl : sl.val < slots := sl.isLt
        simp only [gridOf, hsl, dite_true]
        have hpc' : prodCTA d ⟨sl.val, hsl⟩ = q := hpc
        rw [hpc', hph]; simp [slotCursor, sl, slots]
      rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
      · have hwEq : w0 = 2 * (itemOf q j / slots) := by rw [hweq, ← hdiv, hcur, Nat.mul_add_div (by decide : 0 < 3)]; rfl
        subst hwEq; simp only [hp, ite_true]
        refine ⟨hw, by rw [hr]; simp [hcur], by simp only [turnActor]; rw [if_pos (by omega)]; exact congrArg ctaAgent hpc⟩
      · rw [hcur] at hpm; omega
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hcc : consCTA d sl = q := consCTA_of_cta hhp j
    rcases hk with rfl | rfl
    · have hcur : (gridOf ph (d, sl.val)).consumer = 3 * (itemOf q j / slots) + 1 := by
        have hsl : sl.val < slots := sl.isLt
        simp only [gridOf, hsl, dite_true]
        have hcc' : consCTA d ⟨sl.val, hsl⟩ = q := hcc
        rw [hcc', hph]; simp [slotCursor, sl, slots]
      rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
      · rw [hcur] at hc; omega
      · have hwEq : w0 = 2 * (itemOf q j / slots) + 1 := by rw [hweq, hcur, Nat.mul_add_div (by decide : 0 < 3)]; rfl
        subst hwEq; simp only [hhp, Bool.false_eq_true, ite_false]
        refine ⟨hw, by rw [hr]; simp [hcur], by simp only [turnActor]; rw [if_neg (by omega)]; exact congrArg ctaAgent hcc⟩
    · have hcur : (gridOf ph (d, sl.val)).consumer = 3 * (itemOf q j / slots) + 2 := by
        have hsl : sl.val < slots := sl.isLt
        simp only [gridOf, hsl, dite_true]
        have hcc' : consCTA d ⟨sl.val, hsl⟩ = q := hcc
        rw [hcc', hph]; simp [slotCursor, sl, slots]
      rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
      · rw [hcur] at hc; omega
      · have hwEq : w0 = 2 * (itemOf q j / slots) + 1 := by rw [hweq, hcur, Nat.mul_add_div (by decide : 0 < 3)]; rfl
        subst hwEq; simp only [hhp, Bool.false_eq_true, ite_false]
        refine ⟨hw, by rw [hr]; simp [hcur], by simp only [turnActor]; rw [if_neg (by omega)]; exact congrArg ctaAgent hcc⟩

theorem histInv_init (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    HistInv (g := g) rd initial ((hostLaunch g rd physicalWriter).initial initial) (fun _ => .entry) where
  state := stateInv_init rd hinit
  accessClass := fun _ _ _ _ _ hi => by simp [Launch.initial] at hi
  slotHB := fun d sl => by
    have htot : slotTotal (g := g) (fun _ => .entry) d sl = 0 := by simp [slotTotal, gridOf_init]
    rw [htot]
    refine ⟨fun _ _ _ _ _ _ hi => by simp [Launch.initial] at hi, fun h => by omega⟩
  noRace := fun _ _ _ _ _ _ _ _ _ _ hi => by simp [Launch.initial] at hi

theorem histInv_step_noop {rd initial s t ph ph' q}
    (hinv : HistInv (g := g) rd initial s ph) (inv' : StateInv (g := g) rd initial t ph')
    (hother : ∀ q' ≠ q, ph' q' = ph q')
    (hdec : remaining q (ph' q) + 1 = remaining q (ph q))
    {occ : Occurrence}
    (hhist : t.history = s.history ++ [occ])
    (hgridEq : gridOf ph' = gridOf ph)
    (hnoAcc : ∀ p ak am, ¬ occ.access p ak am) :
    HistInv (g := g) rd initial t ph' where
  state := inv'
  accessClass := fun (i : Nat) x p ak am hi hacc => by
    rw [hhist] at hi
    have hilt : i < s.history.length ∨ i = s.history.length := by
      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
    rcases hilt with hilt | rfl
    · rw [List.getElem?_append_left hilt] at hi
      rcases hinv.accessClass i x p ak am hi hacc with h1 | h2 | ⟨d, item, lane, hp, hpast⟩ | h4
      · exact Or.inl h1
      · exact Or.inr (Or.inl h2)
      · exact Or.inr (Or.inr (Or.inl ⟨d, item, lane, hp,
          outputPast_mono (fun q' => (hinv.state.ctas q').1) (fun q' => (inv'.ctas q').1) hother hdec hpast⟩))
      · exact Or.inr (Or.inr (Or.inr h4))
    · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
      exact False.elim (hnoAcc p ak am hacc)
  slotHB := fun d sl => by
    have htot : slotTotal ph' d sl = slotTotal ph d sl := by simp [slotTotal, hgridEq]
    rw [hhist, htot]
    exact slotHB_append_untouched (hinv.slotHB d sl)
      (fun ak am lane => hnoAcc _ ak am)
      (fun ak am hacc => False.elim (hnoAcc _ ak am hacc))
  noRace := by
    rw [hhist]
    exact noRace_append_of_new hinv.noRace (fun _ _ p _ ak' _ am' _ _ _ hacc =>
      False.elim (hnoAcc p ak' am' hacc))

set_option maxHeartbeats 2200000 in
theorem histInv_step {rd initial s c t ph} (hinit : HostInit g initial)
    (hinv : HistInv (g := g) rd initial s ph)
    (hst : step (hostLaunch g rd physicalWriter) s c t) :
    ∃ ph', HistInv (g := g) rd initial t ph' := by
  let l := hostLaunch g rd physicalWriter
  have inv := hinv.state
  obtain ⟨ph', inv', q0, hother, hdec⟩ := stateInv_step inv hst
  refine ⟨ph', ?_⟩
  cases hst with
  | @deliver pre post o b old hout =>
    rw [inv.pending] at hout; cases pre <;> simp at hout
  | @segment a pc seg mem hatPC hcode howner _ hok =>
    have hex : ∃ q : CTA g, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    have hq0 : q0 = q := step_actor_eq inv inv' (fun b hne => Function.update_of_ne hne ..) hdec
    subst q0
    obtain ⟨hval, hpcq, hregq⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | done => rw [hph] at hatPC; cases hatPC
    | entry =>
      rw [hph] at hatPC
      have hpcEq : pc = (body g.n q.1.val).start := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
      subst hpcEq; subst hcode
      have hloc : DistState.SameLocal (ctaAgent q) (hostState g) s.mem := by simpa [PhaseRegs, hph] using hregq
      obtain ⟨evalState, code, hprep, hpure, _, _⟩ := entry_prepare rd q s.mem hloc
      obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
        pure_segment_info rd q (body g.n q.1.val).start s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
      have hph' : ph' = Function.update ph q (.iter 0 .waitWait) :=
        update_phase_of_dec hother (inv'.ctas q).1 (iterCount_pos q)
          (by have hpos := iterCount_pos q; rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
      have hgridEq : gridOf ph' = gridOf ph := by
        rw [hph']
        exact gridOf_update_same ph q (.iter 0 .waitWait) (fun p hp32 hown => by rw [hph]; exact slotCursor_entry_to_wait0 q hp32 hown)
      exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
        cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      have hlive : LiveRegs q j (s.mem.view (ctaAgent q)) := by simpa [PhaseRegs, hph] using hregq
      rw [hph] at hatPC
      cases kind with
      | waitWait | arrWait | phaseWait | shmemWait | sysWait | setWait =>
        simp [expectedPC] at hatPC
      | arrReady =>
        have hpcEq : pc = curArrReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        have hprep := arrReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
          pure_segment_info rd q (curArrReady q j) s.mem inv.numRanks rfl rfl _ [] _ hprep rfl
        have hph' : ph' = Function.update ph q (.iter j .phaseWait) :=
          update_phase_of_dec hother (inv'.ctas q).1 hj
            (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
        have hgridEq : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .phaseWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
          cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | phaseReady =>
        have hpcEq : pc = curPhaseReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        have hprep := phaseReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
          pure_segment_info rd q (curPhaseReady q j) s.mem inv.numRanks rfl rfl _ [] _ hprep rfl
        have hph' : ph' = Function.update ph q (.iter j .shmemWait) :=
          update_phase_of_dec hother (inv'.ctas q).1 hj
            (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
        have hgridEq : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .shmemWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
          cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | shmemReady =>
        have hpcEq : pc = curShmemReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        have hprep := shmemReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
          pure_segment_info rd q (curShmemReady q j) s.mem inv.numRanks rfl rfl _ [] _ hprep rfl
        have hph' : ph' = Function.update ph q (.iter j .sysWait) :=
          update_phase_of_dec hother (inv'.ctas q).1 hj
            (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
        have hgridEq : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .sysWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
          cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | sysReady =>
        have hpcEq : pc = curSysReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        obtain ⟨evalState, code, hprep, hpure, _, _⟩ := sysReady_prepare rd q hj (s.mem.view (ctaAgent q)) hlive
        obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
          pure_segment_info rd q (curSysReady q j) s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
        have hph' : ph' = Function.update ph q (.iter j .setWait) :=
          update_phase_of_dec hother (inv'.ctas q).1 hj
            (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
        have hgridEq : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .setWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
          cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | setReady =>
        have hpcEq : pc = curSetReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        by_cases hn : j + 1 < iterCount q
        · obtain ⟨evalState, code, hprep, hpure, _, _⟩ := setReady_prepare_next rd q hn (s.mem.view (ctaAgent q)) hlive
          obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
            pure_segment_info rd q (curSetReady q j) s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
          have hph' : ph' = Function.update ph q (.iter (j + 1) .waitWait) :=
            update_phase_of_dec hother (inv'.ctas q).1 hn
              (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
          have hgridEq : gridOf ph' = gridOf ph := by
            rw [hph']
            exact gridOf_update_same ph q (.iter (j + 1) .waitWait) (fun p hp32 hown => by
              rw [hph]; exact slotCursor_setReady_to_next q hn hp32 hown)
          exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
            cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
        · have hlast : j + 1 = iterCount q := by omega
          have hprep := setReady_prepare_done rd q hlast (s.mem.view (ctaAgent q))
          obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
            pure_segment_info rd q (curSetReady q j) s.mem inv.numRanks rfl rfl _ [] none hprep rfl
          have hph' : ph' = Function.update ph q .done :=
            update_phase_of_dec hother (inv'.ctas q).1 trivial
              (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
          have hgridEq : gridOf ph' = gridOf ph := by
            rw [hph']
            exact gridOf_update_same ph q .done (fun p hp32 hown => by
              rw [hph]; exact slotCursor_setReady_to_done q hlast hp32 hown)
          exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
            cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | waitReady =>
        -- The wait has fired and the next segment copies the payload.
        have hpcEq : pc = curWaitReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        obtain ⟨_, _, _, _, _, _, _, _, hfoot⟩ := payload_prepare rd q hj s.mem inv.numRanks hlive
        have hph' : ph' = Function.update ph q (.iter j .arrWait) :=
          update_phase_of_dec hother (inv'.ctas q).1 hj
            (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
        let d0 := destRank q
        let sl0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
        let word0 := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
        obtain ⟨hw0, hr0, hact0⟩ := ordered_active_match hinit inv q j .waitReady hph (Or.inl rfl)
        change slotTotal ph d0 sl0 / 3 = word0 at hw0
        change slotTotal ph d0 sl0 % 3 = 1 at hr0
        have hslot0 : SlotHB rd s.history d0 sl0 word0 1 := by
          simpa only [hw0, hr0] using hinv.slotHB d0 sl0
        obtain ⟨curWait, hcwLt, hcwProg, hcwHB⟩ := hslot0
        have htot_eq : ∀ (d : Fin g.n) (sl : Fin slots),
            slotTotal ph' d sl = if (d, sl) = (d0, sl0) then slotTotal ph d sl + 1 else slotTotal ph d sl :=
          slotTotal_update hph hph' (by simp [slotCursor])
        let occ := Occurrence.segment (ctaAgent q)
          ((((hostLaunch g rd physicalWriter).program (ctaAgent q)).segment (curWaitReady q j)).reads s.mem)
          ((((hostLaunch g rd physicalWriter).program (ctaAgent q)).segment (curWaitReady q j)).writes s.mem)
        have hocc_acc : ∀ p ak am, occ.access p ak am →
            (isProd q = Bool.true ∧
              ((ak = .load ∧ am = .plain ∧ ∃ k : Fin 128, p = ⟨.global q.1.val, "input", itemOf q j * 128 + k.val⟩) ∨
               (ak = .store ∧ am = .plain ∧ ∃ k : Fin 128, p = queueCell d0 sl0 k))) ∨
            (isProd q = Bool.false ∧
              ((ak = .load ∧ am = .plain ∧ ∃ k : Fin 128, p = queueCell d0 sl0 k) ∨
               (ak = .store ∧ am = .plain ∧ ∃ k : Fin 128, p = ⟨.global d0.val, "output", itemOf q j * 128 + k.val⟩))) := by
          intro p ak am hacc
          by_cases hp : isProd q = Bool.true
          · left; refine ⟨hp, ?_⟩
            obtain ⟨hR, hW⟩ := by simpa [hp] using hfoot
            cases ak <;> cases am <;> simp [occ, Occurrence.access] at hacc
            · left; exact ⟨rfl, rfl, hR p hacc⟩
            · right; exact ⟨rfl, rfl, by simpa [queueCell, d0, sl0, tileWidth] using hW p hacc⟩
          · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
            right; refine ⟨hhp, ?_⟩
            obtain ⟨hR, hW⟩ := by simpa [hhp] using hfoot
            cases ak <;> cases am <;> simp [occ, Occurrence.access] at hacc
            · left; exact ⟨rfl, rfl, by simpa [queueCell, d0, sl0, tileWidth] using hR p hacc⟩
            · right; exact ⟨rfl, rfl, hW p hacc⟩
        refine ⟨inv', ?_, ?_, ?_⟩
        · -- accessClass
          intro (i : Nat) x p ak am hi hacc
          have hilt : i < s.history.length ∨ i = s.history.length := by
            have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
          rcases hilt with hilt | rfl
          · rw [List.getElem?_append_left hilt] at hi
            rcases hinv.accessClass i x p ak am hi hacc with h1 | h2 | ⟨d, item, lane, hp, hpast⟩ | h4
            · exact Or.inl h1
            · exact Or.inr (Or.inl h2)
            · exact Or.inr (Or.inr (Or.inl ⟨d, item, lane, hp,
                outputPast_mono (fun q' => (inv.ctas q').1) (fun q' => (inv'.ctas q').1) hother hdec hpast⟩))
            · exact Or.inr (Or.inr (Or.inr h4))
          · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
            rcases hocc_acc p ak am hacc with ⟨_, ⟨rfl, rfl, k, rfl⟩ | ⟨rfl, rfl, k, rfl⟩⟩ |
                ⟨hhp, ⟨rfl, rfl, k, rfl⟩ | ⟨rfl, rfl, k, rfl⟩⟩
            · exact Or.inl ⟨rfl, rfl⟩
            · exact Or.inr (Or.inr (Or.inr ⟨d0, sl0, k, rfl⟩))
            · exact Or.inr (Or.inr (Or.inr ⟨d0, sl0, k, rfl⟩))
            · refine Or.inr (Or.inr (Or.inl ⟨d0, ⟨itemOf q j, itemOf_bound hj⟩, k, rfl, ?_⟩))
              unfold OutputPast
              dsimp only
              have hcc : consCTA d0 ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩ = q := consCTA_of_cta hhp j
              have hdiv : itemOf q j / consumers = j := by
                have hge : ¬ q.2.val < producers := by simpa [isProd] using hhp
                have hlt : q.2.val < producers + consumers := q.2.isLt
                simp only [itemOf, rolePid, strideOf, producers, consumers] at hge hlt ⊢
                simp only [hge, ite_false]
                omega
              rw [hcc, hph', Function.update_self, hdiv]
              exact Or.inr ⟨rfl, by simp [StepKind.ord]⟩
        · -- slotHB
          intro d sl
          rw [htot_eq d sl]
          by_cases heq : (d, sl) = (d0, sl0)
          · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
            simp only [ite_true]
            have hw' : (slotTotal ph d0 sl0 + 1) / 3 = word0 := by omega
            have hr' : (slotTotal ph d0 sl0 + 1) % 3 = 2 := by omega
            rw [hw', hr']
            unfold SlotHB
            refine ⟨s.history.length, by simp, ?_, ?_⟩
            · rw [List.getElem?_append_right (le_refl _)]; simp [Occurrence.program?]
              exact hact0.symm
            · intro (i : Nat) x ak am lane hi hacc
              have hilt : i < s.history.length ∨ i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
              rcases hilt with hilt | rfl
              · right
                rw [List.getElem?_append_left hilt] at hi
                have h1 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) i curWait :=
                  hb_append (hcwHB i x ak am lane hi hacc)
                obtain ⟨cwOcc, hcwAt, hcwP⟩ := Option.bind_eq_some_iff.mp hcwProg
                have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) curWait s.history.length :=
                  hb_program_order (y := occ) hcwLt
                    (by rw [List.getElem?_append_left hcwLt]; exact hcwAt)
                    (by rw [List.getElem?_append_right (le_refl _)]; simp)
                    (hcwP.trans (congrArg some hact0)) rfl
                exact h1.trans h2
              · exact Or.inl rfl
          · simp only [heq, ite_false]
            exact slotHB_append_untouched (hinv.slotHB d sl)
              (fun ak am lane hacc => by
                rcases hocc_acc _ ak am hacc with ⟨_, ⟨_, _, k, hq⟩ | ⟨_, _, k, hq⟩⟩ |
                    ⟨_, ⟨_, _, k, hq⟩ | ⟨_, _, k, hq⟩⟩
                · exact (by decide : ("queue" : RegionName) ≠ "input") (congrArg Addr.region hq)
                · obtain ⟨rfl, rfl, _⟩ := queueCell_inj hq; exact heq rfl
                · obtain ⟨rfl, rfl, _⟩ := queueCell_inj hq; exact heq rfl
                · exact (by decide : ("queue" : RegionName) ≠ "output") (congrArg Addr.region hq))
              (fun ak am hacc => by
                rcases hocc_acc _ ak am hacc with ⟨_, ⟨_, _, k, hq⟩ | ⟨_, _, k, hq⟩⟩ |
                    ⟨_, ⟨_, _, k, hq⟩ | ⟨_, _, k, hq⟩⟩
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "input") (congrArg Addr.region hq))
                · exact False.elim (sig_ne_queueCell d d0 sl.val sl0 k hq)
                · exact False.elim (sig_ne_queueCell d d0 sl.val sl0 k hq)
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "output") (congrArg Addr.region hq)))
        · -- noRace
          apply noRace_append_of_new hinv.noRace
          intro (i : Nat) x p ak ak' am am' hilt hi hax hay hwr _
          rcases hocc_acc p ak' am' hay with ⟨_, ⟨rfl, rfl, k, rfl⟩ | ⟨rfl, rfl, k, rfl⟩⟩ |
              ⟨hhp, ⟨rfl, rfl, k, rfl⟩ | ⟨rfl, rfl, k, rfl⟩⟩
          · -- producer input load: no earlier write to input
            rcases hinv.accessClass i x _ ak am hi hax with ⟨_, hnw⟩ | ⟨hreg, _⟩ | ⟨_, _, _, hreg, _⟩ | ⟨_, _, _, hreg⟩
            · rw [hnw] at hwr; simp [AccessKind.writes] at hwr
            · exact False.elim ((by decide : ("input" : RegionName) ≠ "signal") hreg)
            · exact False.elim ((by decide : ("input" : RegionName) ≠ "output") (congrArg Addr.region hreg))
            · exact False.elim ((by decide : ("input" : RegionName) ≠ "queue") (congrArg Addr.region hreg))
          · -- producer queue write: ordered after curWait -> curPay
            have h1 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 k) i curWait :=
              hb_append (hcwHB i x ak am k hi hax)
            obtain ⟨cwOcc, hcwAt, hcwP⟩ := Option.bind_eq_some_iff.mp hcwProg
            have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 k) curWait s.history.length :=
              hb_program_order (y := occ) hcwLt
                (by rw [List.getElem?_append_left hcwLt]; exact hcwAt)
                (by rw [List.getElem?_append_right (le_refl _)]; simp)
                (hcwP.trans (congrArg some hact0)) rfl
            exact h1.trans h2
          · -- consumer queue load: ordered after curWait -> curPay
            have h1 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 k) i curWait :=
              hb_append (hcwHB i x ak am k hi hax)
            obtain ⟨cwOcc, hcwAt, hcwP⟩ := Option.bind_eq_some_iff.mp hcwProg
            have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 k) curWait s.history.length :=
              hb_program_order (y := occ) hcwLt
                (by rw [List.getElem?_append_left hcwLt]; exact hcwAt)
                (by rw [List.getElem?_append_right (le_refl _)]; simp)
                (hcwP.trans (congrArg some hact0)) rfl
            exact h1.trans h2
          · -- consumer output write: no earlier access to this output cell.
            rcases hinv.accessClass i x _ ak am hi hax with ⟨hreg, _⟩ | ⟨hreg, _⟩ | ⟨d', item', lane', hpEq, hpast⟩ | ⟨_, _, _, hreg⟩
            · exact False.elim ((by decide : ("output" : RegionName) ≠ "input") hreg)
            · exact False.elim ((by decide : ("output" : RegionName) ≠ "signal") hreg)
            · simp only [Addr.mk.injEq, Space.global.injEq, true_and] at hpEq
              have hdEq : d' = d0 := Fin.ext hpEq.1.symm
              have hk1 : k.val < 128 := k.isLt
              have hk2 : lane'.val < 128 := lane'.isLt
              have hoffEq : itemOf q j * 128 + k.val = item'.val * 128 + lane'.val := hpEq.2
              have hiEq : item'.val = itemOf q j := by omega
              subst hdEq
              unfold OutputPast at hpast
              dsimp only at hpast
              have hcc : consCTA d0 ⟨item'.val % slots, Nat.mod_lt _ (by decide)⟩ = q := by
                have hslotEq : (⟨item'.val % slots, Nat.mod_lt _ (by decide)⟩ : Fin slots) =
                    ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩ := Fin.ext (by rw [hiEq])
                rw [hslotEq]; exact consCTA_of_cta hhp j
              have hdiv : item'.val / consumers = j := by
                rw [hiEq]
                have hge : ¬ q.2.val < producers := by simpa [isProd] using hhp
                have hlt : q.2.val < producers + consumers := q.2.isLt
                simp only [itemOf, rolePid, strideOf, producers, consumers] at hge hlt ⊢
                simp only [hge, ite_false]; omega
              rw [hcc, hph, hdiv] at hpast
              simp [StepKind.ord] at hpast
            · exact False.elim ((by decide : ("output" : RegionName) ≠ "queue") (congrArg Addr.region hreg))
  | @fire a h tL k final values hatPC _ hevents =>
    have hex : ∃ q : CTA g, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    have hq0 : q0 = q := step_actor_eq inv inv' (fun b hne => Function.update_of_ne hne ..) hdec
    subst q0
    obtain ⟨hval, hpcq, _⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | done => rw [hph] at hatPC; cases hatPC
    | entry => rw [hph] at hatPC; cases hatPC
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      rw [hph] at hatPC
      cases kind with
      | waitReady | arrReady | phaseReady | shmemReady | sysReady | setReady =>
        simp [expectedPC] at hatPC
      | arrWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have hph' : ph' = Function.update ph q (.iter j .arrReady) :=
              update_phase_of_dec hother (inv'.ctas q).1 hj
                (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
            have hgridEq : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .arrReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
              simp [Occurrence.access, arrEv, Event.accesses, Bump.accesses] at hacc)
      | phaseWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have hph' : ph' = Function.update ph q (.iter j .phaseReady) :=
              update_phase_of_dec hother (inv'.ctas q).1 hj
                (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
            have hgridEq : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .phaseReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
              simp [Occurrence.access, phaseWaitEv, Event.accesses] at hacc)
      | shmemWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have hph' : ph' = Function.update ph q (.iter j .shmemReady) :=
              update_phase_of_dec hother (inv'.ctas q).1 hj
                (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
            have hgridEq : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .shmemReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
              simp [Occurrence.access, shmemEv, Event.accesses] at hacc)
      | sysWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have hph' : ph' = Function.update ph q (.iter j .sysReady) :=
              update_phase_of_dec hother (inv'.ctas q).1 hj
                (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
            have hgridEq : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .sysReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
              simp [Occurrence.access, sysEv, Event.accesses] at hacc)
      | waitWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | wait _ _ _ _ _ old hread hen =>
              let d0 := destRank q
              let sl0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
              let word0 := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
              obtain ⟨hw0, hr0, hact0⟩ := ordered_wait_match hinit inv q j hph hread hen
              change slotTotal ph d0 sl0 / 3 = word0 at hw0
              change slotTotal ph d0 sl0 % 3 = 0 at hr0
              have hslot0 : SlotHB rd s.history d0 sl0 word0 0 := by
                simpa only [hw0, hr0] using hinv.slotHB d0 sl0
              have hph' : ph' = Function.update ph q (.iter j .waitReady) :=
                update_phase_of_dec hother (inv'.ctas q).1 hj
                  (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
              have htot_eq : ∀ (d : Fin g.n) (sl : Fin slots),
                  slotTotal ph' d sl = if (d, sl) = (d0, sl0) then slotTotal ph d sl + 1 else slotTotal ph d sl :=
                slotTotal_update hph hph' (by simp [slotCursor])
              let occ := Occurrence.issued (ctaAgent q) (waitEv rd q j)
              have hocc_acc : ∀ p ak am, occ.access p ak am →
                  ak = .load ∧ p = sig d0 sl0.val ∧ am = .atomic .sys .acquire := by
                intro p ak am hacc
                simp only [occ, Occurrence.access, waitEv, firstWait, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at hacc
                exact ⟨hacc.1, hacc.2.1, hacc.2.2⟩
              refine ⟨inv', ?_, ?_, ?_⟩
              · intro (i : Nat) x p ak am hi hacc
                have hilt : i < s.history.length ∨ i = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                rcases hilt with hilt | rfl
                · rw [List.getElem?_append_left hilt] at hi
                  rcases hinv.accessClass i x p ak am hi hacc with h1 | h2 | ⟨d, item, lane, hp, hpast⟩ | h4
                  · exact Or.inl h1
                  · exact Or.inr (Or.inl h2)
                  · exact Or.inr (Or.inr (Or.inl ⟨d, item, lane, hp,
                      outputPast_mono (fun q' => (inv.ctas q').1) (fun q' => (inv'.ctas q').1) hother hdec hpast⟩))
                  · exact Or.inr (Or.inr (Or.inr h4))
                · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
                  obtain ⟨_, rfl, rfl⟩ := hocc_acc p ak am hacc
                  exact Or.inr (Or.inl ⟨rfl, .acquire, rfl⟩)
              · intro d sl
                rw [htot_eq d sl]
                by_cases heq : (d, sl) = (d0, sl0)
                · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
                  simp only [ite_true]
                  have hw' : (slotTotal ph d0 sl0 + 1) / 3 = word0 := by omega
                  have hr' : (slotTotal ph d0 sl0 + 1) % 3 = 1 := by omega
                  rw [hw', hr']
                  unfold SlotHB
                  refine ⟨s.history.length, by simp, ?_, ?_⟩
                  · rw [List.getElem?_append_right (le_refl _)]; simp [Occurrence.program?]
                    exact hact0.symm
                  · intro (i : Nat) x ak am lane hi hacc
                    have hilt : i < s.history.length ∨ i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    rcases hilt with hilt | rfl
                    · rw [List.getElem?_append_left hilt] at hi
                      by_cases h0 : word0 = 0
                      · exact False.elim (hslot0.1 h0 i x ak am lane hi hacc)
                      · obtain ⟨lastSet, hlsLt, hlsEv, hlsNoW, hlsHB⟩ := hslot0.2 (by omega)
                        have h1 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) i lastSet :=
                          hb_append (hlsHB i x ak am lane hi hacc)
                        have hrf : ReadsFrom (s.history ++ [occ]) lastSet s.history.length (.word (sig d0 sl0.val)) := by
                          refine ⟨hlsLt, ?_, fun h => h⟩
                          intro (k : Nat) y hlk hkl hky ak' am' hyAcc hyW
                          rw [List.getElem?_append_left hkl] at hky
                          have hnf := hlsNoW k y ak' am' hlk hky hyAcc
                          rw [hnf] at hyW; cases hyW
                        have hsync : SyncEdge l.reach (queueCell d0 sl0 lane)
                            (turnActor d0 sl0 (word0 - 1), .bump ⟨.word (sig d0 sl0.val), .set, word0, .atomic .sys .release⟩)
                            (ctaAgent q, firstWait rd d0 sl0.val word0) := by
                          refine ⟨.word (sig d0 sl0.val), .atomic .sys .release, .atomic .sys .acquire,
                            rfl, rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
                        have hatRel : ((s.history ++ [occ])[lastSet]? >>= Occurrence.event?) =
                            some (turnActor d0 sl0 (word0 - 1), .bump ⟨.word (sig d0 sl0.val), .set, word0, .atomic .sys .release⟩) := by
                          rw [List.getElem?_append_left hlsLt]; exact hlsEv
                        have hatAcq : ((s.history ++ [occ])[s.history.length]? >>= Occurrence.event?) =
                            some (ctaAgent q, firstWait rd d0 sl0.val word0) := by
                          rw [List.getElem?_append_right (le_refl _)]; simp [occ, Occurrence.event?, waitEv, d0, sl0, word0]
                        have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) lastSet s.history.length :=
                          t01HB_of_readsFrom hsync hatRel hatAcq rfl hrf
                        exact h1.trans h2
                    · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      exact False.elim (sig_ne_queueCell d0 d0 sl0.val sl0 lane hsigEq.symm)
                · simp only [heq, ite_false]
                  exact slotHB_append_untouched (hinv.slotHB d sl)
                    (fun ak am lane hacc => by
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      exact sig_ne_queueCell d0 d sl0.val sl lane hsigEq.symm)
                    (fun ak am hacc => by
                      obtain ⟨rfl, _, _⟩ := hocc_acc _ ak am hacc; rfl)
              · apply noRace_append_of_new hinv.noRace
                intro (i : Nat) x p ak ak' am am' hilt hi hax hay _ hna
                obtain ⟨_, rfl, rfl⟩ := hocc_acc p ak' am' hay
                rcases hinv.accessClass i x _ ak am hi hax with ⟨hreg, _⟩ | ⟨_, ord, rfl⟩ | ⟨_, _, _, hreg, _⟩ | ⟨_, _, _, hreg⟩
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "input") hreg)
                · exact False.elim (hna ⟨trivial, trivial⟩)
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "output") (congrArg Addr.region hreg))
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "queue") (congrArg Addr.region hreg))
      | setWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | bump _ _ old hread =>
              let d0 := destRank q
              let sl0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
              let word0 := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
              obtain ⟨hw0, hr0, hact0⟩ := ordered_active_match hinit inv q j .setWait hph (Or.inr rfl)
              change slotTotal ph d0 sl0 / 3 = word0 at hw0
              change slotTotal ph d0 sl0 % 3 = 2 at hr0
              have hslot0 : SlotHB rd s.history d0 sl0 word0 2 := by
                simpa only [hw0, hr0] using hinv.slotHB d0 sl0
              obtain ⟨curPay, hcpLt, hcpProg, hcpHB⟩ := hslot0
              have hph' : ph' = Function.update ph q (.iter j .setReady) :=
                update_phase_of_dec hother (inv'.ctas q).1 hj
                  (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
              have htot_eq : ∀ (d : Fin g.n) (sl : Fin slots),
                  slotTotal ph' d sl = if (d, sl) = (d0, sl0) then slotTotal ph d sl + 1 else slotTotal ph d sl :=
                slotTotal_update hph hph' (by simp [slotCursor]; omega)
              let occ := Occurrence.issued (ctaAgent q) (setEv q j)
              have hocc_acc : ∀ p ak am, occ.access p ak am →
                  ak = .store ∧ p = sig d0 sl0.val ∧ am = .atomic .sys .release := by
                intro p ak am hacc
                simp only [occ, Occurrence.access, setEv, Event.accesses, Bump.accesses,
                  List.mem_singleton, Prod.mk.injEq] at hacc
                exact ⟨hacc.1, hacc.2.1, hacc.2.2⟩
              refine ⟨inv', ?_, ?_, ?_⟩
              · intro (i : Nat) x p ak am hi hacc
                have hilt : i < s.history.length ∨ i = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                rcases hilt with hilt | rfl
                · rw [List.getElem?_append_left hilt] at hi
                  rcases hinv.accessClass i x p ak am hi hacc with h1 | h2 | ⟨d, item, lane, hp, hpast⟩ | h4
                  · exact Or.inl h1
                  · exact Or.inr (Or.inl h2)
                  · exact Or.inr (Or.inr (Or.inl ⟨d, item, lane, hp,
                      outputPast_mono (fun q' => (inv.ctas q').1) (fun q' => (inv'.ctas q').1) hother hdec hpast⟩))
                  · exact Or.inr (Or.inr (Or.inr h4))
                · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
                  obtain ⟨_, rfl, rfl⟩ := hocc_acc p ak am hacc
                  exact Or.inr (Or.inl ⟨rfl, .release, rfl⟩)
              · intro d sl
                rw [htot_eq d sl]
                by_cases heq : (d, sl) = (d0, sl0)
                · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
                  simp only [ite_true]
                  have hw' : (slotTotal ph d0 sl0 + 1) / 3 = word0 + 1 := by omega
                  have hr' : (slotTotal ph d0 sl0 + 1) % 3 = 0 := by omega
                  rw [hw', hr']
                  unfold SlotHB
                  refine ⟨fun h => by omega, fun _ => ?_⟩
                  refine ⟨s.history.length, by simp, ?_, ?_, ?_⟩
                  · rw [List.getElem?_append_right (le_refl _)]
                    have hvalEq : (if isProd q then 2 * (itemOf q j / slots) + 1 else 2 * (itemOf q j / slots) + 2) = word0 + 1 := by
                      by_cases hp : isProd q <;> simp [word0, hp]
                    simp [Occurrence.event?, setEv, d0, sl0, hvalEq]
                    exact hact0.symm
                  · intro (k : Nat) y ak am hlk hk _
                    have hklt := (List.getElem?_eq_some_iff.mp hk).1
                    simp at hklt; omega
                  · intro (i : Nat) x ak am lane hi hacc
                    have hilt : i < s.history.length ∨ i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    rcases hilt with hilt | rfl
                    · rw [List.getElem?_append_left hilt] at hi
                      obtain ⟨cpOcc, hcpAt, hcpP⟩ := Option.bind_eq_some_iff.mp hcpProg
                      have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) curPay s.history.length :=
                        hb_program_order (y := occ) hcpLt
                          (by rw [List.getElem?_append_left hcpLt]; exact hcpAt)
                          (by rw [List.getElem?_append_right (le_refl _)]; simp)
                          (hcpP.trans (congrArg some hact0)) rfl
                      rcases hcpHB i x ak am lane hi hacc with rfl | h1
                      · exact h2
                      · exact (hb_append h1).trans h2
                    · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      exact False.elim (sig_ne_queueCell d0 d0 sl0.val sl0 lane hsigEq.symm)
                · simp only [heq, ite_false]
                  exact slotHB_append_untouched (hinv.slotHB d sl)
                    (fun ak am lane hacc => by
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      exact sig_ne_queueCell d0 d sl0.val sl lane hsigEq.symm)
                    (fun ak am hacc => by
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      obtain ⟨rfl, hslEq⟩ := sig_inj hsigEq
                      exact False.elim (heq (Prod.ext rfl (Fin.ext hslEq))))
              · apply noRace_append_of_new hinv.noRace
                intro (i : Nat) x p ak ak' am am' hilt hi hax hay _ hna
                obtain ⟨_, rfl, rfl⟩ := hocc_acc p ak' am' hay
                rcases hinv.accessClass i x _ ak am hi hax with ⟨hreg, _⟩ | ⟨_, ord, rfl⟩ | ⟨_, _, _, hreg, _⟩ | ⟨_, _, _, hreg⟩
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "input") hreg)
                · exact False.elim (hna ⟨trivial, trivial⟩)
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "output") (congrArg Addr.region hreg))
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "queue") (congrArg Addr.region hreg))

theorem histInv_run (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch g rd physicalWriter) ((hostLaunch g rd physicalWriter).initial initial) cs f) :
    ∃ ph, HistInv (g := g) rd initial f ph := by
  suffices aux : ∀ {s : Config Cursor} {cs : Schedule} {f : Config Cursor} {ph : CTA g → Phase},
      HistInv (g := g) rd initial s ph → Run (hostLaunch g rd physicalWriter) s cs f → ∃ ph', HistInv (g := g) rd initial f ph' from
    aux (histInv_init rd hinit) run
  intro s cs f ph hinv r
  induction r generalizing ph with
  | nil => exact ⟨ph, hinv⟩
  | cons st _ ih =>
    obtain ⟨ph', hinv'⟩ := histInv_step hinit hinv st
    exact ih hinv'

#axiomsClean step_actor_eq
#print_trust_assumptions step_actor_eq
#axiomsClean ordered_wait_match
#print_trust_assumptions ordered_wait_match
#axiomsClean ordered_active_match
#print_trust_assumptions ordered_active_match
#axiomsClean histInv_init
#print_trust_assumptions histInv_init
#axiomsClean histInv_step_noop
#print_trust_assumptions histInv_step_noop
#axiomsClean histInv_step
#print_trust_assumptions histInv_step
#axiomsClean histInv_run
#print_trust_assumptions histInv_run

end VeriTile.Bench.T01.Symbolic
