import bench.dist.tutorials.T01.Proofs.Symbolic.Grid
import bench.dist.tutorials.T01.Proofs.Symbolic.SafetyCursor
import bench.dist.tutorials.T01.Proofs.WholeJudgment

/-! Reuse the T01 happens-before subrelation (program order and synchronized
reads-from). The per-slot proof tracks the sender of the current word using
the unique predecessor of the destination, even when the ring has more than
two ranks. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open ConsumerOutput (physicalWriter)
open SlotProtocol (Cursors Ordered)
open private T01HB T01NoRace t01HB_to_hb hb_append hb_program_order
  t01HB_of_readsFrom slotTotal_of_ordered from bench.dist.tutorials.T01.Proofs.WholeJudgment

variable {g : Cfg}

def turnActor (d : Fin g.n) (sl : Fin slots) (word : Nat) : Agent :=
  if word % 2 = 0 then ctaAgent (prodCTA d sl) else ctaAgent (consCTA d sl)

def queueCell (d : Fin g.n) (sl : Fin slots) (lane : Fin tileWidth) : Addr :=
  ⟨.global d.val, "queue", sl.val * tileWidth + lane.val⟩

def slotTotal (ph : CTA g → Phase) (d : Fin g.n) (sl : Fin slots) : Nat :=
  (gridOf ph (d, sl.val)).producer + (gridOf ph (d, sl.val)).consumer

def OutputPast (ph : CTA g → Phase) (d : Fin g.n) (item : Item g) : Prop :=
  let q := consCTA d ⟨item.val % slots, Nat.mod_lt _ (by decide)⟩
  let j := item.val / consumers
  match ph q with
  | .entry => False
  | .done => True
  | .iter j' sk => j < j' ∨ (j = j' ∧ 2 ≤ sk.ord)

def SlotHB (rd : DL.WaitReading) (h : History) (d : Fin g.n) (sl : Fin slots)
    (word r : Nat) : Prop :=
  let l := hostLaunch g rd physicalWriter
  match r with
  | 0 =>
    (word = 0 → ∀ (i : Nat) x ak am (lane : Fin tileWidth),
      h[i]? = some x → x.access (queueCell d sl lane) ak am → False) ∧
    (0 < word → ∃ (lastSet : Nat), lastSet < h.length ∧
      (h[lastSet]? >>= Occurrence.event?) =
        some (turnActor d sl (word - 1), .bump ⟨.word (sig d sl.val), .set, word, .atomic .sys .release⟩) ∧
      (∀ (k : Nat) y ak am, lastSet < k → h[k]? = some y → y.access (sig d sl.val) ak am → ak.writes = Bool.false) ∧
      (∀ (i : Nat) x ak am (lane : Fin tileWidth),
        h[i]? = some x → x.access (queueCell d sl lane) ak am → T01HB l h (queueCell d sl lane) i lastSet))
  | 1 =>
    ∃ (curWait : Nat), curWait < h.length ∧
      (h[curWait]? >>= Occurrence.program?) = some (turnActor d sl word) ∧
      (∀ (i : Nat) x ak am (lane : Fin tileWidth),
        h[i]? = some x → x.access (queueCell d sl lane) ak am → T01HB l h (queueCell d sl lane) i curWait)
  | _ =>
    ∃ (curPay : Nat), curPay < h.length ∧
      (h[curPay]? >>= Occurrence.program?) = some (turnActor d sl word) ∧
      (∀ (i : Nat) x ak am (lane : Fin tileWidth),
        h[i]? = some x → x.access (queueCell d sl lane) ak am →
          i = curPay ∨ T01HB l h (queueCell d sl lane) i curPay)

theorem outputPast_mono {ph ph' : CTA g → Phase} {q : CTA g}
    (hval : ∀ q', (ph q').valid q') (hval' : ∀ q', (ph' q').valid q')
    (hother : ∀ q' ≠ q, ph' q' = ph q')
    (hdec : remaining q (ph' q) + 1 = remaining q (ph q))
    {d : Fin g.n} {item : Item g}
    (hp : OutputPast ph d item) : OutputPast ph' d item := by
  unfold OutputPast at hp ⊢
  dsimp only at hp ⊢
  set qc := consCTA d ⟨item.val % slots, Nat.mod_lt _ (by decide)⟩
  by_cases heq : qc = q
  · subst heq
    have hv := hval qc
    have hv' := hval' qc
    cases h1 : ph qc with
    | entry => rw [h1] at hp; exact False.elim hp
    | done => rw [h1] at hdec; simp [remaining] at hdec
    | iter j k =>
      cases h2 : ph' qc with
      | entry =>
        rw [h1] at hdec hv
        rw [h2] at hdec
        have hk : k.ord ≤ 11 := by cases k <;> decide
        have hlt : j < iterCount qc := hv
        simp [remaining] at hdec; omega
      | done => trivial
      | iter j' k' =>
        rw [h1] at hp hdec hv
        rw [h2] at hdec hv'
        dsimp only at hp ⊢
        have hk : k.ord ≤ 11 := by cases k <;> decide
        have hk' : k'.ord ≤ 11 := by cases k' <;> decide
        have hlt : j < iterCount qc := hv
        have hlt' : j' < iterCount qc := hv'
        simp [remaining] at hdec
        rcases hp with hltj | ⟨hjEq, hge⟩
        · left; omega
        · by_cases hj : j' = j
          · right; exact ⟨hjEq.trans hj.symm, by omega⟩
          · left; omega
  · rw [hother qc heq]; exact hp

theorem slotHB_append_untouched {rd : DL.WaitReading} {h : History} {occ : Occurrence}
    {d : Fin g.n} {sl : Fin slots} {word r : Nat}
    (hs : SlotHB rd h d sl word r)
    (hnoQ : ∀ ak am (lane : Fin tileWidth), ¬ occ.access (queueCell d sl lane) ak am)
    (hnoSigW : ∀ ak am, occ.access (sig d sl.val) ak am → ak.writes = Bool.false) :
    SlotHB rd (h ++ [occ]) d sl word r := by
  unfold SlotHB at hs ⊢
  match r with
  | 0 =>
    refine ⟨?_, ?_⟩
    · intro h0 (i : Nat) x ak am lane hi hacc
      have hilt : i < h.length ∨ i = h.length := by
        have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
      rcases hilt with hilt | rfl
      · rw [List.getElem?_append_left hilt] at hi; exact hs.1 h0 i x ak am lane hi hacc
      · rw [List.getElem?_append_right (le_refl _)] at hi
        simp at hi; subst hi; exact hnoQ ak am lane hacc
    · intro hpos
      obtain ⟨lastSet, hlt, hset, hnow, hhb⟩ := hs.2 hpos
      refine ⟨lastSet, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hset, ?_, ?_⟩
      · intro (k : Nat) y ak am hlk hk hacc
        have hklt : k < h.length ∨ k = h.length := by
          have := (List.getElem?_eq_some_iff.mp hk).1; simp at this; omega
        rcases hklt with hklt | rfl
        · rw [List.getElem?_append_left hklt] at hk; exact hnow k y ak am hlk hk hacc
        · rw [List.getElem?_append_right (le_refl _)] at hk
          simp at hk; subst hk; exact hnoSigW ak am hacc
      · intro (i : Nat) x ak am lane hi hacc
        have hilt : i < h.length ∨ i = h.length := by
          have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
        rcases hilt with hilt | rfl
        · rw [List.getElem?_append_left hilt] at hi
          exact hb_append (hhb i x ak am lane hi hacc)
        · rw [List.getElem?_append_right (le_refl _)] at hi
          simp at hi; subst hi; exact False.elim (hnoQ ak am lane hacc)
  | 1 =>
    obtain ⟨curWait, hlt, hprog, hhb⟩ := hs
    refine ⟨curWait, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hprog, ?_⟩
    intro (i : Nat) x ak am lane hi hacc
    have hilt : i < h.length ∨ i = h.length := by
      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
    rcases hilt with hilt | rfl
    · rw [List.getElem?_append_left hilt] at hi
      exact hb_append (hhb i x ak am lane hi hacc)
    · rw [List.getElem?_append_right (le_refl _)] at hi
      simp at hi; subst hi; exact False.elim (hnoQ ak am lane hacc)
  | r' + 2 =>
    obtain ⟨curPay, hlt, hprog, hhb⟩ := hs
    refine ⟨curPay, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hprog, ?_⟩
    intro (i : Nat) x ak am lane hi hacc
    have hilt : i < h.length ∨ i = h.length := by
      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
    rcases hilt with hilt | rfl
    · rw [List.getElem?_append_left hilt] at hi
      rcases hhb i x ak am lane hi hacc with rfl | hprev
      · exact Or.inl rfl
      · exact Or.inr (hb_append hprev)
    · rw [List.getElem?_append_right (le_refl _)] at hi
      simp at hi; subst hi; exact False.elim (hnoQ ak am lane hacc)

theorem noRace_append_of_new {rd : DL.WaitReading} {h : History} {occ : Occurrence}
    (hprev : T01NoRace (hostLaunch g rd physicalWriter) h)
    (hnew : ∀ (i : Nat) x p ak ak' am am', i < h.length → h[i]? = some x →
      x.access p ak am → occ.access p ak' am' → (ak.writes = Bool.true ∨ ak'.writes = Bool.true) →
      ¬ Mode.AtomicFor x.owner occ.owner am am' → T01HB (hostLaunch g rd physicalWriter) (h ++ [occ]) p i h.length) :
    T01NoRace (hostLaunch g rd physicalWriter) (h ++ [occ]) := by
  intro (i : Nat) (j : Nat) x y p ak ak' am am' hij hi hj hax hay hwr hna
  have hjle : j < h.length ∨ j = h.length := by
    have := (List.getElem?_eq_some_iff.mp hj).1; simp at this; omega
  rcases hjle with hjlt | rfl
  · have hilt : i < h.length := Nat.lt_trans hij hjlt
    rw [List.getElem?_append_left hilt] at hi
    rw [List.getElem?_append_left hjlt] at hj
    exact hb_append (hprev i j x y p ak ak' am am' hij hi hj hax hay hwr hna)
  · rw [List.getElem?_append_left hij] at hi
    rw [List.getElem?_append_right (le_refl _)] at hj
    simp at hj; subst hj
    exact hnew i x p ak ak' am am' hij hi hax hay hwr hna

theorem queueCell_inj {d1 d2 : Fin g.n} {sl1 sl2 : Fin slots} {l1 l2 : Fin tileWidth}
    (h : queueCell d1 sl1 l1 = queueCell d2 sl2 l2) : d1 = d2 ∧ sl1 = sl2 ∧ l1 = l2 := by
  simp only [queueCell, Addr.mk.injEq, Space.global.injEq, true_and] at h
  have h1 : l1.val < 128 := l1.isLt
  have h2 : l2.val < 128 := l2.isLt
  have hEq : sl1.val * 128 + l1.val = sl2.val * 128 + l2.val := h.2
  exact ⟨Fin.ext h.1, Fin.ext (by omega), Fin.ext (by omega)⟩

theorem sig_ne_queueCell (d1 d2 : Fin g.n) (s1 : Nat) (sl2 : Fin slots) (l2 : Fin tileWidth) :
    sig d1 s1 ≠ queueCell d2 sl2 l2 := by
  intro h
  exact (by decide : ("signal" : RegionName) ≠ "queue") (congrArg Addr.region h)

theorem sig_inj {d1 d2 : Fin g.n} {s1 s2 : Nat} (h : sig d1 s1 = sig d2 s2) :
    d1 = d2 ∧ s1 = s2 := by
  simp only [sig, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, h.2⟩

/-- The sole changed phase is determined by the budget decrement. -/
theorem update_phase_of_dec {ph ph' : CTA g → Phase} {q : CTA g} {next : Phase}
    (hother : ∀ r ≠ q, ph' r = ph r)
    (hv : (ph' q).valid q) (hn : next.valid q)
    (heq : remaining q (ph' q) = remaining q next) :
    ph' = Function.update ph q next := by
  funext r
  by_cases h : r = q
  · subst r
    rw [Function.update_self]
    exact phase_step_unique hv hn heq
  · rw [Function.update_of_ne h]
    exact hother r h

/-- A wait, copy, or SET advances the same local turn count by one in the
owning slot. Other rank and slot pairs preserve their counts. -/
theorem slotTotal_update {ph ph' : CTA g → Phase} {q : CTA g}
    {j : Nat} {k k' : StepKind} (hph : ph q = .iter j k)
    (hph' : ph' = Function.update ph q (.iter j k'))
    (hadv : slotCursor q (.iter j k') (itemOf q j % 32) =
      slotCursor q (.iter j k) (itemOf q j % 32) + 1) :
    let d0 := destRank q
    let sl0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    ∀ (d : Fin g.n) (sl : Fin slots),
      slotTotal ph' d sl = if (d, sl) = (d0, sl0) then slotTotal ph d sl + 1 else slotTotal ph d sl := by
  intro d0 sl0 d sl
  by_cases hp : isProd q = Bool.true
  · rw [hph', slotTotal, gridOf_update_atSlot_prod ph q hp j k k' hph hadv]
    by_cases heq : (d, sl) = (d0, sl0)
    · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
      simp [slotTotal, d0, sl0]
      omega
    · have hne : (d, sl.val) ≠ (d0, sl0.val) := fun h =>
        heq (Prod.ext (Prod.mk.inj h).1 (Fin.ext (Prod.mk.inj h).2))
      rw [Function.update_of_ne hne]; simp [slotTotal, heq]
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    rw [hph', slotTotal, gridOf_update_atSlot_cons ph q hhp j k k' hph hadv]
    by_cases heq : (d, sl) = (d0, sl0)
    · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
      simp [slotTotal, d0, sl0, Nat.add_assoc]
    · have hne : (d, sl.val) ≠ (d0, sl0.val) := fun h =>
        heq (Prod.ext (Prod.mk.inj h).1 (Fin.ext (Prod.mk.inj h).2))
      rw [Function.update_of_ne hne]; simp [slotTotal, heq]

#axiomsClean outputPast_mono
#print_trust_assumptions outputPast_mono
#axiomsClean slotHB_append_untouched
#print_trust_assumptions slotHB_append_untouched
#axiomsClean noRace_append_of_new
#print_trust_assumptions noRace_append_of_new
#axiomsClean queueCell_inj
#print_trust_assumptions queueCell_inj
#axiomsClean sig_ne_queueCell
#print_trust_assumptions sig_ne_queueCell
#axiomsClean sig_inj
#print_trust_assumptions sig_inj
#axiomsClean update_phase_of_dec
#print_trust_assumptions update_phase_of_dec
#axiomsClean slotTotal_update
#print_trust_assumptions slotTotal_update

end VeriTile.Bench.T01.Symbolic
