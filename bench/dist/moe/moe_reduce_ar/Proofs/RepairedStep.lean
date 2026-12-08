import bench.dist.moe.moe_reduce_ar.Proofs.RepairedInv

/-! Step preservation (`d5Inv_step`, `d5Inv_run`) for the repaired 8-actor D5
`moe_reduce_ar` launch (`d5Launch true true inp reach w`, `#188`). -/

namespace VeriTile.Bench.MoeReduceAR.Repaired
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.MoeReduceAR.Contract

/-! ### Helper lemmas for history append, `barArrivalsIn`, and `Counter.value` -/

theorem barArrivalsIn_take_le {h : History} {occ : Occurrence} {n : Nat}
    (hn : n ≤ h.length) (r : Fin 2) (who : Agent) :
    barArrivalsIn (h ++ [occ]) n r who = barArrivalsIn h n r who := by
  unfold barArrivalsIn
  rw [List.take_append_of_le_length hn]

theorem barArrivalsIn_mono {h : History} {m n : Nat} (hmn : m ≤ n) (r : Fin 2) (who : Agent) :
    barArrivalsIn h m r who ≤ barArrivalsIn h n r who := by
  unfold barArrivalsIn
  have htake : h.take n = h.take m ++ (h.drop m).take (n - m) := by
    have := List.take_add (l := h) (i := m) (j := n - m)
    rw [Nat.add_sub_cancel' hmn] at this
    exact this
  rw [htake, List.filterMap_append, List.countP_append]
  exact Nat.le_add_right _ _

theorem barArrivalsIn_append_one (h : History) (occ : Occurrence) (r : Fin 2) (who : Agent) :
    barArrivalsIn (h ++ [occ]) (h.length + 1) r who =
      barArrivalsIn h h.length r who +
        match occ.event? with
        | some ae =>
            if decide (ae.1 = who ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
            then 1 else 0
        | none => 0 := by
  unfold barArrivalsIn
  have h1 : (h ++ [occ]).take (h.length + 1) = h ++ [occ] := by
    rw [List.take_of_length_le (by simp)]
  have h2 : h.take h.length = h := List.take_of_length_le (Nat.le_refl _)
  rw [h1, h2, List.filterMap_append, List.countP_append]
  cases he : occ.event? with
  | none => simp [List.filterMap, he]
  | some ae =>
    simp only [List.filterMap, he, List.countP_cons, List.countP_nil]
    split_ifs <;> omega

theorem barArrivalsIn_append_segment (h : History) (a : Agent) (rs ws : Set Addr)
    (r : Fin 2) (who : Agent) :
    barArrivalsIn (h ++ [.segment a rs ws]) (h.length + 1) r who =
      barArrivalsIn h h.length r who := by
  rw [barArrivalsIn_append_one]; rfl

theorem barArrivalsIn_append_nonbar (h : History) (a : Agent) (e : Emission)
    (hnb : e.event.bump? = none) (r : Fin 2) (who : Agent) :
    barArrivalsIn (h ++ [.issued a e]) (h.length + 1) r who =
      barArrivalsIn h h.length r who := by
  rw [barArrivalsIn_append_one]
  simp [Occurrence.event?, hnb]

theorem barArrivalsIn_append_bar (h : History) (r₀ p₀ r : Fin 2) (who : Agent) :
    barArrivalsIn (h ++ [.issued (cons r₀ p₀) (consBarArriveEmit r₀ p₀)]) (h.length + 1) r who =
      barArrivalsIn h h.length r who +
        if who = cons r₀ p₀ ∧ r = r₀ then 1 else 0 := by
  rw [barArrivalsIn_append_one]
  simp only [Occurrence.event?, consBarArriveEmit, Event.bump?, gridBar]
  by_cases h1 : who = cons r₀ p₀ ∧ r = r₀
  · rcases h1 with ⟨rfl, rfl⟩
    simp
  · have hne : ¬ (cons r₀ p₀ = who ∧ r₀.val = r.val) := by
      intro ⟨hwho, hrv⟩
      exact h1 ⟨hwho.symm, Fin.ext hrv.symm⟩
    simp [h1, hne]

theorem counterValue_append_segment (init : Counter → Nat) (h : History)
    (a : Agent) (rs ws : Set Addr) (c : Counter) :
    Counter.value init ((h ++ [Occurrence.segment a rs ws]).filterMap Occurrence.event?) c =
      Counter.value init (h.filterMap Occurrence.event?) c := by
  simp [Counter.value, List.filterMap_append, Occurrence.event?]

theorem counterValue_append_nonbar (init : Counter → Nat) (h : History)
    (a : Agent) (e : Emission) (hnb : e.event.bump? = none) (c : Counter) :
    Counter.value init ((h ++ [Occurrence.issued a e]).filterMap Occurrence.event?) c =
      Counter.value init (h.filterMap Occurrence.event?) c := by
  simp [Counter.value, List.filterMap_append, Occurrence.event?, hnb]

theorem counterValue_append_bar (init : Counter → Nat) (h : History)
    (r₀ p₀ r : Fin 2) :
    Counter.value init
      ((h ++ [Occurrence.issued (cons r₀ p₀) (consBarArriveEmit r₀ p₀)]).filterMap Occurrence.event?)
      (gridBar r) =
    Counter.value init (h.filterMap Occurrence.event?) (gridBar r) +
      if r = r₀ then 1 else 0 := by
  simp only [Counter.value, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
    Occurrence.event?, List.foldl_append, List.foldl_cons, List.foldl_nil,
    consBarArriveEmit, Event.bump?, SignalOp.apply, gridBar, Counter.rendezvous.injEq]
  by_cases hr : r = r₀
  · subst hr; simp
  · have hne : r₀.val ≠ r.val := fun hval => hr (Fin.ext hval.symm)
    simp [hr, hne]

theorem getElem?_append_old {α : Type} {l : List α} {x : α} {i : Nat} (hi : i < l.length) :
    (l ++ [x])[i]? = l[i]? :=
  List.getElem?_append_left hi

theorem getElem?_append_last {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by
  simp


theorem gemmCell_inj {r₁ k₁ p₁ r₂ k₂ p₂ : Fin 2}
    (h : gemmCell r₁.val k₁.val p₁.val = gemmCell r₂.val k₂.val p₂.val) :
    r₁ = r₂ ∧ k₁ = k₂ ∧ p₁ = p₂ := by
  simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext (by omega), Fin.ext (by omega)⟩

theorem reduceCell_inj {r₁ p₁ r₂ p₂ : Fin 2}
    (h : reduceCell r₁.val p₁.val = reduceCell r₂.val p₂.val) :
    r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

theorem outCell_inj {r₁ p₁ r₂ p₂ : Fin 2}
    (h : outCell r₁.val p₁.val = outCell r₂.val p₂.val) :
    r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [outCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

/-! ### Ghost monotonicity and `OccClass` lifting -/

/-- `g'` extends `g` monotonically: stages only advance, and every recorded index
whose threshold was already met in `g` is preserved verbatim in `g'`. -/
structure GhostMono (g g' : Ghost) : Prop where
  pSt : ∀ r k, g.pSt r k ≤ g'.pSt r k
  pSt7 : ∀ r k, g.pSt r k = 7 → g'.pSt r k = 7
  cSt : ∀ r p, g.cSt r p ≤ g'.cSt r p
  iProdStore : ∀ r k, 1 ≤ g.pSt r k → g'.iProdStore r k = g.iProdStore r k
  iProdCnt : ∀ r k, 2 ≤ g.pSt r k → g'.iProdCnt r k = g.iProdCnt r k
  iProdPub : ∀ r k, 6 ≤ g.pSt r k → g'.iProdPub r = g.iProdPub r
  iProdReset : ∀ r k, g.pSt r k = 7 → g'.iProdReset r = g.iProdReset r
  iConsGemmWait : ∀ r p, 2 ≤ g.cSt r p → g'.iConsGemmWait r p = g.iConsGemmWait r p
  iConsLocalRed : ∀ r p, 3 ≤ g.cSt r p → g'.iConsLocalRed r p = g.iConsLocalRed r p
  iConsPreArr : ∀ r p, 4 ≤ g.cSt r p → g'.iConsPreArr r p = g.iConsPreArr r p
  iConsPreWait : ∀ r p, 6 ≤ g.cSt r p → g'.iConsPreWait r p = g.iConsPreWait r p
  iConsPub : ∀ r, 8 ≤ g.cSt r 0 → g'.iConsPub r = g.iConsPub r
  iConsPoll0 : ∀ r, 10 ≤ g.cSt r 0 → g'.iConsPoll0 r = g.iConsPoll0 r
  iConsPoll1 : ∀ r, 12 ≤ g.cSt r 0 → g'.iConsPoll1 r = g.iConsPoll1 r
  iConsPostArr : ∀ r p, 14 ≤ g.cSt r p → g'.iConsPostArr r p = g.iConsPostArr r p
  iConsPostWait : ∀ r p, 16 ≤ g.cSt r p → g'.iConsPostWait r p = g.iConsPostWait r p
  iConsAR : ∀ r p, 17 ≤ g.cSt r p → g'.iConsAR r p = g.iConsAR r p

theorem OccClass.of_mono {g g' : Ghost} (hm : GhostMono g g') {i : Nat} {occ : Occurrence}
    (hc : OccClass g i occ) : OccClass g' i occ := by
  cases hc with
  | emptySeg i a => exact .emptySeg i a
  | prodStore r k h =>
    rw [← hm.iProdStore r k h]
    exact .prodStore r k (Nat.le_trans h (hm.pSt r k))
  | prodCnt r k h =>
    rw [← hm.iProdCnt r k h]
    exact .prodCnt r k (Nat.le_trans h (hm.pSt r k))
  | prodPub r k h =>
    rw [← hm.iProdPub r k h]
    exact .prodPub r k (Nat.le_trans h (hm.pSt r k))
  | prodReset r k h =>
    rw [← hm.iProdReset r k h]
    exact .prodReset r k (hm.pSt7 r k h)
  | consGemmWait r p h =>
    rw [← hm.iConsGemmWait r p h]
    exact .consGemmWait r p (Nat.le_trans h (hm.cSt r p))
  | consLocalRed r p h =>
    rw [← hm.iConsLocalRed r p h]
    exact .consLocalRed r p (Nat.le_trans h (hm.cSt r p))
  | consPreArr r p h =>
    rw [← hm.iConsPreArr r p h]
    exact .consPreArr r p (Nat.le_trans h (hm.cSt r p))
  | consPreWait r p h =>
    rw [← hm.iConsPreWait r p h]
    exact .consPreWait r p (Nat.le_trans h (hm.cSt r p))
  | consPub r h =>
    rw [← hm.iConsPub r h]
    exact .consPub r (Nat.le_trans h (hm.cSt r 0))
  | consPoll r peer i h =>
    refine .consPoll r peer i ?_
    by_cases hp : peer = 0
    · subst hp
      simp only [↓reduceIte] at h ⊢
      exact ⟨Nat.le_trans h.1 (hm.cSt r 0), h.2.trans (hm.iConsPoll0 r h.1).symm⟩
    · simp only [hp, ↓reduceIte] at h ⊢
      exact ⟨Nat.le_trans h.1 (hm.cSt r 0), h.2.trans (hm.iConsPoll1 r h.1).symm⟩
  | consPostArr r p h =>
    rw [← hm.iConsPostArr r p h]
    exact .consPostArr r p (Nat.le_trans h (hm.cSt r p))
  | consPostWait r p h =>
    rw [← hm.iConsPostWait r p h]
    exact .consPostWait r p (Nat.le_trans h (hm.cSt r p))
  | consAR r p h =>
    rw [← hm.iConsAR r p h]
    exact .consAR r p (Nat.le_trans h (hm.cSt r p))

theorem histClass_append {g g' : Ghost} {h : History} {occ' : Occurrence}
    (hm : GhostMono g g')
    (hold : ∀ i occ, h[i]? = some occ → OccClass g i occ)
    (hnew : OccClass g' h.length occ') :
    ∀ i occ, (h ++ [occ'])[i]? = some occ → OccClass g' i occ := by
  intro i occ hi
  by_cases hlt : i < h.length
  · rw [getElem?_append_old hlt] at hi
    exact (hold i occ hi).of_mono hm
  · have hle : h.length ≤ i := Nat.le_of_not_lt hlt
    by_cases heq : i = h.length
    · subst heq
      rw [getElem?_append_last] at hi
      cases Option.some.inj hi
      exact hnew
    · have hgt : h.length + 1 ≤ i := by omega
      have hnone : (h ++ [occ'])[i]? = none := List.getElem?_eq_none (by simp; omega)
      rw [hnone] at hi; cases hi

/-! ### Helper: updating a single producer or consumer stage in `Ghost` -/

def updPSt (g : Ghost) (r₀ k₀ : Fin 2) (v : Nat) : Fin 2 → Fin 2 → Nat :=
  fun r k => if r = r₀ ∧ k = k₀ then v else g.pSt r k

def updCSt (g : Ghost) (r₀ p₀ : Fin 2) (v : Nat) : Fin 2 → Fin 2 → Nat :=
  fun r p => if r = r₀ ∧ p = p₀ then v else g.cSt r p

def updIdx2 (f : Fin 2 → Fin 2 → Nat) (r₀ x₀ : Fin 2) (v : Nat) : Fin 2 → Fin 2 → Nat :=
  fun r x => if r = r₀ ∧ x = x₀ then v else f r x

def updIdx1 (f : Fin 2 → Nat) (r₀ : Fin 2) (v : Nat) : Fin 2 → Nat :=
  fun r => if r = r₀ then v else f r

theorem other_fin2 (x : Fin 2) : ∃ y : Fin 2, y ≠ x ∧ ∀ z : Fin 2, z = x ∨ z = y := by
  fin_cases x
  · exact ⟨1, by decide, fun z => by fin_cases z <;> simp⟩
  · exact ⟨0, by decide, fun z => by fin_cases z <;> simp⟩

theorem pc_update_prod_other {pc : Agent → Option (Cursor PC)} {r₀ k₀ r k : Fin 2}
    {val : Option (Cursor PC)} (hne : ¬ (r = r₀ ∧ k = k₀)) :
    Function.update pc (prod r₀ k₀) val (prod r k) = pc (prod r k) := by
  apply Function.update_of_ne
  intro h; exact hne (prod_inj h)

theorem pc_update_cons_other {pc : Agent → Option (Cursor PC)} {r₀ p₀ r p : Fin 2}
    {val : Option (Cursor PC)} (hne : ¬ (r = r₀ ∧ p = p₀)) :
    Function.update pc (cons r₀ p₀) val (cons r p) = pc (cons r p) := by
  apply Function.update_of_ne
  intro h; exact hne (cons_inj h)

theorem pc_update_prod_cons {pc : Agent → Option (Cursor PC)} {r₀ k₀ r p : Fin 2}
    {val : Option (Cursor PC)} :
    Function.update pc (prod r₀ k₀) val (cons r p) = pc (cons r p) :=
  Function.update_of_ne (Ne.symm (prod_ne_cons r₀ k₀ r p)) _ _

theorem pc_update_cons_prod {pc : Agent → Option (Cursor PC)} {r₀ p₀ r k : Fin 2}
    {val : Option (Cursor PC)} :
    Function.update pc (cons r₀ p₀) val (prod r k) = pc (prod r k) :=
  Function.update_of_ne (prod_ne_cons r k r₀ p₀) _ _

/-! ### Generic empty-segment preservation when only one actor's stage changes -/

/-- Any empty-segment step (`reads = ∅`, `writes = ∅`, `mem` unchanged) by consumer `cons r₀ p₀`
advancing `g.cSt r₀ p₀` from `v₀` to `v₀ + 1` where `v₀ ∈ {0, 4, 6, 8, 10, 12, 14}`
(none of which crosses any `at*`/`lt*`/value/barrier threshold) preserves `D5InvAt`. -/
private theorem d5InvAt_cons_emptySeg {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s)
    (r₀ p₀ : Fin 2) (v₀ : Nat)
    (hcur : g.cSt r₀ p₀ = v₀)
    (hv₀ : v₀ = 0 ∨ v₀ = 4 ∨ v₀ = 6 ∨ v₀ = 8 ∨ v₀ = 10 ∨ v₀ = 12 ∨ v₀ = 14)
    {nextCur : Option (Cursor PC)}
    (hnext : ConsAt r₀ p₀ nextCur (v₀ + 1)) :
    D5InvAt inp reach w init { g with cSt := updCSt g r₀ p₀ (v₀ + 1) }
      { s with
        history := s.history ++ [.segment (cons r₀ p₀) ∅ ∅]
        pc := Function.update s.pc (cons r₀ p₀) nextCur } := by
  have hmono : GhostMono g { g with cSt := updCSt g r₀ p₀ (v₀ + 1) } := by
    refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
      fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
      fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
      fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
      fun _ _ _ => rfl, fun _ _ _ => rfl⟩
    intro r p
    by_cases h : r = r₀ ∧ p = p₀
    · rcases h with ⟨rfl, rfl⟩; simp [updCSt, hcur]
    · simp [updCSt, h]
  have hbarEq : ∀ r p, consBarArrivals (updCSt g r₀ p₀ (v₀ + 1)) r p = consBarArrivals g.cSt r p := by
    intro r p
    by_cases h : r = r₀ ∧ p = p₀
    · rcases h with ⟨rfl, rfl⟩
      simp only [consBarArrivals, updCSt, and_self, ↓reduceIte, hcur]
      rcases hv₀ with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
    · simp [consBarArrivals, updCSt, h]
  have hge : ∀ r p k, (k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 6 ∨ k = 8 ∨ k = 10 ∨ k = 12 ∨ k = 14 ∨ k = 16 ∨ k = 17) →
      k ≤ updCSt g r₀ p₀ (v₀ + 1) r p → k ≤ g.cSt r p := by
    intro r p k hk hle
    by_cases h : r = r₀ ∧ p = p₀
    · rcases h with ⟨rfl, rfl⟩
      simp only [updCSt, and_self, ↓reduceIte] at hle
      rw [hcur]
      rcases hv₀ with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        rcases hk with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
    · simp only [updCSt, h, ↓reduceIte] at hle; exact hle
  refine
    { pendingNil := hinv.pendingNil
      otherNone := fun a hp hc => by
        dsimp only; rw [Function.update_of_ne (hc r₀ p₀)]; exact hinv.otherNone a hp hc
      prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
      consAt := fun r p => by
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [updCSt, and_self, ↓reduceIte, Function.update_self]; exact hnext
        · dsimp only; simp only [updCSt, h, ↓reduceIte, pc_update_cons_other h]; exact hinv.consAt r p
      prodUniqueLast := hinv.prodUniqueLast
      prodLastNeedsBoth := hinv.prodLastNeedsBoth
      prodTwoHasLast := hinv.prodTwoHasLast
      consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p (hge r p 2 (by simp) h)
      consPreWaitNeedsBoth := fun r p h => by
        have h' := hinv.consPreWaitNeedsBoth r p (hge r p 6 (by simp) h)
        exact ⟨Nat.le_trans h'.1 (hmono.cSt r 0), Nat.le_trans h'.2 (hmono.cSt r 1)⟩
      consPoll0NeedsPub := fun r h =>
        Nat.le_trans (hinv.consPoll0NeedsPub r (hge r 0 10 (by simp) h)) (hmono.cSt 0 0)
      consPoll1NeedsPub := fun r h =>
        Nat.le_trans (hinv.consPoll1NeedsPub r (hge r 0 12 (by simp) h)) (hmono.cSt 1 0)
      consPostWaitNeedsBoth := fun r p h => by
        have h' := hinv.consPostWaitNeedsBoth r p (hge r p 16 (by simp) h)
        exact ⟨Nat.le_trans h'.1 (hmono.cSt r 0), Nat.le_trans h'.2 (hmono.cSt r 1)⟩
      cntVal := hinv.cntVal
      gemmDoneVal := hinv.gemmDoneVal
      topkDoneVal := fun r => by
        have hiff : (8 ≤ updCSt g r₀ p₀ (v₀ + 1) r 0) ↔ (8 ≤ g.cSt r 0) :=
          ⟨hge r 0 8 (by simp), fun h => Nat.le_trans h (hmono.cSt r 0)⟩
        simpa [hiff] using hinv.topkDoneVal r
      gemmVal := hinv.gemmVal
      reduceVal := fun r p h => hinv.reduceVal r p (hge r p 3 (by simp) h)
      outVal := fun r p h => hinv.outVal r p (hge r p 17 (by simp) h)
      frame := hinv.frame
      histClass := histClass_append hmono hinv.histClass (.emptySeg _ _)
      barVal := fun r => by
        simp only [Machine.trace, counterValue_append_segment, hbarEq]
        exact hinv.barVal r
      barCount := fun r p => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment, hbarEq]
        exact hinv.barCount r p
      barOtherZero := fun r a h0 h1 => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barOtherZero r a h0 h1
      atProdStore := fun r k h => by
        have ha := hinv.atProdStore r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdCnt := fun r k h => by
        have ha := hinv.atProdCnt r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdPub := fun r k h => by
        have ha := hinv.atProdPub r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdReset := fun r k h => by
        have ha := hinv.atProdReset r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsGemmWait := fun r p h => by
        have ha := hinv.atConsGemmWait r p (hge r p 2 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsLocalRed := fun r p h => by
        have ha := hinv.atConsLocalRed r p (hge r p 3 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPreArr := fun r p h => by
        have ha := hinv.atConsPreArr r p (hge r p 4 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPreWait := fun r p h => by
        have ha := hinv.atConsPreWait r p (hge r p 6 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPub := fun r h => by
        have ha := hinv.atConsPub r (hge r 0 8 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll0 := fun r h => by
        have ha := hinv.atConsPoll0 r (hge r 0 10 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll1 := fun r h => by
        have ha := hinv.atConsPoll1 r (hge r 0 12 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPostArr := fun r p h => by
        have ha := hinv.atConsPostArr r p (hge r p 14 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPostWait := fun r p h => by
        have ha := hinv.atConsPostWait r p (hge r p 16 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsAR := fun r p h => by
        have ha := hinv.atConsAR r p (hge r p 17 (by simp) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      ltStoreToCnt := hinv.ltStoreToCnt
      ltCntToLastCnt := hinv.ltCntToLastCnt
      ltLastCntToPub := hinv.ltLastCntToPub
      ltPubToReset := hinv.ltPubToReset
      ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p (hge r p 2 (by simp) h)
      ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p (hge r p 3 (by simp) h)
      ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p (hge r p 4 (by simp) h)
      ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ (hge r p₂ 6 (by simp) h)
      ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r (hge r 0 8 (by simp) h)
      ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r (hge r 0 10 (by simp) h)
      ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r (hge r 0 12 (by simp) h)
      ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r (hge r 0 14 (by simp) h)
      ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r (hge r 0 14 (by simp) h)
      ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p (hge r p 14 (by simp) h)
      ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ (hge r p₂ 16 (by simp) h)
      ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p (hge r p 17 (by simp) h) }

/-! ### Segment step cases -/

set_option maxHeartbeats 600000 in
private theorem d5InvAt_segment_prod {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r₀ k₀ : Fin 2)
    {pc : PC} {seg : Segment} {mem : DistState}
    (atPC : s.pc (prod r₀ k₀) = some (.ready pc))
    (code : seg = ((repLaunch inp reach w).program (prod r₀ k₀)).segment pc)
    (success : seg.run s.mem = some mem) :
    D5Inv inp reach w init
      { s with
        mem := mem
        history := s.history ++ [.segment (prod r₀ k₀) (seg.reads s.mem) (seg.writes s.mem)]
        pc := Function.update s.pc (prod r₀ k₀)
          (((repLaunch inp reach w).program (prod r₀ k₀)).next pc s.mem).cursor } := by
  have hpat := hinv.prodAt r₀ k₀
  rw [program_prod] at code ⊢
  generalize hst : g.pSt r₀ k₀ = st at hpat
  match st with
  | 0 =>
    simp only [ProdAt] at hpat
    rw [hpat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [prodProg, prodStoreSeg] at success
    cases Option.some.inj success
    let g' : Ghost := { g with
      pSt := updPSt g r₀ k₀ 1
      iProdStore := updIdx2 g.iProdStore r₀ k₀ s.history.length }
    have hmono : GhostMono g g' := by
      refine ⟨?_, ?_, fun _ _ => Nat.le_refl _, ?_,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl⟩
      · intro r k; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
        · simp [g', updPSt, h]
      · intro r k h7; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; omega
        · simp [g', updPSt, h, h7]
      · intro r k h1; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; omega
        · simp [g', updIdx2, h]
    have hge2 : ∀ r k n, 2 ≤ n → n ≤ g'.pSt r k → n ≤ g.pSt r k := by
      intro r k n hn hle; by_cases h : r = r₀ ∧ k = k₀
      · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt] at hle; omega
      · simp [g', updPSt, h] at hle; exact hle
    have harrEq : ∀ r, rankProdArrivals g'.pSt r = rankProdArrivals g.pSt r := by
      intro r; simp only [rankProdArrivals]
      have h0 : (2 ≤ g'.pSt r 0) ↔ (2 ≤ g.pSt r 0) :=
        ⟨hge2 r 0 2 (by omega), fun h => Nat.le_trans h (hmono.pSt r 0)⟩
      have h1 : (2 ≤ g'.pSt r 1) ↔ (2 ≤ g.pSt r 1) :=
        ⟨hge2 r 1 2 (by omega), fun h => Nat.le_trans h (hmono.pSt r 1)⟩
      simp [h0, h1]
    have hpubEq : ∀ r, rankGemmPublished g'.pSt r = rankGemmPublished g.pSt r := by
      intro r; simp only [rankGemmPublished]
      have h0 : (6 ≤ g'.pSt r 0) ↔ (6 ≤ g.pSt r 0) :=
        ⟨hge2 r 0 6 (by omega), fun h => Nat.le_trans h (hmono.pSt r 0)⟩
      have h1 : (6 ≤ g'.pSt r 1) ↔ (6 ≤ g.pSt r 1) :=
        ⟨hge2 r 1 6 (by omega), fun h => Nat.le_trans h (hmono.pSt r 1)⟩
      simp [h0, h1]
    have hrstEq : ∀ r, rankCounterReset g'.pSt r = rankCounterReset g.pSt r := by
      intro r; simp only [rankCounterReset]
      have h0 : (g'.pSt r 0 = 7) ↔ (g.pSt r 0 = 7) := by
        constructor
        · intro h7; by_cases h : r = r₀ ∧ (0 : Fin 2) = k₀
          · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt] at h7
          · simp [g', updPSt, h] at h7; exact h7
        · exact hmono.pSt7 r 0
      have h1 : (g'.pSt r 1 = 7) ↔ (g.pSt r 1 = 7) := by
        constructor
        · intro h7; by_cases h : r = r₀ ∧ (1 : Fin 2) = k₀
          · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt] at h7
          · simp [g', updPSt, h] at h7; exact h7
        · exact hmono.pSt7 r 1
      simp [h0, h1]
    refine ⟨g', {
      pendingNil := hinv.pendingNil
      otherNone := fun a hp hc => by
        dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hinv.otherNone a hp hc
      prodAt := fun r k => by
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩
          dsimp only; simp only [g', updPSt, and_self, ↓reduceIte, Function.update_self, ProdAt, prodProg, Next.cursor]; try rfl
        · dsimp only; simp only [g', updPSt, h, ↓reduceIte, pc_update_prod_other h]; exact hinv.prodAt r k
      consAt := fun r p => by dsimp only; rw [pc_update_prod_cons]; exact hinv.consAt r p
      prodUniqueLast := fun r ⟨h0, h1⟩ =>
        hinv.prodUniqueLast r ⟨hge2 r 0 4 (by omega) h0, hge2 r 1 4 (by omega) h1⟩
      prodLastNeedsBoth := fun r k h => by
        have h' := hinv.prodLastNeedsBoth r k (hge2 r k 4 (by omega) h)
        exact ⟨Nat.le_trans h'.1 (hmono.pSt r 0), Nat.le_trans h'.2 (hmono.pSt r 1)⟩
      prodTwoHasLast := fun r h0 h1 => by
        rcases hinv.prodTwoHasLast r (hge2 r 0 2 (by omega) h0) (hge2 r 1 2 (by omega) h1) with h | h
        · exact Or.inl (Nat.le_trans h (hmono.pSt r 0))
        · exact Or.inr (Nat.le_trans h (hmono.pSt r 1))
      consNeedsGemmPub := fun r p h => by rw [hpubEq]; exact hinv.consNeedsGemmPub r p h
      consPreWaitNeedsBoth := hinv.consPreWaitNeedsBoth
      consPoll0NeedsPub := hinv.consPoll0NeedsPub
      consPoll1NeedsPub := hinv.consPoll1NeedsPub
      consPostWaitNeedsBoth := hinv.consPostWaitNeedsBoth
      cntVal := fun r => by
        dsimp only; rw [prodStoreSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)),
            if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)), harrEq, hrstEq]
        exact hinv.cntVal r
      gemmDoneVal := fun r => by
        dsimp only; rw [prodStoreSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)),
            if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)), hpubEq]
        exact hinv.gemmDoneVal r
      topkDoneVal := fun r => by
        dsimp only; rw [prodStoreSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)),
            if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.topkDoneVal r
      gemmVal := fun r k p h1 => by
        dsimp only; rw [prodStoreSeg_cell]
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩
          fin_cases p
          · rw [if_neg (by simp [gemmCell]), if_pos rfl]; rfl
          · rw [if_pos rfl]; rfl
        · have hne1 : gemmCell r.val k.val p.val ≠ gemmCell r₀.val k₀.val 1 := by
            fin_cases r <;> fin_cases k <;> fin_cases p <;> fin_cases r₀ <;> fin_cases k₀ <;>
              simp_all [gemmCell]
          have hne0 : gemmCell r.val k.val p.val ≠ gemmCell r₀.val k₀.val 0 := by
            fin_cases r <;> fin_cases k <;> fin_cases p <;> fin_cases r₀ <;> fin_cases k₀ <;>
              simp_all [gemmCell]
          rw [if_neg hne1, if_neg hne0]
          simp only [g', updPSt, h, ↓reduceIte] at h1
          exact hinv.gemmVal r k p h1
      reduceVal := fun r p h => by
        dsimp only; rw [prodStoreSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)),
            if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.reduceVal r p h
      outVal := fun r p h => by
        dsimp only; rw [prodStoreSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)),
            if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.outVal r p h
      frame := fun q hq => by
        dsimp only; rw [prodStoreSeg_cell]
        have hne1 : q ≠ gemmCell r₀.val k₀.val 1 := fun h => hq (.inl ⟨r₀, k₀, 1, h⟩)
        have hne0 : q ≠ gemmCell r₀.val k₀.val 0 := fun h => hq (.inl ⟨r₀, k₀, 0, h⟩)
        rw [if_neg hne1, if_neg hne0]
        exact hinv.frame q hq
      histClass := by
        rw [code]; simp only [prodProg, prodStoreSeg]
        refine histClass_append hmono hinv.histClass ?_
        have hidx : g'.iProdStore r₀ k₀ = s.history.length := by simp [g', updIdx2]
        rw [← hidx]
        exact .prodStore r₀ k₀ (by simp [g', updPSt])
      barVal := fun r => by
        simp only [Machine.trace, counterValue_append_segment]; exact hinv.barVal r
      barCount := fun r p => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barCount r p
      barOtherZero := fun r a h0 h1 => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barOtherZero r a h0 h1
      atProdStore := fun r k h1 => by
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updIdx2, and_self, ↓reduceIte, code, prodProg, prodStoreSeg]
          exact ⟨by simp, by rw [getElem?_append_last]⟩
        · simp only [g', updPSt, updIdx2, h, ↓reduceIte] at h1 ⊢
          have ha := hinv.atProdStore r k h1
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdCnt := fun r k h => by
        have ha := hinv.atProdCnt r k (hge2 r k 2 (by omega) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdPub := fun r k h => by
        have ha := hinv.atProdPub r k (hge2 r k 6 (by omega) h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdReset := fun r k h => by
        have h7 : g.pSt r k = 7 := by
          by_cases he : r = r₀ ∧ k = k₀
          · rcases he with ⟨rfl, rfl⟩; simp [g', updPSt] at h
          · simp [g', updPSt, he] at h; exact h
        have ha := hinv.atProdReset r k h7
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsGemmWait := fun r p h => by
        have ha := hinv.atConsGemmWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsLocalRed := fun r p h => by
        have ha := hinv.atConsLocalRed r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPreArr := fun r p h => by
        have ha := hinv.atConsPreArr r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPreWait := fun r p h => by
        have ha := hinv.atConsPreWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPub := fun r h => by
        have ha := hinv.atConsPub r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll0 := fun r h => by
        have ha := hinv.atConsPoll0 r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll1 := fun r h => by
        have ha := hinv.atConsPoll1 r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPostArr := fun r p h => by
        have ha := hinv.atConsPostArr r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPostWait := fun r p h => by
        have ha := hinv.atConsPostWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsAR := fun r p h => by
        have ha := hinv.atConsAR r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      ltStoreToCnt := fun r k h => by
        have h2 := hge2 r k 2 (by omega) h
        have hne : ¬ (r = r₀ ∧ k = k₀) := fun ⟨hr, hk⟩ => by subst hr; subst hk; omega
        simpa [g', updIdx2, hne] using hinv.ltStoreToCnt r k h2
      ltCntToLastCnt := fun r k₁ k₂ h1 h2 hne =>
        hinv.ltCntToLastCnt r k₁ k₂ (hge2 r k₁ 2 (by omega) h1) (hge2 r k₂ 4 (by omega) h2) hne
      ltLastCntToPub := fun r k h => hinv.ltLastCntToPub r k (hge2 r k 6 (by omega) h)
      ltPubToReset := fun r k h => by
        have h7 : g.pSt r k = 7 := by
          by_cases he : r = r₀ ∧ k = k₀
          · rcases he with ⟨rfl, rfl⟩; simp [g', updPSt] at h
          · simp [g', updPSt, he] at h; exact h
        exact hinv.ltPubToReset r k h7
      ltPubToGemmWait := hinv.ltPubToGemmWait
      ltGemmWaitToLocalRed := hinv.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hinv.ltLocalRedToPreArr
      ltPreArrToPreWait := hinv.ltPreArrToPreWait
      ltPreWaitToPub := hinv.ltPreWaitToPub
      ltPubToPoll0 := hinv.ltPubToPoll0
      ltPubToPoll1 := hinv.ltPubToPoll1
      ltPoll0ToPostArr0 := hinv.ltPoll0ToPostArr0
      ltPoll1ToPostArr0 := hinv.ltPoll1ToPostArr0
      ltPreArrToPostArr := hinv.ltPreArrToPostArr
      ltPostArrToPostWait := hinv.ltPostArrToPostWait
      ltPostWaitToAR := hinv.ltPostWaitToAR }⟩
  | 1 | 3 | 5 | 7 => simp [ProdAt] at hpat; rw [hpat] at atPC; cases atPC
  | _ + 8 => simp [ProdAt] at hpat
  | 2 =>
    simp only [ProdAt] at hpat
    rw [hpat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [prodProg, emptySeg] at success
    cases Option.some.inj success
    let g' : Ghost := { g with pSt := updPSt g r₀ k₀ 3 }
    have hmono : GhostMono g g' := by
      refine ⟨?_, ?_, fun _ _ => Nat.le_refl _,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl⟩
      · intro r k; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
        · simp [g', updPSt, h]
      · intro r k h7; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; omega
        · simp [g', updPSt, h, h7]
    have hiff : ∀ r k n, (n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 6) → (n ≤ g'.pSt r k ↔ n ≤ g.pSt r k) := by
      intro r k n hn
      by_cases h : r = r₀ ∧ k = k₀
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updPSt, and_self, ↓reduceIte, hst]
        rcases hn with rfl | rfl | rfl | rfl <;> omega
      · simp [g', updPSt, h]
    have hiff7 : ∀ r k, g'.pSt r k = 7 ↔ g.pSt r k = 7 := by
      intro r k; by_cases h : r = r₀ ∧ k = k₀
      · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
      · simp [g', updPSt, h]
    have harrEq : ∀ r, rankProdArrivals g'.pSt r = rankProdArrivals g.pSt r := by
      intro r; simp only [rankProdArrivals, hiff r 0 2 (by simp), hiff r 1 2 (by simp)]
    have hpubEq : ∀ r, rankGemmPublished g'.pSt r = rankGemmPublished g.pSt r := by
      intro r; simp only [rankGemmPublished, hiff r 0 6 (by simp), hiff r 1 6 (by simp)]
    have hrstEq : ∀ r, rankCounterReset g'.pSt r = rankCounterReset g.pSt r := by
      intro r; simp only [rankCounterReset, hiff7]
    refine ⟨g', {
      pendingNil := hinv.pendingNil
      otherNone := fun a hp hc => by
        dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hinv.otherNone a hp hc
      prodAt := fun r k => by
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩
          dsimp only; simp only [g', updPSt, and_self, ↓reduceIte, Function.update_self, ProdAt, prodProg, Next.cursor]; try rfl
        · dsimp only; simp only [g', updPSt, h, ↓reduceIte, pc_update_prod_other h]; exact hinv.prodAt r k
      consAt := fun r p => by dsimp only; rw [pc_update_prod_cons]; exact hinv.consAt r p
      prodUniqueLast := fun r ⟨h0, h1⟩ =>
        hinv.prodUniqueLast r ⟨(hiff r 0 4 (by simp)).mp h0, (hiff r 1 4 (by simp)).mp h1⟩
      prodLastNeedsBoth := fun r k h => by
        have h' := hinv.prodLastNeedsBoth r k ((hiff r k 4 (by simp)).mp h)
        exact ⟨(hiff r 0 2 (by simp)).mpr h'.1, (hiff r 1 2 (by simp)).mpr h'.2⟩
      prodTwoHasLast := fun r h0 h1 => by
        rcases hinv.prodTwoHasLast r ((hiff r 0 2 (by simp)).mp h0) ((hiff r 1 2 (by simp)).mp h1) with h | h
        · exact Or.inl ((hiff r 0 4 (by simp)).mpr h)
        · exact Or.inr ((hiff r 1 4 (by simp)).mpr h)
      consNeedsGemmPub := fun r p h => by rw [hpubEq]; exact hinv.consNeedsGemmPub r p h
      consPreWaitNeedsBoth := hinv.consPreWaitNeedsBoth
      consPoll0NeedsPub := hinv.consPoll0NeedsPub
      consPoll1NeedsPub := hinv.consPoll1NeedsPub
      consPostWaitNeedsBoth := hinv.consPostWaitNeedsBoth
      cntVal := fun r => by rw [harrEq, hrstEq]; exact hinv.cntVal r
      gemmDoneVal := fun r => by rw [hpubEq]; exact hinv.gemmDoneVal r
      topkDoneVal := hinv.topkDoneVal
      gemmVal := fun r k p h => hinv.gemmVal r k p ((hiff r k 1 (by simp)).mp h)
      reduceVal := hinv.reduceVal
      outVal := hinv.outVal
      frame := hinv.frame
      histClass := by
        rw [code]; simp only [prodProg, emptySeg]
        exact histClass_append hmono hinv.histClass (.emptySeg _ _)
      barVal := fun r => by
        simp only [Machine.trace, counterValue_append_segment]; exact hinv.barVal r
      barCount := fun r p => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barCount r p
      barOtherZero := fun r a h0 h1 => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barOtherZero r a h0 h1
      atProdStore := fun r k h => by
        have ha := hinv.atProdStore r k ((hiff r k 1 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdCnt := fun r k h => by
        have ha := hinv.atProdCnt r k ((hiff r k 2 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdPub := fun r k h => by
        have ha := hinv.atProdPub r k ((hiff r k 6 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdReset := fun r k h => by
        have ha := hinv.atProdReset r k ((hiff7 r k).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsGemmWait := fun r p h => by
        have ha := hinv.atConsGemmWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsLocalRed := fun r p h => by
        have ha := hinv.atConsLocalRed r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPreArr := fun r p h => by
        have ha := hinv.atConsPreArr r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPreWait := fun r p h => by
        have ha := hinv.atConsPreWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPub := fun r h => by
        have ha := hinv.atConsPub r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll0 := fun r h => by
        have ha := hinv.atConsPoll0 r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll1 := fun r h => by
        have ha := hinv.atConsPoll1 r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPostArr := fun r p h => by
        have ha := hinv.atConsPostArr r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPostWait := fun r p h => by
        have ha := hinv.atConsPostWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsAR := fun r p h => by
        have ha := hinv.atConsAR r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      ltStoreToCnt := fun r k h => hinv.ltStoreToCnt r k ((hiff r k 2 (by simp)).mp h)
      ltCntToLastCnt := fun r k₁ k₂ h1 h2 hne =>
        hinv.ltCntToLastCnt r k₁ k₂ ((hiff r k₁ 2 (by simp)).mp h1) ((hiff r k₂ 4 (by simp)).mp h2) hne
      ltLastCntToPub := fun r k h => hinv.ltLastCntToPub r k ((hiff r k 6 (by simp)).mp h)
      ltPubToReset := fun r k h => hinv.ltPubToReset r k ((hiff7 r k).mp h)
      ltPubToGemmWait := hinv.ltPubToGemmWait
      ltGemmWaitToLocalRed := hinv.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hinv.ltLocalRedToPreArr
      ltPreArrToPreWait := hinv.ltPreArrToPreWait
      ltPreWaitToPub := hinv.ltPreWaitToPub
      ltPubToPoll0 := hinv.ltPubToPoll0
      ltPubToPoll1 := hinv.ltPubToPoll1
      ltPoll0ToPostArr0 := hinv.ltPoll0ToPostArr0
      ltPoll1ToPostArr0 := hinv.ltPoll1ToPostArr0
      ltPreArrToPostArr := hinv.ltPreArrToPostArr
      ltPostArrToPostWait := hinv.ltPostArrToPostWait
      ltPostWaitToAR := hinv.ltPostWaitToAR }⟩
  | 4 =>
    simp only [ProdAt] at hpat
    rw [hpat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [prodProg, emptySeg] at success
    cases Option.some.inj success
    let g' : Ghost := { g with pSt := updPSt g r₀ k₀ 5 }
    have hmono : GhostMono g g' := by
      refine ⟨?_, ?_, fun _ _ => Nat.le_refl _,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl⟩
      · intro r k; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
        · simp [g', updPSt, h]
      · intro r k h7; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; omega
        · simp [g', updPSt, h, h7]
    have hiff : ∀ r k n, (n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 6) → (n ≤ g'.pSt r k ↔ n ≤ g.pSt r k) := by
      intro r k n hn
      by_cases h : r = r₀ ∧ k = k₀
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updPSt, and_self, ↓reduceIte, hst]
        rcases hn with rfl | rfl | rfl | rfl <;> omega
      · simp [g', updPSt, h]
    have hiff7 : ∀ r k, g'.pSt r k = 7 ↔ g.pSt r k = 7 := by
      intro r k; by_cases h : r = r₀ ∧ k = k₀
      · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
      · simp [g', updPSt, h]
    have harrEq : ∀ r, rankProdArrivals g'.pSt r = rankProdArrivals g.pSt r := by
      intro r; simp only [rankProdArrivals, hiff r 0 2 (by simp), hiff r 1 2 (by simp)]
    have hpubEq : ∀ r, rankGemmPublished g'.pSt r = rankGemmPublished g.pSt r := by
      intro r; simp only [rankGemmPublished, hiff r 0 6 (by simp), hiff r 1 6 (by simp)]
    have hrstEq : ∀ r, rankCounterReset g'.pSt r = rankCounterReset g.pSt r := by
      intro r; simp only [rankCounterReset, hiff7]
    refine ⟨g', {
      pendingNil := hinv.pendingNil
      otherNone := fun a hp hc => by
        dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hinv.otherNone a hp hc
      prodAt := fun r k => by
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩
          dsimp only; simp only [g', updPSt, and_self, ↓reduceIte, Function.update_self, ProdAt, prodProg, Next.cursor]; try rfl
        · dsimp only; simp only [g', updPSt, h, ↓reduceIte, pc_update_prod_other h]; exact hinv.prodAt r k
      consAt := fun r p => by dsimp only; rw [pc_update_prod_cons]; exact hinv.consAt r p
      prodUniqueLast := fun r ⟨h0, h1⟩ =>
        hinv.prodUniqueLast r ⟨(hiff r 0 4 (by simp)).mp h0, (hiff r 1 4 (by simp)).mp h1⟩
      prodLastNeedsBoth := fun r k h => by
        have h' := hinv.prodLastNeedsBoth r k ((hiff r k 4 (by simp)).mp h)
        exact ⟨(hiff r 0 2 (by simp)).mpr h'.1, (hiff r 1 2 (by simp)).mpr h'.2⟩
      prodTwoHasLast := fun r h0 h1 => by
        rcases hinv.prodTwoHasLast r ((hiff r 0 2 (by simp)).mp h0) ((hiff r 1 2 (by simp)).mp h1) with h | h
        · exact Or.inl ((hiff r 0 4 (by simp)).mpr h)
        · exact Or.inr ((hiff r 1 4 (by simp)).mpr h)
      consNeedsGemmPub := fun r p h => by rw [hpubEq]; exact hinv.consNeedsGemmPub r p h
      consPreWaitNeedsBoth := hinv.consPreWaitNeedsBoth
      consPoll0NeedsPub := hinv.consPoll0NeedsPub
      consPoll1NeedsPub := hinv.consPoll1NeedsPub
      consPostWaitNeedsBoth := hinv.consPostWaitNeedsBoth
      cntVal := fun r => by rw [harrEq, hrstEq]; exact hinv.cntVal r
      gemmDoneVal := fun r => by rw [hpubEq]; exact hinv.gemmDoneVal r
      topkDoneVal := hinv.topkDoneVal
      gemmVal := fun r k p h => hinv.gemmVal r k p ((hiff r k 1 (by simp)).mp h)
      reduceVal := hinv.reduceVal
      outVal := hinv.outVal
      frame := hinv.frame
      histClass := by
        rw [code]; simp only [prodProg, emptySeg]
        exact histClass_append hmono hinv.histClass (.emptySeg _ _)
      barVal := fun r => by
        simp only [Machine.trace, counterValue_append_segment]; exact hinv.barVal r
      barCount := fun r p => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barCount r p
      barOtherZero := fun r a h0 h1 => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barOtherZero r a h0 h1
      atProdStore := fun r k h => by
        have ha := hinv.atProdStore r k ((hiff r k 1 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdCnt := fun r k h => by
        have ha := hinv.atProdCnt r k ((hiff r k 2 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdPub := fun r k h => by
        have ha := hinv.atProdPub r k ((hiff r k 6 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdReset := fun r k h => by
        have ha := hinv.atProdReset r k ((hiff7 r k).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsGemmWait := fun r p h => by
        have ha := hinv.atConsGemmWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsLocalRed := fun r p h => by
        have ha := hinv.atConsLocalRed r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPreArr := fun r p h => by
        have ha := hinv.atConsPreArr r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPreWait := fun r p h => by
        have ha := hinv.atConsPreWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPub := fun r h => by
        have ha := hinv.atConsPub r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll0 := fun r h => by
        have ha := hinv.atConsPoll0 r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll1 := fun r h => by
        have ha := hinv.atConsPoll1 r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPostArr := fun r p h => by
        have ha := hinv.atConsPostArr r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPostWait := fun r p h => by
        have ha := hinv.atConsPostWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsAR := fun r p h => by
        have ha := hinv.atConsAR r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      ltStoreToCnt := fun r k h => hinv.ltStoreToCnt r k ((hiff r k 2 (by simp)).mp h)
      ltCntToLastCnt := fun r k₁ k₂ h1 h2 hne =>
        hinv.ltCntToLastCnt r k₁ k₂ ((hiff r k₁ 2 (by simp)).mp h1) ((hiff r k₂ 4 (by simp)).mp h2) hne
      ltLastCntToPub := fun r k h => hinv.ltLastCntToPub r k ((hiff r k 6 (by simp)).mp h)
      ltPubToReset := fun r k h => hinv.ltPubToReset r k ((hiff7 r k).mp h)
      ltPubToGemmWait := hinv.ltPubToGemmWait
      ltGemmWaitToLocalRed := hinv.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hinv.ltLocalRedToPreArr
      ltPreArrToPreWait := hinv.ltPreArrToPreWait
      ltPreWaitToPub := hinv.ltPreWaitToPub
      ltPubToPoll0 := hinv.ltPubToPoll0
      ltPubToPoll1 := hinv.ltPubToPoll1
      ltPoll0ToPostArr0 := hinv.ltPoll0ToPostArr0
      ltPoll1ToPostArr0 := hinv.ltPoll1ToPostArr0
      ltPreArrToPostArr := hinv.ltPreArrToPostArr
      ltPostArrToPostWait := hinv.ltPostArrToPostWait
      ltPostWaitToAR := hinv.ltPostWaitToAR }⟩
  | 6 =>
    simp only [ProdAt] at hpat
    rw [hpat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [prodProg, prodResetSeg] at success
    cases Option.some.inj success
    have hother_lt4 : ∀ k : Fin 2, k ≠ k₀ → g.pSt r₀ k < 4 := by
      intro k hne
      have hu := hinv.prodUniqueLast r₀
      fin_cases k₀ <;> fin_cases k <;> simp_all
    let g' : Ghost := { g with
      pSt := updPSt g r₀ k₀ 7
      iProdReset := updIdx1 g.iProdReset r₀ s.history.length }
    have hmono : GhostMono g g' := by
      refine ⟨?_, ?_, fun _ _ => Nat.le_refl _,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, ?_,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl⟩
      · intro r k; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
        · simp [g', updPSt, h]
      · intro r k h7; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; omega
        · simp [g', updPSt, h, h7]
      · intro r k h7; by_cases hr : r = r₀
        · subst hr
          by_cases hk : k = k₀
          · subst hk; omega
          · have := hother_lt4 k hk; omega
        · simp [g', updIdx1, hr]
    have hiff : ∀ r k n, (n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 6) → (n ≤ g'.pSt r k ↔ n ≤ g.pSt r k) := by
      intro r k n hn
      by_cases h : r = r₀ ∧ k = k₀
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updPSt, and_self, ↓reduceIte, hst]
        rcases hn with rfl | rfl | rfl | rfl <;> omega
      · simp [g', updPSt, h]
    have harrEq : ∀ r, rankProdArrivals g'.pSt r = rankProdArrivals g.pSt r := by
      intro r; simp only [rankProdArrivals, hiff r 0 2 (by simp), hiff r 1 2 (by simp)]
    have hpubEq : ∀ r, rankGemmPublished g'.pSt r = rankGemmPublished g.pSt r := by
      intro r; simp only [rankGemmPublished, hiff r 0 6 (by simp), hiff r 1 6 (by simp)]
    have hrst_r0 : rankCounterReset g'.pSt r₀ = true := by
      simp only [rankCounterReset, Bool.or_eq_true, decide_eq_true_eq]
      fin_cases k₀
      · exact Or.inl (by simp [g', updPSt])
      · exact Or.inr (by simp [g', updPSt])
    have hrst_ne : ∀ r, r ≠ r₀ → rankCounterReset g'.pSt r = rankCounterReset g.pSt r := by
      intro r hr; simp [rankCounterReset, g', updPSt, hr]
    refine ⟨g', {
      pendingNil := hinv.pendingNil
      otherNone := fun a hp hc => by
        dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hinv.otherNone a hp hc
      prodAt := fun r k => by
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩
          dsimp only; simp only [g', updPSt, and_self, ↓reduceIte, Function.update_self, ProdAt, prodProg, Next.cursor]; try rfl
        · dsimp only; simp only [g', updPSt, h, ↓reduceIte, pc_update_prod_other h]; exact hinv.prodAt r k
      consAt := fun r p => by dsimp only; rw [pc_update_prod_cons]; exact hinv.consAt r p
      prodUniqueLast := fun r ⟨h0, h1⟩ =>
        hinv.prodUniqueLast r ⟨(hiff r 0 4 (by simp)).mp h0, (hiff r 1 4 (by simp)).mp h1⟩
      prodLastNeedsBoth := fun r k h => by
        have h' := hinv.prodLastNeedsBoth r k ((hiff r k 4 (by simp)).mp h)
        exact ⟨(hiff r 0 2 (by simp)).mpr h'.1, (hiff r 1 2 (by simp)).mpr h'.2⟩
      prodTwoHasLast := fun r h0 h1 => by
        rcases hinv.prodTwoHasLast r ((hiff r 0 2 (by simp)).mp h0) ((hiff r 1 2 (by simp)).mp h1) with h | h
        · exact Or.inl ((hiff r 0 4 (by simp)).mpr h)
        · exact Or.inr ((hiff r 1 4 (by simp)).mpr h)
      consNeedsGemmPub := fun r p h => by rw [hpubEq]; exact hinv.consNeedsGemmPub r p h
      consPreWaitNeedsBoth := hinv.consPreWaitNeedsBoth
      consPoll0NeedsPub := hinv.consPoll0NeedsPub
      consPoll1NeedsPub := hinv.consPoll1NeedsPub
      consPostWaitNeedsBoth := hinv.consPostWaitNeedsBoth
      cntVal := fun r => by
        dsimp only; rw [prodResetSeg_cell]
        by_cases hr : r = r₀
        · subst hr; rw [if_pos rfl, hrst_r0]; rfl
        · have hne : cntCell r.val ≠ cntCell r₀.val := by
            fin_cases r <;> fin_cases r₀ <;> simp_all [cntCell]
          rw [if_neg hne, hrst_ne r hr, harrEq]; exact hinv.cntVal r
      gemmDoneVal := fun r => by
        dsimp only; rw [prodResetSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)), hpubEq]
        exact hinv.gemmDoneVal r
      topkDoneVal := fun r => by
        dsimp only; rw [prodResetSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.topkDoneVal r
      gemmVal := fun r k p h => by
        dsimp only; rw [prodResetSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.gemmVal r k p ((hiff r k 1 (by simp)).mp h)
      reduceVal := fun r p h => by
        dsimp only; rw [prodResetSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.reduceVal r p h
      outVal := fun r p h => by
        dsimp only; rw [prodResetSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.outVal r p h
      frame := fun q hq => by
        dsimp only; rw [prodResetSeg_cell, if_neg (fun h => hq (.inr (.inl ⟨r₀, h⟩)))]
        exact hinv.frame q hq
      histClass := by
        rw [code]; simp only [prodProg, prodResetSeg]
        refine histClass_append hmono hinv.histClass ?_
        have hidx : g'.iProdReset r₀ = s.history.length := by simp [g', updIdx1]
        rw [← hidx]
        exact .prodReset r₀ k₀ (by simp [g', updPSt])
      barVal := fun r => by
        simp only [Machine.trace, counterValue_append_segment]; exact hinv.barVal r
      barCount := fun r p => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barCount r p
      barOtherZero := fun r a h0 h1 => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barOtherZero r a h0 h1
      atProdStore := fun r k h => by
        have ha := hinv.atProdStore r k ((hiff r k 1 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdCnt := fun r k h => by
        have ha := hinv.atProdCnt r k ((hiff r k 2 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdPub := fun r k h => by
        have ha := hinv.atProdPub r k ((hiff r k 6 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdReset := fun r k h7 => by
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updIdx1, ↓reduceIte, code, prodProg, prodResetSeg]
          exact ⟨by simp, by rw [getElem?_append_last]⟩
        · by_cases hr : r = r₀
          · subst hr
            have hk : k ≠ k₀ := fun hk => h ⟨rfl, hk⟩
            simp only [g', updPSt, hk, and_false, ↓reduceIte] at h7
            have := hother_lt4 k hk; omega
          · simp only [g', updPSt, updIdx1, hr, ↓reduceIte] at h7 ⊢
            have ha := hinv.atProdReset r k h7
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsGemmWait := fun r p h => by
        have ha := hinv.atConsGemmWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsLocalRed := fun r p h => by
        have ha := hinv.atConsLocalRed r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPreArr := fun r p h => by
        have ha := hinv.atConsPreArr r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPreWait := fun r p h => by
        have ha := hinv.atConsPreWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPub := fun r h => by
        have ha := hinv.atConsPub r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll0 := fun r h => by
        have ha := hinv.atConsPoll0 r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll1 := fun r h => by
        have ha := hinv.atConsPoll1 r h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPostArr := fun r p h => by
        have ha := hinv.atConsPostArr r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPostWait := fun r p h => by
        have ha := hinv.atConsPostWait r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsAR := fun r p h => by
        have ha := hinv.atConsAR r p h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      ltStoreToCnt := fun r k h => hinv.ltStoreToCnt r k ((hiff r k 2 (by simp)).mp h)
      ltCntToLastCnt := fun r k₁ k₂ h1 h2 hne =>
        hinv.ltCntToLastCnt r k₁ k₂ ((hiff r k₁ 2 (by simp)).mp h1) ((hiff r k₂ 4 (by simp)).mp h2) hne
      ltLastCntToPub := fun r k h => hinv.ltLastCntToPub r k ((hiff r k 6 (by simp)).mp h)
      ltPubToReset := fun r k h7 => by
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updIdx1, ↓reduceIte]
          exact (hinv.atProdPub r k (by omega)).1
        · by_cases hr : r = r₀
          · subst hr; have hk : k ≠ k₀ := fun hk => h ⟨rfl, hk⟩
            simp only [g', updPSt, hk, and_false, ↓reduceIte] at h7
            have := hother_lt4 k hk; omega
          · simp only [g', updPSt, updIdx1, hr, ↓reduceIte] at h7 ⊢
            exact hinv.ltPubToReset r k h7
      ltPubToGemmWait := hinv.ltPubToGemmWait
      ltGemmWaitToLocalRed := hinv.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hinv.ltLocalRedToPreArr
      ltPreArrToPreWait := hinv.ltPreArrToPreWait
      ltPreWaitToPub := hinv.ltPreWaitToPub
      ltPubToPoll0 := hinv.ltPubToPoll0
      ltPubToPoll1 := hinv.ltPubToPoll1
      ltPoll0ToPostArr0 := hinv.ltPoll0ToPostArr0
      ltPoll1ToPostArr0 := hinv.ltPoll1ToPostArr0
      ltPreArrToPostArr := hinv.ltPreArrToPostArr
      ltPostArrToPostWait := hinv.ltPostArrToPostWait
      ltPostWaitToAR := hinv.ltPostWaitToAR }⟩

set_option maxHeartbeats 600000 in
private theorem d5InvAt_segment_cons {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r₀ p₀ : Fin 2)
    {pc : PC} {seg : Segment} {mem : DistState}
    (atPC : s.pc (cons r₀ p₀) = some (.ready pc))
    (code : seg = ((repLaunch inp reach w).program (cons r₀ p₀)).segment pc)
    (success : seg.run s.mem = some mem) :
    D5Inv inp reach w init
      { s with
        mem := mem
        history := s.history ++ [.segment (cons r₀ p₀) (seg.reads s.mem) (seg.writes s.mem)]
        pc := Function.update s.pc (cons r₀ p₀)
          (((repLaunch inp reach w).program (cons r₀ p₀)).next pc s.mem).cursor } := by
  have hcat := hinv.consAt r₀ p₀
  rw [program_cons] at code ⊢
  generalize hst : g.cSt r₀ p₀ = st at hcat
  match st with
  | 0 =>
    simp only [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, emptySeg] at success; cases Option.some.inj success
    rw [code]; simp only [consProg, emptySeg, Next.cursor]
    exact ⟨_, d5InvAt_cons_emptySeg hinv r₀ p₀ 0 hst (by simp) rfl⟩
  | 4 =>
    simp only [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, emptySeg] at success; cases Option.some.inj success
    rw [code]; simp only [consProg, emptySeg, Next.cursor]
    exact ⟨_, d5InvAt_cons_emptySeg hinv r₀ p₀ 4 hst (by simp) rfl⟩
  | 6 =>
    simp only [ConsAt] at hcat; rcases hcat with ⟨hp0, hcat⟩; subst hp0
    rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, emptySeg] at success; cases Option.some.inj success
    rw [code]; simp only [consProg, emptySeg, Next.cursor, ↓reduceIte]
    exact ⟨_, d5InvAt_cons_emptySeg hinv r₀ 0 6 hst (by simp) ⟨rfl, rfl⟩⟩
  | 8 =>
    simp only [ConsAt] at hcat; rcases hcat with ⟨hp0, hcat⟩; subst hp0
    rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, emptySeg] at success; cases Option.some.inj success
    rw [code]; simp only [consProg, emptySeg, Next.cursor, ↓reduceIte]
    exact ⟨_, d5InvAt_cons_emptySeg hinv r₀ 0 8 hst (by simp) ⟨rfl, rfl⟩⟩
  | 10 =>
    simp only [ConsAt] at hcat; rcases hcat with ⟨hp0, hcat⟩; subst hp0
    rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, emptySeg] at success; cases Option.some.inj success
    rw [code]; simp only [consProg, emptySeg, Next.cursor, ↓reduceIte]
    exact ⟨_, d5InvAt_cons_emptySeg hinv r₀ 0 10 hst (by simp) ⟨rfl, rfl⟩⟩
  | 12 =>
    simp only [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, emptySeg] at success; cases Option.some.inj success
    rw [code]; simp only [consProg, emptySeg, Next.cursor]
    exact ⟨_, d5InvAt_cons_emptySeg hinv r₀ p₀ 12 hst (by simp) rfl⟩
  | 14 =>
    simp only [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, emptySeg] at success; cases Option.some.inj success
    rw [code]; simp only [consProg, emptySeg, Next.cursor]
    exact ⟨_, d5InvAt_cons_emptySeg hinv r₀ p₀ 14 hst (by simp) rfl⟩
  | 2 =>
    simp only [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, consLocalReduceSeg] at success
    cases Option.some.inj success
    have hpub : rankGemmPublished g.pSt r₀ = true := hinv.consNeedsGemmPub r₀ p₀ (by omega)
    have hboth : 1 ≤ g.pSt r₀ 0 ∧ 1 ≤ g.pSt r₀ 1 := by
      simp only [rankGemmPublished, Bool.or_eq_true, decide_eq_true_eq] at hpub
      rcases hpub with h0 | h1
      · have hb := hinv.prodLastNeedsBoth r₀ 0 (by omega); exact ⟨by omega, by omega⟩
      · have hb := hinv.prodLastNeedsBoth r₀ 1 (by omega); exact ⟨by omega, by omega⟩
    have hg0 := hinv.gemmVal r₀ 0 p₀ hboth.1
    have hg1 := hinv.gemmVal r₀ 1 p₀ hboth.2
    let g' : Ghost := { g with
      cSt := updCSt g r₀ p₀ 3
      iConsLocalRed := updIdx2 g.iConsLocalRed r₀ p₀ s.history.length }
    have hmono : GhostMono g g' := by
      refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, ?_, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl⟩
      · intro r p; by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
        · simp [g', updCSt, h]
      · intro r p h3; by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩; omega
        · simp [g', updIdx2, h]
    have hiff : ∀ r p n, (n = 2 ∨ n = 4 ∨ n = 6 ∨ n = 8 ∨ n = 10 ∨ n = 12 ∨ n = 14 ∨ n = 16 ∨ n = 17) →
        (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
      intro r p n hn
      by_cases h : r = r₀ ∧ p = p₀
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
        rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
      · simp [g', updCSt, h]
    have hbarEq : ∀ r p, consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
      intro r p; simp only [consBarArrivals, hiff r p 4 (by simp), hiff r p 14 (by simp)]
    refine ⟨g', {
      pendingNil := hinv.pendingNil
      otherNone := fun a hp hc => by
        dsimp only; rw [Function.update_of_ne (hc r₀ p₀)]; exact hinv.otherNone a hp hc
      prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
      consAt := fun r p => by
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          dsimp only; simp only [g', updCSt, and_self, ↓reduceIte, Function.update_self, ConsAt, consProg, Next.cursor, ↓reduceIte]; try rfl
        · dsimp only; simp only [g', updCSt, h, ↓reduceIte, pc_update_cons_other h]; exact hinv.consAt r p
      prodUniqueLast := hinv.prodUniqueLast
      prodLastNeedsBoth := hinv.prodLastNeedsBoth
      prodTwoHasLast := hinv.prodTwoHasLast
      consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
      consPreWaitNeedsBoth := fun r p h => by
        have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h)
        exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
      consPoll0NeedsPub := fun r h =>
        (hiff 0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r ((hiff r 0 10 (by simp)).mp h))
      consPoll1NeedsPub := fun r h =>
        (hiff 1 0 8 (by simp)).mpr (hinv.consPoll1NeedsPub r ((hiff r 0 12 (by simp)).mp h))
      consPostWaitNeedsBoth := fun r p h => by
        have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h)
        exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
      cntVal := fun r => by
        dsimp only; rw [consLocalReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.cntVal r
      gemmDoneVal := fun r => by
        dsimp only; rw [consLocalReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.gemmDoneVal r
      topkDoneVal := fun r => by
        dsimp only; rw [consLocalReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        simp only [hiff r 0 8 (by simp)]
        exact hinv.topkDoneVal r
      gemmVal := fun r k p h => by
        dsimp only; rw [consLocalReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.gemmVal r k p h
      reduceVal := fun r p h3 => by
        dsimp only; rw [consLocalReduceSeg_cell]
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          rw [if_pos rfl]; simp only [Fin.val_zero, Fin.val_one] at hg0 hg1; rw [hg0, hg1, readReal_real, readReal_real]
        · have hne : reduceCell r.val p.val ≠ reduceCell r₀.val p₀.val := fun heq => h (reduceCell_inj heq)
          rw [if_neg hne]
          simp only [g', updCSt, h, ↓reduceIte] at h3
          exact hinv.reduceVal r p h3
      outVal := fun r p h => by
        dsimp only; rw [consLocalReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
      frame := fun q hq => by
        dsimp only; rw [consLocalReduceSeg_cell, if_neg (fun h => hq (.inr (.inr (.inr (.inl ⟨r₀, p₀, h⟩)))))]
        exact hinv.frame q hq
      histClass := by
        rw [code]; simp only [consProg, consLocalReduceSeg]
        refine histClass_append hmono hinv.histClass ?_
        have hidx : g'.iConsLocalRed r₀ p₀ = s.history.length := by simp [g', updIdx2]
        rw [← hidx]
        exact .consLocalRed r₀ p₀ (by simp [g', updCSt])
      barVal := fun r => by
        simp only [Machine.trace, counterValue_append_segment, hbarEq]; exact hinv.barVal r
      barCount := fun r p => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment, hbarEq]
        exact hinv.barCount r p
      barOtherZero := fun r a h0 h1 => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barOtherZero r a h0 h1
      atProdStore := fun r k h => by
        have ha := hinv.atProdStore r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdCnt := fun r k h => by
        have ha := hinv.atProdCnt r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdPub := fun r k h => by
        have ha := hinv.atProdPub r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdReset := fun r k h => by
        have ha := hinv.atProdReset r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsGemmWait := fun r p h => by
        have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsLocalRed := fun r p h3 => by
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updIdx2, and_self, ↓reduceIte, code, consProg, consLocalReduceSeg]
          exact ⟨by simp, by rw [getElem?_append_last]⟩
        · simp only [g', updCSt, updIdx2, h, ↓reduceIte] at h3 ⊢
          have ha := hinv.atConsLocalRed r p h3
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPreArr := fun r p h => by
        have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPreWait := fun r p h => by
        have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPub := fun r h => by
        have ha := hinv.atConsPub r ((hiff r 0 8 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll0 := fun r h => by
        have ha := hinv.atConsPoll0 r ((hiff r 0 10 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll1 := fun r h => by
        have ha := hinv.atConsPoll1 r ((hiff r 0 12 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPostArr := fun r p h => by
        have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPostWait := fun r p h => by
        have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsAR := fun r p h => by
        have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      ltStoreToCnt := hinv.ltStoreToCnt
      ltCntToLastCnt := hinv.ltCntToLastCnt
      ltLastCntToPub := hinv.ltLastCntToPub
      ltPubToReset := hinv.ltPubToReset
      ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
      ltGemmWaitToLocalRed := fun r p h3 => by
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updIdx2, and_self, ↓reduceIte]
          exact (hinv.atConsGemmWait r p (by omega)).1
        · simp only [g', updCSt, updIdx2, h, ↓reduceIte] at h3 ⊢
          exact hinv.ltGemmWaitToLocalRed r p h3
      ltLocalRedToPreArr := fun r p h => by
        have h4 := (hiff r p 4 (by simp)).mp h
        have hne : ¬ (r = r₀ ∧ p = p₀) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
        simpa [g', updIdx2, hne] using hinv.ltLocalRedToPreArr r p h4
      ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ ((hiff r p₂ 6 (by simp)).mp h)
      ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r ((hiff r 0 8 (by simp)).mp h)
      ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r ((hiff r 0 10 (by simp)).mp h)
      ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r ((hiff r 0 12 (by simp)).mp h)
      ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
      ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
      ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p ((hiff r p 14 (by simp)).mp h)
      ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ ((hiff r p₂ 16 (by simp)).mp h)
      ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p ((hiff r p 17 (by simp)).mp h) }⟩
  | 16 =>
    simp only [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
    rw [code] at success; simp only [consProg, consAllReduceSeg] at success
    cases Option.some.inj success
    -- Both ranks' reduce cells are populated before stage 16!
    have hpost := hinv.consPostWaitNeedsBoth r₀ p₀ (by omega)
    have hpub0 := hinv.consPoll0NeedsPub r₀ (by omega)
    have hpub1 := hinv.consPoll1NeedsPub r₀ (by omega)
    have hpre0 := hinv.consPreWaitNeedsBoth 0 0 (by omega)
    have hpre1 := hinv.consPreWaitNeedsBoth 1 0 (by omega)
    have hr0 : s.mem.cell (reduceCell 0 p₀.val) = MemCell.real (inp 0 0 p₀ + inp 0 1 p₀) := by
      fin_cases p₀
      · exact hinv.reduceVal 0 0 (by omega)
      · exact hinv.reduceVal 0 1 (by omega)
    have hr1 : s.mem.cell (reduceCell 1 p₀.val) = MemCell.real (inp 1 0 p₀ + inp 1 1 p₀) := by
      fin_cases p₀
      · exact hinv.reduceVal 1 0 (by omega)
      · exact hinv.reduceVal 1 1 (by omega)
    let g' : Ghost := { g with
      cSt := updCSt g r₀ p₀ 17
      iConsAR := updIdx2 g.iConsAR r₀ p₀ s.history.length }
    have hmono : GhostMono g g' := by
      refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
        fun _ _ _ => rfl, ?_⟩
      · intro r p; by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
        · simp [g', updCSt, h]
      · intro r p h17; by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩; omega
        · simp [g', updIdx2, h]
    have hiff : ∀ r p n, (n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 6 ∨ n = 8 ∨ n = 10 ∨ n = 12 ∨ n = 14 ∨ n = 16) →
        (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
      intro r p n hn
      by_cases h : r = r₀ ∧ p = p₀
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
        rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
      · simp [g', updCSt, h]
    have hbarEq : ∀ r p, consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
      intro r p; simp only [consBarArrivals, hiff r p 4 (by simp), hiff r p 14 (by simp)]
    refine ⟨g', {
      pendingNil := hinv.pendingNil
      otherNone := fun a hp hc => by
        dsimp only; rw [Function.update_of_ne (hc r₀ p₀)]; exact hinv.otherNone a hp hc
      prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
      consAt := fun r p => by
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          dsimp only; simp only [g', updCSt, and_self, ↓reduceIte, Function.update_self, ConsAt, consProg, Next.cursor]; try rfl
        · dsimp only; simp only [g', updCSt, h, ↓reduceIte, pc_update_cons_other h]; exact hinv.consAt r p
      prodUniqueLast := hinv.prodUniqueLast
      prodLastNeedsBoth := hinv.prodLastNeedsBoth
      prodTwoHasLast := hinv.prodTwoHasLast
      consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
      consPreWaitNeedsBoth := fun r p h => by
        have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h)
        exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
      consPoll0NeedsPub := fun r h =>
        (hiff 0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r ((hiff r 0 10 (by simp)).mp h))
      consPoll1NeedsPub := fun r h =>
        (hiff 1 0 8 (by simp)).mpr (hinv.consPoll1NeedsPub r ((hiff r 0 12 (by simp)).mp h))
      consPostWaitNeedsBoth := fun r p h => by
        have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h)
        exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
      cntVal := fun r => by
        dsimp only; rw [consAllReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.cntVal r
      gemmDoneVal := fun r => by
        dsimp only; rw [consAllReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.gemmDoneVal r
      topkDoneVal := fun r => by
        dsimp only; rw [consAllReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        simp only [hiff r 0 8 (by simp)]
        exact hinv.topkDoneVal r
      gemmVal := fun r k p h => by
        dsimp only; rw [consAllReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.gemmVal r k p h
      reduceVal := fun r p h => by
        dsimp only; rw [consAllReduceSeg_cell, if_neg (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
        exact hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
      outVal := fun r p h17 => by
        dsimp only; rw [consAllReduceSeg_cell]
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          rw [if_pos rfl, hr0, hr1, readReal_real, readReal_real]
        · have hne : outCell r.val p.val ≠ outCell r₀.val p₀.val := fun heq => h (outCell_inj heq)
          rw [if_neg hne]
          simp only [g', updCSt, h, ↓reduceIte] at h17
          exact hinv.outVal r p h17
      frame := fun q hq => by
        dsimp only; rw [consAllReduceSeg_cell, if_neg (fun h => hq (.inr (.inr (.inr (.inr (.inr ⟨r₀, p₀, h⟩))))))]
        exact hinv.frame q hq
      histClass := by
        rw [code]; simp only [consProg, consAllReduceSeg]
        refine histClass_append hmono hinv.histClass ?_
        have hidx : g'.iConsAR r₀ p₀ = s.history.length := by simp [g', updIdx2]
        rw [← hidx]
        exact .consAR r₀ p₀ (by simp [g', updCSt])
      barVal := fun r => by
        simp only [Machine.trace, counterValue_append_segment, hbarEq]; exact hinv.barVal r
      barCount := fun r p => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment, hbarEq]
        exact hinv.barCount r p
      barOtherZero := fun r a h0 h1 => by
        simp only [List.length_append, List.length_singleton, barArrivalsIn_append_segment]
        exact hinv.barOtherZero r a h0 h1
      atProdStore := fun r k h => by
        have ha := hinv.atProdStore r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdCnt := fun r k h => by
        have ha := hinv.atProdCnt r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdPub := fun r k h => by
        have ha := hinv.atProdPub r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atProdReset := fun r k h => by
        have ha := hinv.atProdReset r k h
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsGemmWait := fun r p h => by
        have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsLocalRed := fun r p h => by
        have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPreArr := fun r p h => by
        have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPreWait := fun r p h => by
        have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPub := fun r h => by
        have ha := hinv.atConsPub r ((hiff r 0 8 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll0 := fun r h => by
        have ha := hinv.atConsPoll0 r ((hiff r 0 10 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPoll1 := fun r h => by
        have ha := hinv.atConsPoll1 r ((hiff r 0 12 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsPostArr := fun r p h => by
        have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
          by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
      atConsPostWait := fun r p h => by
        have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
        exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      atConsAR := fun r p h17 => by
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updIdx2, and_self, ↓reduceIte, code, consProg, consAllReduceSeg]
          exact ⟨by simp, by rw [getElem?_append_last]⟩
        · simp only [g', updCSt, updIdx2, h, ↓reduceIte] at h17 ⊢
          have ha := hinv.atConsAR r p h17
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
      ltStoreToCnt := hinv.ltStoreToCnt
      ltCntToLastCnt := hinv.ltCntToLastCnt
      ltLastCntToPub := hinv.ltLastCntToPub
      ltPubToReset := hinv.ltPubToReset
      ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
      ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p ((hiff r p 3 (by simp)).mp h)
      ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p ((hiff r p 4 (by simp)).mp h)
      ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ ((hiff r p₂ 6 (by simp)).mp h)
      ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r ((hiff r 0 8 (by simp)).mp h)
      ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r ((hiff r 0 10 (by simp)).mp h)
      ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r ((hiff r 0 12 (by simp)).mp h)
      ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
      ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
      ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p ((hiff r p 14 (by simp)).mp h)
      ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ ((hiff r p₂ 16 (by simp)).mp h)
      ltPostWaitToAR := fun r p h17 => by
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updIdx2, and_self, ↓reduceIte]
          exact (hinv.atConsPostWait r p (by omega)).1
        · simp only [g', updCSt, updIdx2, h, ↓reduceIte] at h17 ⊢
          exact hinv.ltPostWaitToAR r p h17 }⟩
  | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 =>
    simp [ConsAt] at hcat; try (rcases hcat with ⟨_, hcat⟩)
    rw [hcat] at atPC; cases atPC
  | _ + 18 => simp [ConsAt] at hcat

/-! ### Fire step cases -/

set_option maxHeartbeats 600000 in
private theorem d5InvAt_fire_prod {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r₀ k₀ : Fin 2)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (atPC : s.pc (prod r₀ k₀) = some (.waiting h t k))
    (events : FireGroup (repLaunch inp reach w) (prod r₀ k₀) s.toMachine (h :: t) final values) :
    D5Inv inp reach w init { final with pc := Function.update s.pc (prod r₀ k₀) (some (.ready (k values))) } := by
  have hpat := hinv.prodAt r₀ k₀
  generalize hst : g.pSt r₀ k₀ = st at hpat
  match st with
  | 0 | 2 | 3 | 4 | 6 | 7 => simp [ProdAt] at hpat; rw [hpat] at atPC; cases atPC
  | _ + 8 => simp [ProdAt] at hpat
  | 1 =>
    simp only [ProdAt] at hpat
    rw [hpat] at atPC
    have hinj := Cursor.waiting.inj (Option.some.inj atPC)
    rcases hinj with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire
      -- Other producer on rank r₀ has pSt < 4 (since pSt r₀ k₀ = 1 < 2, by prodLastNeedsBoth)
      have hother_lt4 : ∀ k' : Fin 2, g.pSt r₀ k' < 4 := by
        intro k'
        by_contra hge
        have hb := hinv.prodLastNeedsBoth r₀ k' (Nat.le_of_not_lt hge)
        rcases fin2_cases k₀ with rfl | rfl <;> omega
      have hnoReset : rankCounterReset g.pSt r₀ = false := by
        simp only [rankCounterReset, Bool.or_eq_false_iff, decide_eq_false_iff_not]
        exact ⟨by have := hother_lt4 0; omega, by have := hother_lt4 1; omega⟩
      have hcnt0 := hinv.cntVal r₀
      simp only [hnoReset, Bool.false_eq_true, ↓reduceIte] at hcnt0
      obtain ⟨k₁, hk₁_ne, hk₁_all⟩ := other_fin2 k₀
      -- Split on whether the other producer k₁ has already fired its counter RMW
      by_cases hother2 : 2 ≤ g.pSt r₀ k₁
      · -- Second arriver: old = 1, new = 2, transitions to stage 4 (.prodPublish)
        have harr1 : rankProdArrivals g.pSt r₀ = 1 := by
          simp only [rankProdArrivals]
          fin_cases k₀ <;> fin_cases k₁ <;> simp_all <;> omega
        rw [harr1] at hcnt0
        have hmem_upd :
            w.put s.mem (cntCell r₀.val)
              (match (s.mem.cell (cntCell r₀.val)).readAs .nat with
               | some n => .of .nat (n + 1)
               | none => .of .nat 1) =
            w.put s.mem (cntCell r₀.val) (.of .nat 2) := by
          simp [hcnt0]
        let g' : Ghost := { g with
          pSt := updPSt g r₀ k₀ 4
          iProdCnt := updIdx2 g.iProdCnt r₀ k₀ s.history.length }
        have hmono : GhostMono g g' := by
          refine ⟨?_, ?_, fun _ _ => Nat.le_refl _,
            fun _ _ _ => rfl, ?_, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl⟩
          · intro r k; by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
            · simp [g', updPSt, h]
          · intro r k h7; by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩; omega
            · simp [g', updPSt, h, h7]
          · intro r k h2; by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩; omega
            · simp [g', updIdx2, h]
        have hiff16 : ∀ r k n, (n = 1 ∨ n = 6) → (n ≤ g'.pSt r k ↔ n ≤ g.pSt r k) := by
          intro r k n hn
          by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩; simp only [g', updPSt, and_self, ↓reduceIte, hst]
            rcases hn with rfl | rfl <;> omega
          · simp [g', updPSt, h]
        have hiff7 : ∀ r k, g'.pSt r k = 7 ↔ g.pSt r k = 7 := by
          intro r k; by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
          · simp [g', updPSt, h]
        have hpubEq : ∀ r, rankGemmPublished g'.pSt r = rankGemmPublished g.pSt r := by
          intro r; simp only [rankGemmPublished, hiff16 r 0 6 (by simp), hiff16 r 1 6 (by simp)]
        have hrstEq : ∀ r, rankCounterReset g'.pSt r = rankCounterReset g.pSt r := by
          intro r; simp only [rankCounterReset, hiff7]
        have harr_r0 : rankProdArrivals g'.pSt r₀ = 2 := by
          simp only [rankProdArrivals, g', updPSt]
          fin_cases k₀ <;> fin_cases k₁ <;> simp_all <;> omega
        have harr_ne : ∀ r, r ≠ r₀ → rankProdArrivals g'.pSt r = rankProdArrivals g.pSt r := by
          intro r hr; simp [rankProdArrivals, g', updPSt, hr]
        refine ⟨g', {
          pendingNil := hinv.pendingNil
          otherNone := fun a hp hc => by
            dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hinv.otherNone a hp hc
          prodAt := fun r k => by
            by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩
              simp only [g', updPSt, and_self, ↓reduceIte, Function.update_self, ProdAt, hcnt0]
              simp
            · dsimp only; simp only [g', updPSt, h, ↓reduceIte, pc_update_prod_other h]; exact hinv.prodAt r k
          consAt := fun r p => by dsimp only; rw [pc_update_prod_cons]; exact hinv.consAt r p
          prodUniqueLast := fun r ⟨h0, h1⟩ => by
            by_cases hr : r = r₀
            · subst hr
              fin_cases k₀
              · simp [g', updPSt] at h1; have := hother_lt4 1; omega
              · simp [g', updPSt] at h0; have := hother_lt4 0; omega
            · simp only [g', updPSt, hr, false_and, ↓reduceIte] at h0 h1
              exact hinv.prodUniqueLast r ⟨h0, h1⟩
          prodLastNeedsBoth := fun r k h4 => by
            by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩
              rcases fin2_cases k with rfl | rfl <;> rcases fin2_cases k₁ with rfl | rfl <;> simp_all [g', updPSt]
            · simp only [g', updPSt, h, ↓reduceIte] at h4
              have h' := hinv.prodLastNeedsBoth r k h4
              exact ⟨Nat.le_trans h'.1 (hmono.pSt r 0), Nat.le_trans h'.2 (hmono.pSt r 1)⟩
          prodTwoHasLast := fun r h0 h1 => by
            by_cases hr : r = r₀
            · subst hr; fin_cases k₀
              · exact Or.inl (by simp [g', updPSt])
              · exact Or.inr (by simp [g', updPSt])
            · simp only [g', updPSt, hr, false_and, ↓reduceIte] at h0 h1 ⊢
              exact hinv.prodTwoHasLast r h0 h1
          consNeedsGemmPub := fun r p h => by rw [hpubEq]; exact hinv.consNeedsGemmPub r p h
          consPreWaitNeedsBoth := hinv.consPreWaitNeedsBoth
          consPoll0NeedsPub := hinv.consPoll0NeedsPub
          consPoll1NeedsPub := hinv.consPoll1NeedsPub
          consPostWaitNeedsBoth := hinv.consPostWaitNeedsBoth
          cntVal := fun r => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (cntCell r.val) = _
            by_cases hr : r = r₀
            · subst hr; rw [w.read_same, hrstEq, hnoReset, harr_r0]; simp [hcnt0]
            · have hne : cntCell r.val ≠ cntCell r₀.val := by
                fin_cases r <;> fin_cases r₀ <;> simp_all [cntCell]
              rw [w.read_other _ _ _ _ hne, hrstEq, harr_ne r hr]; exact hinv.cntVal r
          gemmDoneVal := fun r => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (gemmDoneCell r.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)), hpubEq]
            exact hinv.gemmDoneVal r
          topkDoneVal := fun r => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (topkDoneCell r.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
            exact hinv.topkDoneVal r
          gemmVal := fun r k p h1 => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (gemmCell r.val k.val p.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
            exact hinv.gemmVal r k p ((hiff16 r k 1 (by simp)).mp h1)
          reduceVal := fun r p h => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (reduceCell r.val p.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
            exact hinv.reduceVal r p h
          outVal := fun r p h => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (outCell r.val p.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
            exact hinv.outVal r p h
          frame := fun q hq => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell q = _
            rw [w.read_other _ _ _ _ (fun h => hq (.inr (.inl ⟨r₀, h⟩)))]
            exact hinv.frame q hq
          histClass := by
            refine histClass_append hmono hinv.histClass ?_
            have hidx : g'.iProdCnt r₀ k₀ = s.history.length := by simp [g', updIdx2]
            rw [← hidx]
            exact .prodCnt r₀ k₀ (by simp [g', updPSt])
          barVal := fun r => by
            simp only [Machine.trace]
            rw [counterValue_append_nonbar _ _ _ _ rfl]; exact hinv.barVal r
          barCount := fun r p => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barCount r p
          barOtherZero := fun r a h0 h1 => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
          atProdStore := fun r k h => by
            have ha := hinv.atProdStore r k ((hiff16 r k 1 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdCnt := fun r k h2 => by
            by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              exact ⟨by simp, by rw [getElem?_append_last]⟩
            · simp only [g', updPSt, updIdx2, h, ↓reduceIte] at h2 ⊢
              have ha := hinv.atProdCnt r k h2
              exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdPub := fun r k h => by
            have ha := hinv.atProdPub r k ((hiff16 r k 6 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdReset := fun r k h => by
            have ha := hinv.atProdReset r k ((hiff7 r k).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsGemmWait := fun r p h => by
            have ha := hinv.atConsGemmWait r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsLocalRed := fun r p h => by
            have ha := hinv.atConsLocalRed r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPreArr := fun r p h => by
            have ha := hinv.atConsPreArr r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPreWait := fun r p h => by
            have ha := hinv.atConsPreWait r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPub := fun r h => by
            have ha := hinv.atConsPub r h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll0 := fun r h => by
            have ha := hinv.atConsPoll0 r h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll1 := fun r h => by
            have ha := hinv.atConsPoll1 r h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPostArr := fun r p h => by
            have ha := hinv.atConsPostArr r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPostWait := fun r p h => by
            have ha := hinv.atConsPostWait r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsAR := fun r p h => by
            have ha := hinv.atConsAR r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          ltStoreToCnt := fun r k h2 => by
            by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              exact (hinv.atProdStore r k (by omega)).1
            · simp only [g', updPSt, updIdx2, h, ↓reduceIte] at h2 ⊢
              exact hinv.ltStoreToCnt r k h2
          ltCntToLastCnt := fun r k₁' k₂' h1 h2 hne => by
            by_cases hr : r = r₀
            · subst hr
              by_cases hk2 : k₂' = k₀
              · subst hk2
                have hk1_eq : k₁' = k₁ := by
                  rcases hk₁_all k₁' with rfl | rfl
                  · exact False.elim (hne rfl)
                  · rfl
                subst hk1_eq
                have hne1 : k₁' ≠ k₂' := hk₁_ne
                simp only [g', updIdx2, hne1, and_false, ↓reduceIte]
                exact (hinv.atProdCnt r _ hother2).1
              · simp only [g', updPSt, hk2, and_false, ↓reduceIte] at h2
                have := hother_lt4 k₂'; omega
            · simp only [g', updPSt, updIdx2, hr, false_and, ↓reduceIte] at h1 h2 ⊢
              exact hinv.ltCntToLastCnt r k₁' k₂' h1 h2 hne
          ltLastCntToPub := fun r k h => by
            have h6 := (hiff16 r k 6 (by simp)).mp h
            have hne : ¬ (r = r₀ ∧ k = k₀) := fun ⟨hr, hk⟩ => by subst hr; subst hk; omega
            simpa [g', updIdx2, hne] using hinv.ltLastCntToPub r k h6
          ltPubToReset := fun r k h => hinv.ltPubToReset r k ((hiff7 r k).mp h)
          ltPubToGemmWait := hinv.ltPubToGemmWait
          ltGemmWaitToLocalRed := hinv.ltGemmWaitToLocalRed
          ltLocalRedToPreArr := hinv.ltLocalRedToPreArr
          ltPreArrToPreWait := hinv.ltPreArrToPreWait
          ltPreWaitToPub := hinv.ltPreWaitToPub
          ltPubToPoll0 := hinv.ltPubToPoll0
          ltPubToPoll1 := hinv.ltPubToPoll1
          ltPoll0ToPostArr0 := hinv.ltPoll0ToPostArr0
          ltPoll1ToPostArr0 := hinv.ltPoll1ToPostArr0
          ltPreArrToPostArr := hinv.ltPreArrToPostArr
          ltPostArrToPostWait := hinv.ltPostArrToPostWait
          ltPostWaitToAR := hinv.ltPostWaitToAR }⟩
      · -- First arriver: old = 0, new = 1, transitions to stage 2 (.prodDone)
        have harr0 : rankProdArrivals g.pSt r₀ = 0 := by
          simp only [rankProdArrivals]
          fin_cases k₀ <;> fin_cases k₁ <;> simp_all <;> omega
        rw [harr0] at hcnt0
        have hmem_upd :
            w.put s.mem (cntCell r₀.val)
              (match (s.mem.cell (cntCell r₀.val)).readAs .nat with
               | some n => .of .nat (n + 1)
               | none => .of .nat 1) =
            w.put s.mem (cntCell r₀.val) (.of .nat 1) := by
          simp [hcnt0]
        let g' : Ghost := { g with
          pSt := updPSt g r₀ k₀ 2
          iProdCnt := updIdx2 g.iProdCnt r₀ k₀ s.history.length }
        have hmono : GhostMono g g' := by
          refine ⟨?_, ?_, fun _ _ => Nat.le_refl _,
            fun _ _ _ => rfl, ?_, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl⟩
          · intro r k; by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
            · simp [g', updPSt, h]
          · intro r k h7; by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩; omega
            · simp [g', updPSt, h, h7]
          · intro r k h2; by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩; omega
            · simp [g', updIdx2, h]
        have hiff146 : ∀ r k n, (n = 1 ∨ n = 4 ∨ n = 6) → (n ≤ g'.pSt r k ↔ n ≤ g.pSt r k) := by
          intro r k n hn
          by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩; simp only [g', updPSt, and_self, ↓reduceIte, hst]
            rcases hn with rfl | rfl | rfl <;> omega
          · simp [g', updPSt, h]
        have hiff7 : ∀ r k, g'.pSt r k = 7 ↔ g.pSt r k = 7 := by
          intro r k; by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
          · simp [g', updPSt, h]
        have hpubEq : ∀ r, rankGemmPublished g'.pSt r = rankGemmPublished g.pSt r := by
          intro r; simp only [rankGemmPublished, hiff146 r 0 6 (by simp), hiff146 r 1 6 (by simp)]
        have hrstEq : ∀ r, rankCounterReset g'.pSt r = rankCounterReset g.pSt r := by
          intro r; simp only [rankCounterReset, hiff7]
        have harr_r0 : rankProdArrivals g'.pSt r₀ = 1 := by
          simp only [rankProdArrivals, g', updPSt]
          fin_cases k₀ <;> fin_cases k₁ <;> simp_all <;> omega
        have harr_ne : ∀ r, r ≠ r₀ → rankProdArrivals g'.pSt r = rankProdArrivals g.pSt r := by
          intro r hr; simp [rankProdArrivals, g', updPSt, hr]
        refine ⟨g', {
          pendingNil := hinv.pendingNil
          otherNone := fun a hp hc => by
            dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hinv.otherNone a hp hc
          prodAt := fun r k => by
            by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩
              simp only [g', updPSt, and_self, ↓reduceIte, Function.update_self, ProdAt, hcnt0]
              simp
            · dsimp only; simp only [g', updPSt, h, ↓reduceIte, pc_update_prod_other h]; exact hinv.prodAt r k
          consAt := fun r p => by dsimp only; rw [pc_update_prod_cons]; exact hinv.consAt r p
          prodUniqueLast := fun r ⟨h0, h1⟩ =>
            hinv.prodUniqueLast r ⟨(hiff146 r 0 4 (by simp)).mp h0, (hiff146 r 1 4 (by simp)).mp h1⟩
          prodLastNeedsBoth := fun r k h4 => by
            have h' := hinv.prodLastNeedsBoth r k ((hiff146 r k 4 (by simp)).mp h4)
            exact ⟨Nat.le_trans h'.1 (hmono.pSt r 0), Nat.le_trans h'.2 (hmono.pSt r 1)⟩
          prodTwoHasLast := fun r h0 h1 => by
            by_cases hr : r = r₀
            · subst hr
              rcases fin2_cases k₀ with rfl | rfl <;> rcases fin2_cases k₁ with rfl | rfl <;> simp_all [g', updPSt]
            · simp only [g', updPSt, hr, false_and, ↓reduceIte] at h0 h1 ⊢
              exact hinv.prodTwoHasLast r h0 h1
          consNeedsGemmPub := fun r p h => by rw [hpubEq]; exact hinv.consNeedsGemmPub r p h
          consPreWaitNeedsBoth := hinv.consPreWaitNeedsBoth
          consPoll0NeedsPub := hinv.consPoll0NeedsPub
          consPoll1NeedsPub := hinv.consPoll1NeedsPub
          consPostWaitNeedsBoth := hinv.consPostWaitNeedsBoth
          cntVal := fun r => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (cntCell r.val) = _
            by_cases hr : r = r₀
            · subst hr; rw [w.read_same, hrstEq, hnoReset, harr_r0]; simp [hcnt0]
            · have hne : cntCell r.val ≠ cntCell r₀.val := by
                fin_cases r <;> fin_cases r₀ <;> simp_all [cntCell]
              rw [w.read_other _ _ _ _ hne, hrstEq, harr_ne r hr]; exact hinv.cntVal r
          gemmDoneVal := fun r => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (gemmDoneCell r.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)), hpubEq]
            exact hinv.gemmDoneVal r
          topkDoneVal := fun r => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (topkDoneCell r.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
            exact hinv.topkDoneVal r
          gemmVal := fun r k p h1 => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (gemmCell r.val k.val p.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
            exact hinv.gemmVal r k p ((hiff146 r k 1 (by simp)).mp h1)
          reduceVal := fun r p h => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (reduceCell r.val p.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
            exact hinv.reduceVal r p h
          outVal := fun r p h => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell (outCell r.val p.val) = _
            rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
            exact hinv.outVal r p h
          frame := fun q hq => by
            dsimp only [repLaunch, d5Launch, prodCounterEmit]; change (w.put s.mem (cntCell r₀.val) _).cell q = _
            rw [w.read_other _ _ _ _ (fun h => hq (.inr (.inl ⟨r₀, h⟩)))]
            exact hinv.frame q hq
          histClass := by
            refine histClass_append hmono hinv.histClass ?_
            have hidx : g'.iProdCnt r₀ k₀ = s.history.length := by simp [g', updIdx2]
            rw [← hidx]
            exact .prodCnt r₀ k₀ (by simp [g', updPSt])
          barVal := fun r => by
            simp only [Machine.trace]
            rw [counterValue_append_nonbar _ _ _ _ rfl]; exact hinv.barVal r
          barCount := fun r p => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barCount r p
          barOtherZero := fun r a h0 h1 => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
          atProdStore := fun r k h => by
            have ha := hinv.atProdStore r k ((hiff146 r k 1 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdCnt := fun r k h2 => by
            by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              exact ⟨by simp, by rw [getElem?_append_last]⟩
            · simp only [g', updPSt, updIdx2, h, ↓reduceIte] at h2 ⊢
              have ha := hinv.atProdCnt r k h2
              exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdPub := fun r k h => by
            have ha := hinv.atProdPub r k ((hiff146 r k 6 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdReset := fun r k h => by
            have ha := hinv.atProdReset r k ((hiff7 r k).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsGemmWait := fun r p h => by
            have ha := hinv.atConsGemmWait r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsLocalRed := fun r p h => by
            have ha := hinv.atConsLocalRed r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPreArr := fun r p h => by
            have ha := hinv.atConsPreArr r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPreWait := fun r p h => by
            have ha := hinv.atConsPreWait r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPub := fun r h => by
            have ha := hinv.atConsPub r h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll0 := fun r h => by
            have ha := hinv.atConsPoll0 r h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll1 := fun r h => by
            have ha := hinv.atConsPoll1 r h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPostArr := fun r p h => by
            have ha := hinv.atConsPostArr r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPostWait := fun r p h => by
            have ha := hinv.atConsPostWait r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsAR := fun r p h => by
            have ha := hinv.atConsAR r p h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          ltStoreToCnt := fun r k h2 => by
            by_cases h : r = r₀ ∧ k = k₀
            · rcases h with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              exact (hinv.atProdStore r k (by omega)).1
            · simp only [g', updPSt, updIdx2, h, ↓reduceIte] at h2 ⊢
              exact hinv.ltStoreToCnt r k h2
          ltCntToLastCnt := fun r k₁' k₂' h1 h2 hne => by
            by_cases hr : r = r₀
            · subst hr
              have h4 := (hiff146 r k₂' 4 (by simp)).mp h2
              have := hother_lt4 k₂'; omega
            · simp only [g', updPSt, updIdx2, hr, false_and, ↓reduceIte] at h1 h2 ⊢
              exact hinv.ltCntToLastCnt r k₁' k₂' h1 h2 hne
          ltLastCntToPub := fun r k h => by
            have h6 := (hiff146 r k 6 (by simp)).mp h
            have hne : ¬ (r = r₀ ∧ k = k₀) := fun ⟨hr, hk⟩ => by subst hr; subst hk; omega
            simpa [g', updIdx2, hne] using hinv.ltLastCntToPub r k h6
          ltPubToReset := fun r k h => hinv.ltPubToReset r k ((hiff7 r k).mp h)
          ltPubToGemmWait := hinv.ltPubToGemmWait
          ltGemmWaitToLocalRed := hinv.ltGemmWaitToLocalRed
          ltLocalRedToPreArr := hinv.ltLocalRedToPreArr
          ltPreArrToPreWait := hinv.ltPreArrToPreWait
          ltPreWaitToPub := hinv.ltPreWaitToPub
          ltPubToPoll0 := hinv.ltPubToPoll0
          ltPubToPoll1 := hinv.ltPubToPoll1
          ltPoll0ToPostArr0 := hinv.ltPoll0ToPostArr0
          ltPoll1ToPostArr0 := hinv.ltPoll1ToPostArr0
          ltPreArrToPostArr := hinv.ltPreArrToPostArr
          ltPostArrToPostWait := hinv.ltPostArrToPostWait
          ltPostWaitToAR := hinv.ltPostWaitToAR }⟩
  | 5 =>
    simp only [ProdAt] at hpat
    rw [hpat] at atPC
    have hinj := Cursor.waiting.inj (Option.some.inj atPC)
    rcases hinj with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire
      have hother_lt4 : ∀ k' : Fin 2, k' ≠ k₀ → g.pSt r₀ k' < 4 := by
        intro k' hne
        have hu := hinv.prodUniqueLast r₀
        fin_cases k₀ <;> fin_cases k' <;> simp_all <;> omega
      have hnoPub : rankGemmPublished g.pSt r₀ = false := by
        simp only [rankGemmPublished, Bool.or_eq_false_iff, decide_eq_false_iff_not]
        rcases fin2_cases k₀ with rfl | rfl
        · exact ⟨by omega, by have := hother_lt4 1 (by decide); omega⟩
        · exact ⟨by have := hother_lt4 0 (by decide); omega, by omega⟩
      have hgd0 := hinv.gemmDoneVal r₀
      simp only [hnoPub, Bool.false_eq_true, ↓reduceIte] at hgd0
      have hmem_upd :
          w.put s.mem (gemmDoneCell r₀.val)
            (match (s.mem.cell (gemmDoneCell r₀.val)).readAs .nat with
             | some n => .of .nat (n + 1)
             | none => .of .nat 1) =
          w.put s.mem (gemmDoneCell r₀.val) (.of .nat 1) := by
        simp [hgd0]
      let g' : Ghost := { g with
        pSt := updPSt g r₀ k₀ 6
        iProdPub := updIdx1 g.iProdPub r₀ s.history.length }
      have hmono : GhostMono g g' := by
        refine ⟨?_, ?_, fun _ _ => Nat.le_refl _,
          fun _ _ _ => rfl, fun _ _ _ => rfl, ?_, fun _ _ _ => rfl,
          fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
          fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
          fun _ _ _ => rfl, fun _ _ _ => rfl⟩
        · intro r k; by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
          · simp [g', updPSt, h]
        · intro r k h7; by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩; omega
          · simp [g', updPSt, h, h7]
        · intro r k h6; by_cases hr : r = r₀
          · subst hr
            by_cases hk : k = k₀
            · subst hk; omega
            · have := hother_lt4 k hk; omega
          · simp [g', updIdx1, hr]
      have hiff124 : ∀ r k n, (n = 1 ∨ n = 2 ∨ n = 4) → (n ≤ g'.pSt r k ↔ n ≤ g.pSt r k) := by
        intro r k n hn
        by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updPSt, and_self, ↓reduceIte, hst]
          rcases hn with rfl | rfl | rfl <;> omega
        · simp [g', updPSt, h]
      have hiff7 : ∀ r k, g'.pSt r k = 7 ↔ g.pSt r k = 7 := by
        intro r k; by_cases h : r = r₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl⟩; simp [g', updPSt, hst]
        · simp [g', updPSt, h]
      have harrEq : ∀ r, rankProdArrivals g'.pSt r = rankProdArrivals g.pSt r := by
        intro r; simp only [rankProdArrivals, hiff124 r 0 2 (by simp), hiff124 r 1 2 (by simp)]
      have hrstEq : ∀ r, rankCounterReset g'.pSt r = rankCounterReset g.pSt r := by
        intro r; simp only [rankCounterReset, hiff7]
      have hpub_r0 : rankGemmPublished g'.pSt r₀ = true := by
        simp only [rankGemmPublished, Bool.or_eq_true, decide_eq_true_eq]
        fin_cases k₀
        · exact Or.inl (by simp [g', updPSt])
        · exact Or.inr (by simp [g', updPSt])
      have hpub_ne : ∀ r, r ≠ r₀ → rankGemmPublished g'.pSt r = rankGemmPublished g.pSt r := by
        intro r hr; simp [rankGemmPublished, g', updPSt, hr]
      refine ⟨g', {
        pendingNil := hinv.pendingNil
        otherNone := fun a hp hc => by
          dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hinv.otherNone a hp hc
        prodAt := fun r k => by
          by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩
            dsimp only; simp only [g', updPSt, and_self, ↓reduceIte, Function.update_self, ProdAt]; try rfl
          · dsimp only; simp only [g', updPSt, h, ↓reduceIte, pc_update_prod_other h]; exact hinv.prodAt r k
        consAt := fun r p => by dsimp only; rw [pc_update_prod_cons]; exact hinv.consAt r p
        prodUniqueLast := fun r ⟨h0, h1⟩ =>
          hinv.prodUniqueLast r ⟨(hiff124 r 0 4 (by simp)).mp h0, (hiff124 r 1 4 (by simp)).mp h1⟩
        prodLastNeedsBoth := fun r k h => by
          have h' := hinv.prodLastNeedsBoth r k ((hiff124 r k 4 (by simp)).mp h)
          exact ⟨(hiff124 r 0 2 (by simp)).mpr h'.1, (hiff124 r 1 2 (by simp)).mpr h'.2⟩
        prodTwoHasLast := fun r h0 h1 => by
          rcases hinv.prodTwoHasLast r ((hiff124 r 0 2 (by simp)).mp h0) ((hiff124 r 1 2 (by simp)).mp h1) with h | h
          · exact Or.inl ((hiff124 r 0 4 (by simp)).mpr h)
          · exact Or.inr ((hiff124 r 1 4 (by simp)).mpr h)
        consNeedsGemmPub := fun r p h => by
          by_cases hr : r = r₀
          · subst hr; exact hpub_r0
          · rw [hpub_ne r hr]; exact hinv.consNeedsGemmPub r p h
        consPreWaitNeedsBoth := hinv.consPreWaitNeedsBoth
        consPoll0NeedsPub := hinv.consPoll0NeedsPub
        consPoll1NeedsPub := hinv.consPoll1NeedsPub
        consPostWaitNeedsBoth := hinv.consPostWaitNeedsBoth
        cntVal := fun r => by
          dsimp only [repLaunch, d5Launch, prodPublishEmit]; change (w.put s.mem (gemmDoneCell r₀.val) _).cell (cntCell r.val) = _
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide)), harrEq, hrstEq]
          exact hinv.cntVal r
        gemmDoneVal := fun r => by
          dsimp only [repLaunch, d5Launch, prodPublishEmit]; change (w.put s.mem (gemmDoneCell r₀.val) _).cell (gemmDoneCell r.val) = _
          by_cases hr : r = r₀
          · subst hr; rw [w.read_same, hpub_r0]; simp [hgd0]
          · have hne : gemmDoneCell r.val ≠ gemmDoneCell r₀.val := by
              fin_cases r <;> fin_cases r₀ <;> simp_all [gemmDoneCell]
            rw [w.read_other _ _ _ _ hne, hpub_ne r hr]; exact hinv.gemmDoneVal r
        topkDoneVal := fun r => by
          dsimp only [repLaunch, d5Launch, prodPublishEmit]; change (w.put s.mem (gemmDoneCell r₀.val) _).cell (topkDoneCell r.val) = _
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
          exact hinv.topkDoneVal r
        gemmVal := fun r k p h => by
          dsimp only [repLaunch, d5Launch, prodPublishEmit]; change (w.put s.mem (gemmDoneCell r₀.val) _).cell (gemmCell r.val k.val p.val) = _
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
          exact hinv.gemmVal r k p ((hiff124 r k 1 (by simp)).mp h)
        reduceVal := fun r p h => by
          dsimp only [repLaunch, d5Launch, prodPublishEmit]; change (w.put s.mem (gemmDoneCell r₀.val) _).cell (reduceCell r.val p.val) = _
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
          exact hinv.reduceVal r p h
        outVal := fun r p h => by
          dsimp only [repLaunch, d5Launch, prodPublishEmit]; change (w.put s.mem (gemmDoneCell r₀.val) _).cell (outCell r.val p.val) = _
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
          exact hinv.outVal r p h
        frame := fun q hq => by
          dsimp only [repLaunch, d5Launch, prodPublishEmit]; change (w.put s.mem (gemmDoneCell r₀.val) _).cell q = _
          rw [w.read_other _ _ _ _ (fun h => hq (.inr (.inr (.inl ⟨r₀, h⟩))))]
          exact hinv.frame q hq
        histClass := by
          refine histClass_append hmono hinv.histClass ?_
          have hidx : g'.iProdPub r₀ = s.history.length := by simp [g', updIdx1]
          rw [← hidx]
          exact .prodPub r₀ k₀ (by simp [g', updPSt])
        barVal := fun r => by
          simp only [Machine.trace]
          rw [counterValue_append_nonbar _ _ _ _ rfl]; exact hinv.barVal r
        barCount := fun r p => by
          simp only [List.length_append, List.length_singleton]
          rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barCount r p
        barOtherZero := fun r a h0 h1 => by
          simp only [List.length_append, List.length_singleton]
          rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
        atProdStore := fun r k h => by
          have ha := hinv.atProdStore r k ((hiff124 r k 1 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdCnt := fun r k h => by
          have ha := hinv.atProdCnt r k ((hiff124 r k 2 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdPub := fun r k h6 => by
          by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩
            simp only [g', updIdx1, ↓reduceIte]
            exact ⟨by simp, by rw [getElem?_append_last]⟩
          · by_cases hr : r = r₀
            · subst hr; have hk : k ≠ k₀ := fun hk => h ⟨rfl, hk⟩
              simp only [g', updPSt, hk, and_false, ↓reduceIte] at h6
              have := hother_lt4 k hk; omega
            · simp only [g', updPSt, updIdx1, hr, ↓reduceIte] at h6 ⊢
              have ha := hinv.atProdPub r k h6
              exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdReset := fun r k h => by
          have ha := hinv.atProdReset r k ((hiff7 r k).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsGemmWait := fun r p h => by
          have ha := hinv.atConsGemmWait r p h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsLocalRed := fun r p h => by
          have ha := hinv.atConsLocalRed r p h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPreArr := fun r p h => by
          have ha := hinv.atConsPreArr r p h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
            by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
        atConsPreWait := fun r p h => by
          have ha := hinv.atConsPreWait r p h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPub := fun r h => by
          have ha := hinv.atConsPub r h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPoll0 := fun r h => by
          have ha := hinv.atConsPoll0 r h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPoll1 := fun r h => by
          have ha := hinv.atConsPoll1 r h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPostArr := fun r p h => by
          have ha := hinv.atConsPostArr r p h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
            by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
        atConsPostWait := fun r p h => by
          have ha := hinv.atConsPostWait r p h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsAR := fun r p h => by
          have ha := hinv.atConsAR r p h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        ltStoreToCnt := fun r k h => hinv.ltStoreToCnt r k ((hiff124 r k 2 (by simp)).mp h)
        ltCntToLastCnt := fun r k₁ k₂ h1 h2 hne =>
          hinv.ltCntToLastCnt r k₁ k₂ ((hiff124 r k₁ 2 (by simp)).mp h1) ((hiff124 r k₂ 4 (by simp)).mp h2) hne
        ltLastCntToPub := fun r k h6 => by
          by_cases h : r = r₀ ∧ k = k₀
          · rcases h with ⟨rfl, rfl⟩
            simp only [g', updIdx1, ↓reduceIte]
            exact (hinv.atProdCnt r k (by omega)).1
          · by_cases hr : r = r₀
            · subst hr; have hk : k ≠ k₀ := fun hk => h ⟨rfl, hk⟩
              simp only [g', updPSt, hk, and_false, ↓reduceIte] at h6
              have := hother_lt4 k hk; omega
            · simp only [g', updPSt, updIdx1, hr, ↓reduceIte] at h6 ⊢
              exact hinv.ltLastCntToPub r k h6
        ltPubToReset := fun r k h => by
          have h7 := (hiff7 r k).mp h
          have hr : r ≠ r₀ := fun hr => by
            subst hr
            by_cases hk : k = k₀
            · subst hk; omega
            · have := hother_lt4 k hk; omega
          simpa [g', updIdx1, hr] using hinv.ltPubToReset r k h7
        ltPubToGemmWait := fun r p h => by
          have hr : r ≠ r₀ := fun hr => by
            subst hr
            have := hinv.consNeedsGemmPub r p h
            rw [hnoPub] at this; cases this
          simpa [g', updIdx1, hr] using hinv.ltPubToGemmWait r p h
        ltGemmWaitToLocalRed := hinv.ltGemmWaitToLocalRed
        ltLocalRedToPreArr := hinv.ltLocalRedToPreArr
        ltPreArrToPreWait := hinv.ltPreArrToPreWait
        ltPreWaitToPub := hinv.ltPreWaitToPub
        ltPubToPoll0 := hinv.ltPubToPoll0
        ltPubToPoll1 := hinv.ltPubToPoll1
        ltPoll0ToPostArr0 := hinv.ltPoll0ToPostArr0
        ltPoll1ToPostArr0 := hinv.ltPoll1ToPostArr0
        ltPreArrToPostArr := hinv.ltPreArrToPostArr
        ltPostArrToPostWait := hinv.ltPostArrToPostWait
        ltPostWaitToAR := hinv.ltPostWaitToAR }⟩

set_option maxHeartbeats 800000 in
private theorem d5InvAt_fire_cons {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r₀ p₀ : Fin 2)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    {final : Machine} {values : List (Option MemCell)}
    (atPC : s.pc (cons r₀ p₀) = some (.waiting h t k))
    (events : FireGroup (repLaunch inp reach w) (cons r₀ p₀) s.toMachine (h :: t) final values) :
    D5Inv inp reach w init { final with pc := Function.update s.pc (cons r₀ p₀) (some (.ready (k values))) } := by
  have hcat := hinv.consAt r₀ p₀
  generalize hst : g.cSt r₀ p₀ = st at hcat
  match st with
  | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 17 =>
    simp [ConsAt] at hcat; try (rcases hcat with ⟨_, hcat⟩)
    rw [hcat] at atPC; cases atPC
  | _ + 18 => simp [ConsAt] at hcat
  | 1 =>
    -- consGemmWaitEmit: wait gemmDoneCell r₀ == 1
    simp only [ConsAt] at hcat; rw [hcat] at atPC
    rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire with
      | wait _ _ _ _ _ old read enabled =>
        have hgd := hinv.gemmDoneVal r₀
        have hpub : rankGemmPublished g.pSt r₀ = true := by
          cases hpb : rankGemmPublished g.pSt r₀
          · simp [Machine.count?, hgd, hpb] at read
            subst read; simp [Cmp.holds] at enabled
          · rfl
        have hpubIdx : g.iProdPub r₀ < s.history.length := by
          simp only [rankGemmPublished, Bool.or_eq_true, decide_eq_true_eq] at hpub
          rcases hpub with h0 | h1
          · exact (hinv.atProdPub r₀ 0 h0).1
          · exact (hinv.atProdPub r₀ 1 h1).1
        let g' : Ghost := { g with
          cSt := updCSt g r₀ p₀ 2
          iConsGemmWait := updIdx2 g.iConsGemmWait r₀ p₀ s.history.length }
        have hmono : GhostMono g g' := by
          refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            ?_, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl⟩
          · intro r p; by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
            · simp [g', updCSt, he]
          · intro r p h2; by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩; omega
            · simp [g', updIdx2, he]
        have hiff : ∀ r p n, (n = 3 ∨ n = 4 ∨ n = 6 ∨ n = 8 ∨ n = 10 ∨ n = 12 ∨ n = 14 ∨ n = 16 ∨ n = 17) →
            (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
          intro r p n hn; by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
            rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
          · simp [g', updCSt, he]
        have hbarEq : ∀ r p, consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
          intro r p; simp only [consBarArrivals, hiff r p 4 (by simp), hiff r p 14 (by simp)]
        refine ⟨g', {
          pendingNil := hinv.pendingNil
          otherNone := fun a hp hc => by
            dsimp only; rw [Function.update_of_ne (hc r₀ p₀)]; exact hinv.otherNone a hp hc
          prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
          consAt := fun r p => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              dsimp only; simp only [g', updCSt, and_self, ↓reduceIte, Function.update_self, ConsAt]; try rfl
            · dsimp only; simp only [g', updCSt, he, ↓reduceIte, pc_update_cons_other he]; exact hinv.consAt r p
          prodUniqueLast := hinv.prodUniqueLast
          prodLastNeedsBoth := hinv.prodLastNeedsBoth
          prodTwoHasLast := hinv.prodTwoHasLast
          consNeedsGemmPub := fun r p h2 => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩; exact hpub
            · simp only [g', updCSt, he, ↓reduceIte] at h2; exact hinv.consNeedsGemmPub r p h2
          consPreWaitNeedsBoth := fun r p h6 => by
            have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h6)
            exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
          consPoll0NeedsPub := fun r h10 =>
            (hiff 0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r ((hiff r 0 10 (by simp)).mp h10))
          consPoll1NeedsPub := fun r h12 =>
            (hiff 1 0 8 (by simp)).mpr (hinv.consPoll1NeedsPub r ((hiff r 0 12 (by simp)).mp h12))
          consPostWaitNeedsBoth := fun r p h16 => by
            have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h16)
            exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
          cntVal := hinv.cntVal
          gemmDoneVal := hinv.gemmDoneVal
          topkDoneVal := fun r => by dsimp only; simp only [hiff r 0 8 (by simp)]; exact hinv.topkDoneVal r
          gemmVal := hinv.gemmVal
          reduceVal := fun r p h => hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
          outVal := fun r p h => hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
          frame := hinv.frame
          histClass := by
            refine histClass_append hmono hinv.histClass ?_
            have hidx : g'.iConsGemmWait r₀ p₀ = s.history.length := by simp [g', updIdx2]
            rw [← hidx]
            exact .consGemmWait r₀ p₀ (by simp [g', updCSt])
          barVal := fun r => by
            simp only [Machine.trace]
            rw [counterValue_append_nonbar _ _ _ _ rfl, hbarEq, hbarEq]; exact hinv.barVal r
          barCount := fun r p => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl, hbarEq]; exact hinv.barCount r p
          barOtherZero := fun r a h0 h1 => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
          atProdStore := fun r k h => by
            have ha := hinv.atProdStore r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdCnt := fun r k h => by
            have ha := hinv.atProdCnt r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdPub := fun r k h => by
            have ha := hinv.atProdPub r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdReset := fun r k h => by
            have ha := hinv.atProdReset r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsGemmWait := fun r p h2 => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              exact ⟨by simp, by rw [getElem?_append_last]⟩
            · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h2 ⊢
              have ha := hinv.atConsGemmWait r p h2
              exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsLocalRed := fun r p h => by
            have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPreArr := fun r p h => by
            have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPreWait := fun r p h => by
            have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPub := fun r h => by
            have ha := hinv.atConsPub r ((hiff r 0 8 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll0 := fun r h => by
            have ha := hinv.atConsPoll0 r ((hiff r 0 10 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll1 := fun r h => by
            have ha := hinv.atConsPoll1 r ((hiff r 0 12 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPostArr := fun r p h => by
            have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPostWait := fun r p h => by
            have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsAR := fun r p h => by
            have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          ltStoreToCnt := hinv.ltStoreToCnt
          ltCntToLastCnt := hinv.ltCntToLastCnt
          ltLastCntToPub := hinv.ltLastCntToPub
          ltPubToReset := hinv.ltPubToReset
          ltPubToGemmWait := fun r p h2 => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]; exact hpubIdx
            · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h2 ⊢
              exact hinv.ltPubToGemmWait r p h2
          ltGemmWaitToLocalRed := fun r p h3 => by
            have h3' := (hiff r p 3 (by simp)).mp h3
            have hne : ¬ (r = r₀ ∧ p = p₀) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            simpa [g', updIdx2, hne] using hinv.ltGemmWaitToLocalRed r p h3'
          ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p ((hiff r p 4 (by simp)).mp h)
          ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ ((hiff r p₂ 6 (by simp)).mp h)
          ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r ((hiff r 0 8 (by simp)).mp h)
          ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r ((hiff r 0 10 (by simp)).mp h)
          ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r ((hiff r 0 12 (by simp)).mp h)
          ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
          ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
          ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p ((hiff r p 14 (by simp)).mp h)
          ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ ((hiff r p₂ 16 (by simp)).mp h)
          ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p ((hiff r p 17 (by simp)).mp h) }⟩
  | 3 =>
    -- consBarArriveEmit (phase 1 arrival): bump gridBar r₀ +1
    simp only [ConsAt] at hcat; rw [hcat] at atPC
    rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire
      let g' : Ghost := { g with
        cSt := updCSt g r₀ p₀ 4
        iConsPreArr := updIdx2 g.iConsPreArr r₀ p₀ s.history.length }
      have hmono : GhostMono g g' := by
        refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
          fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
          fun _ _ _ => rfl, fun _ _ _ => rfl, ?_, fun _ _ _ => rfl,
          fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
          fun _ _ _ => rfl, fun _ _ _ => rfl⟩
        · intro r p; by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
          · simp [g', updCSt, he]
        · intro r p h4; by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; omega
          · simp [g', updIdx2, he]
      have hiff : ∀ r p n, (n = 2 ∨ n = 3 ∨ n = 6 ∨ n = 8 ∨ n = 10 ∨ n = 12 ∨ n = 14 ∨ n = 16 ∨ n = 17) →
          (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
        intro r p n hn; by_cases he : r = r₀ ∧ p = p₀
        · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
          rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
        · simp [g', updCSt, he]
      have hbar_self : consBarArrivals g'.cSt r₀ p₀ = consBarArrivals g.cSt r₀ p₀ + 1 := by
        simp [consBarArrivals, g', updCSt, hst]
      have hbar_other : ∀ r p, ¬ (r = r₀ ∧ p = p₀) → consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
        intro r p hne; simp [consBarArrivals, g', updCSt, hne]
      have hbar0 : barArrivalsIn s.history s.history.length r₀ (cons r₀ p₀) = 0 := by
        rw [hinv.barCount r₀ p₀]; simp [consBarArrivals, hst]
      refine ⟨g', {
        pendingNil := hinv.pendingNil
        otherNone := fun a hp hc => by
          dsimp only; rw [Function.update_of_ne (hc r₀ p₀)]; exact hinv.otherNone a hp hc
        prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
        consAt := fun r p => by
          by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩
            dsimp only; simp only [g', updCSt, and_self, ↓reduceIte, Function.update_self, ConsAt]; try rfl
          · dsimp only; simp only [g', updCSt, he, ↓reduceIte, pc_update_cons_other he]; exact hinv.consAt r p
        prodUniqueLast := hinv.prodUniqueLast
        prodLastNeedsBoth := hinv.prodLastNeedsBoth
        prodTwoHasLast := hinv.prodTwoHasLast
        consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
        consPreWaitNeedsBoth := fun r p h6 => by
          have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h6)
          exact ⟨Nat.le_trans h'.1 (hmono.cSt r 0), Nat.le_trans h'.2 (hmono.cSt r 1)⟩
        consPoll0NeedsPub := fun r h10 =>
          (hiff 0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r ((hiff r 0 10 (by simp)).mp h10))
        consPoll1NeedsPub := fun r h12 =>
          (hiff 1 0 8 (by simp)).mpr (hinv.consPoll1NeedsPub r ((hiff r 0 12 (by simp)).mp h12))
        consPostWaitNeedsBoth := fun r p h16 => by
          have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h16)
          exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
        cntVal := hinv.cntVal
        gemmDoneVal := hinv.gemmDoneVal
        topkDoneVal := fun r => by dsimp only; simp only [hiff r 0 8 (by simp)]; exact hinv.topkDoneVal r
        gemmVal := hinv.gemmVal
        reduceVal := fun r p h => hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
        outVal := fun r p h => hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
        frame := hinv.frame
        histClass := by
          refine histClass_append hmono hinv.histClass ?_
          have hidx : g'.iConsPreArr r₀ p₀ = s.history.length := by simp [g', updIdx2]
          rw [← hidx]
          exact .consPreArr r₀ p₀ (by simp [g', updCSt])
        barVal := fun r => by
          have hbv := hinv.barVal r; simp only [Machine.trace] at hbv ⊢
          rw [counterValue_append_bar, hbv]
          by_cases hr : r = r₀
          · subst hr; simp only [↓reduceIte]
            rcases fin2_cases p₀ with rfl | rfl
            · rw [hbar_self, hbar_other r 1 (by simp)]; omega
            · rw [hbar_self, hbar_other r 0 (by simp)]; omega
          · simp only [hr, ↓reduceIte, Nat.add_zero]
            rw [hbar_other r 0 (by intro ⟨h, _⟩; exact hr h),
                hbar_other r 1 (by intro ⟨h, _⟩; exact hr h)]
        barCount := fun r p => by
          simp only [List.length_append, List.length_singleton]
          rw [barArrivalsIn_append_bar, hinv.barCount r p]
          by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; simp [hbar_self]
          · have hne : ¬ (cons r p = cons r₀ p₀ ∧ r = r₀) := fun ⟨hc, hr⟩ =>
              he ⟨hr, (cons_inj hc).2⟩
            simp [hne, hbar_other r p he]
        barOtherZero := fun r a h0 h1 => by
          simp only [List.length_append, List.length_singleton]
          rw [barArrivalsIn_append_bar, hinv.barOtherZero r a h0 h1]
          have hne : ¬ (a = cons r₀ p₀ ∧ r = r₀) := by
            rintro ⟨rfl, rfl⟩; fin_cases p₀
            · exact h0 rfl
            · exact h1 rfl
          simp [hne]
        atProdStore := fun r k h => by
          have ha := hinv.atProdStore r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdCnt := fun r k h => by
          have ha := hinv.atProdCnt r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdPub := fun r k h => by
          have ha := hinv.atProdPub r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdReset := fun r k h => by
          have ha := hinv.atProdReset r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsGemmWait := fun r p h => by
          have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsLocalRed := fun r p h => by
          have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPreArr := fun r p h4 => by
          by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩
            simp only [g', updIdx2, and_self, ↓reduceIte]
            refine ⟨by simp, by rw [getElem?_append_last], ?_⟩
            dsimp only; rw [barArrivalsIn_append_bar, if_pos ⟨rfl, rfl⟩, hbar0]
          · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h4 ⊢
            have ha := hinv.atConsPreArr r p h4
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
        atConsPreWait := fun r p h => by
          have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPub := fun r h => by
          have ha := hinv.atConsPub r ((hiff r 0 8 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPoll0 := fun r h => by
          have ha := hinv.atConsPoll0 r ((hiff r 0 10 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPoll1 := fun r h => by
          have ha := hinv.atConsPoll1 r ((hiff r 0 12 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPostArr := fun r p h => by
          have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
            by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
        atConsPostWait := fun r p h => by
          have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsAR := fun r p h => by
          have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        ltStoreToCnt := hinv.ltStoreToCnt
        ltCntToLastCnt := hinv.ltCntToLastCnt
        ltLastCntToPub := hinv.ltLastCntToPub
        ltPubToReset := hinv.ltPubToReset
        ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
        ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p ((hiff r p 3 (by simp)).mp h)
        ltLocalRedToPreArr := fun r p h4 => by
          by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩
            simp only [g', updIdx2, and_self, ↓reduceIte]
            exact (hinv.atConsLocalRed r p (by omega)).1
          · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h4 ⊢
            exact hinv.ltLocalRedToPreArr r p h4
        ltPreArrToPreWait := fun r p₁ p₂ h6 => by
          have h6' := (hiff r p₂ 6 (by simp)).mp h6
          have h4 := hinv.consPreWaitNeedsBoth r p₂ h6'
          have hne : ¬ (r = r₀ ∧ p₁ = p₀) := by
            rintro ⟨rfl, rfl⟩; rcases fin2_cases p₁ with rfl | rfl <;> omega
          simpa [g', updIdx2, hne] using hinv.ltPreArrToPreWait r p₁ p₂ h6'
        ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r ((hiff r 0 8 (by simp)).mp h)
        ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r ((hiff r 0 10 (by simp)).mp h)
        ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r ((hiff r 0 12 (by simp)).mp h)
        ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
        ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
        ltPreArrToPostArr := fun r p h14 => by
          have h14' := (hiff r p 14 (by simp)).mp h14
          have hne : ¬ (r = r₀ ∧ p = p₀) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
          simpa [g', updIdx2, hne] using hinv.ltPreArrToPostArr r p h14'
        ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ ((hiff r p₂ 16 (by simp)).mp h)
        ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p ((hiff r p 17 (by simp)).mp h) }⟩
  | 5 =>
    -- consBarWaitEmit 2 (phase 1 wait): gridBar r₀ ≥ 2; p₀ = 0 -> 6, p₀ = 1 -> 12
    simp only [ConsAt] at hcat; rw [hcat] at atPC
    rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire with
      | wait _ _ _ _ _ old read enabled =>
        have hbv := hinv.barVal r₀
        have hold : old = consBarArrivals g.cSt r₀ 0 + consBarArrivals g.cSt r₀ 1 := by
          simp only [Machine.count?] at read
          have := Option.some.inj read
          rw [← this]; exact hbv
        have hge2 : 2 ≤ consBarArrivals g.cSt r₀ 0 + consBarArrivals g.cSt r₀ 1 := by
          rw [← hold]; exact enabled
        -- Since g.cSt r₀ p₀ = 5, consBarArrivals r₀ p₀ = 1, so the other consumer must have ≥ 1 (i.e. ≥ 4)!
        have hboth4 : 4 ≤ g.cSt r₀ 0 ∧ 4 ≤ g.cSt r₀ 1 := by
          rcases fin2_cases p₀ with rfl | rfl
          · have h0 : consBarArrivals g.cSt r₀ 0 = 1 := by simp [consBarArrivals, hst]
            have h1 : 1 ≤ consBarArrivals g.cSt r₀ 1 := by omega
            simp only [consBarArrivals] at h1
            exact ⟨by omega, by split_ifs at h1 <;> omega⟩
          · have h1 : consBarArrivals g.cSt r₀ 1 = 1 := by simp [consBarArrivals, hst]
            have h0 : 1 ≤ consBarArrivals g.cSt r₀ 0 := by omega
            simp only [consBarArrivals] at h0
            exact ⟨by split_ifs at h0 <;> omega, by omega⟩
        let nextSt : Nat := if p₀ = 0 then 6 else 12
        let g' : Ghost := { g with
          cSt := updCSt g r₀ p₀ nextSt
          iConsPreWait := updIdx2 g.iConsPreWait r₀ p₀ s.history.length }
        have hmono : GhostMono g g' := by
          refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, ?_,
            fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl⟩
          · intro r p; by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, nextSt, and_self, ↓reduceIte, hst]
              split_ifs <;> omega
            · simp [g', updCSt, he]
          · intro r p h6; by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩; omega
            · simp [g', updIdx2, he]
        have hiff : ∀ r p n, (n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 14 ∨ n = 16 ∨ n = 17) →
            (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
          intro r p n hn; by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, nextSt, and_self, ↓reduceIte, hst]
            rcases fin2_cases p with rfl | rfl <;> (simp only [↓reduceIte, Fin.one_eq_zero_iff]; rcases hn with rfl | rfl | rfl | rfl | rfl | rfl <;> (try split_ifs) <;> omega)
          · simp [g', updCSt, he]
        have hiff0 : ∀ r n, (n = 8 ∨ n = 10 ∨ n = 12) → (n ≤ g'.cSt r 0 ↔ n ≤ g.cSt r 0) := by
          intro r n hn; by_cases he : r = r₀ ∧ (0 : Fin 2) = p₀
          · rcases he with ⟨rfl, hp⟩; subst hp
            simp only [g', updCSt, nextSt, and_self, ↓reduceIte, hst]
            rcases hn with rfl | rfl | rfl <;> omega
          · simp [g', updCSt, he]
        have hbarEq : ∀ r p, consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
          intro r p; simp only [consBarArrivals, hiff r p 4 (by simp), hiff r p 14 (by simp)]
        refine ⟨g', {
          pendingNil := hinv.pendingNil
          otherNone := fun a hp hc => by
            dsimp only; rw [Function.update_of_ne (hc r₀ p₀)]; exact hinv.otherNone a hp hc
          prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
          consAt := fun r p => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              fin_cases p
              · simp [g', updCSt, nextSt, ConsAt]
              · simp [g', updCSt, nextSt, ConsAt]
            · dsimp only; simp only [g', updCSt, he, ↓reduceIte, pc_update_cons_other he]; exact hinv.consAt r p
          prodUniqueLast := hinv.prodUniqueLast
          prodLastNeedsBoth := hinv.prodLastNeedsBoth
          prodTwoHasLast := hinv.prodTwoHasLast
          consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
          consPreWaitNeedsBoth := fun r p h6 => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              exact ⟨(hiff r 0 4 (by simp)).mpr hboth4.1, (hiff r 1 4 (by simp)).mpr hboth4.2⟩
            · simp only [g', updCSt, he, ↓reduceIte] at h6
              have h' := hinv.consPreWaitNeedsBoth r p h6
              exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
          consPoll0NeedsPub := fun r h10 =>
            (hiff0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r ((hiff0 r 10 (by simp)).mp h10))
          consPoll1NeedsPub := fun r h12 =>
            (hiff0 1 8 (by simp)).mpr (hinv.consPoll1NeedsPub r ((hiff0 r 12 (by simp)).mp h12))
          consPostWaitNeedsBoth := fun r p h16 => by
            have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h16)
            exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
          cntVal := hinv.cntVal
          gemmDoneVal := hinv.gemmDoneVal
          topkDoneVal := fun r => by dsimp only; simp only [hiff0 r 8 (by simp)]; exact hinv.topkDoneVal r
          gemmVal := hinv.gemmVal
          reduceVal := fun r p h => hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
          outVal := fun r p h => hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
          frame := hinv.frame
          histClass := by
            refine histClass_append hmono hinv.histClass ?_
            have hidx : g'.iConsPreWait r₀ p₀ = s.history.length := by simp [g', updIdx2]
            rw [← hidx]
            refine .consPreWait r₀ p₀ ?_
            simp only [g', updCSt, nextSt, and_self, ↓reduceIte]
            split_ifs <;> omega
          barVal := fun r => by
            simp only [Machine.trace]
            rw [counterValue_append_nonbar _ _ _ _ rfl, hbarEq, hbarEq]; exact hinv.barVal r
          barCount := fun r p => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl, hbarEq]; exact hinv.barCount r p
          barOtherZero := fun r a h0 h1 => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
          atProdStore := fun r k h => by
            have ha := hinv.atProdStore r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdCnt := fun r k h => by
            have ha := hinv.atProdCnt r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdPub := fun r k h => by
            have ha := hinv.atProdPub r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdReset := fun r k h => by
            have ha := hinv.atProdReset r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsGemmWait := fun r p h => by
            have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsLocalRed := fun r p h => by
            have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPreArr := fun r p h => by
            have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPreWait := fun r p h6 => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              exact ⟨by simp, by rw [getElem?_append_last]⟩
            · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h6 ⊢
              have ha := hinv.atConsPreWait r p h6
              exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPub := fun r h => by
            have ha := hinv.atConsPub r ((hiff0 r 8 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll0 := fun r h => by
            have ha := hinv.atConsPoll0 r ((hiff0 r 10 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll1 := fun r h => by
            have ha := hinv.atConsPoll1 r ((hiff0 r 12 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPostArr := fun r p h => by
            have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPostWait := fun r p h => by
            have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsAR := fun r p h => by
            have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          ltStoreToCnt := hinv.ltStoreToCnt
          ltCntToLastCnt := hinv.ltCntToLastCnt
          ltLastCntToPub := hinv.ltLastCntToPub
          ltPubToReset := hinv.ltPubToReset
          ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
          ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p ((hiff r p 3 (by simp)).mp h)
          ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p ((hiff r p 4 (by simp)).mp h)
          ltPreArrToPreWait := fun r p₁ p₂ h6 => by
            by_cases he : r = r₀ ∧ p₂ = p₀
            · rcases he with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              fin_cases p₁
              · exact (hinv.atConsPreArr r 0 hboth4.1).1
              · exact (hinv.atConsPreArr r 1 hboth4.2).1
            · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h6 ⊢
              exact hinv.ltPreArrToPreWait r p₁ p₂ h6
          ltPreWaitToPub := fun r h8 => by
            have h8' := (hiff0 r 8 (by simp)).mp h8
            have hne : ¬ (r = r₀ ∧ (0 : Fin 2) = p₀) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            simpa [g', updIdx2, hne] using hinv.ltPreWaitToPub r h8'
          ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r ((hiff0 r 10 (by simp)).mp h)
          ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r ((hiff0 r 12 (by simp)).mp h)
          ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
          ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
          ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p ((hiff r p 14 (by simp)).mp h)
          ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ ((hiff r p₂ 16 (by simp)).mp h)
          ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p ((hiff r p 17 (by simp)).mp h) }⟩
  | 7 =>
    -- consPublishEmit: sys/release store 1 to topkDoneCell r₀ (p₀ = 0)
    simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩
    rw [hcat] at atPC
    rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire
      let g' : Ghost := { g with
        cSt := updCSt g r₀ 0 8
        iConsPub := updIdx1 g.iConsPub r₀ s.history.length }
      have hmono : GhostMono g g' := by
        refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
          fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
          fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
          ?_, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
          fun _ _ _ => rfl, fun _ _ _ => rfl⟩
        · intro r p; by_cases he : r = r₀ ∧ p = 0
          · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
          · simp [g', updCSt, he]
        · intro r h8; by_cases hr : r = r₀
          · subst hr; omega
          · simp [g', updIdx1, hr]
      have hiff : ∀ r p n, (n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 6 ∨ n = 10 ∨ n = 12 ∨ n = 14 ∨ n = 16 ∨ n = 17) →
          (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
        intro r p n hn; by_cases he : r = r₀ ∧ p = 0
        · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
          rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
        · simp [g', updCSt, he]
      have hbarEq : ∀ r p, consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
        intro r p; simp only [consBarArrivals, hiff r p 4 (by simp), hiff r p 14 (by simp)]
      refine ⟨g', {
        pendingNil := hinv.pendingNil
        otherNone := fun a hp hc => by
          dsimp only; rw [Function.update_of_ne (hc r₀ 0)]; exact hinv.otherNone a hp hc
        prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
        consAt := fun r p => by
          by_cases he : r = r₀ ∧ p = 0
          · rcases he with ⟨rfl, rfl⟩
            simp [g', updCSt, ConsAt]
          · dsimp only; simp only [g', updCSt, he, ↓reduceIte, pc_update_cons_other he]; exact hinv.consAt r p
        prodUniqueLast := hinv.prodUniqueLast
        prodLastNeedsBoth := hinv.prodLastNeedsBoth
        prodTwoHasLast := hinv.prodTwoHasLast
        consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
        consPreWaitNeedsBoth := fun r p h6 => by
          have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h6)
          exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
        consPoll0NeedsPub := fun r h10 =>
          Nat.le_trans (hinv.consPoll0NeedsPub r ((hiff r 0 10 (by simp)).mp h10)) (hmono.cSt 0 0)
        consPoll1NeedsPub := fun r h12 =>
          Nat.le_trans (hinv.consPoll1NeedsPub r ((hiff r 0 12 (by simp)).mp h12)) (hmono.cSt 1 0)
        consPostWaitNeedsBoth := fun r p h16 => by
          have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h16)
          exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
        cntVal := fun r => by
          dsimp only [repLaunch, d5Launch, consPublishEmit]
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]; exact hinv.cntVal r
        gemmDoneVal := fun r => by
          dsimp only [repLaunch, d5Launch, consPublishEmit]
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]; exact hinv.gemmDoneVal r
        topkDoneVal := fun r => by
          dsimp only [repLaunch, d5Launch, consPublishEmit]
          by_cases hr : r = r₀
          · subst hr; rw [w.read_same]; simp [g', updCSt]
          · have hne : topkDoneCell r.val ≠ topkDoneCell r₀.val := by
              fin_cases r <;> fin_cases r₀ <;> simp_all [topkDoneCell]
            rw [w.read_other _ _ _ _ hne]; simp [g', updCSt, hr]; exact hinv.topkDoneVal r
        gemmVal := fun r k p h => by
          dsimp only [repLaunch, d5Launch, consPublishEmit]
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
          exact hinv.gemmVal r k p h
        reduceVal := fun r p h => by
          dsimp only [repLaunch, d5Launch, consPublishEmit]
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
          exact hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
        outVal := fun r p h => by
          dsimp only [repLaunch, d5Launch, consPublishEmit]
          rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; dsimp [cntCell, gemmCell, gemmDoneCell, topkDoneCell, reduceCell, outCell] at this; exact absurd this (by decide))]
          exact hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
        frame := fun q hq => by
          dsimp only [repLaunch, d5Launch, consPublishEmit]
          have hne : q ≠ topkDoneCell r₀.val := fun h => hq (h ▸ topkDone_writtenByD5 r₀)
          rw [w.read_other _ _ _ _ hne]
          exact hinv.frame q hq
        histClass := by
          refine histClass_append hmono hinv.histClass ?_
          have hidx : g'.iConsPub r₀ = s.history.length := by simp [g', updIdx1]
          rw [← hidx]
          exact .consPub r₀ (by simp [g', updCSt])
        barVal := fun r => by
          simp only [Machine.trace]
          rw [counterValue_append_nonbar _ _ _ _ rfl, hbarEq, hbarEq]; exact hinv.barVal r
        barCount := fun r p => by
          simp only [List.length_append, List.length_singleton]
          rw [barArrivalsIn_append_nonbar _ _ _ rfl, hbarEq]; exact hinv.barCount r p
        barOtherZero := fun r a h0 h1 => by
          simp only [List.length_append, List.length_singleton]
          rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
        atProdStore := fun r k h => by
          have ha := hinv.atProdStore r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdCnt := fun r k h => by
          have ha := hinv.atProdCnt r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdPub := fun r k h => by
          have ha := hinv.atProdPub r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdReset := fun r k h => by
          have ha := hinv.atProdReset r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsGemmWait := fun r p h => by
          have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsLocalRed := fun r p h => by
          have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPreArr := fun r p h => by
          have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
            by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
        atConsPreWait := fun r p h => by
          have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPub := fun r h8 => by
          by_cases hr : r = r₀
          · subst hr; simp only [g', updIdx1, ↓reduceIte]
            exact ⟨by simp, by rw [getElem?_append_last]⟩
          · simp only [g', updCSt, updIdx1, hr, false_and, ↓reduceIte] at h8 ⊢
            have ha := hinv.atConsPub r h8
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPoll0 := fun r h => by
          have ha := hinv.atConsPoll0 r ((hiff r 0 10 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPoll1 := fun r h => by
          have ha := hinv.atConsPoll1 r ((hiff r 0 12 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPostArr := fun r p h => by
          have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
            by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
        atConsPostWait := fun r p h => by
          have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsAR := fun r p h => by
          have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        ltStoreToCnt := hinv.ltStoreToCnt
        ltCntToLastCnt := hinv.ltCntToLastCnt
        ltLastCntToPub := hinv.ltLastCntToPub
        ltPubToReset := hinv.ltPubToReset
        ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
        ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p ((hiff r p 3 (by simp)).mp h)
        ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p ((hiff r p 4 (by simp)).mp h)
        ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ ((hiff r p₂ 6 (by simp)).mp h)
        ltPreWaitToPub := fun r h8 => by
          by_cases hr : r = r₀
          · subst hr; simp only [g', updIdx1, ↓reduceIte]
            exact (hinv.atConsPreWait r 0 (by omega)).1
          · simp only [g', updCSt, updIdx1, hr, false_and, ↓reduceIte] at h8 ⊢
            exact hinv.ltPreWaitToPub r h8
        ltPubToPoll0 := fun r h10 => by
          have h10' := (hiff r 0 10 (by simp)).mp h10
          have h0 := hinv.consPoll0NeedsPub r h10'
          have hne : (0 : Fin 2) ≠ r₀ := fun h => by subst h; omega
          simpa [g', updIdx1, hne] using hinv.ltPubToPoll0 r h10'
        ltPubToPoll1 := fun r h12 => by
          have h12' := (hiff r 0 12 (by simp)).mp h12
          have h1 := hinv.consPoll1NeedsPub r h12'
          have hne : (1 : Fin 2) ≠ r₀ := fun h => by subst h; omega
          simpa [g', updIdx1, hne] using hinv.ltPubToPoll1 r h12'
        ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
        ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
        ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p ((hiff r p 14 (by simp)).mp h)
        ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ ((hiff r p₂ 16 (by simp)).mp h)
        ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p ((hiff r p 17 (by simp)).mp h) }⟩
  | 9 =>
    -- consPollEmit r₀ 0: wait topkDoneCell 0 == 1 (p₀ = 0)
    simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩
    rw [hcat] at atPC
    rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire with
      | wait _ _ _ _ _ old read enabled =>
        have htk := hinv.topkDoneVal 0
        have hpub0 : 8 ≤ g.cSt 0 0 := by
          by_contra hlt
          simp only [hlt, ↓reduceIte] at htk
          dsimp only [Machine.count?] at read
          rw [htk] at read
          simp [MemCell.of, MemCell.readAs] at read
          subst read; simp [Cmp.holds] at enabled
        let g' : Ghost := { g with
          cSt := updCSt g r₀ 0 10
          iConsPoll0 := updIdx1 g.iConsPoll0 r₀ s.history.length }
        have hmono : GhostMono g g' := by
          refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ => rfl, ?_, fun _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl⟩
          · intro r p; by_cases he : r = r₀ ∧ p = 0
            · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
            · simp [g', updCSt, he]
          · intro r h10; by_cases hr : r = r₀
            · subst hr; omega
            · simp [g', updIdx1, hr]
        have hiff : ∀ r p n, (n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 6 ∨ n = 8 ∨ n = 12 ∨ n = 14 ∨ n = 16 ∨ n = 17) →
            (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
          intro r p n hn; by_cases he : r = r₀ ∧ p = 0
          · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
            rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
          · simp [g', updCSt, he]
        have hbarEq : ∀ r p, consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
          intro r p; simp only [consBarArrivals, hiff r p 4 (by simp), hiff r p 14 (by simp)]
        refine ⟨g', {
          pendingNil := hinv.pendingNil
          otherNone := fun a hp hc => by
            dsimp only; rw [Function.update_of_ne (hc r₀ 0)]; exact hinv.otherNone a hp hc
          prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
          consAt := fun r p => by
            by_cases he : r = r₀ ∧ p = 0
            · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, ConsAt]
            · dsimp only; simp only [g', updCSt, he, ↓reduceIte, pc_update_cons_other he]; exact hinv.consAt r p
          prodUniqueLast := hinv.prodUniqueLast
          prodLastNeedsBoth := hinv.prodLastNeedsBoth
          prodTwoHasLast := hinv.prodTwoHasLast
          consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
          consPreWaitNeedsBoth := fun r p h6 => by
            have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h6)
            exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
          consPoll0NeedsPub := fun r h10 => by
            by_cases hr : r = r₀
            · subst hr; exact (hiff 0 0 8 (by simp)).mpr hpub0
            · simp only [g', updCSt, hr, false_and, ↓reduceIte] at h10
              exact (hiff 0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r h10)
          consPoll1NeedsPub := fun r h12 =>
            (hiff 1 0 8 (by simp)).mpr (hinv.consPoll1NeedsPub r ((hiff r 0 12 (by simp)).mp h12))
          consPostWaitNeedsBoth := fun r p h16 => by
            have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h16)
            exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
          cntVal := hinv.cntVal
          gemmDoneVal := hinv.gemmDoneVal
          topkDoneVal := fun r => by dsimp only; simp only [hiff r 0 8 (by simp)]; exact hinv.topkDoneVal r
          gemmVal := hinv.gemmVal
          reduceVal := fun r p h => hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
          outVal := fun r p h => hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
          frame := hinv.frame
          histClass := by
            refine histClass_append hmono hinv.histClass ?_
            exact .consPoll r₀ 0 s.history.length (by simp [g', updCSt, updIdx1])
          barVal := fun r => by
            simp only [Machine.trace]
            rw [counterValue_append_nonbar _ _ _ _ rfl, hbarEq, hbarEq]; exact hinv.barVal r
          barCount := fun r p => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl, hbarEq]; exact hinv.barCount r p
          barOtherZero := fun r a h0 h1 => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
          atProdStore := fun r k h => by
            have ha := hinv.atProdStore r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdCnt := fun r k h => by
            have ha := hinv.atProdCnt r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdPub := fun r k h => by
            have ha := hinv.atProdPub r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdReset := fun r k h => by
            have ha := hinv.atProdReset r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsGemmWait := fun r p h => by
            have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsLocalRed := fun r p h => by
            have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPreArr := fun r p h => by
            have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPreWait := fun r p h => by
            have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPub := fun r h => by
            have ha := hinv.atConsPub r ((hiff r 0 8 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll0 := fun r h10 => by
            by_cases hr : r = r₀
            · subst hr; simp only [g', updIdx1, ↓reduceIte]
              exact ⟨by simp, by rw [getElem?_append_last]⟩
            · simp only [g', updCSt, updIdx1, hr, false_and, ↓reduceIte] at h10 ⊢
              have ha := hinv.atConsPoll0 r h10
              exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll1 := fun r h => by
            have ha := hinv.atConsPoll1 r ((hiff r 0 12 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPostArr := fun r p h => by
            have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPostWait := fun r p h => by
            have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsAR := fun r p h => by
            have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          ltStoreToCnt := hinv.ltStoreToCnt
          ltCntToLastCnt := hinv.ltCntToLastCnt
          ltLastCntToPub := hinv.ltLastCntToPub
          ltPubToReset := hinv.ltPubToReset
          ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
          ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p ((hiff r p 3 (by simp)).mp h)
          ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p ((hiff r p 4 (by simp)).mp h)
          ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ ((hiff r p₂ 6 (by simp)).mp h)
          ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r ((hiff r 0 8 (by simp)).mp h)
          ltPubToPoll0 := fun r h10 => by
            by_cases hr : r = r₀
            · subst hr; simp only [g', updIdx1, ↓reduceIte]
              exact (hinv.atConsPub 0 hpub0).1
            · simp only [g', updCSt, updIdx1, hr, false_and, ↓reduceIte] at h10 ⊢
              exact hinv.ltPubToPoll0 r h10
          ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r ((hiff r 0 12 (by simp)).mp h)
          ltPoll0ToPostArr0 := fun r h14 => by
            have h14' := (hiff r 0 14 (by simp)).mp h14
            have hne : r ≠ r₀ := fun h => by subst h; omega
            simpa [g', updIdx1, hne] using hinv.ltPoll0ToPostArr0 r h14'
          ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
          ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p ((hiff r p 14 (by simp)).mp h)
          ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ ((hiff r p₂ 16 (by simp)).mp h)
          ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p ((hiff r p 17 (by simp)).mp h) }⟩
  | 11 =>
    -- consPollEmit r₀ 1: wait topkDoneCell 1 == 1 (p₀ = 0)
    simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩
    rw [hcat] at atPC
    rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire with
      | wait _ _ _ _ _ old read enabled =>
        have htk := hinv.topkDoneVal 1
        have hpub1 : 8 ≤ g.cSt 1 0 := by
          by_contra hlt
          simp only [hlt, ↓reduceIte] at htk
          dsimp only [Machine.count?] at read
          rw [htk] at read
          simp [MemCell.of, MemCell.readAs] at read
          subst read; simp [Cmp.holds] at enabled
        let g' : Ghost := { g with
          cSt := updCSt g r₀ 0 12
          iConsPoll1 := updIdx1 g.iConsPoll1 r₀ s.history.length }
        have hmono : GhostMono g g' := by
          refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ => rfl, fun _ _ => rfl, ?_, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl⟩
          · intro r p; by_cases he : r = r₀ ∧ p = 0
            · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
            · simp [g', updCSt, he]
          · intro r h12; by_cases hr : r = r₀
            · subst hr; omega
            · simp [g', updIdx1, hr]
        have hiff : ∀ r p n, (n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 6 ∨ n = 8 ∨ n = 10 ∨ n = 14 ∨ n = 16 ∨ n = 17) →
            (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
          intro r p n hn; by_cases he : r = r₀ ∧ p = 0
          · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
            rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
          · simp [g', updCSt, he]
        have hbarEq : ∀ r p, consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
          intro r p; simp only [consBarArrivals, hiff r p 4 (by simp), hiff r p 14 (by simp)]
        refine ⟨g', {
          pendingNil := hinv.pendingNil
          otherNone := fun a hp hc => by
            dsimp only; rw [Function.update_of_ne (hc r₀ 0)]; exact hinv.otherNone a hp hc
          prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
          consAt := fun r p => by
            by_cases he : r = r₀ ∧ p = 0
            · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, ConsAt]
            · dsimp only; simp only [g', updCSt, he, ↓reduceIte, pc_update_cons_other he]; exact hinv.consAt r p
          prodUniqueLast := hinv.prodUniqueLast
          prodLastNeedsBoth := hinv.prodLastNeedsBoth
          prodTwoHasLast := hinv.prodTwoHasLast
          consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
          consPreWaitNeedsBoth := fun r p h6 => by
            have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h6)
            exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
          consPoll0NeedsPub := fun r h10 =>
            (hiff 0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r ((hiff r 0 10 (by simp)).mp h10))
          consPoll1NeedsPub := fun r h12 => by
            by_cases hr : r = r₀
            · subst hr; exact (hiff 1 0 8 (by simp)).mpr hpub1
            · simp only [g', updCSt, hr, false_and, ↓reduceIte] at h12
              exact (hiff 1 0 8 (by simp)).mpr (hinv.consPoll1NeedsPub r h12)
          consPostWaitNeedsBoth := fun r p h16 => by
            have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h16)
            exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
          cntVal := hinv.cntVal
          gemmDoneVal := hinv.gemmDoneVal
          topkDoneVal := fun r => by dsimp only; simp only [hiff r 0 8 (by simp)]; exact hinv.topkDoneVal r
          gemmVal := hinv.gemmVal
          reduceVal := fun r p h => hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
          outVal := fun r p h => hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
          frame := hinv.frame
          histClass := by
            refine histClass_append hmono hinv.histClass ?_
            exact .consPoll r₀ 1 s.history.length (by simp [g', updCSt, updIdx1])
          barVal := fun r => by
            simp only [Machine.trace]
            rw [counterValue_append_nonbar _ _ _ _ rfl, hbarEq, hbarEq]; exact hinv.barVal r
          barCount := fun r p => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl, hbarEq]; exact hinv.barCount r p
          barOtherZero := fun r a h0 h1 => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
          atProdStore := fun r k h => by
            have ha := hinv.atProdStore r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdCnt := fun r k h => by
            have ha := hinv.atProdCnt r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdPub := fun r k h => by
            have ha := hinv.atProdPub r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdReset := fun r k h => by
            have ha := hinv.atProdReset r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsGemmWait := fun r p h => by
            have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsLocalRed := fun r p h => by
            have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPreArr := fun r p h => by
            have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPreWait := fun r p h => by
            have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPub := fun r h => by
            have ha := hinv.atConsPub r ((hiff r 0 8 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll0 := fun r h => by
            have ha := hinv.atConsPoll0 r ((hiff r 0 10 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll1 := fun r h12 => by
            by_cases hr : r = r₀
            · subst hr; simp only [g', updIdx1, ↓reduceIte]
              exact ⟨by simp, by rw [getElem?_append_last]⟩
            · simp only [g', updCSt, updIdx1, hr, false_and, ↓reduceIte] at h12 ⊢
              have ha := hinv.atConsPoll1 r h12
              exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPostArr := fun r p h => by
            have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPostWait := fun r p h => by
            have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsAR := fun r p h => by
            have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          ltStoreToCnt := hinv.ltStoreToCnt
          ltCntToLastCnt := hinv.ltCntToLastCnt
          ltLastCntToPub := hinv.ltLastCntToPub
          ltPubToReset := hinv.ltPubToReset
          ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
          ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p ((hiff r p 3 (by simp)).mp h)
          ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p ((hiff r p 4 (by simp)).mp h)
          ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ ((hiff r p₂ 6 (by simp)).mp h)
          ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r ((hiff r 0 8 (by simp)).mp h)
          ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r ((hiff r 0 10 (by simp)).mp h)
          ltPubToPoll1 := fun r h12 => by
            by_cases hr : r = r₀
            · subst hr; simp only [g', updIdx1, ↓reduceIte]
              exact (hinv.atConsPub 1 hpub1).1
            · simp only [g', updCSt, updIdx1, hr, false_and, ↓reduceIte] at h12 ⊢
              exact hinv.ltPubToPoll1 r h12
          ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
          ltPoll1ToPostArr0 := fun r h14 => by
            have h14' := (hiff r 0 14 (by simp)).mp h14
            have hne : r ≠ r₀ := fun h => by subst h; omega
            simpa [g', updIdx1, hne] using hinv.ltPoll1ToPostArr0 r h14'
          ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p ((hiff r p 14 (by simp)).mp h)
          ltPostArrToPostWait := fun r p₁ p₂ h => hinv.ltPostArrToPostWait r p₁ p₂ ((hiff r p₂ 16 (by simp)).mp h)
          ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p ((hiff r p 17 (by simp)).mp h) }⟩
  | 13 =>
    -- consBarArriveEmit (phase 2 arrival): bump gridBar r₀ +1
    simp only [ConsAt] at hcat; rw [hcat] at atPC
    rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire
      let g' : Ghost := { g with
        cSt := updCSt g r₀ p₀ 14
        iConsPostArr := updIdx2 g.iConsPostArr r₀ p₀ s.history.length }
      have hmono : GhostMono g g' := by
        refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
          fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
          fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
          fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, ?_,
          fun _ _ _ => rfl, fun _ _ _ => rfl⟩
        · intro r p; by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
          · simp [g', updCSt, he]
        · intro r p h14; by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; omega
          · simp [g', updIdx2, he]
      have hiff : ∀ r p n, (n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 6 ∨ n = 8 ∨ n = 10 ∨ n = 12 ∨ n = 16 ∨ n = 17) →
          (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
        intro r p n hn; by_cases he : r = r₀ ∧ p = p₀
        · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
          rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
        · simp [g', updCSt, he]
      have hbar_self : consBarArrivals g'.cSt r₀ p₀ = consBarArrivals g.cSt r₀ p₀ + 1 := by
        simp [consBarArrivals, g', updCSt, hst]
      have hbar_other : ∀ r p, ¬ (r = r₀ ∧ p = p₀) → consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
        intro r p hne; simp [consBarArrivals, g', updCSt, hne]
      have hbar1 : barArrivalsIn s.history s.history.length r₀ (cons r₀ p₀) = 1 := by
        rw [hinv.barCount r₀ p₀]; simp [consBarArrivals, hst]
      refine ⟨g', {
        pendingNil := hinv.pendingNil
        otherNone := fun a hp hc => by
          dsimp only; rw [Function.update_of_ne (hc r₀ p₀)]; exact hinv.otherNone a hp hc
        prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
        consAt := fun r p => by
          by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, ConsAt]
          · dsimp only; simp only [g', updCSt, he, ↓reduceIte, pc_update_cons_other he]; exact hinv.consAt r p
        prodUniqueLast := hinv.prodUniqueLast
        prodLastNeedsBoth := hinv.prodLastNeedsBoth
        prodTwoHasLast := hinv.prodTwoHasLast
        consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
        consPreWaitNeedsBoth := fun r p h6 => by
          have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h6)
          exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
        consPoll0NeedsPub := fun r h10 =>
          (hiff 0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r ((hiff r 0 10 (by simp)).mp h10))
        consPoll1NeedsPub := fun r h12 =>
          (hiff 1 0 8 (by simp)).mpr (hinv.consPoll1NeedsPub r ((hiff r 0 12 (by simp)).mp h12))
        consPostWaitNeedsBoth := fun r p h16 => by
          have h' := hinv.consPostWaitNeedsBoth r p ((hiff r p 16 (by simp)).mp h16)
          exact ⟨Nat.le_trans h'.1 (hmono.cSt r 0), Nat.le_trans h'.2 (hmono.cSt r 1)⟩
        cntVal := hinv.cntVal
        gemmDoneVal := hinv.gemmDoneVal
        topkDoneVal := fun r => by dsimp only; simp only [hiff r 0 8 (by simp)]; exact hinv.topkDoneVal r
        gemmVal := hinv.gemmVal
        reduceVal := fun r p h => hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
        outVal := fun r p h => hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
        frame := hinv.frame
        histClass := by
          refine histClass_append hmono hinv.histClass ?_
          have hidx : g'.iConsPostArr r₀ p₀ = s.history.length := by simp [g', updIdx2]
          rw [← hidx]
          exact .consPostArr r₀ p₀ (by simp [g', updCSt])
        barVal := fun r => by
          have hbv := hinv.barVal r; simp only [Machine.trace] at hbv ⊢
          rw [counterValue_append_bar, hbv]
          by_cases hr : r = r₀
          · subst hr; simp only [↓reduceIte]
            rcases fin2_cases p₀ with rfl | rfl
            · rw [hbar_self, hbar_other r 1 (by simp)]; omega
            · rw [hbar_self, hbar_other r 0 (by simp)]; omega
          · simp only [hr, ↓reduceIte, Nat.add_zero]
            rw [hbar_other r 0 (by intro ⟨h, _⟩; exact hr h),
                hbar_other r 1 (by intro ⟨h, _⟩; exact hr h)]
        barCount := fun r p => by
          simp only [List.length_append, List.length_singleton]
          rw [barArrivalsIn_append_bar, hinv.barCount r p]
          by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; simp [hbar_self]
          · have hne : ¬ (cons r p = cons r₀ p₀ ∧ r = r₀) := fun ⟨hc, hr⟩ =>
              he ⟨hr, (cons_inj hc).2⟩
            simp [hne, hbar_other r p he]
        barOtherZero := fun r a h0 h1 => by
          simp only [List.length_append, List.length_singleton]
          rw [barArrivalsIn_append_bar, hinv.barOtherZero r a h0 h1]
          have hne : ¬ (a = cons r₀ p₀ ∧ r = r₀) := by
            rintro ⟨rfl, rfl⟩; fin_cases p₀
            · exact h0 rfl
            · exact h1 rfl
          simp [hne]
        atProdStore := fun r k h => by
          have ha := hinv.atProdStore r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdCnt := fun r k h => by
          have ha := hinv.atProdCnt r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdPub := fun r k h => by
          have ha := hinv.atProdPub r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atProdReset := fun r k h => by
          have ha := hinv.atProdReset r k h
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsGemmWait := fun r p h => by
          have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsLocalRed := fun r p h => by
          have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPreArr := fun r p h => by
          have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
            by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
        atConsPreWait := fun r p h => by
          have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPub := fun r h => by
          have ha := hinv.atConsPub r ((hiff r 0 8 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPoll0 := fun r h => by
          have ha := hinv.atConsPoll0 r ((hiff r 0 10 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPoll1 := fun r h => by
          have ha := hinv.atConsPoll1 r ((hiff r 0 12 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsPostArr := fun r p h14 => by
          by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩
            simp only [g', updIdx2, and_self, ↓reduceIte]
            refine ⟨by simp, by rw [getElem?_append_last], ?_⟩
            dsimp only; rw [barArrivalsIn_append_bar, if_pos ⟨rfl, rfl⟩, hbar1]
          · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h14 ⊢
            have ha := hinv.atConsPostArr r p h14
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
        atConsPostWait := fun r p h => by
          have ha := hinv.atConsPostWait r p ((hiff r p 16 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        atConsAR := fun r p h => by
          have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
          exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
        ltStoreToCnt := hinv.ltStoreToCnt
        ltCntToLastCnt := hinv.ltCntToLastCnt
        ltLastCntToPub := hinv.ltLastCntToPub
        ltPubToReset := hinv.ltPubToReset
        ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
        ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p ((hiff r p 3 (by simp)).mp h)
        ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p ((hiff r p 4 (by simp)).mp h)
        ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ ((hiff r p₂ 6 (by simp)).mp h)
        ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r ((hiff r 0 8 (by simp)).mp h)
        ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r ((hiff r 0 10 (by simp)).mp h)
        ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r ((hiff r 0 12 (by simp)).mp h)
        ltPoll0ToPostArr0 := fun r h14 => by
          by_cases he : r = r₀ ∧ (0 : Fin 2) = p₀
          · rcases he with ⟨rfl, hp⟩; subst hp
            simp only [g', updIdx2, and_self, ↓reduceIte]
            exact (hinv.atConsPoll0 r (by omega)).1
          · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h14 ⊢
            exact hinv.ltPoll0ToPostArr0 r h14
        ltPoll1ToPostArr0 := fun r h14 => by
          by_cases he : r = r₀ ∧ (0 : Fin 2) = p₀
          · rcases he with ⟨rfl, hp⟩; subst hp
            simp only [g', updIdx2, and_self, ↓reduceIte]
            exact (hinv.atConsPoll1 r (by omega)).1
          · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h14 ⊢
            exact hinv.ltPoll1ToPostArr0 r h14
        ltPreArrToPostArr := fun r p h14 => by
          by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩
            simp only [g', updIdx2, and_self, ↓reduceIte]
            exact (hinv.atConsPreArr r p (by omega)).1
          · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h14 ⊢
            exact hinv.ltPreArrToPostArr r p h14
        ltPostArrToPostWait := fun r p₁ p₂ h16 => by
          have h16' := (hiff r p₂ 16 (by simp)).mp h16
          have h14 := hinv.consPostWaitNeedsBoth r p₂ h16'
          have hne : ¬ (r = r₀ ∧ p₁ = p₀) := by
            rintro ⟨rfl, rfl⟩; rcases fin2_cases p₁ with rfl | rfl <;> omega
          simpa [g', updIdx2, hne] using hinv.ltPostArrToPostWait r p₁ p₂ h16'
        ltPostWaitToAR := fun r p h => hinv.ltPostWaitToAR r p ((hiff r p 17 (by simp)).mp h) }⟩
  | 15 =>
    -- consBarWaitEmit 4 (phase 2 wait): gridBar r₀ ≥ 4
    simp only [ConsAt] at hcat; rw [hcat] at atPC
    rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire with
      | wait _ _ _ _ _ old read enabled =>
        have hbv := hinv.barVal r₀
        have hold : old = consBarArrivals g.cSt r₀ 0 + consBarArrivals g.cSt r₀ 1 := by
          simp only [Machine.count?] at read
          have := Option.some.inj read
          rw [← this]; exact hbv
        have hge4 : 4 ≤ consBarArrivals g.cSt r₀ 0 + consBarArrivals g.cSt r₀ 1 := by
          rw [← hold]; exact enabled
        have hboth14 : 14 ≤ g.cSt r₀ 0 ∧ 14 ≤ g.cSt r₀ 1 := by
          have hb0 : consBarArrivals g.cSt r₀ 0 ≤ 2 := by simp only [consBarArrivals]; split_ifs <;> omega
          have hb1 : consBarArrivals g.cSt r₀ 1 ≤ 2 := by simp only [consBarArrivals]; split_ifs <;> omega
          have he0 : consBarArrivals g.cSt r₀ 0 = 2 := by omega
          have he1 : consBarArrivals g.cSt r₀ 1 = 2 := by omega
          simp only [consBarArrivals] at he0 he1
          exact ⟨by split_ifs at he0 <;> omega, by split_ifs at he1 <;> omega⟩
        let g' : Ghost := { g with
          cSt := updCSt g r₀ p₀ 16
          iConsPostWait := updIdx2 g.iConsPostWait r₀ p₀ s.history.length }
        have hmono : GhostMono g g' := by
          refine ⟨fun _ _ => Nat.le_refl _, fun _ _ h => h, ?_,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
            fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl,
            ?_, fun _ _ _ => rfl⟩
          · intro r p; by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, hst]
            · simp [g', updCSt, he]
          · intro r p h16; by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩; omega
            · simp [g', updIdx2, he]
        have hiff : ∀ r p n, (n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 6 ∨ n = 8 ∨ n = 10 ∨ n = 12 ∨ n = 14 ∨ n = 17) →
            (n ≤ g'.cSt r p ↔ n ≤ g.cSt r p) := by
          intro r p n hn; by_cases he : r = r₀ ∧ p = p₀
          · rcases he with ⟨rfl, rfl⟩; simp only [g', updCSt, and_self, ↓reduceIte, hst]
            rcases hn with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
          · simp [g', updCSt, he]
        have hbarEq : ∀ r p, consBarArrivals g'.cSt r p = consBarArrivals g.cSt r p := by
          intro r p; simp only [consBarArrivals, hiff r p 4 (by simp), hiff r p 14 (by simp)]
        refine ⟨g', {
          pendingNil := hinv.pendingNil
          otherNone := fun a hp hc => by
            dsimp only; rw [Function.update_of_ne (hc r₀ p₀)]; exact hinv.otherNone a hp hc
          prodAt := fun r k => by dsimp only; rw [pc_update_cons_prod]; exact hinv.prodAt r k
          consAt := fun r p => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩; simp [g', updCSt, ConsAt]
            · dsimp only; simp only [g', updCSt, he, ↓reduceIte, pc_update_cons_other he]; exact hinv.consAt r p
          prodUniqueLast := hinv.prodUniqueLast
          prodLastNeedsBoth := hinv.prodLastNeedsBoth
          prodTwoHasLast := hinv.prodTwoHasLast
          consNeedsGemmPub := fun r p h => hinv.consNeedsGemmPub r p ((hiff r p 2 (by simp)).mp h)
          consPreWaitNeedsBoth := fun r p h6 => by
            have h' := hinv.consPreWaitNeedsBoth r p ((hiff r p 6 (by simp)).mp h6)
            exact ⟨(hiff r 0 4 (by simp)).mpr h'.1, (hiff r 1 4 (by simp)).mpr h'.2⟩
          consPoll0NeedsPub := fun r h10 =>
            (hiff 0 0 8 (by simp)).mpr (hinv.consPoll0NeedsPub r ((hiff r 0 10 (by simp)).mp h10))
          consPoll1NeedsPub := fun r h12 =>
            (hiff 1 0 8 (by simp)).mpr (hinv.consPoll1NeedsPub r ((hiff r 0 12 (by simp)).mp h12))
          consPostWaitNeedsBoth := fun r p h16 => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              exact ⟨(hiff r 0 14 (by simp)).mpr hboth14.1, (hiff r 1 14 (by simp)).mpr hboth14.2⟩
            · simp only [g', updCSt, he, ↓reduceIte] at h16
              have h' := hinv.consPostWaitNeedsBoth r p h16
              exact ⟨(hiff r 0 14 (by simp)).mpr h'.1, (hiff r 1 14 (by simp)).mpr h'.2⟩
          cntVal := hinv.cntVal
          gemmDoneVal := hinv.gemmDoneVal
          topkDoneVal := fun r => by dsimp only; simp only [hiff r 0 8 (by simp)]; exact hinv.topkDoneVal r
          gemmVal := hinv.gemmVal
          reduceVal := fun r p h => hinv.reduceVal r p ((hiff r p 3 (by simp)).mp h)
          outVal := fun r p h => hinv.outVal r p ((hiff r p 17 (by simp)).mp h)
          frame := hinv.frame
          histClass := by
            refine histClass_append hmono hinv.histClass ?_
            have hidx : g'.iConsPostWait r₀ p₀ = s.history.length := by simp [g', updIdx2]
            rw [← hidx]
            exact .consPostWait r₀ p₀ (by simp [g', updCSt])
          barVal := fun r => by
            simp only [Machine.trace]
            rw [counterValue_append_nonbar _ _ _ _ rfl, hbarEq, hbarEq]; exact hinv.barVal r
          barCount := fun r p => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl, hbarEq]; exact hinv.barCount r p
          barOtherZero := fun r a h0 h1 => by
            simp only [List.length_append, List.length_singleton]
            rw [barArrivalsIn_append_nonbar _ _ _ rfl]; exact hinv.barOtherZero r a h0 h1
          atProdStore := fun r k h => by
            have ha := hinv.atProdStore r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdCnt := fun r k h => by
            have ha := hinv.atProdCnt r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdPub := fun r k h => by
            have ha := hinv.atProdPub r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atProdReset := fun r k h => by
            have ha := hinv.atProdReset r k h
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsGemmWait := fun r p h => by
            have ha := hinv.atConsGemmWait r p ((hiff r p 2 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsLocalRed := fun r p h => by
            have ha := hinv.atConsLocalRed r p ((hiff r p 3 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPreArr := fun r p h => by
            have ha := hinv.atConsPreArr r p ((hiff r p 4 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPreWait := fun r p h => by
            have ha := hinv.atConsPreWait r p ((hiff r p 6 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPub := fun r h => by
            have ha := hinv.atConsPub r ((hiff r 0 8 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll0 := fun r h => by
            have ha := hinv.atConsPoll0 r ((hiff r 0 10 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPoll1 := fun r h => by
            have ha := hinv.atConsPoll1 r ((hiff r 0 12 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsPostArr := fun r p h => by
            have ha := hinv.atConsPostArr r p ((hiff r p 14 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2.1,
              by rw [barArrivalsIn_take_le (Nat.succ_le_of_lt ha.1)]; exact ha.2.2⟩
          atConsPostWait := fun r p h16 => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              exact ⟨by simp, by rw [getElem?_append_last]⟩
            · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h16 ⊢
              have ha := hinv.atConsPostWait r p h16
              exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          atConsAR := fun r p h => by
            have ha := hinv.atConsAR r p ((hiff r p 17 (by simp)).mp h)
            exact ⟨by simpa using Nat.lt_succ_of_lt ha.1, by rw [getElem?_append_old ha.1]; exact ha.2⟩
          ltStoreToCnt := hinv.ltStoreToCnt
          ltCntToLastCnt := hinv.ltCntToLastCnt
          ltLastCntToPub := hinv.ltLastCntToPub
          ltPubToReset := hinv.ltPubToReset
          ltPubToGemmWait := fun r p h => hinv.ltPubToGemmWait r p ((hiff r p 2 (by simp)).mp h)
          ltGemmWaitToLocalRed := fun r p h => hinv.ltGemmWaitToLocalRed r p ((hiff r p 3 (by simp)).mp h)
          ltLocalRedToPreArr := fun r p h => hinv.ltLocalRedToPreArr r p ((hiff r p 4 (by simp)).mp h)
          ltPreArrToPreWait := fun r p₁ p₂ h => hinv.ltPreArrToPreWait r p₁ p₂ ((hiff r p₂ 6 (by simp)).mp h)
          ltPreWaitToPub := fun r h => hinv.ltPreWaitToPub r ((hiff r 0 8 (by simp)).mp h)
          ltPubToPoll0 := fun r h => hinv.ltPubToPoll0 r ((hiff r 0 10 (by simp)).mp h)
          ltPubToPoll1 := fun r h => hinv.ltPubToPoll1 r ((hiff r 0 12 (by simp)).mp h)
          ltPoll0ToPostArr0 := fun r h => hinv.ltPoll0ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
          ltPoll1ToPostArr0 := fun r h => hinv.ltPoll1ToPostArr0 r ((hiff r 0 14 (by simp)).mp h)
          ltPreArrToPostArr := fun r p h => hinv.ltPreArrToPostArr r p ((hiff r p 14 (by simp)).mp h)
          ltPostArrToPostWait := fun r p₁ p₂ h16 => by
            by_cases he : r = r₀ ∧ p₂ = p₀
            · rcases he with ⟨rfl, rfl⟩
              simp only [g', updIdx2, and_self, ↓reduceIte]
              fin_cases p₁
              · exact (hinv.atConsPostArr r 0 hboth14.1).1
              · exact (hinv.atConsPostArr r 1 hboth14.2).1
            · simp only [g', updCSt, updIdx2, he, ↓reduceIte] at h16 ⊢
              exact hinv.ltPostArrToPostWait r p₁ p₂ h16
          ltPostWaitToAR := fun r p h17 => by
            have h17' := (hiff r p 17 (by simp)).mp h17
            have hne : ¬ (r = r₀ ∧ p = p₀) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            simpa [g', updIdx2, hne] using hinv.ltPostWaitToAR r p h17' }⟩

/-! ### Top-level step and run preservation -/

private theorem classify_active_agent {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {a : Agent} {cur : Cursor PC}
    (ha : s.pc a = some cur) :
    (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cons r p) := by
  by_contra hnot
  push Not at hnot
  have hnone := hinv.otherNone a hnot.1 hnot.2
  rw [hnone] at ha; cases ha

theorem d5Inv_step {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s t : Config PC} {c : Choice}
    (hinv : D5Inv inp reach w init s)
    (hstep : step (repLaunch inp reach w) s c t) :
    D5Inv inp reach w init t := by
  obtain ⟨g, hg⟩ := hinv
  cases hstep with
  | segment atPC code _ _ success =>
    rcases classify_active_agent hg atPC with ⟨r₀, k₀, rfl⟩ | ⟨r₀, p₀, rfl⟩
    · exact d5InvAt_segment_prod hg r₀ k₀ atPC code success
    · exact d5InvAt_segment_cons hg r₀ p₀ atPC code success
  | fire atPC _ events =>
    rcases classify_active_agent hg atPC with ⟨r₀, k₀, rfl⟩ | ⟨r₀, p₀, rfl⟩
    · exact d5InvAt_fire_prod hg r₀ k₀ atPC events
    · exact d5InvAt_fire_cons hg r₀ p₀ atPC events
  | deliver outstanding =>
    simp [hg.pendingNil] at outstanding

theorem d5Inv_run {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s t : Config PC} {cs : Schedule}
    (hinv : D5Inv inp reach w init s)
    (hrun : Run (repLaunch inp reach w) s cs t) :
    D5Inv inp reach w init t := by
  induction hrun with
  | nil => exact hinv
  | cons hs _ ih => exact ih (d5Inv_step hinv hs)

end VeriTile.Bench.MoeReduceAR.Repaired
