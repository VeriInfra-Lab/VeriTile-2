import bench.dist.tutorials.T08.Proofs.RingHandoffNInv

/-!
# Tutorial 08: Step Preservation (`inv_step`, `run_inv`) for Symbolic-`N` (`2 ≤ N`) Single-Node Ring

Proves that every S4 step (`step.segment`, `step.fire`, `step.deliver`) of
`RingHandoffN.launch hN w vals` preserves `InvAt hN w vals init`, yielding `run_inv`
for every reachable finite prefix from `ClearedRingFlags N init ∧ RingK21Env N init`,
sitting beside the signed fixed-configuration `N = 4` step proof in `RingHandoffStep.lean`.
-/

namespace VeriTile.Bench.T08.RingHandoffN

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08

noncomputable section

/-! ## Small structural update helpers -/

private theorem seg_inj {a1 a2 r1 r2 w1 w2}
    (h : Occurrence.segment a1 r1 w1 = Occurrence.segment a2 r2 w2) :
    a1 = a2 ∧ r1 = r2 ∧ w1 = w2 := by
  cases h; exact ⟨rfl, rfl, rfl⟩

private theorem issued_inj {a1 a2 e1 e2}
    (h : Occurrence.issued a1 e1 = Occurrence.issued a2 e2) :
    a1 = a2 ∧ e1 = e2 := by
  cases h; exact ⟨rfl, rfl⟩

private theorem deliv_inj {a1 a2 t1 t2 s1 s2}
    (h : Occurrence.delivered a1 t1 s1 = Occurrence.delivered a2 t2 s2) :
    a1 = a2 ∧ t1 = t2 ∧ s1 = s2 := by
  cases h; exact ⟨rfl, rfl, rfl⟩

private theorem outstanding_inj {a1 a2 t1 t2 s1 s2 v1 v2}
    (h : (⟨a1, t1, s1, v1⟩ : Outstanding) = ⟨a2, t2, s2, v2⟩) :
    a1 = a2 ∧ t1 = t2 ∧ s1 = s2 ∧ v1 = v2 := by
  cases h; exact ⟨rfl, rfl, rfl, rfl⟩

@[simp] private theorem launch_cells {N : Nat} (hN : 2 ≤ N) (w : CellWrites) (vals : Fin N → Fin N → Bool → ℝ) :
    (launch hN w vals).cells = w := rfl

private theorem prodStored_update_self {N : Nat} {st : InvState N} {r0 s0 : Fin N} {q0 : Bool} {p' : Fin 6}
    (hp : 1 ≤ p'.val) :
    prodStored { st with stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then p' else st.stP r s q }
      r0 s0 q0 := by
  simp [prodStored, hp]

private theorem cntCount_other {N : Nat} {st : InvState N} {r0 s0 r s : Fin N} {q0 : Bool} {p' : Fin 6}
    (hne : ¬ (r = r0 ∧ s = s0)) :
    cntCount { st with stP := fun r' s' q' => if r' = r0 ∧ s' = s0 ∧ q' = q0 then p' else st.stP r' s' q' }
      r s = cntCount st r s := by
  have h1 : ¬ (r = r0 ∧ s = s0 ∧ Bool.false = q0) := fun h => hne ⟨h.1, h.2.1⟩
  have h2 : ¬ (r = r0 ∧ s = s0 ∧ Bool.true = q0) := fun h => hne ⟨h.1, h.2.1⟩
  simp only [cntCount, h1, h2, ↓reduceIte]

private theorem addOne_nat (n : Nat) : addOne (.of .nat n) = .of .nat (n + 1) := rfl

private theorem ringTransfer_inj {N : Nat} {r1 r2 : Fin N} {h1 h2 : Fin (N - 1)}
    (heq : ringTransfer r1 h1 = ringTransfer r2 h2) : r1 = r2 ∧ h1 = h2 := by
  have hdst := congrArg Transfer.dst heq
  simp only [ringTransfer, List.cons.injEq] at hdst
  obtain ⟨hr, hs, _⟩ := redAddr_inj hdst.1
  have hrEq : r1 = r2 := by rw [← fromRank_toRank r1, ← fromRank_toRank r2, hr]
  subst hrEq
  have hst := congrArg (stageOf r1) hs
  rw [stageOf_segOf, stageOf_segOf] at hst
  exact ⟨rfl, Fin.ext (by simpa using congrArg Fin.val hst)⟩

private theorem pending_erase_iff {N : Nat} {hN : 2 ≤ N} {c : Config (PC N)} {st : InvState N} {w vals init}
    (inv : InvAt hN w vals init st c) {pre post : List Outstanding} {o : Outstanding}
    (hp : c.pending = pre ++ o :: post) {r0 : Fin N} {h0 : Fin (N - 1)} {sIdx : Nat}
    (ho : o = ⟨ring r0, ringTransfer r0 h0, sIdx, none⟩) :
    ∀ x, x ∈ pre ++ post ↔
      ∃ (r : Fin N) (h : Fin (N - 1)) (sI : Nat),
        (if r = r0 ∧ h = h0 then XferStage.delivered sIdx c.history.length else st.xfer r h) = .inFlight sI ∧
        x = ⟨ring r, ringTransfer r h, sI, none⟩ := by
  have hnd := inv.pendingNodup
  rw [hp] at hnd
  have hoNotIn : o ∉ pre ++ post := by
    have h1 := List.nodup_append.mp hnd
    have h2 := List.nodup_cons.mp h1.2.1
    intro hmem
    rcases List.mem_append.mp hmem with hpre | hpost
    · exact h1.2.2 o hpre o List.mem_cons_self rfl
    · exact h2.1 hpost
  intro x
  constructor
  · intro hx
    have hxin : x ∈ c.pending := by
      rw [hp]; rcases List.mem_append.mp hx with h1 | h2
      · exact List.mem_append_left _ h1
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
    obtain ⟨r, h, sI, hxf, rfl⟩ := (inv.pendingMem x).mp hxin
    have hne : ¬ (r = r0 ∧ h = h0) := by
      rintro ⟨rfl, rfl⟩
      have hsEq : sI = sIdx := by
        have hinf := (inv.pendingMem o).mp (by rw [hp]; exact List.mem_append_right _ List.mem_cons_self)
        obtain ⟨r', h', sI', hxf', ho'⟩ := hinf
        rw [ho] at ho'
        obtain ⟨ha', ht', hs', _⟩ := outstanding_inj ho'
        have hr' := ring_inj ha'; subst hr'
        have hh' := (ringTransfer_inj ht').2; subst hh'
        rw [hxf] at hxf'; cases hxf'; exact hs'.symm
      subst hsEq; exact hoNotIn (ho ▸ hx)
    exact ⟨r, h, sI, by simp [hne, hxf], rfl⟩
  · rintro ⟨r, h, sI, hxf, rfl⟩
    by_cases heq : r = r0 ∧ h = h0
    · simp [heq] at hxf
    · simp only [heq, ↓reduceIte] at hxf
      have hxin : (⟨ring r, ringTransfer r h, sI, none⟩ : Outstanding) ∈ c.pending :=
        (inv.pendingMem _).mpr ⟨r, h, sI, hxf, rfl⟩
      rw [hp] at hxin
      rcases List.mem_append.mp hxin with h1 | h2
      · exact List.mem_append_left _ h1
      · rcases List.mem_cons.mp h2 with heqO | h3
        · rw [ho] at heqO
          obtain ⟨ha', ht', _, _⟩ := outstanding_inj heqO
          exact (heq ⟨ring_inj ha', (ringTransfer_inj ht').2⟩).elim
        · exact List.mem_append_right _ h3

/-! ## Case 1: Producer `step.segment` -/

private theorem inv_step_prod_segment {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 s0 : Fin N} {q0 : Bool} {pc0 seg0 mem0}
    (atPC : c.pc (prod r0 s0 q0) = some (.ready pc0))
    (code : seg0 = ((launch hN w vals).program (prod r0 s0 q0)).segment pc0)
    (success : seg0.run c.mem = some mem0) :
    ∃ st', InvAt hN w vals init st' { c with
      mem := mem0
      history := c.history ++ [.segment (prod r0 s0 q0) (seg0.reads c.mem) (seg0.writes c.mem)]
      pc := Function.update c.pc (prod r0 s0 q0) (((launch hN w vals).program (prod r0 s0 q0)).next pc0 c.mem).cursor } := by
  have hpc := inv.pcProd r0 s0 q0
  rw [atPC] at hpc
  rw [launch_prog_prod] at code ⊢
  generalize hp0 : st.stP r0 s0 q0 = p0 at hpc
  fin_cases p0 <;> dsimp at hp0
  · -- Phase 0: `.prodStore` → `1`
    simp [prodPC] at hpc; subst hpc
    simp only [prodProg] at code ⊢
    subst code
    obtain ⟨σ', hrun, hreads, hwrites, hcell, hframe, hsame⟩ := prodStoreSeg_run r0 s0 q0 (vals r0 s0 q0) c.mem
    rw [hrun] at success; cases success
    let st' : InvState N := { st with
      stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨1, by decide⟩ else st.stP r s q }
    have hwin_ne : ∀ r s q, st.winner r s = some q → ¬ (r = r0 ∧ s = s0 ∧ q = q0) := by
      rintro r s q hw ⟨rfl, rfl, rfl⟩
      have := (inv.winnerSome r s q hw).1; rw [hp0] at this; omega
    have hwin_ne' : ∀ r s q, st.winner r s = some q → ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := by
      rintro r s q hw ⟨rfl, rfl, hq⟩
      have := (inv.winnerSome r s q hw).2.1; rw [hq, hp0] at this; omega
    have hcntEq : ∀ r s, cntCount st' r s = cntCount st r s := by
      intro r s
      by_cases h : r = r0 ∧ s = s0
      · obtain ⟨rfl, rfl⟩ := h
        cases q0 <;> simp [cntCount, st', hp0]
      · exact cntCount_other h
    have hpubEq : ∀ r s, pubDone st' r s ↔ pubDone st r s := by
      intro r s; unfold pubDone; constructor
      · rintro ⟨q, hw, h4⟩
        refine ⟨q, hw, ?_⟩
        have hne := hwin_ne r s q hw; simpa [st', hne] using h4
      · rintro ⟨q, hw, h4⟩
        refine ⟨q, hw, ?_⟩
        have hne := hwin_ne r s q hw; simpa [st', hne] using h4
    have hinFlagEq : ∀ r s, inFlagVal st' r s = inFlagVal st r s := by
      intro r s; unfold inFlagVal
      cases hw : st.winner r s with
      | none => rfl
      | some q => have hne := hwin_ne r s q hw; simp [st', hw, hne]
    refine ⟨st', {
      pcProd := fun r s q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h
          simp [Function.update_self, Next.cursor, st', prodPC]
        · have hne : prod r s q ≠ prod r0 s0 q0 := fun heq => h (prod_inj heq)
          simp [Function.update_of_ne hne, inv.pcProd, st', h]
      pcRing := fun r => by
        simp [Function.update_of_ne (prod_ne_ring r0 s0 r q0).symm, inv.pcRing, st']
      pcOther := fun a hP hR => by
        simp [Function.update_of_ne (hP r0 s0 q0), inv.pcOther a hP hR]
      winnerSome := fun r s q hw => by
        have h1 := hwin_ne r s q hw; have h2 := hwin_ne' r s q hw
        have orig := inv.winnerSome r s q hw; simp only [st', if_neg h1, if_neg h2]; exact orig
      winnerNone := fun r s hw q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; exact Or.inr (Or.inl (by simp [st']))
        · have horig := inv.winnerNone r s hw q
          rcases horig with h0 | h1 | ⟨h4, hle⟩
          · exact Or.inl (by simpa [st', h] using h0)
          · exact Or.inr (Or.inl (by simpa [st', h] using h1))
          · refine Or.inr (Or.inr ⟨by simp only [st', if_neg h]; exact h4, ?_⟩)
            by_cases h' : r = r0 ∧ s = s0 ∧ (!q) = q0
            · simp only [st', if_pos h']; decide
            · simp only [st', if_neg h']; exact hle
      ringWaitIn := fun r k hk => (hpubEq _ _).mpr (inv.ringWaitIn r k hk)
      ringWaitRed := inv.ringWaitRed
      xferNotStarted := inv.xferNotStarted
      pendingMem := inv.pendingMem
      pendingNodup := inv.pendingNodup
      inCell := fun r s q hst => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; exact hcell
        · have hne : inAddr r s q ≠ inAddr r0 s0 q0 := fun heq => h (inAddr_inj heq)
          rw [hframe _ hne]
          exact inv.inCell r s q (by simpa [prodStored, st', h] using hst)
      cntCell := fun r s => by
        rw [hframe _ (inAddr_ne_cntAddr r0 s0 r s q0).symm, hcntEq]; exact inv.cntCell r s
      inFlagCell := fun r s => by
        rw [hframe _ (inAddr_ne_inFlagAddr r0 s0 r s q0).symm, hinFlagEq]; exact inv.inFlagCell r s
      redFlagCell := fun r k => by
        dsimp only; rw [hframe _ (inAddr_ne_redFlagAddr r0 s0 r _ q0).symm]; exact inv.redFlagCell r k
      redFlagZero0 := fun r => by
        rw [hframe _ (inAddr_ne_redFlagAddr r0 s0 r _ q0).symm]; exact inv.redFlagZero0 r
      redCellDeliv := fun r k q hd hlt => by
        rw [hframe _ (inAddr_ne_redAddr r0 s0 r _ q0 q).symm]; exact inv.redCellDeliv r k q hd hlt
      redCellK21 := fun r k q hle => by
        rw [hframe _ (inAddr_ne_redAddr r0 s0 r _ q0 q).symm]; exact inv.redCellK21 r k q hle
      outCell := fun r q hle => by
        rw [hframe _ (inAddr_ne_outAddr r0 s0 r q0 q).symm]; exact inv.outCell r q hle
      frameCell := fun p hnw => by
        have hne : p ≠ inAddr r0 s0 q0 := fun heq => hnw (Or.inl ⟨r0, s0, q0, heq⟩)
        rw [hframe p hne]; exact inv.frameCell p hnw
      k21Env := ringK21Env_of_sameLocal inv.k21Env (fun r => hsame (ring r) (prod_ne_ring r0 s0 r q0).symm)
      histAllowed := fun j occ hj => by
        rcases getElem?_append_singleton hj with ⟨_, hj0⟩ | ⟨_, rfl⟩
        · exact inv.histAllowed j occ hj0
        · rw [hreads, hwrites]; exact Or.inl ⟨r0, s0, q0, rfl⟩
      histProdStore := fun r s q hst => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h
          exact ⟨c.history.length, by rw [List.getElem?_append_right (le_refl _)]; simp [hreads, hwrites]⟩
        · obtain ⟨i, hi⟩ := inv.histProdStore r s q (by simpa [prodStored, st', h] using hst)
          exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
      histProdRmw := fun r s q hr => by
        have hne : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := by
          rintro ⟨rfl, rfl, rfl⟩; simp [prodRmwed, st'] at hr
        obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q (by simpa [prodRmwed, st', hne] using hr)
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
          fun p => hb_append (hhb p)⟩
      histWinnerRmw := fun r s q hw => by
        obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histPubSet := fun r s hp => by
        obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s ((hpubEq r s).mp hp)
        exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histWaitIn := fun r k hk => by
        obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histWaitRed := fun r k hk => by
        obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histK21 := fun r k hk => by
        obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histXferInit := fun r h sI hxf => by
        obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
        refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
          hbFromRingPrefix_append hhb, fun k hk => ?_⟩
        obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
        exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
          fun p => hb_append (hhbK p)⟩
      histXferDeliv := fun r h sI dI hxf => by
        obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
        exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      uniqProdStore := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, hj0⟩ | ⟨_, heq⟩
        · have hst0 := inv.uniqProdStore j r s q hj0
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; exact prodStored_update_self (by decide)
          · simpa [prodStored, st', h] using hst0
        · rw [hreads, hwrites] at heq
          obtain ⟨ha, _, _⟩ := seg_inj heq
          obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
          exact prodStored_update_self (by decide)
      uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
        have hfresh : ∀ (j : Nat), c.history[j]? = some (.segment (prod r0 s0 q0) ∅ {inAddr r0 s0 q0}) → False := by
          intro j hj; have := inv.uniqProdStore j r0 s0 q0 hj; simp [prodStored, hp0] at this
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨rfl, heq1⟩ <;>
        rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨rfl, heq2⟩
        · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
        · rw [hreads, hwrites] at heq2
          obtain ⟨ha, _, _⟩ := seg_inj heq2
          obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha; exact (hfresh j1 h1).elim
        · rw [hreads, hwrites] at heq1
          obtain ⟨ha, _, _⟩ := seg_inj heq1
          obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha; exact (hfresh j2 h2).elim
        · rfl
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqK21 j r k h0
        · rw [hreads, hwrites] at heq
          obtain ⟨ha, _, _⟩ := seg_inj heq; exact (prod_ne_ring _ _ _ _ ha.symm).elim
      uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqK21Eq j1 j2 r k h1 h2
          · rw [hreads, hwrites] at heq2
            obtain ⟨ha, _, _⟩ := seg_inj heq2; exact (prod_ne_ring _ _ _ _ ha.symm).elim
        · rw [hreads, hwrites] at heq1
          obtain ⟨ha, _, _⟩ := seg_inj heq1; exact (prod_ne_ring _ _ _ _ ha.symm).elim
      uniqInit := fun j r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqInit j r h h0
        · cases heq
      uniqDeliv := fun j sI r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqDeliv j sI r h h0
        · cases heq
      uniqPubSet := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · obtain ⟨hw, h4⟩ := inv.uniqPubSet j r s q h0
          have hne := hwin_ne r s q hw; exact ⟨hw, by simpa [st', hne] using h4⟩
        · cases heq
      uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
          · cases heq2
        · cases heq1
    }⟩
  · simp [prodPC] at hpc
  · -- Phase 2: `.prodSet` → `3` (idleSeg)
    simp [prodPC] at hpc; subst hpc
    simp only [prodProg] at code ⊢; subst code
    simp [idleSeg] at success; subst success
    let st' : InvState N := { st with
      stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨3, by decide⟩ else st.stP r s q }
    have hwin : st.winner r0 s0 = some q0 := by
      cases hw : st.winner r0 s0 with
      | none =>
        rcases inv.winnerNone r0 s0 hw q0 with h0 | h1 | ⟨h4, _⟩ <;> rw [hp0] at * <;> omega
      | some q =>
        by_cases hq : q = q0
        · subst hq; rfl
        · have hne : (!q) = q0 := by cases q <;> cases q0 <;> first | rfl | exact (hq rfl).elim
          have h4 := (inv.winnerSome r0 s0 q hw).2.2; rw [hne, hp0] at h4; simp at h4
    have hcntEq : ∀ r s, cntCount st' r s = cntCount st r s := by
      intro r s
      by_cases h : r = r0 ∧ s = s0
      · obtain ⟨rfl, rfl⟩ := h; cases q0 <;> simp [cntCount, st', hp0]
      · exact cntCount_other h
    have hpubEq : ∀ r s, pubDone st' r s ↔ pubDone st r s := by
      intro r s; unfold pubDone; constructor
      · rintro ⟨q, hw, h4⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [st'] at h4
        · exact ⟨q, hw, by simpa [st', h] using h4⟩
      · rintro ⟨q, hw, h4⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hp0] at h4; omega
        · exact ⟨q, hw, by simpa [st', h] using h4⟩
    have hinFlagEq : ∀ r s, inFlagVal st' r s = inFlagVal st r s := by
      intro r s; unfold inFlagVal
      cases hw : st.winner r s with
      | none => rfl
      | some q =>
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [st', hp0]
        · simp [st', h]
    refine ⟨st', {
      pcProd := fun r s q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, Next.cursor, st', prodPC]
        · have hne : prod r s q ≠ prod r0 s0 q0 := fun heq => h (prod_inj heq)
          simp [Function.update_of_ne hne, inv.pcProd, st', h]
      pcRing := fun r => by
        simp [Function.update_of_ne (prod_ne_ring r0 s0 r q0).symm, inv.pcRing, st']
      pcOther := fun a hP hR => by
        simp [Function.update_of_ne (hP r0 s0 q0), inv.pcOther a hP hR]
      winnerSome := fun r s q hw => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h
          have hne : ¬ (r = r ∧ s = s ∧ (!q) = q) := by rintro ⟨_, _, hq⟩; cases q <;> cases hq
          have orig := inv.winnerSome r s q hw
          exact ⟨by simp [st'], by simpa [st', hne] using orig.2.1, by simpa [st', hne] using orig.2.2⟩
        · have hne' : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := by
            rintro ⟨rfl, rfl, hq⟩; rw [hwin] at hw; cases hw; cases q0 <;> cases hq
          have orig := inv.winnerSome r s q hw; simp only [st', if_neg h, if_neg hne']; exact orig
      winnerNone := fun r s hw q => by
        have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hwin] at hw; cases hw
        have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
        have h2 : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := fun x => hne ⟨x.1, x.2.1⟩
        have orig := inv.winnerNone r s hw q; simp only [st', if_neg h1, if_neg h2]; exact orig
      ringWaitIn := fun r k hk => (hpubEq _ _).mpr (inv.ringWaitIn r k hk)
      ringWaitRed := inv.ringWaitRed
      xferNotStarted := inv.xferNotStarted
      pendingMem := inv.pendingMem
      pendingNodup := inv.pendingNodup
      inCell := fun r s q hst => inv.inCell r s q (by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
        · simpa [prodStored, st', h] using hst)
      cntCell := fun r s => by rw [hcntEq]; exact inv.cntCell r s
      inFlagCell := fun r s => by rw [hinFlagEq]; exact inv.inFlagCell r s
      redFlagCell := inv.redFlagCell
      redFlagZero0 := inv.redFlagZero0
      redCellDeliv := inv.redCellDeliv
      redCellK21 := inv.redCellK21
      outCell := inv.outCell
      frameCell := inv.frameCell
      k21Env := inv.k21Env
      histAllowed := fun j occ hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, rfl⟩
        · exact inv.histAllowed j occ h0
        · exact Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩)
      histProdStore := fun r s q hst => by
        have hst0 : prodStored st r s q := by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
          · simpa [prodStored, st', h] using hst
        obtain ⟨i, hi⟩ := inv.histProdStore r s q hst0
        exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
      histProdRmw := fun r s q hr => by
        have hr0 : prodRmwed st r s q := by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodRmwed, hp0]
          · simpa [prodRmwed, st', h] using hr
        obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr0
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
          fun p => hb_append (hhb p)⟩
      histWinnerRmw := fun r s q hw => by
        obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histPubSet := fun r s hp => by
        obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s ((hpubEq r s).mp hp)
        exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histWaitIn := fun r k hk => by
        obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histWaitRed := fun r k hk => by
        obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histK21 := fun r k hk => by
        obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histXferInit := fun r h sI hxf => by
        obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
        refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
          hbFromRingPrefix_append hhb, fun k hk => ?_⟩
        obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
        exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
          fun p => hb_append (hhbK p)⟩
      histXferDeliv := fun r h sI dI hxf => by
        obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
        exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      uniqProdStore := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · have := inv.uniqProdStore j r s q h0
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; exact prodStored_update_self (by decide)
          · simpa [prodStored, st', h] using this
        · obtain ⟨_, _, hw⟩ := seg_inj heq; exact absurd (Set.mem_singleton (inAddr r s q)) (by rw [hw]; rintro ⟨⟩)
      uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
          · obtain ⟨_, _, hw⟩ := seg_inj heq2; exact absurd (Set.mem_singleton (inAddr r s q)) (by rw [hw]; rintro ⟨⟩)
        · obtain ⟨_, _, hw⟩ := seg_inj heq1; exact absurd (Set.mem_singleton (inAddr r s q)) (by rw [hw]; rintro ⟨⟩)
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqK21 j r k h0
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
      uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqK21Eq j1 j2 r k h1 h2
          · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq2).1.symm | exact (seg_inj heq2).1 | exact (issued_inj heq2).1.symm | exact (issued_inj heq2).1)).elim
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq1).1.symm | exact (seg_inj heq1).1 | exact (issued_inj heq1).1.symm | exact (issued_inj heq1).1)).elim
      uniqInit := fun j r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqInit j r h h0
        · cases heq
      uniqDeliv := fun j sI r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqDeliv j sI r h h0
        · cases heq
      uniqPubSet := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · obtain ⟨hw, h4⟩ := inv.uniqPubSet j r s q h0
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hp0] at h4; omega
          · exact ⟨hw, by simpa [st', h] using h4⟩
        · cases heq
      uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
          · cases heq2
        · cases heq1
    }⟩
  · simp [prodPC] at hpc
  · -- Phase 4: `.prodStop` → `5` (idleSeg, finish)
    simp [prodPC] at hpc; subst hpc
    simp only [prodProg] at code ⊢; subst code
    simp [idleSeg] at success; subst success
    let st' : InvState N := { st with
      stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨5, by decide⟩ else st.stP r s q }
    have hcntEq : ∀ r s, cntCount st' r s = cntCount st r s := by
      intro r s
      by_cases h : r = r0 ∧ s = s0
      · obtain ⟨rfl, rfl⟩ := h; cases q0 <;> simp [cntCount, st', hp0]
      · exact cntCount_other h
    have hpubEq : ∀ r s, pubDone st' r s ↔ pubDone st r s := by
      intro r s; unfold pubDone; constructor
      · rintro ⟨q, hw, h4⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨q, hw, by rw [hp0]; simp⟩
        · exact ⟨q, hw, by simpa [st', h] using h4⟩
      · rintro ⟨q, hw, h4⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨q, hw, by simp [st']⟩
        · exact ⟨q, hw, by simpa [st', h] using h4⟩
    have hinFlagEq : ∀ r s, inFlagVal st' r s = inFlagVal st r s := by
      intro r s; unfold inFlagVal
      cases hw : st.winner r s with
      | none => rfl
      | some q =>
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [st', hp0]
        · simp [st', h]
    refine ⟨st', {
      pcProd := fun r s q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, Next.cursor, st', prodPC]
        · have hne : prod r s q ≠ prod r0 s0 q0 := fun heq => h (prod_inj heq)
          simp [Function.update_of_ne hne, inv.pcProd, st', h]
      pcRing := fun r => by
        simp [Function.update_of_ne (prod_ne_ring r0 s0 r q0).symm, inv.pcRing, st']
      pcOther := fun a hP hR => by
        simp [Function.update_of_ne (hP r0 s0 q0), inv.pcOther a hP hR]
      winnerSome := fun r s q hw => by
        have orig := inv.winnerSome r s q hw
        refine ⟨?_, ?_, ?_⟩
        · by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · simp [st', h]
          · simpa [st', h] using orig.1
        · by_cases h : r = r0 ∧ s = s0 ∧ (!q) = q0
          · simp only [st', if_pos h]; decide
          · simp only [st', if_neg h]; exact orig.2.1
        · by_cases h : r = r0 ∧ s = s0 ∧ (!q) = q0
          · simp only [st', if_pos h]; decide
          · simp only [st', if_neg h]; exact orig.2.2
      winnerNone := fun r s hw q => by
        have orig := inv.winnerNone r s hw q
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h
          rcases orig with h0 | h1 | ⟨_, hle⟩
          · rw [hp0] at h0; omega
          · rw [hp0] at h1; omega
          · have hne : ¬ (r = r ∧ s = s ∧ (!q) = q) := by rintro ⟨_, _, hq⟩; cases q <;> cases hq
            exact Or.inr (Or.inr ⟨by simp [st'], by simpa [st', hne] using hle⟩)
        · rcases orig with h0 | h1 | ⟨h4, hle⟩
          · exact Or.inl (by simp only [st', if_neg h]; exact h0)
          · exact Or.inr (Or.inl (by simp only [st', if_neg h]; exact h1))
          · have hne' : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := by
              rintro ⟨rfl, rfl, hq⟩; rw [hq, hp0] at hle; omega
            exact Or.inr (Or.inr ⟨by simp only [st', if_neg h]; exact h4, by simp only [st', if_neg hne']; exact hle⟩)
      ringWaitIn := fun r k hk => (hpubEq _ _).mpr (inv.ringWaitIn r k hk)
      ringWaitRed := inv.ringWaitRed
      xferNotStarted := inv.xferNotStarted
      pendingMem := inv.pendingMem
      pendingNodup := inv.pendingNodup
      inCell := fun r s q hst => inv.inCell r s q (by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
        · simpa [prodStored, st', h] using hst)
      cntCell := fun r s => by rw [hcntEq]; exact inv.cntCell r s
      inFlagCell := fun r s => by rw [hinFlagEq]; exact inv.inFlagCell r s
      redFlagCell := inv.redFlagCell
      redFlagZero0 := inv.redFlagZero0
      redCellDeliv := inv.redCellDeliv
      redCellK21 := inv.redCellK21
      outCell := inv.outCell
      frameCell := inv.frameCell
      k21Env := inv.k21Env
      histAllowed := fun j occ hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, rfl⟩
        · exact inv.histAllowed j occ h0
        · exact Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩)
      histProdStore := fun r s q hst => by
        have hst0 : prodStored st r s q := by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
          · simpa [prodStored, st', h] using hst
        obtain ⟨i, hi⟩ := inv.histProdStore r s q hst0
        exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
      histProdRmw := fun r s q hr => by
        have hr0 : prodRmwed st r s q := by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodRmwed, hp0]
          · simpa [prodRmwed, st', h] using hr
        obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr0
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
          fun p => hb_append (hhb p)⟩
      histWinnerRmw := fun r s q hw => by
        obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histPubSet := fun r s hp => by
        obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s ((hpubEq r s).mp hp)
        exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histWaitIn := fun r k hk => by
        obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histWaitRed := fun r k hk => by
        obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histK21 := fun r k hk => by
        obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histXferInit := fun r h sI hxf => by
        obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
        refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
          hbFromRingPrefix_append hhb, fun k hk => ?_⟩
        obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
        exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
          fun p => hb_append (hhbK p)⟩
      histXferDeliv := fun r h sI dI hxf => by
        obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
        exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      uniqProdStore := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · have := inv.uniqProdStore j r s q h0
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; exact prodStored_update_self (by decide)
          · simpa [prodStored, st', h] using this
        · obtain ⟨_, _, hw⟩ := seg_inj heq; exact absurd (Set.mem_singleton (inAddr r s q)) (by rw [hw]; rintro ⟨⟩)
      uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
          · obtain ⟨_, _, hw⟩ := seg_inj heq2; exact absurd (Set.mem_singleton (inAddr r s q)) (by rw [hw]; rintro ⟨⟩)
        · obtain ⟨_, _, hw⟩ := seg_inj heq1; exact absurd (Set.mem_singleton (inAddr r s q)) (by rw [hw]; rintro ⟨⟩)
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqK21 j r k h0
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
      uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqK21Eq j1 j2 r k h1 h2
          · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq2).1.symm | exact (seg_inj heq2).1 | exact (issued_inj heq2).1.symm | exact (issued_inj heq2).1)).elim
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq1).1.symm | exact (seg_inj heq1).1 | exact (issued_inj heq1).1.symm | exact (issued_inj heq1).1)).elim
      uniqInit := fun j r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqInit j r h h0
        · cases heq
      uniqDeliv := fun j sI r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqDeliv j sI r h h0
        · cases heq
      uniqPubSet := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · obtain ⟨hw, h4⟩ := inv.uniqPubSet j r s q h0
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨hw, by simp [st']⟩
          · exact ⟨hw, by simpa [st', h] using h4⟩
        · cases heq
      uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
          · cases heq2
        · cases heq1
    }⟩
  · simp [prodPC] at hpc

/-! ## Case 2: Producer `step.fire` -/

private theorem inv_step_prod_fire {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 s0 : Fin N} {q0 : Bool} {h0 t0 k0 final0 vs0}
    (atPC : c.pc (prod r0 s0 q0) = some (.waiting h0 t0 k0))
    (events : FireGroup (launch hN w vals) (prod r0 s0 q0) c.toMachine (h0 :: t0) final0 vs0) :
    ∃ st', InvAt hN w vals init st' { final0 with
      pc := Function.update c.pc (prod r0 s0 q0) (some (.ready (k0 vs0))) } := by
  have hpc := inv.pcProd r0 s0 q0
  rw [atPC] at hpc
  generalize hp0 : st.stP r0 s0 q0 = p0 at hpc
  fin_cases p0 <;> dsimp at hp0
  · simp [prodPC] at hpc
  · -- Phase 1: `prodRmwEmit r0 s0 q0`
    simp [prodPC] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc
    obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
    cases hfire
    have hcntOld := inv.cntCell r0 s0
    have hnotWin : st.winner r0 s0 = none := by
      cases hw : st.winner r0 s0 with
      | none => rfl
      | some q =>
        have hws := inv.winnerSome r0 s0 q hw
        by_cases hq : q = q0
        · subst hq; rw [hp0] at hws; omega
        · have : (!q) = q0 := by cases q <;> cases q0 <;> first | rfl | exact (hq rfl).elim
          obtain ⟨h1, h2, h3⟩ := hws; rw [this, hp0] at h2; omega
    have hqNot2 : ¬ (2 ≤ (st.stP r0 s0 q0).val) := by rw [hp0]; decide
    have hother := inv.winnerNone r0 s0 hnotWin (!q0)
    by_cases hoth2 : 2 ≤ (st.stP r0 s0 (!q0)).val
    · -- Second RMW (`cnt = 1 → 2`, winner = `some q0`, next phase = `2`)
      have hoth4 : 4 ≤ (st.stP r0 s0 (!q0)).val := by
        rcases hother with h0 | h1 | ⟨h4, _⟩
        · exact absurd h0 (by omega)
        · exact absurd h1 (by omega)
        · exact h4
      have hcnt1 : cntCount st r0 s0 = 1 := by
        cases q0 <;> (simp only [Bool.not_false, Bool.not_true] at hoth2; simp [cntCount, hp0, hoth2])
      have hv1 : c.mem.cell (cntAddr r0 s0) = .of .nat 1 := by rw [hcntOld, hcnt1]
      let st' : InvState N := { st with
        stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨2, by decide⟩ else st.stP r s q
        winner := fun r s => if r = r0 ∧ s = s0 then some q0 else st.winner r s }
      have hcntNew : ∀ r s, cntCount st' r s = if r = r0 ∧ s = s0 then 2 else cntCount st r s := by
        intro r s
        by_cases h : r = r0 ∧ s = s0
        · obtain ⟨rfl, rfl⟩ := h
          cases q0 <;> (simp only [Bool.not_false, Bool.not_true] at hoth2; simp [cntCount, st', hoth2])
        · rw [if_neg h]; exact cntCount_other h
      have hpubEq : ∀ r s, pubDone st' r s ↔ pubDone st r s := by
        intro r s; unfold pubDone; constructor
        · rintro ⟨q, hw, h4⟩
          by_cases h : r = r0 ∧ s = s0
          · obtain ⟨rfl, rfl⟩ := h
            simp only [st', and_self, ↓reduceIte, Option.some.injEq] at hw; subst hw
            simp [st'] at h4
          · have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => h ⟨x.1, x.2.1⟩
            exact ⟨q, by simpa [st', h] using hw, by simpa [st', h1] using h4⟩
        · rintro ⟨q, hw, h4⟩
          have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hnotWin] at hw; cases hw
          have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
          exact ⟨q, by simpa [st', hne] using hw, by simpa [st', h1] using h4⟩
      have hinFlagEq : ∀ r s, inFlagVal st' r s = inFlagVal st r s := by
        intro r s; unfold inFlagVal
        by_cases h : r = r0 ∧ s = s0
        · obtain ⟨rfl, rfl⟩ := h; simp [st', hnotWin]
        · cases hw : st.winner r s with
          | none => simp [st', h, hw]
          | some q =>
            have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => h ⟨x.1, x.2.1⟩
            simp [st', h, hw, h1]
      -- Build HB from both producers to the new RMW at `jNew = c.history.length`
      let hNew := c.history ++ [.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)]
      have hjNew : hNew[c.history.length]? = some (.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)) := by
        simp [hNew]
      obtain ⟨iSelf, hiSelf⟩ := inv.histProdStore r0 s0 q0 (by simp [prodStored, hp0])
      have hiSelfLt : iSelf < c.history.length := (List.getElem?_eq_some_iff.mp hiSelf).1
      have hiSelf' : hNew[iSelf]? = some (.segment (prod r0 s0 q0) ∅ {inAddr r0 s0 q0}) := by
        rw [List.getElem?_append_left hiSelfLt]; exact hiSelf
      have hhbSelf : ∀ p : Addr, RingHB (launch hN w vals) hNew p iSelf c.history.length := fun p =>
        hb_of_programOrder hiSelf' hjNew hiSelfLt rfl rfl
      obtain ⟨jOth, hjOth, iOth, hiOth, hhbOth⟩ := inv.histProdRmw r0 s0 (!q0) (by simpa [prodRmwed] using hoth2)
      have hjOthLt : jOth < c.history.length := (List.getElem?_eq_some_iff.mp hjOth).1
      have hjOth' : hNew[jOth]? = some (.issued (prod r0 s0 (!q0)) (prodRmwEmit r0 s0 (!q0))) := by
        rw [List.getElem?_append_left hjOthLt]; exact hjOth
      have hiOth' : hNew[iOth]? = some (.segment (prod r0 s0 (!q0)) ∅ {inAddr r0 s0 (!q0)}) := by
        rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiOth).1]; exact hiOth
      have hhbOthToNew : ∀ p : Addr, RingHB (launch hN w vals) hNew p jOth c.history.length := by
        intro p
        have hsync : SyncEdge (launch hN w vals).reach p
            (prod r0 s0 (!q0), (prodRmwEmit r0 s0 (!q0)).event)
            (prod r0 s0 q0, (prodRmwEmit r0 s0 q0).event) :=
          ⟨.word (cntAddr r0 s0), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl,
            ⟨rfl, rfl, rfl, rfl⟩⟩
        have hrf : ReadsFrom hNew jOth c.history.length (.word (cntAddr r0 s0)) := by
          refine ⟨hjOthLt, ?_, by simp [Counter.IsBarrier]⟩
          intro k x _ h2 hk
          rw [List.getElem?_append_left h2] at hk
          exact allowed_extendsRelease_cnt (inv.histAllowed k x hk)
        exact RingHB.rf hsync
          (by simp [hjOth', Occurrence.event?, prodRmwEmit])
          (by simp [hjNew, Occurrence.event?, prodRmwEmit])
          rfl hrf
      have hhbBoth : HBFromBothProds hN w vals hNew r0 s0 c.history.length := by
        intro q
        by_cases hq : q = q0
        · subst hq; exact ⟨iSelf, hiSelf', hhbSelf⟩
        · have : q = !q0 := by cases q <;> cases q0 <;> simp_all
          subst this
          exact ⟨iOth, hiOth', fun p => (hb_append (hhbOth p)).trans (hhbOthToNew p)⟩
      refine ⟨st', {
        pcProd := fun r s q => by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h
            change Function.update c.pc (prod r s q) (some (.ready (prodAfterRmw [some (c.mem.cell (cntAddr r s))]))) (prod r s q) = _; rw [Function.update_self, hv1]; simp [prodAfterRmw, st', prodPC]; rfl
          · have hne : prod r s q ≠ prod r0 s0 q0 := fun heq => h (prod_inj heq)
            simp [Function.update_of_ne hne, inv.pcProd, st', h]
        pcRing := fun r => by
          simp [Function.update_of_ne (prod_ne_ring r0 s0 r q0).symm, inv.pcRing, st']
        pcOther := fun a hP hR => by
          simp [Function.update_of_ne (hP r0 s0 q0), inv.pcOther a hP hR]
        winnerSome := fun r s q hw => by
          by_cases h : r = r0 ∧ s = s0
          · obtain ⟨rfl, rfl⟩ := h
            simp only [st', and_self, ↓reduceIte, Option.some.injEq] at hw; subst hw
            have hne : ¬ (r = r ∧ s = s ∧ (!q0) = q0) := by rintro ⟨_, _, hq⟩; cases q0 <;> cases hq
            exact ⟨by simp [st'], by dsimp only [st']; rw [if_neg hne]; exact hoth2, by dsimp only [st']; rw [if_neg hne]; exact hoth4⟩
          · have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => h ⟨x.1, x.2.1⟩
            have h2 : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := fun x => h ⟨x.1, x.2.1⟩
            have orig := inv.winnerSome r s q (by simpa [st', h] using hw); simp only [st', if_neg h1, if_neg h2]; exact orig
        winnerNone := fun r s hw q => by
          have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; simp [st'] at hw
          have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
          have h2 : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := fun x => hne ⟨x.1, x.2.1⟩
          have orig := inv.winnerNone r s (by simpa [st', hne] using hw) q; simp only [st', if_neg h1, if_neg h2]; exact orig
        ringWaitIn := fun r k hk => (hpubEq _ _).mpr (inv.ringWaitIn r k hk)
        ringWaitRed := inv.ringWaitRed
        xferNotStarted := inv.xferNotStarted
        pendingMem := inv.pendingMem
        pendingNodup := inv.pendingNodup
        inCell := fun r s q hst => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (inAddr_ne_cntAddr r s r0 s0 q)]
          exact inv.inCell r s q (by
            by_cases h : r = r0 ∧ s = s0 ∧ q = q0
            · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
            · simpa [prodStored, st', h] using hst)
        cntCell := fun r s => by
          rw [hcntNew r s]
          by_cases h : r = r0 ∧ s = s0
          · obtain ⟨rfl, rfl⟩ := h
            simp only [and_self, ↓reduceIte]
            simp only [launch_cells]; rw [w.read_same, hv1]; rfl
          · have hne : cntAddr r s ≠ cntAddr r0 s0 := fun heq => h (cntAddr_inj heq)
            simp only [h, ↓reduceIte]
            simp only [launch_cells]; rw [w.read_other _ _ _ _ hne]; exact inv.cntCell r s
        inFlagCell := fun r s => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (cntAddr_ne_inFlagAddr r0 s0 r s).symm, hinFlagEq]
          exact inv.inFlagCell r s
        redFlagCell := fun r k => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r0 s0 r _).symm]
          exact inv.redFlagCell r k
        redFlagZero0 := fun r => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r0 s0 r _).symm]
          exact inv.redFlagZero0 r
        redCellDeliv := fun r k q hd hlt => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (redAddr_ne_cntAddr r _ r0 s0 q)]
          exact inv.redCellDeliv r k q hd hlt
        redCellK21 := fun r k q hle => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (redAddr_ne_cntAddr r _ r0 s0 q)]
          exact inv.redCellK21 r k q hle
        outCell := fun r q hle => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (outAddr_ne_cntAddr r r0 s0 q)]
          exact inv.outCell r q hle
        frameCell := fun p hnw => by
          have hne : p ≠ cntAddr r0 s0 := fun heq => hnw (Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, s0, heq⟩))))
          simp only [launch_cells]; rw [w.read_other _ _ _ _ hne]; exact inv.frameCell p hnw
        k21Env := by simp only [launch_cells]; exact ringK21Env_put w inv.k21Env _ _
        histAllowed := fun j occ hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, rfl⟩
          · exact inv.histAllowed j occ h0
          · exact Or.inr (Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩))
        histProdStore := fun r s q hst => by
          have hst0 : prodStored st r s q := by
            by_cases h : r = r0 ∧ s = s0 ∧ q = q0
            · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
            · simpa [prodStored, st', h] using hst
          obtain ⟨i, hi⟩ := inv.histProdStore r s q hst0
          exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
        histProdRmw := fun r s q hr => by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h
            exact ⟨c.history.length, hjNew, iSelf, hiSelf', hhbSelf⟩
          · obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q (by simpa [prodRmwed, st', h] using hr)
            exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
              i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
              fun p => hb_append (hhb p)⟩
        histWinnerRmw := fun r s q hw => by
          by_cases h : r = r0 ∧ s = s0
          · obtain ⟨rfl, rfl⟩ := h
            simp only [st', and_self, ↓reduceIte, Option.some.injEq] at hw; subst hw
            exact ⟨c.history.length, hjNew, hhbBoth⟩
          · obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q (by simpa [st', h] using hw)
            exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
              hbFromBothProds_append hhb⟩
        histPubSet := fun r s hp => by
          obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s ((hpubEq r s).mp hp)
          exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
        histWaitIn := fun r k hk => by
          obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk
          exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
        histWaitRed := fun r k hk => by
          obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk
          exact ⟨j, sI, dI, hxf,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        histK21 := fun r k hk => by
          obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk
          exact ⟨j, sI, dI, hxf,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        histXferInit := fun r h sI hxf => by
          obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
          refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
            hbFromRingPrefix_append hhb, fun k hk => ?_⟩
          obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
          exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
            fun p => hb_append (hhbK p)⟩
        histXferDeliv := fun r h sI dI hxf => by
          obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
          exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
            fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        uniqProdStore := fun j r s q hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · have := inv.uniqProdStore j r s q h0
            by_cases h : r = r0 ∧ s = s0 ∧ q = q0
            · obtain ⟨rfl, rfl, rfl⟩ := h; exact prodStored_update_self (by decide)
            · simpa [prodStored, st', h] using this
          · cases heq
        uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
            · cases heq2
          · cases heq1
        uniqK21 := fun j r k hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · exact inv.uniqK21 j r k h0
          · cases heq
        uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqK21Eq j1 j2 r k h1 h2
            · cases heq2
          · cases heq1
        uniqInit := fun j r h hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · exact inv.uniqInit j r h h0
          · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
        uniqDeliv := fun j sI r h hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · exact inv.uniqDeliv j sI r h h0
          · cases heq
        uniqPubSet := fun j r s q hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · obtain ⟨hw, h4⟩ := inv.uniqPubSet j r s q h0
            have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hnotWin] at hw; cases hw
            have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
            exact ⟨by simpa [st', hne] using hw, by simpa [st', h1] using h4⟩
          · have := (issued_inj heq).2; simp [prodRmwEmit, prodSetEmit] at this
        uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
            · have := (issued_inj heq2).2; simp [prodRmwEmit, prodSetEmit] at this
          · have := (issued_inj heq1).2; simp [prodRmwEmit, prodSetEmit] at this
      }⟩
    · -- First RMW (`cnt = 0 → 1`, loser goes straight to phase `4`, `winner` stays `none`)
      have hothLe1 : (st.stP r0 s0 (!q0)).val ≤ 1 := by omega
      have hcnt0 : cntCount st r0 s0 = 0 := by
        cases q0 <;> (simp only [Bool.not_false, Bool.not_true] at hoth2; simp [cntCount, hp0, hoth2])
      have hv0 : c.mem.cell (cntAddr r0 s0) = .of .nat 0 := by rw [hcntOld, hcnt0]
      let st' : InvState N := { st with
        stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨4, by decide⟩ else st.stP r s q }
      have hcntNew : ∀ r s, cntCount st' r s = if r = r0 ∧ s = s0 then 1 else cntCount st r s := by
        intro r s
        by_cases h : r = r0 ∧ s = s0
        · obtain ⟨rfl, rfl⟩ := h
          cases q0 <;> (simp only [Bool.not_false, Bool.not_true] at hoth2; simp [cntCount, st', hoth2])
        · rw [if_neg h]; exact cntCount_other h
      have hwin_ne : ∀ r s q, st.winner r s = some q → ¬ (r = r0 ∧ s = s0) := by
        rintro r s q hw ⟨rfl, rfl⟩; rw [hnotWin] at hw; cases hw
      have hpubEq : ∀ r s, pubDone st' r s ↔ pubDone st r s := by
        intro r s; unfold pubDone; constructor
        · rintro ⟨q, hw, h4⟩
          have hne := hwin_ne r s q hw
          have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
          exact ⟨q, hw, by simpa [st', h1] using h4⟩
        · rintro ⟨q, hw, h4⟩
          have hne := hwin_ne r s q hw
          have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
          exact ⟨q, hw, by simpa [st', h1] using h4⟩
      have hinFlagEq : ∀ r s, inFlagVal st' r s = inFlagVal st r s := by
        intro r s; unfold inFlagVal
        cases hw : st.winner r s with
        | none => rfl
        | some q =>
          have hne := hwin_ne r s q hw
          have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
          simp [st', h1]
      let hNew := c.history ++ [.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)]
      have hjNew : hNew[c.history.length]? = some (.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)) := by
        simp [hNew]
      obtain ⟨iSelf, hiSelf⟩ := inv.histProdStore r0 s0 q0 (by simp [prodStored, hp0])
      have hiSelfLt : iSelf < c.history.length := (List.getElem?_eq_some_iff.mp hiSelf).1
      have hiSelf' : hNew[iSelf]? = some (.segment (prod r0 s0 q0) ∅ {inAddr r0 s0 q0}) := by
        rw [List.getElem?_append_left hiSelfLt]; exact hiSelf
      have hhbSelf : ∀ p : Addr, RingHB (launch hN w vals) hNew p iSelf c.history.length := fun p =>
        hb_of_programOrder hiSelf' hjNew hiSelfLt rfl rfl
      refine ⟨st', {
        pcProd := fun r s q => by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h
            change Function.update c.pc (prod r s q) (some (.ready (prodAfterRmw [some (c.mem.cell (cntAddr r s))]))) (prod r s q) = _; rw [Function.update_self, hv0]; simp [prodAfterRmw, st', prodPC]; rfl
          · have hne : prod r s q ≠ prod r0 s0 q0 := fun heq => h (prod_inj heq)
            simp [Function.update_of_ne hne, inv.pcProd, st', h]
        pcRing := fun r => by
          simp [Function.update_of_ne (prod_ne_ring r0 s0 r q0).symm, inv.pcRing, st']
        pcOther := fun a hP hR => by
          simp [Function.update_of_ne (hP r0 s0 q0), inv.pcOther a hP hR]
        winnerSome := fun r s q hw => by
          have hne := hwin_ne r s q hw
          have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
          have h2 : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := fun x => hne ⟨x.1, x.2.1⟩
          have orig := inv.winnerSome r s q hw; simp only [st', if_neg h1, if_neg h2]; exact orig
        winnerNone := fun r s hw q => by
          by_cases h : r = r0 ∧ s = s0
          · obtain ⟨rfl, rfl⟩ := h
            by_cases hq : q = q0
            · subst hq
              have hne : ¬ (r = r ∧ s = s ∧ (!q) = q) := by rintro ⟨_, _, hq⟩; cases q <;> cases hq
              exact Or.inr (Or.inr ⟨by simp [st'], by simpa [st', hne] using hothLe1⟩)
            · have : q = !q0 := by cases q <;> cases q0 <;> simp_all
              subst this
              have hne : ¬ (r = r ∧ s = s ∧ (!q0) = q0) := by rintro ⟨_, _, hq⟩; cases q0 <;> cases hq
              rcases hother with h0 | h1 | ⟨h4, _⟩
              · exact Or.inl (by simpa [st', hne] using h0)
              · exact Or.inr (Or.inl (by simpa [st', hne] using h1))
              · omega
          · have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => h ⟨x.1, x.2.1⟩
            have h2 : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := fun x => h ⟨x.1, x.2.1⟩
            have orig := inv.winnerNone r s hw q; simp only [st', if_neg h1, if_neg h2]; exact orig
        ringWaitIn := fun r k hk => (hpubEq _ _).mpr (inv.ringWaitIn r k hk)
        ringWaitRed := inv.ringWaitRed
        xferNotStarted := inv.xferNotStarted
        pendingMem := inv.pendingMem
        pendingNodup := inv.pendingNodup
        inCell := fun r s q hst => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (inAddr_ne_cntAddr r s r0 s0 q)]
          exact inv.inCell r s q (by
            by_cases h : r = r0 ∧ s = s0 ∧ q = q0
            · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
            · simpa [prodStored, st', h] using hst)
        cntCell := fun r s => by
          rw [hcntNew r s]
          by_cases h : r = r0 ∧ s = s0
          · obtain ⟨rfl, rfl⟩ := h
            simp only [and_self, ↓reduceIte]
            simp only [launch_cells]; rw [w.read_same, hv0]; rfl
          · have hne : cntAddr r s ≠ cntAddr r0 s0 := fun heq => h (cntAddr_inj heq)
            simp only [h, ↓reduceIte]
            simp only [launch_cells]; rw [w.read_other _ _ _ _ hne]; exact inv.cntCell r s
        inFlagCell := fun r s => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (cntAddr_ne_inFlagAddr r0 s0 r s).symm, hinFlagEq]
          exact inv.inFlagCell r s
        redFlagCell := fun r k => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r0 s0 r _).symm]
          exact inv.redFlagCell r k
        redFlagZero0 := fun r => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r0 s0 r _).symm]
          exact inv.redFlagZero0 r
        redCellDeliv := fun r k q hd hlt => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (redAddr_ne_cntAddr r _ r0 s0 q)]
          exact inv.redCellDeliv r k q hd hlt
        redCellK21 := fun r k q hle => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (redAddr_ne_cntAddr r _ r0 s0 q)]
          exact inv.redCellK21 r k q hle
        outCell := fun r q hle => by
          simp only [launch_cells]; rw [w.read_other _ _ _ _ (outAddr_ne_cntAddr r r0 s0 q)]
          exact inv.outCell r q hle
        frameCell := fun p hnw => by
          have hne : p ≠ cntAddr r0 s0 := fun heq => hnw (Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, s0, heq⟩))))
          simp only [launch_cells]; rw [w.read_other _ _ _ _ hne]; exact inv.frameCell p hnw
        k21Env := by simp only [launch_cells]; exact ringK21Env_put w inv.k21Env _ _
        histAllowed := fun j occ hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, rfl⟩
          · exact inv.histAllowed j occ h0
          · exact Or.inr (Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩))
        histProdStore := fun r s q hst => by
          have hst0 : prodStored st r s q := by
            by_cases h : r = r0 ∧ s = s0 ∧ q = q0
            · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
            · simpa [prodStored, st', h] using hst
          obtain ⟨i, hi⟩ := inv.histProdStore r s q hst0
          exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
        histProdRmw := fun r s q hr => by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h
            exact ⟨c.history.length, hjNew, iSelf, hiSelf', hhbSelf⟩
          · obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q (by simpa [prodRmwed, st', h] using hr)
            exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
              i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
              fun p => hb_append (hhb p)⟩
        histWinnerRmw := fun r s q hw => by
          obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
          exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
        histPubSet := fun r s hp => by
          obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s ((hpubEq r s).mp hp)
          exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
        histWaitIn := fun r k hk => by
          obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk
          exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
        histWaitRed := fun r k hk => by
          obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk
          exact ⟨j, sI, dI, hxf,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        histK21 := fun r k hk => by
          obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk
          exact ⟨j, sI, dI, hxf,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        histXferInit := fun r h sI hxf => by
          obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
          refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
            hbFromRingPrefix_append hhb, fun k hk => ?_⟩
          obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
          exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
            fun p => hb_append (hhbK p)⟩
        histXferDeliv := fun r h sI dI hxf => by
          obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
          exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
            fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        uniqProdStore := fun j r s q hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · have := inv.uniqProdStore j r s q h0
            by_cases h : r = r0 ∧ s = s0 ∧ q = q0
            · obtain ⟨rfl, rfl, rfl⟩ := h; exact prodStored_update_self (by decide)
            · simpa [prodStored, st', h] using this
          · cases heq
        uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
            · cases heq2
          · cases heq1
        uniqK21 := fun j r k hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · exact inv.uniqK21 j r k h0
          · cases heq
        uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqK21Eq j1 j2 r k h1 h2
            · cases heq2
          · cases heq1
        uniqInit := fun j r h hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · exact inv.uniqInit j r h h0
          · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
        uniqDeliv := fun j sI r h hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · exact inv.uniqDeliv j sI r h h0
          · cases heq
        uniqPubSet := fun j r s q hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
          · obtain ⟨hw, h4⟩ := inv.uniqPubSet j r s q h0
            have hne := hwin_ne r s q hw
            have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
            exact ⟨hw, by simpa [st', h1] using h4⟩
          · have := (issued_inj heq).2; simp [prodRmwEmit, prodSetEmit] at this
        uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
            · have := (issued_inj heq2).2; simp [prodRmwEmit, prodSetEmit] at this
          · have := (issued_inj heq1).2; simp [prodRmwEmit, prodSetEmit] at this
      }⟩
  · simp [prodPC] at hpc
  · -- Phase 3: `prodSetEmit r0 s0 q0` (sets `inFlagAddr r0 s0 := 1`, moves to phase `4`)
    simp [prodPC] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc
    obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
    cases hfire
    have hwin : st.winner r0 s0 = some q0 := by
      cases hw : st.winner r0 s0 with
      | none =>
        rcases inv.winnerNone r0 s0 hw q0 with h0 | h1 | ⟨h4, _⟩ <;> rw [hp0] at * <;> omega
      | some q =>
        by_cases hq : q = q0
        · subst hq; rfl
        · have : (!q) = q0 := by cases q <;> cases q0 <;> first | rfl | exact (hq rfl).elim
          have h4 := (inv.winnerSome r0 s0 q hw).2.2; rw [this, hp0] at h4; omega
    let st' : InvState N := { st with
      stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨4, by decide⟩ else st.stP r s q }
    have hcntEq : ∀ r s, cntCount st' r s = cntCount st r s := by
      intro r s
      by_cases h : r = r0 ∧ s = s0
      · obtain ⟨rfl, rfl⟩ := h; cases q0 <;> simp [cntCount, st', hp0]
      · exact cntCount_other h
    have hinFlagNew : ∀ r s, inFlagVal st' r s = if r = r0 ∧ s = s0 then 1 else inFlagVal st r s := by
      intro r s; unfold inFlagVal
      by_cases h : r = r0 ∧ s = s0
      · obtain ⟨rfl, rfl⟩ := h; simp [st', hwin]
      · simp only [h, ↓reduceIte]
        cases hw : st.winner r s with
        | none => rfl
        | some q =>
          have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => h ⟨x.1, x.2.1⟩
          simp [st', h1]
    let hNew := c.history ++ [.issued (prod r0 s0 q0) (prodSetEmit r0 s0 q0)]
    have hjNew : hNew[c.history.length]? = some (.issued (prod r0 s0 q0) (prodSetEmit r0 s0 q0)) := by
      simp [hNew]
    obtain ⟨jW, hjW, hhbW⟩ := inv.histWinnerRmw r0 s0 q0 hwin
    have hjWLt : jW < c.history.length := (List.getElem?_eq_some_iff.mp hjW).1
    have hjW' : hNew[jW]? = some (.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)) := by
      rw [List.getElem?_append_left hjWLt]; exact hjW
    have hhbSet : HBFromBothProds hN w vals hNew r0 s0 c.history.length :=
      hbFromBothProds_trans (hbFromBothProds_append hhbW)
        (fun p => hb_of_programOrder hjW' hjNew hjWLt rfl rfl)
    refine ⟨st', {
      pcProd := fun r s q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, st', prodPC]
        · have hne : prod r s q ≠ prod r0 s0 q0 := fun heq => h (prod_inj heq)
          simp [Function.update_of_ne hne, inv.pcProd, st', h]
      pcRing := fun r => by
        simp [Function.update_of_ne (prod_ne_ring r0 s0 r q0).symm, inv.pcRing, st']
      pcOther := fun a hP hR => by
        simp [Function.update_of_ne (hP r0 s0 q0), inv.pcOther a hP hR]
      winnerSome := fun r s q hw => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · obtain ⟨rfl, rfl, rfl⟩ := h
          have hne : ¬ (r = r ∧ s = s ∧ (!q) = q) := by rintro ⟨_, _, hq⟩; cases q <;> cases hq
          have orig := inv.winnerSome r s q hw
          exact ⟨by simp [st'], by simpa [st', hne] using orig.2.1, by simpa [st', hne] using orig.2.2⟩
        · have hne' : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := by
            rintro ⟨rfl, rfl, hq⟩; rw [hwin] at hw; cases hw; cases q0 <;> cases hq
          have orig := inv.winnerSome r s q hw; simp only [st', if_neg h, if_neg hne']; exact orig
      winnerNone := fun r s hw q => by
        have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hwin] at hw; cases hw
        have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => hne ⟨x.1, x.2.1⟩
        have h2 : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := fun x => hne ⟨x.1, x.2.1⟩
        have orig := inv.winnerNone r s hw q; simp only [st', if_neg h1, if_neg h2]; exact orig
      ringWaitIn := fun r k hk => by
        obtain ⟨q, hw, h4⟩ := inv.ringWaitIn r k hk
        by_cases h : r = r0 ∧ segOf r k = s0 ∧ q = q0
        · obtain ⟨rfl, hs, rfl⟩ := h; exact ⟨q, hw, by simp [st', hs]⟩
        · exact ⟨q, hw, by simpa [st', h] using h4⟩
      ringWaitRed := inv.ringWaitRed
      xferNotStarted := inv.xferNotStarted
      pendingMem := inv.pendingMem
      pendingNodup := inv.pendingNodup
      inCell := fun r s q hst => by
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell (inAddr r s q) = _
        rw [w.read_other _ _ _ _ (inAddr_ne_inFlagAddr r s r0 s0 q)]
        exact inv.inCell r s q (by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
          · simpa [prodStored, st', h] using hst)
      cntCell := fun r s => by
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell (cntAddr r s) = _
        rw [w.read_other _ _ _ _ (cntAddr_ne_inFlagAddr r s r0 s0), hcntEq]; exact inv.cntCell r s
      inFlagCell := fun r s => by
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell (inFlagAddr r s) = _
        rw [hinFlagNew r s]
        by_cases h : r = r0 ∧ s = s0
        · obtain ⟨rfl, rfl⟩ := h; simp only [and_self, ↓reduceIte]; exact w.read_same _ _ _
        · have hne : inFlagAddr r s ≠ inFlagAddr r0 s0 := fun heq => h (inFlagAddr_inj heq)
          simp only [h, ↓reduceIte]
          rw [w.read_other _ _ _ _ hne]; exact inv.inFlagCell r s
      redFlagCell := fun r k => by
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
        rw [w.read_other _ _ _ _ (inFlagAddr_ne_redFlagAddr r0 s0 r _).symm]
        exact inv.redFlagCell r k
      redFlagZero0 := fun r => by
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
        rw [w.read_other _ _ _ _ (inFlagAddr_ne_redFlagAddr r0 s0 r _).symm]
        exact inv.redFlagZero0 r
      redCellDeliv := fun r k q hd hlt => by
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
        rw [w.read_other _ _ _ _ (redAddr_ne_inFlagAddr r _ r0 s0 q)]
        exact inv.redCellDeliv r k q hd hlt
      redCellK21 := fun r k q hle => by
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
        rw [w.read_other _ _ _ _ (redAddr_ne_inFlagAddr r _ r0 s0 q)]
        exact inv.redCellK21 r k q hle
      outCell := fun r q hle => by
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
        rw [w.read_other _ _ _ _ (outAddr_ne_inFlagAddr r r0 s0 q)]
        exact inv.outCell r q hle
      frameCell := fun p hnw => by
        have hne : p ≠ inFlagAddr r0 s0 := fun heq => hnw (heq ▸ written_inFlag r0 s0)
        change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell p = _
        rw [w.read_other _ _ _ _ hne]; exact inv.frameCell p hnw
      k21Env := by
        change RingK21Env N (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1))
        exact ringK21Env_put w inv.k21Env _ _
      histAllowed := fun j occ hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, rfl⟩
        · exact inv.histAllowed j occ h0
        · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩)))
      histProdStore := fun r s q hst => by
        have hst0 : prodStored st r s q := by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodStored, hp0]
          · simpa [prodStored, st', h] using hst
        obtain ⟨i, hi⟩ := inv.histProdStore r s q hst0
        exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
      histProdRmw := fun r s q hr => by
        have hr0 : prodRmwed st r s q := by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [prodRmwed, hp0]
          · simpa [prodRmwed, st', h] using hr
        obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr0
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
          fun p => hb_append (hhb p)⟩
      histWinnerRmw := fun r s q hw => by
        obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histPubSet := fun r s hp => by
        by_cases h : r = r0 ∧ s = s0
        · obtain ⟨rfl, rfl⟩ := h; exact ⟨q0, c.history.length, hjNew, hhbSet⟩
        · obtain ⟨q, hw, h4⟩ := hp
          have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun x => h ⟨x.1, x.2.1⟩
          obtain ⟨q', j, hj, hhb⟩ := inv.histPubSet r s ⟨q, hw, by simpa [st', h1] using h4⟩
          exact ⟨q', j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
      histWaitIn := fun r k hk => by
        obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histWaitRed := fun r k hk => by
        obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histK21 := fun r k hk => by
        obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histXferInit := fun r h sI hxf => by
        obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
        refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
          hbFromRingPrefix_append hhb, fun k hk => ?_⟩
        obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
        exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
          fun p => hb_append (hhbK p)⟩
      histXferDeliv := fun r h sI dI hxf => by
        obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
        exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      uniqProdStore := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · have := inv.uniqProdStore j r s q h0
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; exact prodStored_update_self (by decide)
          · simpa [prodStored, st', h] using this
        · cases heq
      uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
          · cases heq2
        · cases heq1
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqK21 j r k h0
        · cases heq
      uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqK21Eq j1 j2 r k h1 h2
          · cases heq2
        · cases heq1
      uniqInit := fun j r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqInit j r h h0
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
      uniqDeliv := fun j sI r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqDeliv j sI r h h0
        · cases heq
      uniqPubSet := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · obtain ⟨hw, h4⟩ := inv.uniqPubSet j r s q h0
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hp0] at h4; omega
          · exact ⟨hw, by simpa [st', h] using h4⟩
        · obtain ⟨ha, _⟩ := issued_inj heq
          obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
          exact ⟨hwin, by simp [st']⟩
      uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
        have hfresh : ∀ (j : Nat) (q : Bool), c.history[j]? = some (.issued (prod r0 s0 q) (prodSetEmit r0 s0 q)) → False := by
          intro j q hj
          obtain ⟨hw, h4⟩ := inv.uniqPubSet j r0 s0 q hj
          rw [hwin] at hw; cases hw; rw [hp0] at h4; omega
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨rfl, heq1⟩ <;>
        rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨rfl, heq2⟩
        · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
        · obtain ⟨ha, _⟩ := issued_inj heq2; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha; exact (hfresh j1 q1 h1).elim
        · obtain ⟨ha, _⟩ := issued_inj heq1; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha; exact (hfresh j2 q2 h2).elim
        · obtain ⟨_, _, hq1⟩ := prod_inj (issued_inj heq1).1
          obtain ⟨_, _, hq2⟩ := prod_inj (issued_inj heq2).1
          exact ⟨rfl, hq1.trans hq2.symm⟩
    }⟩
  · simp [prodPC] at hpc
  · simp [prodPC] at hpc

/-! ## Case 3: Ring consumer `step.segment` (8 idle phases + 3 K21 phases) -/

/-- Shared preservation lemma for all 8 idle ring segment phases (`0, 2, 4, 6, 10, 12, 16, 18`),
which do not cross any `waitInDonePh`, `putDonePh`, `waitRedDonePh`, or `k21DonePh` boundary. -/
private theorem inv_step_ring_idle {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 : Fin N} {p0 p1 : Fin (6 * N - 2)} {nextCursor : Option (Cursor (PC N))}
    (hp0 : st.stR r0 = p0) (hp1 : p1.val = p0.val + 1)
    (hnext : nextCursor = ringPC hN r0 p1)
    (hNoWI : ∀ k : Fin N, waitInDonePh k ≤ p1.val → waitInDonePh k ≤ p0.val)
    (hNoPut : ∀ h : Fin (N - 1), p0.val < putDonePh h ↔ p1.val < putDonePh h)
    (hNoWR : ∀ k : Fin (N - 1), waitRedDonePh k ≤ p1.val → waitRedDonePh k ≤ p0.val)
    (hNoK21 : ∀ k : Fin (N - 1), k21DonePh k ≤ p1.val → k21DonePh k ≤ p0.val) :
    InvAt hN w vals init { st with stR := fun r => if r = r0 then p1 else st.stR r }
      { c with
        history := c.history ++ [.segment (ring r0) ∅ ∅]
        pc := Function.update c.pc (ring r0) nextCursor } := by
  let st' : InvState N := { st with stR := fun r => if r = r0 then p1 else st.stR r }
  exact {
    pcProd := fun r s q => by
      simp [Function.update_of_ne (prod_ne_ring r s r0 q), inv.pcProd, st']
    pcRing := fun r => by
      by_cases hr : r = r0
      · subst hr; simp [Function.update_self, hnext, st']
      · simp [Function.update_of_ne (fun h => hr (ring_inj h)), inv.pcRing, st', hr]
    pcOther := fun a hP hR => by
      simp [Function.update_of_ne (hR r0), inv.pcOther a hP hR]
    winnerSome := inv.winnerSome
    winnerNone := inv.winnerNone
    ringWaitIn := fun r k hk => by
      by_cases hr : r = r0
      · subst hr; exact inv.ringWaitIn r k (by rw [hp0]; exact hNoWI k (by simpa [st'] using hk))
      · exact inv.ringWaitIn r k (by simpa [st', hr] using hk)
    ringWaitRed := fun r k hk => by
      by_cases hr : r = r0
      · subst hr; exact inv.ringWaitRed r k (by rw [hp0]; exact hNoWR k (by simpa [st'] using hk))
      · exact inv.ringWaitRed r k (by simpa [st', hr] using hk)
    xferNotStarted := fun r h => by
      by_cases hr : r = r0
      · subst hr; simpa [st', hp0, ← hNoPut h] using inv.xferNotStarted r h
      · simpa [st', hr] using inv.xferNotStarted r h
    pendingMem := inv.pendingMem
    pendingNodup := inv.pendingNodup
    inCell := inv.inCell
    cntCell := inv.cntCell
    inFlagCell := inv.inFlagCell
    redFlagCell := inv.redFlagCell
    redFlagZero0 := inv.redFlagZero0
    redCellDeliv := fun r k q hd hlt => by
      by_cases hr : r = r0
      · subst hr
        have hlt0 : (st.stR r).val < k21DonePh k := by rw [hp0]; simp [st'] at hlt; omega
        exact inv.redCellDeliv r k q hd hlt0
      · exact inv.redCellDeliv r k q hd (by simpa [st', hr] using hlt)
    redCellK21 := fun r k q hle => by
      by_cases hr : r = r0
      · subst hr
        exact inv.redCellK21 r k q (by rw [hp0]; exact hNoK21 ⟨k.val, by omega⟩ (by simpa [st'] using hle))
      · exact inv.redCellK21 r k q (by simpa [st', hr] using hle)
    outCell := fun r q hle => by
      by_cases hr : r = r0
      · subst hr
        exact inv.outCell r q (by rw [hp0]; exact hNoK21 ⟨N - 2, by omega⟩ (by simpa [st'] using hle))
      · exact inv.outCell r q (by simpa [st', hr] using hle)
    frameCell := inv.frameCell
    k21Env := inv.k21Env
    histAllowed := fun j occ hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, rfl⟩
      · exact inv.histAllowed j occ h0
      · exact allowed_ringIdle r0
    histProdStore := fun r s q hst => by
      obtain ⟨i, hi⟩ := inv.histProdStore r s q hst
      exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
    histProdRmw := fun r s q hr => by
      obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
        fun p => hb_append (hhb p)⟩
    histWinnerRmw := fun r s q hw => by
      obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histPubSet := fun r s hp => by
      obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s hp
      exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histWaitIn := fun r k hk => by
      have hk0 : waitInDonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoWI k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk0
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histWaitRed := fun r k hk => by
      have hk0 : waitRedDonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoWR k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk0
      exact ⟨j, sI, dI, hxf,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    histK21 := fun r k hk => by
      have hk0 : k21DonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoK21 k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk0
      exact ⟨j, sI, dI, hxf,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    histXferInit := fun r h sI hxf => by
      obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
      refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
        hbFromRingPrefix_append hhb, fun k hk => ?_⟩
      obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
      exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
        fun p => hb_append (hhbK p)⟩
    histXferDeliv := fun r h sI dI hxf => by
      obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
      exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    uniqProdStore := fun j r s q hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · exact inv.uniqProdStore j r s q h0
      · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
    uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq2).1.symm | exact (seg_inj heq2).1 | exact (issued_inj heq2).1.symm | exact (issued_inj heq2).1)).elim
      · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq1).1.symm | exact (seg_inj heq1).1 | exact (issued_inj heq1).1.symm | exact (issued_inj heq1).1)).elim
    uniqK21 := fun j r k hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · have hle := inv.uniqK21 j r k h0
        by_cases hr : r = r0
        · subst hr; rw [hp0] at hle; simp [st']; omega
        · simpa [st', hr] using hle
      · obtain ⟨_, hr, _⟩ := seg_inj heq
        exact absurd (Set.mem_insert (inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) _)
          (by rw [hr]; simp)
    uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqK21Eq j1 j2 r k h1 h2
        · obtain ⟨_, hr, _⟩ := seg_inj heq2
          exact absurd (Set.mem_insert (inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) _)
            (by rw [hr]; simp)
      · obtain ⟨_, hr, _⟩ := seg_inj heq1
        exact absurd (Set.mem_insert (inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) _)
          (by rw [hr]; simp)
    uniqInit := fun j r h hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · exact inv.uniqInit j r h h0
      · cases heq
    uniqDeliv := fun j sI r h hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · exact inv.uniqDeliv j sI r h h0
      · cases heq
    uniqPubSet := fun j r s q hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · exact inv.uniqPubSet j r s q h0
      · cases heq
    uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
        · cases heq2
      · cases heq1
  }

/-- Shared preservation lemma for all 3 verbatim K21 segment phases (`k = 0, 1, 2` at `ph = 8, 14, 20`). -/
private theorem inv_step_ring_k21 {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 : Fin N} {k0 : Fin (N - 1)} {p0 p1 : Fin (6 * N - 2)} {mem0 : DistState}
    (hp0 : st.stR r0 = p0) (hp0Val : p0.val = waitRedDonePh k0)
    (hp1 : p1.val = p0.val + 1)
    (hnext : ((ringProg hN r0).next (.ringRunK21 k0) c.mem).cursor = ringPC hN r0 p1)
    (success : (ringK21Seg r0 k0).run c.mem = some mem0) :
    InvAt hN w vals init { st with stR := fun r => if r = r0 then p1 else st.stR r }
      { c with
        mem := mem0
        history := c.history ++ [.segment (ring r0) ((ringK21Seg r0 k0).reads c.mem)
          ((ringK21Seg r0 k0).writes c.mem)]
        pc := Function.update c.pc (ring r0) (((ringProg hN r0).next (.ringRunK21 k0) c.mem).cursor) } := by
  let s0 := segOf r0 ⟨k0.val + 1, by omega⟩
  let outRName := if k0.val + 2 = N then outReg else redReg s0
  have hwiPh : waitInDonePh (N := N) ⟨k0.val + 1, by omega⟩ ≤ p0.val := by
    simp only [waitInDonePh, waitRedDonePh] at hp0Val ⊢; split_ifs <;> omega
  have hpub : pubDone st r0 s0 := inv.ringWaitIn r0 ⟨k0.val + 1, by omega⟩ (by rw [hp0]; exact hwiPh)
  have hbothStored : ∀ q : Bool, prodStored st r0 s0 q := by
    obtain ⟨qw, hw, _⟩ := hpub
    have hws := inv.winnerSome r0 s0 qw hw
    intro q
    by_cases hq : q = qw
    · subst hq; simp [prodStored]; omega
    · have : q = !qw := by cases q <;> cases qw <;> simp_all
      subst this; simp [prodStored]; omega
  have hdeliv := inv.ringWaitRed r0 k0 (by rw [hp0, hp0Val])
  have hk21Lt : (st.stR r0).val < k21DonePh k0 := by
    rw [hp0, hp0Val]; simp [waitRedDonePh, k21DonePh]
  have hin0 : c.mem.cell (inAddr r0 s0 Bool.false) = .of .bf16 (some (vals r0 s0 Bool.false)) :=
    inv.inCell r0 s0 Bool.false (hbothStored Bool.false)
  have hin1 : c.mem.cell (inAddr r0 s0 Bool.true) = .of .bf16 (some (vals r0 s0 Bool.true)) :=
    inv.inCell r0 s0 Bool.true (hbothStored Bool.true)
  have hred0 : c.mem.cell (redAddr r0 s0 Bool.false) = .of .bf16 (some (partialSum vals s0 ⟨k0.val, by omega⟩ Bool.false)) :=
    inv.redCellDeliv r0 k0 Bool.false hdeliv hk21Lt
  have hred1 : c.mem.cell (redAddr r0 s0 Bool.true) = .of .bf16 (some (partialSum vals s0 ⟨k0.val, by omega⟩ Bool.true)) :=
    inv.redCellDeliv r0 k0 Bool.true hdeliv hk21Lt
  have hOutAddr : ∀ i : Nat, ViewName.address (ring r0) outRName i = ⟨.global r0.val, outRName, i⟩ := by
    intro i; dsimp only [outRName]; split_ifs
    · exact viewAddr_outReg r0 i
    · exact viewAddr_redReg r0 s0 i
  obtain ⟨σ', hrunK, hreadsK, hwritesK, ho0, ho1, hframeK, hpid0K, hnp1K, hN2K, hsameK⟩ :=
    K21.k21_run_two (ringCta r0) (inReg s0) (redReg s0) outRName
      (viewAddr_inReg r0 s0) (viewAddr_redReg r0 s0) hOutAddr c.mem
      (vals r0 s0 Bool.false) (vals r0 s0 Bool.true)
      (partialSum vals s0 ⟨k0.val, by omega⟩ Bool.false)
      (partialSum vals s0 ⟨k0.val, by omega⟩ Bool.true)
      (inv.k21Env.pidZero r0) (inv.k21Env.numPidOne r0) (inv.k21Env.nTwo r0)
      hin0 hin1 hred0 hred1
  change (K21.segment (ringCta r0) (inReg s0) (redReg s0) outRName 2).run c.mem = some mem0 at success
  rw [hrunK] at success; cases success
  have hReadsEq : (ringK21Seg r0 k0).reads c.mem =
      {inAddr r0 s0 Bool.false, inAddr r0 s0 Bool.true, redAddr r0 s0 Bool.false, redAddr r0 s0 Bool.true} := hreadsK
  have hWritesEq : (ringK21Seg r0 k0).writes c.mem =
      if k0.val + 2 = N then {outAddr r0 Bool.false, outAddr r0 Bool.true}
      else {redAddr r0 s0 Bool.false, redAddr r0 s0 Bool.true} := by
    change (K21.segment (ringCta r0) (inReg s0) (redReg s0) outRName 2).writes c.mem = _
    rw [hwritesK]; dsimp only [outRName]; split_ifs <;> rfl
  have hsumEq : ∀ q : Bool,
      vals r0 s0 q + partialSum vals s0 ⟨k0.val, by omega⟩ q =
        partialSum vals s0 ⟨k0.val + 1, by omega⟩ q := by
    intro q
    have hrk : r0 = rankOf s0 ⟨k0.val + 1, by omega⟩ := (rankOf_segOf r0 ⟨k0.val + 1, by omega⟩).symm
    conv_lhs => rw [hrk]
    exact partialSum_step vals s0 k0 q
  have hNotWr : ∀ p, p ≠ ⟨.global r0.val, outRName, 0⟩ → p ≠ ⟨.global r0.val, outRName, 1⟩ →
      mem0.cell p = c.mem.cell p := hframeK
  have hOutNotIn : ∀ (r s : Fin N) (q : Bool), inAddr r s q ≠ ⟨.global r0.val, outRName, 0⟩ ∧ inAddr r s q ≠ ⟨.global r0.val, outRName, 1⟩ := by
    intro r s q; dsimp only [outRName]; split_ifs
    · exact ⟨inAddr_ne_outAddr r s r0 q Bool.false, inAddr_ne_outAddr r s r0 q Bool.true⟩
    · exact ⟨inAddr_ne_redAddr r s r0 s0 q Bool.false, inAddr_ne_redAddr r s r0 s0 q Bool.true⟩
  have hOutNotCnt : ∀ (r s : Fin N), cntAddr r s ≠ ⟨.global r0.val, outRName, 0⟩ ∧ cntAddr r s ≠ ⟨.global r0.val, outRName, 1⟩ := by
    intro r s; dsimp only [outRName]; split_ifs
    · exact ⟨(outAddr_ne_cntAddr r0 r s Bool.false).symm, (outAddr_ne_cntAddr r0 r s Bool.true).symm⟩
    · exact ⟨(redAddr_ne_cntAddr r0 s0 r s Bool.false).symm, (redAddr_ne_cntAddr r0 s0 r s Bool.true).symm⟩
  have hOutNotInF : ∀ (r s : Fin N), inFlagAddr r s ≠ ⟨.global r0.val, outRName, 0⟩ ∧ inFlagAddr r s ≠ ⟨.global r0.val, outRName, 1⟩ := by
    intro r s; dsimp only [outRName]; split_ifs
    · exact ⟨(outAddr_ne_inFlagAddr r0 r s Bool.false).symm, (outAddr_ne_inFlagAddr r0 r s Bool.true).symm⟩
    · exact ⟨(redAddr_ne_inFlagAddr r0 s0 r s Bool.false).symm, (redAddr_ne_inFlagAddr r0 s0 r s Bool.true).symm⟩
  have hOutNotRedF : ∀ (r s : Fin N), redFlagAddr r s ≠ ⟨.global r0.val, outRName, 0⟩ ∧ redFlagAddr r s ≠ ⟨.global r0.val, outRName, 1⟩ := by
    intro r s; dsimp only [outRName]; split_ifs
    · exact ⟨(outAddr_ne_redFlagAddr r0 r s Bool.false).symm, (outAddr_ne_redFlagAddr r0 r s Bool.true).symm⟩
    · exact ⟨(redAddr_ne_redFlagAddr r0 s0 r s Bool.false).symm, (redAddr_ne_redFlagAddr r0 s0 r s Bool.true).symm⟩
  -- Build HB for the new K21 segment at `jNew = c.history.length`
  let hNew := c.history ++ [.segment (ring r0) ((ringK21Seg r0 k0).reads c.mem) ((ringK21Seg r0 k0).writes c.mem)]
  have hjNew : hNew[c.history.length]? =
      some (.segment (ring r0)
        {inAddr r0 s0 Bool.false, inAddr r0 s0 Bool.true, redAddr r0 s0 Bool.false, redAddr r0 s0 Bool.true}
        (if k0.val + 2 = N then {outAddr r0 Bool.false, outAddr r0 Bool.true}
         else {redAddr r0 s0 Bool.false, redAddr r0 s0 Bool.true})) := by
    simp [hNew, hReadsEq, hWritesEq]
  obtain ⟨jWI, hjWI, hhbWI⟩ := inv.histWaitIn r0 ⟨k0.val + 1, by omega⟩ (by rw [hp0]; exact hwiPh)
  have hjWILt : jWI < c.history.length := (List.getElem?_eq_some_iff.mp hjWI).1
  have hjWI' : hNew[jWI]? = some (.issued (ring r0) (waitInEmit r0 s0)) := by
    rw [List.getElem?_append_left hjWILt]; exact hjWI
  obtain ⟨jWR, sIdx0, dIdx0, hxf0, hd0, hjWR, hhbDelWR, hhbPreWR⟩ :=
    inv.histWaitRed r0 k0 (by rw [hp0, hp0Val])
  have hjWRLt : jWR < c.history.length := (List.getElem?_eq_some_iff.mp hjWR).1
  have hjWR' : hNew[jWR]? = some (.issued (ring r0) (waitRedEmit r0 s0)) := by
    rw [List.getElem?_append_left hjWRLt]; exact hjWR
  have hhbDelK21 : ∀ p : Addr, RingHB (launch hN w vals) hNew p dIdx0 c.history.length := fun p =>
    (hb_append (hhbDelWR p)).trans (hb_of_programOrder hjWR' hjNew hjWRLt rfl rfl)
  have hhbPrefix : HBFromRingPrefix hN w vals hNew s0 ⟨k0.val + 1, by omega⟩ c.history.length := by
    intro m hm
    dsimp only at hm
    rcases Nat.lt_or_eq_of_le hm with hlt | heq
    · exact hbFromBothProds_trans (hbFromBothProds_append (hhbPreWR m (by simp; omega)))
        (fun p => hb_of_programOrder hjWR' hjNew hjWRLt rfl rfl)
    · have hmEq : m = ⟨k0.val + 1, by omega⟩ := Fin.ext heq
      rw [hmEq, rankOf_segOf]
      exact hbFromBothProds_trans (hbFromBothProds_append hhbWI)
        (fun p => hb_of_programOrder hjWI' hjNew hjWILt rfl rfl)
  let st' : InvState N := { st with stR := fun r => if r = r0 then p1 else st.stR r }
  have hk21Eq : p1.val = k21DonePh k0 := by simp [waitRedDonePh, k21DonePh] at hp0Val hp1 ⊢; omega
  have hNoWI : ∀ k : Fin N, waitInDonePh k ≤ p1.val → waitInDonePh k ≤ p0.val := by
    intro k hk; simp only [waitInDonePh, waitRedDonePh] at hp0Val hp1 hk ⊢; split_ifs at hk ⊢ <;> omega
  have hNoWR : ∀ k : Fin (N - 1), waitRedDonePh k ≤ p1.val → waitRedDonePh k ≤ p0.val := by
    intro k hk; simp only [waitRedDonePh] at hp0Val hp1 hk ⊢; omega
  have hNoPut : ∀ h : Fin (N - 1), p0.val < putDonePh h ↔ p1.val < putDonePh h := by
    intro h; simp only [waitRedDonePh, putDonePh] at hp0Val hp1 ⊢; omega
  have hOtherK21 : ∀ k : Fin (N - 1), k ≠ k0 → (k21DonePh k ≤ p1.val → k21DonePh k ≤ p0.val) := by
    intro k hne hk
    have hvalNe : k.val ≠ k0.val := fun h => hne (Fin.ext h)
    simp only [waitRedDonePh, k21DonePh] at hp0Val hp1 hk ⊢; omega
  exact {
    pcProd := fun r s q => by
      simp [Function.update_of_ne (prod_ne_ring r s r0 q), inv.pcProd, st']
    pcRing := fun r => by
      by_cases hr : r = r0
      · subst hr; simp [Function.update_self, hnext, st']
      · simp [Function.update_of_ne (fun h => hr (ring_inj h)), inv.pcRing, st', hr]
    pcOther := fun a hP hR => by
      simp [Function.update_of_ne (hR r0), inv.pcOther a hP hR]
    winnerSome := inv.winnerSome
    winnerNone := inv.winnerNone
    ringWaitIn := fun r k hk => by
      by_cases hr : r = r0
      · subst hr; exact inv.ringWaitIn r k (by rw [hp0]; exact hNoWI k (by simpa [st'] using hk))
      · exact inv.ringWaitIn r k (by simpa [st', hr] using hk)
    ringWaitRed := fun r k hk => by
      by_cases hr : r = r0
      · subst hr; exact inv.ringWaitRed r k (by rw [hp0]; exact hNoWR k (by simpa [st'] using hk))
      · exact inv.ringWaitRed r k (by simpa [st', hr] using hk)
    xferNotStarted := fun r h => by
      by_cases hr : r = r0
      · subst hr; simpa [st', hp0, ← hNoPut h] using inv.xferNotStarted r h
      · simpa [st', hr] using inv.xferNotStarted r h
    pendingMem := inv.pendingMem
    pendingNodup := inv.pendingNodup
    inCell := fun r s q hst => by
      rw [hNotWr _ (hOutNotIn r s q).1 (hOutNotIn r s q).2]; exact inv.inCell r s q hst
    cntCell := fun r s => by
      rw [hNotWr _ (hOutNotCnt r s).1 (hOutNotCnt r s).2]; exact inv.cntCell r s
    inFlagCell := fun r s => by
      rw [hNotWr _ (hOutNotInF r s).1 (hOutNotInF r s).2]; exact inv.inFlagCell r s
    redFlagCell := fun r k => by
      dsimp only; rw [hNotWr _ (hOutNotRedF r _).1 (hOutNotRedF r _).2]; exact inv.redFlagCell r k
    redFlagZero0 := fun r => by
      rw [hNotWr _ (hOutNotRedF r _).1 (hOutNotRedF r _).2]; exact inv.redFlagZero0 r
    redCellDeliv := fun r k q hd hlt => by
      have hneAddr : redAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ ⟨.global r0.val, outRName, 0⟩ ∧
                     redAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ ⟨.global r0.val, outRName, 1⟩ := by
        dsimp only [outRName]; split_ifs with hk2
        · exact ⟨redAddr_ne_outAddr r _ r0 q Bool.false, redAddr_ne_outAddr r _ r0 q Bool.true⟩
        · constructor <;> intro heq
          · change redAddr r (segOf r ⟨k.val + 1, by omega⟩) q = redAddr r0 s0 Bool.false at heq
            obtain ⟨hrEq, hsEq, _⟩ := redAddr_inj heq; subst hrEq
            have hkEq : k = k0 := by
              have h1 := congrArg (stageOf r) hsEq
              rw [stageOf_segOf, stageOf_segOf] at h1
              exact Fin.ext (by have := congrArg Fin.val h1; simp at this; omega)
            subst hkEq; simp [st'] at hlt; omega
          · change redAddr r (segOf r ⟨k.val + 1, by omega⟩) q = redAddr r0 s0 Bool.true at heq
            obtain ⟨hrEq, hsEq, _⟩ := redAddr_inj heq; subst hrEq
            have hkEq : k = k0 := by
              have h1 := congrArg (stageOf r) hsEq
              rw [stageOf_segOf, stageOf_segOf] at h1
              exact Fin.ext (by have := congrArg Fin.val h1; simp at this; omega)
            subst hkEq; simp [st'] at hlt; omega
      rw [hNotWr _ hneAddr.1 hneAddr.2]
      by_cases hr : r = r0
      · subst hr; exact inv.redCellDeliv r k q hd (by rw [hp0]; simp [st'] at hlt; omega)
      · exact inv.redCellDeliv r k q hd (by simpa [st', hr] using hlt)
    redCellK21 := fun r k q hle => by
      by_cases hmatch : r = r0 ∧ k.val = k0.val
      · obtain ⟨rfl, hkEq⟩ := hmatch
        have hk2 : k0.val + 2 ≠ N := by have := k.isLt; omega
        have hsEq : segOf r ⟨k.val + 1, by omega⟩ = s0 := by
          dsimp only [s0]; congr 1; exact Fin.ext (by dsimp only; omega)
        rw [hsEq]
        cases q
        · have h0' : mem0.cell (redAddr r s0 Bool.false) = .of .bf16 (some (vals r s0 Bool.false + partialSum vals s0 ⟨k0.val, by omega⟩ Bool.false)) := by
            simpa [outRName, hk2, redAddr, colOff] using ho0
          rw [h0', hsumEq Bool.false]; congr 4; omega
        · have h1' : mem0.cell (redAddr r s0 Bool.true) = .of .bf16 (some (vals r s0 Bool.true + partialSum vals s0 ⟨k0.val, by omega⟩ Bool.true)) := by
            simpa [outRName, hk2, redAddr, colOff] using ho1
          rw [h1', hsumEq Bool.true]; congr 4; omega
      · have hneAddr : redAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ ⟨.global r0.val, outRName, 0⟩ ∧
                       redAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ ⟨.global r0.val, outRName, 1⟩ := by
          dsimp only [outRName]; split_ifs
          · exact ⟨redAddr_ne_outAddr r _ r0 q Bool.false, redAddr_ne_outAddr r _ r0 q Bool.true⟩
          · constructor
            · intro heq
              change redAddr r (segOf r ⟨k.val + 1, by omega⟩) q = redAddr r0 s0 Bool.false at heq
              obtain ⟨hrEq, hsEq, _⟩ := redAddr_inj heq; subst hrEq
              have h1 := congrArg (stageOf r) hsEq
              rw [stageOf_segOf, stageOf_segOf] at h1
              exact hmatch ⟨rfl, by have := congrArg Fin.val h1; simp at this; omega⟩
            · intro heq
              change redAddr r (segOf r ⟨k.val + 1, by omega⟩) q = redAddr r0 s0 Bool.true at heq
              obtain ⟨hrEq, hsEq, _⟩ := redAddr_inj heq; subst hrEq
              have h1 := congrArg (stageOf r) hsEq
              rw [stageOf_segOf, stageOf_segOf] at h1
              exact hmatch ⟨rfl, by have := congrArg Fin.val h1; simp at this; omega⟩
          -- replaced:
          /-
               have h1 := congrArg (stageOf r) hsEq
               rw [stageOf_segOf, stageOf_segOf] at h1
               exact hmatch ⟨rfl, by have := congrArg Fin.val h1; simp at this; omega⟩) -/
        rw [hNotWr _ hneAddr.1 hneAddr.2]
        by_cases hr : r = r0
        · subst hr
          have hkNe : (⟨k.val, by omega⟩ : Fin (N - 1)) ≠ k0 := fun heq => hmatch ⟨rfl, congrArg Fin.val heq⟩
          exact inv.redCellK21 r k q (by rw [hp0]; exact hOtherK21 _ hkNe (by simpa [st'] using hle))
        · exact inv.redCellK21 r k q (by simpa [st', hr] using hle)
    outCell := fun r q hle => by
      by_cases hmatch : r = r0 ∧ k0.val + 2 = N
      · obtain ⟨rfl, hk2⟩ := hmatch
        have hs3 : s0 = r := by
          have hkEq : (⟨k0.val + 1, by omega⟩ : Fin N) = ⟨N - 1, by omega⟩ := Fin.ext (by dsimp; omega)
          dsimp only [s0]; rw [hkEq, segOf_last hN]
        have hkLastEq : (⟨k0.val + 1, by omega⟩ : Fin N) = ⟨N - 1, by omega⟩ := Fin.ext (by dsimp; omega)
        cases q
        · have h0' : mem0.cell (outAddr r Bool.false) = .of .bf16 (some (vals r s0 Bool.false + partialSum vals s0 ⟨k0.val, by omega⟩ Bool.false)) := by
            simpa [outRName, hk2, outAddr, colOff] using ho0
          rw [h0', hsumEq Bool.false, hkLastEq, hs3]
        · have h1' : mem0.cell (outAddr r Bool.true) = .of .bf16 (some (vals r s0 Bool.true + partialSum vals s0 ⟨k0.val, by omega⟩ Bool.true)) := by
            simpa [outRName, hk2, outAddr, colOff] using ho1
          rw [h1', hsumEq Bool.true, hkLastEq, hs3]
      · have hneAddr : outAddr r q ≠ ⟨.global r0.val, outRName, 0⟩ ∧ outAddr r q ≠ ⟨.global r0.val, outRName, 1⟩ := by
          dsimp only [outRName]; split_ifs with hk2
          · have hrNe : r ≠ r0 := fun heq => hmatch ⟨heq, hk2⟩
            exact ⟨fun h => hrNe (outAddr_inj (show outAddr r q = outAddr r0 Bool.false from h)).1,
                   fun h => hrNe (outAddr_inj (show outAddr r q = outAddr r0 Bool.true from h)).1⟩
          · exact ⟨(redAddr_ne_outAddr r0 s0 r Bool.false q).symm, (redAddr_ne_outAddr r0 s0 r Bool.true q).symm⟩
        rw [hNotWr _ hneAddr.1 hneAddr.2]
        by_cases hr : r = r0
        · subst hr
          have hkNe : (⟨N - 2, by omega⟩ : Fin (N - 1)) ≠ k0 := fun heq => hmatch ⟨rfl, by have := congrArg Fin.val heq; dsimp at this; omega⟩
          exact inv.outCell r q (by rw [hp0]; exact hOtherK21 _ hkNe (by simpa [st'] using hle))
        · exact inv.outCell r q (by simpa [st', hr] using hle)
    frameCell := fun p hnw => by
      have hne0 : p ≠ ⟨.global r0.val, outRName, 0⟩ := by
        intro heq; dsimp only [outRName] at heq; split_ifs at heq
        · exact hnw (Or.inr (Or.inr (Or.inl ⟨r0, Bool.false, heq⟩)))
        · exact hnw (Or.inr (Or.inl ⟨r0, s0, Bool.false, heq⟩))
      have hne1 : p ≠ ⟨.global r0.val, outRName, 1⟩ := by
        intro heq; dsimp only [outRName] at heq; split_ifs at heq
        · exact hnw (Or.inr (Or.inr (Or.inl ⟨r0, Bool.true, heq⟩)))
        · exact hnw (Or.inr (Or.inl ⟨r0, s0, Bool.true, heq⟩))
      rw [hNotWr p hne0 hne1]; exact inv.frameCell p hnw
    k21Env := {
      pidZero := fun r => by
        by_cases hr : r = r0
        · subst hr; exact hpid0K
        · rw [← hsameK (ring r) (fun h => hr (ring_inj h))]; exact inv.k21Env.pidZero r
      numPidOne := fun r => by
        by_cases hr : r = r0
        · subst hr; exact hnp1K
        · rw [← hsameK (ring r) (fun h => hr (ring_inj h))]; exact inv.k21Env.numPidOne r
      nTwo := fun r => by
        by_cases hr : r = r0
        · subst hr; exact hN2K
        · rw [← hsameK (ring r) (fun h => hr (ring_inj h))]; exact inv.k21Env.nTwo r
    }
    histAllowed := fun j occ hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, rfl⟩
      · exact inv.histAllowed j occ h0
      · rw [hReadsEq, hWritesEq]
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, k0, rfl⟩)))))
    histProdStore := fun r s q hst => by
      obtain ⟨i, hi⟩ := inv.histProdStore r s q hst
      exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
    histProdRmw := fun r s q hr => by
      obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
        fun p => hb_append (hhb p)⟩
    histWinnerRmw := fun r s q hw => by
      obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histPubSet := fun r s hp => by
      obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s hp
      exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histWaitIn := fun r k hk => by
      have hk0 : waitInDonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoWI k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk0
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histWaitRed := fun r k hk => by
      have hk0 : waitRedDonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoWR k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk0
      exact ⟨j, sI, dI, hxf,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    histK21 := fun r k hk => by
      by_cases hmatch : r = r0 ∧ k = k0
      · obtain ⟨rfl, rfl⟩ := hmatch
        exact ⟨c.history.length, sIdx0, dIdx0, hxf0, hjNew, hhbDelK21, hhbPrefix⟩
      · have hk0 : k21DonePh k ≤ (st.stR r).val := by
          by_cases hr : r = r0
          · subst hr; rw [hp0]; exact hOtherK21 k (fun h => hmatch ⟨rfl, h⟩) (by simpa [st'] using hk)
          · simpa [st', hr] using hk
        obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk0
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    histXferInit := fun r h sI hxf => by
      obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
      refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
        hbFromRingPrefix_append hhb, fun k hk => ?_⟩
      obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
      exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
        fun p => hb_append (hhbK p)⟩
    histXferDeliv := fun r h sI dI hxf => by
      obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
      exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    uniqProdStore := fun j r s q hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · exact inv.uniqProdStore j r s q h0
      · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
    uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq2).1.symm | exact (seg_inj heq2).1 | exact (issued_inj heq2).1.symm | exact (issued_inj heq2).1)).elim
      · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq1).1.symm | exact (seg_inj heq1).1 | exact (issued_inj heq1).1.symm | exact (issued_inj heq1).1)).elim
    uniqK21 := fun j r k hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · have hle := inv.uniqK21 j r k h0
        by_cases hr : r = r0
        · subst hr; rw [hp0] at hle; simp [st']; omega
        · simpa [st', hr] using hle
      · rw [hReadsEq, hWritesEq] at heq
        obtain ⟨ha, hr, _⟩ := seg_inj heq
        have hrEq := ring_inj ha
        subst hrEq
        have hkEq : k = k0 := by
          have hmem : inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false ∈
              ({inAddr r s0 Bool.false, inAddr r s0 Bool.true,
                redAddr r s0 Bool.false, redAddr r s0 Bool.true} : Set Addr) := by
            rw [← hr]; simp
          rcases hmem with h1 | h2 | h3 | h4
          · have hsEq := (inAddr_inj h1).2.1
            have hst := congrArg (stageOf r) hsEq
            rw [stageOf_segOf, stageOf_segOf] at hst
            exact Fin.ext (by have := congrArg Fin.val hst; simp at this; omega)
          · exact absurd (inAddr_inj h2).2.2 (by decide)
          · exact (inAddr_ne_redAddr _ _ _ _ _ _ h3).elim
          · exact (inAddr_ne_redAddr _ _ _ _ _ _ h4).elim
        subst hkEq; simp [st', hk21Eq]
    uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
      have hfresh : ∀ (j : Nat), c.history[j]? =
          some (.segment (ring r0)
            {inAddr r0 s0 Bool.false, inAddr r0 s0 Bool.true, redAddr r0 s0 Bool.false, redAddr r0 s0 Bool.true}
            (if k0.val + 2 = N then {outAddr r0 Bool.false, outAddr r0 Bool.true}
             else {redAddr r0 s0 Bool.false, redAddr r0 s0 Bool.true})) → False := by
        intro j hj; have := inv.uniqK21 j r0 k0 hj; omega
      have hmatchK : ∀ (heq : Occurrence.segment (ring r)
          {inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
           inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true,
           redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
           redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}
          (if k.val + 2 = N then {outAddr r Bool.false, outAddr r Bool.true}
           else {redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
                 redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}) =
          Occurrence.segment (ring r0) ((ringK21Seg r0 k0).reads c.mem) ((ringK21Seg r0 k0).writes c.mem)),
          r = r0 ∧ k = k0 := by
        intro heq; rw [hReadsEq, hWritesEq] at heq
        obtain ⟨ha, hr, _⟩ := seg_inj heq
        have hrEq := ring_inj ha; subst hrEq
        have hmem : inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false ∈
            ({inAddr r s0 Bool.false, inAddr r s0 Bool.true,
              redAddr r s0 Bool.false, redAddr r s0 Bool.true} : Set Addr) := by
          rw [← hr]; simp
        rcases hmem with h1 | h2 | h3 | h4
        · have hst := congrArg (stageOf r) (inAddr_inj h1).2.1
          rw [stageOf_segOf, stageOf_segOf] at hst
          exact ⟨rfl, Fin.ext (by have := congrArg Fin.val hst; simp at this; omega)⟩
        · exact absurd (inAddr_inj h2).2.2 (by decide)
        · exact (inAddr_ne_redAddr _ _ _ _ _ _ h3).elim
        · exact (inAddr_ne_redAddr _ _ _ _ _ _ h4).elim
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨rfl, heq1⟩ <;>
      rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨rfl, heq2⟩
      · exact inv.uniqK21Eq j1 j2 r k h1 h2
      · obtain ⟨rfl, rfl⟩ := hmatchK heq2; exact (hfresh j1 h1).elim
      · obtain ⟨rfl, rfl⟩ := hmatchK heq1; exact (hfresh j2 h2).elim
      · rfl
    uniqInit := fun j r h hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · exact inv.uniqInit j r h h0
      · cases heq
    uniqDeliv := fun j sI r h hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · exact inv.uniqDeliv j sI r h h0
      · cases heq
    uniqPubSet := fun j r s q hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
      · exact inv.uniqPubSet j r s q h0
      · cases heq
    uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
        · cases heq2
      · cases heq1
  }

private theorem inv_step_ring_segment {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 : Fin N} {pc0 seg0 mem0}
    (atPC : c.pc (ring r0) = some (.ready pc0))
    (code : seg0 = ((launch hN w vals).program (ring r0)).segment pc0)
    (success : seg0.run c.mem = some mem0) :
    ∃ st', InvAt hN w vals init st' { c with
      mem := mem0
      history := c.history ++ [.segment (ring r0) (seg0.reads c.mem) (seg0.writes c.mem)]
      pc := Function.update c.pc (ring r0) (((launch hN w vals).program (ring r0)).next pc0 c.mem).cursor } := by
  have hpc := inv.pcRing r0
  rw [atPC] at hpc
  rw [launch_prog_ring] at code ⊢
  generalize hp0 : st.stR r0 = p0 at hpc
  have hp0Lt := p0.isLt
  by_cases h0 : p0.val = 0
  · have hpEq : p0 = ⟨0, by omega⟩ := Fin.ext h0
    rw [hpEq] at hp0 hpc; rw [ringPC_zero] at hpc; cases hpc
    simp [ringProg] at code; subst code; simp [idleSeg] at success; subst success
    exact ⟨_, inv_step_ring_idle inv hp0 (p1 := ⟨1, by omega⟩) rfl
      (by simp [ringProg, Next.cursor, ringPC_one])
      (fun k hk => by simp only [waitInDonePh] at hk ⊢; split_ifs at hk ⊢ <;> omega)
      (fun h => by simp only [putDonePh]; omega)
      (fun k hk => by simp only [waitRedDonePh] at hk ⊢; omega)
      (fun k hk => by simp only [k21DonePh] at hk ⊢; omega)⟩
  · by_cases h1 : p0.val = 1
    · have hpEq : p0 = ⟨1, by omega⟩ := Fin.ext h1; rw [hpEq] at hpc; rw [ringPC_one] at hpc; cases hpc
    · by_cases h2 : p0.val = 2
      · have hpEq : p0 = ⟨2, by omega⟩ := Fin.ext h2
        rw [hpEq] at hp0 hpc; rw [ringPC_two] at hpc; cases hpc
        simp [ringProg] at code; subst code; simp [idleSeg] at success; subst success
        exact ⟨_, inv_step_ring_idle inv hp0 (p1 := ⟨3, by omega⟩) rfl
          (by simp [ringProg, Next.cursor, ringPC_three])
          (fun k hk => by simp only [waitInDonePh] at hk ⊢; split_ifs at hk ⊢ <;> omega)
          (fun h => by simp only [putDonePh]; omega)
          (fun k hk => by simp only [waitRedDonePh] at hk ⊢; omega)
          (fun k hk => by simp only [k21DonePh] at hk ⊢; omega)⟩
      · by_cases h3 : p0.val = 3
        · have hpEq : p0 = ⟨3, by omega⟩ := Fin.ext h3; rw [hpEq] at hpc; rw [ringPC_three] at hpc; cases hpc
        · by_cases hdone : p0.val = 6 * N - 3
          · have hpEq : p0 = ⟨6 * N - 3, by omega⟩ := Fin.ext hdone; rw [hpEq] at hpc; rw [ringPC_done] at hpc; cases hpc
          · let k0 : Fin (N - 1) := ⟨(p0.val - 4) / 6, by omega⟩
            match hrem : (p0.val - 4) % 6 with
            | 0 =>
              have hpEq : p0 = ⟨6 * k0.val + 4, by omega⟩ := Fin.ext (by dsimp [k0]; omega)
              rw [hpEq] at hp0 hpc; rw [ringPC_stage_waitIn] at hpc; cases hpc
              simp [ringProg] at code; subst code; simp [idleSeg] at success; subst success
              have hne0 : (⟨k0.val + 1, by omega⟩ : Fin N).val ≠ 0 := by dsimp; omega
              have hsub : (⟨k0.val + 1 - 1, by omega⟩ : Fin (N - 1)) = k0 := Fin.ext rfl
              exact ⟨_, inv_step_ring_idle inv hp0 (p1 := ⟨6 * k0.val + 5, by omega⟩) rfl
                (by simp [ringProg, Next.cursor, hne0, hsub, ringPC_stage_waitIn_wait])
                (fun k hk => by simp only [waitInDonePh] at hk ⊢; split_ifs at hk ⊢ <;> omega)
                (fun h => by simp only [putDonePh]; omega)
                (fun k hk => by simp only [waitRedDonePh] at hk ⊢; omega)
                (fun k hk => by simp only [k21DonePh] at hk ⊢; omega)⟩
            | 1 =>
              have hpEq : p0 = ⟨6 * k0.val + 5, by omega⟩ := Fin.ext (by dsimp [k0]; omega)
              rw [hpEq] at hpc; rw [ringPC_stage_waitIn_wait] at hpc; cases hpc
            | 2 =>
              have hpEq : p0 = ⟨6 * k0.val + 6, by omega⟩ := Fin.ext (by dsimp [k0]; omega)
              rw [hpEq] at hp0 hpc; rw [ringPC_stage_waitRed] at hpc; cases hpc
              simp [ringProg] at code; subst code; simp [idleSeg] at success; subst success
              exact ⟨_, inv_step_ring_idle inv hp0 (p1 := ⟨6 * k0.val + 7, by omega⟩) rfl
                (by simp [ringProg, Next.cursor, ringPC_stage_waitRed_wait])
                (fun k hk => by simp only [waitInDonePh] at hk ⊢; split_ifs at hk ⊢ <;> omega)
                (fun h => by simp only [putDonePh]; omega)
                (fun k hk => by simp only [waitRedDonePh] at hk ⊢; omega)
                (fun k hk => by simp only [k21DonePh] at hk ⊢; omega)⟩
            | 3 =>
              have hpEq : p0 = ⟨6 * k0.val + 7, by omega⟩ := Fin.ext (by dsimp [k0]; omega)
              rw [hpEq] at hpc; rw [ringPC_stage_waitRed_wait] at hpc; cases hpc
            | 4 =>
              have hpEq : p0 = ⟨6 * k0.val + 8, by omega⟩ := Fin.ext (by dsimp [k0]; omega)
              rw [hpEq] at hp0 hpc; rw [ringPC_stage_k21] at hpc; cases hpc
              simp [ringProg] at code; subst code
              have hnextK21 : ((ringProg hN r0).next (.ringRunK21 k0) c.mem).cursor =
                  ringPC hN r0 ⟨6 * k0.val + 9, by omega⟩ := by
                by_cases hlt : k0.val + 2 < N
                · have hEqPut := ringPC_stage_put hN r0 ⟨k0.val, by omega⟩
                  simpa [ringProg, Next.cursor, hlt] using hEqPut.symm
                · have hLast : 6 * k0.val + 9 = 6 * N - 3 := by omega
                  have hFin : (⟨6 * k0.val + 9, by omega⟩ : Fin (6 * N - 2)) = ⟨6 * N - 3, by omega⟩ := Fin.ext hLast
                  rw [hFin, ringPC_done]
                  simp [ringProg, Next.cursor, hlt]
              exact ⟨_, inv_step_ring_k21 inv hp0 (k0 := k0) rfl (p1 := ⟨6 * k0.val + 9, by omega⟩) rfl
                hnextK21 success⟩
            | 5 =>
              have hlt2 : k0.val + 2 < N := by dsimp [k0]; omega
              have hpEq : p0 = ⟨6 * k0.val + 9, by omega⟩ := Fin.ext (by dsimp [k0]; omega)
              rw [hpEq] at hpc
              have hEqPut := ringPC_stage_put hN r0 ⟨k0.val, by omega⟩
              rw [hEqPut] at hpc; cases hpc
            | _ + 6 => omega

/-! ## Case 4: Ring consumer `step.fire` (`waitIn`, `put`, `waitRed`) -/

private theorem inv_step_ring_waitIn {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 : Fin N} {k0 : Fin N} {p0 p1 : Fin (6 * N - 2)} {kCont : List (Option MemCell) → PC N}
    {final0 : Machine} {vs0 : List (Option MemCell)}
    (hp0 : st.stR r0 = p0) (hp1 : p1.val = waitInDonePh k0) (hp01 : p0.val + 1 = p1.val)
    (hnext : ∀ v, some (.ready (kCont [v])) = ringPC hN r0 p1)
    (events : FireGroup (launch hN w vals) (ring r0) c.toMachine [waitInEmit r0 (segOf r0 k0)] final0 vs0) :
    InvAt hN w vals init { st with stR := fun r => if r = r0 then p1 else st.stR r }
      { final0 with pc := Function.update c.pc (ring r0) (some (.ready (kCont vs0))) } := by
  obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
  cases hfire with
  | wait _ _ _ _ _ old hread henabled =>
    have hfl := inv.inFlagCell r0 (segOf r0 k0)
    rw [Machine.count?, hfl] at hread
    change some (inFlagVal st r0 (segOf r0 k0)) = some old at hread
    cases hread
    simp only [Cmp.holds] at henabled
    have hpub : pubDone st r0 (segOf r0 k0) := inFlagVal_eq_one_iff.mp henabled
    obtain ⟨qSet, jSet, hjSet, hhbSet⟩ := inv.histPubSet r0 (segOf r0 k0) hpub
    let hNew := c.history ++ [.issued (ring r0) (waitInEmit r0 (segOf r0 k0))]
    have hjSetLt : jSet < c.history.length := (List.getElem?_eq_some_iff.mp hjSet).1
    have hjSet' : hNew[jSet]? = some (.issued (prod r0 (segOf r0 k0) qSet) (prodSetEmit r0 (segOf r0 k0) qSet)) := by
      rw [List.getElem?_append_left hjSetLt]; exact hjSet
    have hjNew : hNew[c.history.length]? = some (.issued (ring r0) (waitInEmit r0 (segOf r0 k0))) := by
      simp [hNew]
    have hhbWI : HBFromBothProds hN w vals hNew r0 (segOf r0 k0) c.history.length := by
      have hrf : ReadsFrom hNew jSet c.history.length (.word (inFlagAddr r0 (segOf r0 k0))) := by
        refine ⟨hjSetLt, ?_, by simp [Counter.IsBarrier]⟩
        intro k x h1 h2 hk
        rw [List.getElem?_append_left h2] at hk
        refine allowed_extendsRelease_inFlag (inv.histAllowed k x hk) (fun q' heq => ?_)
        subst heq
        have hEq := (inv.uniqPubSetEq jSet k r0 (segOf r0 k0) qSet q' hjSet hk).1
        omega
      exact hbFromBothProds_trans (hbFromBothProds_append hhbSet) (fun p => by
        have hsync : SyncEdge (launch hN w vals).reach p
            (prod r0 (segOf r0 k0) qSet, (prodSetEmit r0 (segOf r0 k0) qSet).event)
            (ring r0, (waitInEmit r0 (segOf r0 k0)).event) :=
          ⟨.word (inFlagAddr r0 (segOf r0 k0)), .atomic .gpu .release, .atomic .gpu .acquire,
            rfl, rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
        exact RingHB.rf hsync
          (by rw [hjSet']; rfl)
          (by rw [hjNew]; rfl)
          rfl hrf)
    have hOtherWI : ∀ k : Fin N, k ≠ k0 → (waitInDonePh k ≤ p1.val → waitInDonePh k ≤ p0.val) := by
      intro k hne hk
      have hvalNe : k.val ≠ k0.val := fun h => hne (Fin.ext h)
      simp only [waitInDonePh] at hp1 hp01 hk ⊢
      split_ifs at hp1 hk ⊢ <;> omega
    have hNoPut : ∀ h : Fin (N - 1), p0.val < putDonePh h ↔ p1.val < putDonePh h := by
      intro h; simp only [waitInDonePh, putDonePh] at hp1 hp01 ⊢; split_ifs at hp1 <;> omega
    have hNoWR : ∀ k : Fin (N - 1), waitRedDonePh k ≤ p1.val → waitRedDonePh k ≤ p0.val := by
      intro k hk; simp only [waitInDonePh, waitRedDonePh] at hp1 hp01 hk ⊢; split_ifs at hp1 <;> omega
    have hNoK21 : ∀ k : Fin (N - 1), k21DonePh k ≤ p1.val → k21DonePh k ≤ p0.val := by
      intro k hk; simp only [waitInDonePh, k21DonePh] at hp1 hp01 hk ⊢; split_ifs at hp1 <;> omega
    let st' : InvState N := { st with stR := fun r => if r = r0 then p1 else st.stR r }
    exact {
      pcProd := fun r s q => by simp [Function.update_of_ne (prod_ne_ring r s r0 q), inv.pcProd, st']
      pcRing := fun r => by
        by_cases hr : r = r0
        · subst hr; simp [Function.update_self, hnext, st']
        · simp [Function.update_of_ne (fun h => hr (ring_inj h)), inv.pcRing, st', hr]
      pcOther := fun a hP hR => by simp [Function.update_of_ne (hR r0), inv.pcOther a hP hR]
      winnerSome := inv.winnerSome
      winnerNone := inv.winnerNone
      ringWaitIn := fun r k hk => by
        by_cases hmatch : r = r0 ∧ k = k0
        · obtain ⟨rfl, rfl⟩ := hmatch; exact hpub
        · by_cases hr : r = r0
          · subst hr; exact inv.ringWaitIn r k (by rw [hp0]; exact hOtherWI k (fun h => hmatch ⟨rfl, h⟩) (by simpa [st'] using hk))
          · exact inv.ringWaitIn r k (by simpa [st', hr] using hk)
      ringWaitRed := fun r k hk => by
        by_cases hr : r = r0
        · subst hr; exact inv.ringWaitRed r k (by rw [hp0]; exact hNoWR k (by simpa [st'] using hk))
        · exact inv.ringWaitRed r k (by simpa [st', hr] using hk)
      xferNotStarted := fun r h => by
        by_cases hr : r = r0
        · subst hr; simpa [st', hp0, ← hNoPut h] using inv.xferNotStarted r h
        · simpa [st', hr] using inv.xferNotStarted r h
      pendingMem := inv.pendingMem
      pendingNodup := inv.pendingNodup
      inCell := inv.inCell
      cntCell := inv.cntCell
      inFlagCell := inv.inFlagCell
      redFlagCell := inv.redFlagCell
      redFlagZero0 := inv.redFlagZero0
      redCellDeliv := fun r k q hd hlt => by
        by_cases hr : r = r0
        · subst hr; exact inv.redCellDeliv r k q hd (by rw [hp0]; simp [st'] at hlt; omega)
        · exact inv.redCellDeliv r k q hd (by simpa [st', hr] using hlt)
      redCellK21 := fun r k q hle => by
        by_cases hr : r = r0
        · subst hr; exact inv.redCellK21 r k q (by rw [hp0]; exact hNoK21 ⟨k.val, by omega⟩ (by simpa [st'] using hle))
        · exact inv.redCellK21 r k q (by simpa [st', hr] using hle)
      outCell := fun r q hle => by
        by_cases hr : r = r0
        · subst hr; exact inv.outCell r q (by rw [hp0]; exact hNoK21 ⟨N - 2, by omega⟩ (by simpa [st'] using hle))
        · exact inv.outCell r q (by simpa [st', hr] using hle)
      frameCell := inv.frameCell
      k21Env := inv.k21Env
      histAllowed := fun j occ hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, rfl⟩
        · exact inv.histAllowed j occ h0
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, k0, rfl⟩))))))
      histProdStore := fun r s q hst => by
        obtain ⟨i, hi⟩ := inv.histProdStore r s q hst
        exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
      histProdRmw := fun r s q hr => by
        obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
          fun p => hb_append (hhb p)⟩
      histWinnerRmw := fun r s q hw => by
        obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
        exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histPubSet := fun r s hp => by
        obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s hp
        exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          hbFromBothProds_append hhb⟩
      histWaitIn := fun r k hk => by
        by_cases hmatch : r = r0 ∧ k = k0
        · obtain ⟨rfl, rfl⟩ := hmatch; exact ⟨c.history.length, hjNew, hhbWI⟩
        · have hk0 : waitInDonePh k ≤ (st.stR r).val := by
            by_cases hr : r = r0
            · subst hr; rw [hp0]; exact hOtherWI k (fun h => hmatch ⟨rfl, h⟩) (by simpa [st'] using hk)
            · simpa [st', hr] using hk
          obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk0
          exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
      histWaitRed := fun r k hk => by
        have hk0 : waitRedDonePh k ≤ (st.stR r).val := by
          by_cases hr : r = r0
          · subst hr; rw [hp0]; exact hNoWR k (by simpa [st'] using hk)
          · simpa [st', hr] using hk
        obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk0
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histK21 := fun r k hk => by
        have hk0 : k21DonePh k ≤ (st.stR r).val := by
          by_cases hr : r = r0
          · subst hr; rw [hp0]; exact hNoK21 k (by simpa [st'] using hk)
          · simpa [st', hr] using hk
        obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk0
        exact ⟨j, sI, dI, hxf,
          by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      histXferInit := fun r h sI hxf => by
        obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf
        refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
          hbFromRingPrefix_append hhb, fun k hk => ?_⟩
        obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
        exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
          fun p => hb_append (hhbK p)⟩
      histXferDeliv := fun r h sI dI hxf => by
        obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf
        exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
      uniqProdStore := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqProdStore j r s q h0
        · cases heq
      uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
          · cases heq2
        · cases heq1
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · have hle := inv.uniqK21 j r k h0
          by_cases hr : r = r0
          · subst hr; rw [hp0] at hle; simp [st']; omega
          · simpa [st', hr] using hle
        · cases heq
      uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqK21Eq j1 j2 r k h1 h2
          · cases heq2
        · cases heq1
      uniqInit := fun j r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqInit j r h h0
        · have := (issued_inj heq).2; simp [waitInEmit, putEmit] at this
      uniqDeliv := fun j sI r h hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqDeliv j sI r h h0
        · cases heq
      uniqPubSet := fun j r s q hj => by
        rcases getElem?_append_singleton hj with ⟨_, h0⟩ | ⟨_, heq⟩
        · exact inv.uniqPubSet j r s q h0
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
      uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
        rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
        · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
          · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
          · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq2).1.symm | exact (seg_inj heq2).1 | exact (issued_inj heq2).1.symm | exact (issued_inj heq2).1)).elim
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq1).1.symm | exact (seg_inj heq1).1 | exact (issued_inj heq1).1.symm | exact (issued_inj heq1).1)).elim
    }

private theorem inv_step_ring_put {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 : Fin N} {h0 : Fin (N - 1)} {p0 p1 : Fin (6 * N - 2)} {kCont : List (Option MemCell) → PC N}
    {final0 : Machine} {vs0 : List (Option MemCell)}
    (hp0 : st.stR r0 = p0) (hp1 : p1.val = putDonePh h0) (hp01 : p0.val + 1 = p1.val)
    (hnext : ∀ v, some (.ready (kCont [v])) = ringPC hN r0 p1)
    (events : FireGroup (launch hN w vals) (ring r0) c.toMachine [putEmit r0 h0] final0 vs0) :
    InvAt hN w vals init
      { st with
        stR := fun r => if r = r0 then p1 else st.stR r
        xfer := fun r h => if r = r0 ∧ h = h0 then .inFlight c.history.length else st.xfer r h }
      { final0 with pc := Function.update c.pc (ring r0) (some (.ready (kCont vs0))) } := by
  obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
  cases hfire
  have hns : st.xfer r0 h0 = .notStarted := (inv.xferNotStarted r0 h0).mp (by rw [hp0]; omega)
  let hNew := c.history ++ [.issued (ring r0) (putEmit r0 h0)]
  have hjNew : hNew[c.history.length]? = some (.issued (ring r0) (putEmit r0 h0)) := by simp [hNew]
  have hNewNotIn : (⟨ring r0, ringTransfer r0 h0, c.history.length, none⟩ : Outstanding) ∉ c.pending := by
    intro hmem
    obtain ⟨r', h', sI', hxf', heq⟩ := (inv.pendingMem _).mp hmem
    obtain ⟨ha, ht, _, _⟩ := outstanding_inj heq
    have hrEq := ring_inj ha; subst hrEq
    have hhEq := (ringTransfer_inj ht).2; subst hhEq
    rw [hns] at hxf'; cases hxf'
  -- HBFromRingPrefix for the new initiation
  have hhbInit : HBFromRingPrefix hN w vals hNew (segOf r0 ⟨h0.val, by omega⟩) ⟨h0.val, by omega⟩ c.history.length ∧
      (∀ (k : Fin (N - 2)), h0.val = k.val + 1 →
        let s := segOf r0 ⟨k.val + 1, by omega⟩
        ∃ jK : Nat,
          hNew[jK]? = some (.segment (ring r0) {inAddr r0 s Bool.false, inAddr r0 s Bool.true,
            redAddr r0 s Bool.false, redAddr r0 s Bool.true}
            {redAddr r0 s Bool.false, redAddr r0 s Bool.true}) ∧
          ∀ p : Addr, RingHB (launch hN w vals) hNew p jK c.history.length) := by
    by_cases h0z : h0.val = 0
    · have h0Eq : (⟨h0.val, by omega⟩ : Fin N) = ⟨0, by omega⟩ := Fin.ext h0z
      obtain ⟨jWI, hjWI, hhbWI⟩ := inv.histWaitIn r0 ⟨0, by omega⟩
        (by rw [hp0]; simp only [putDonePh, waitInDonePh, h0z, ↓reduceIte] at hp1 ⊢; omega)
      have hjWILt : jWI < c.history.length := (List.getElem?_eq_some_iff.mp hjWI).1
      have hjWI' : hNew[jWI]? = some (.issued (ring r0) (waitInEmit r0 (segOf r0 ⟨0, by omega⟩))) := by
        rw [List.getElem?_append_left hjWILt]; exact hjWI
      refine ⟨fun m hm => ?_, fun k hk => by omega⟩
      have hm0 : m = ⟨0, by omega⟩ := Fin.ext (by change m.val ≤ h0.val at hm; change m.val = 0; omega)
      rw [hm0, h0Eq, rankOf_segOf]
      exact hbFromBothProds_trans (hbFromBothProds_append hhbWI)
        (fun p => hb_of_programOrder hjWI' hjNew hjWILt rfl rfl)
    · let kPrev : Fin (N - 1) := ⟨h0.val - 1, by omega⟩
      have hkPrevNotLast : kPrev.val + 2 ≠ N := by dsimp [kPrev]; omega
      have hsegEq : (⟨kPrev.val + 1, by omega⟩ : Fin N) = ⟨h0.val, by omega⟩ :=
        Fin.ext (by dsimp [kPrev]; omega)
      obtain ⟨jK, sI, dI, _, hjK, _, hhbK⟩ := inv.histK21 r0 kPrev
        (by rw [hp0]; simp only [putDonePh, k21DonePh, kPrev] at hp1 ⊢; omega)
      have hjKLt : jK < c.history.length := (List.getElem?_eq_some_iff.mp hjK).1
      have hjK' : hNew[jK]? = some (.segment (ring r0)
          {inAddr r0 (segOf r0 ⟨h0.val, by omega⟩) Bool.false, inAddr r0 (segOf r0 ⟨h0.val, by omega⟩) Bool.true,
           redAddr r0 (segOf r0 ⟨h0.val, by omega⟩) Bool.false, redAddr r0 (segOf r0 ⟨h0.val, by omega⟩) Bool.true}
          {redAddr r0 (segOf r0 ⟨h0.val, by omega⟩) Bool.false, redAddr r0 (segOf r0 ⟨h0.val, by omega⟩) Bool.true}) := by
        rw [List.getElem?_append_left hjKLt]
        simpa [hkPrevNotLast, hsegEq] using hjK
      have hhbK' : HBFromRingPrefix hN w vals c.history (segOf r0 ⟨h0.val, by omega⟩) ⟨h0.val, by omega⟩ jK := by
        simpa [hsegEq] using hhbK
      refine ⟨hbFromRingPrefix_trans (hbFromRingPrefix_append hhbK')
        (fun p => hb_of_programOrder hjK' hjNew hjKLt rfl rfl), fun k hk => ?_⟩
      have hkEq : (⟨k.val + 1, by omega⟩ : Fin N) = ⟨h0.val, by omega⟩ := Fin.ext (by dsimp; omega)
      exact ⟨jK, by simpa [hkEq] using hjK', fun p => hb_of_programOrder hjK' hjNew hjKLt rfl rfl⟩
  have hNoWI : ∀ k : Fin N, waitInDonePh k ≤ p1.val → waitInDonePh k ≤ p0.val := by
    intro k hk; simp only [putDonePh, waitInDonePh] at hp1 hp01 hk ⊢; split_ifs at hk ⊢ <;> omega
  have hNoWR : ∀ k : Fin (N - 1), waitRedDonePh k ≤ p1.val → waitRedDonePh k ≤ p0.val := by
    intro k hk; simp only [putDonePh, waitRedDonePh] at hp1 hp01 hk ⊢; omega
  have hNoK21 : ∀ k : Fin (N - 1), k21DonePh k ≤ p1.val → k21DonePh k ≤ p0.val := by
    intro k hk; simp only [putDonePh, k21DonePh] at hp1 hp01 hk ⊢; omega
  have hOtherPut : ∀ h : Fin (N - 1), h ≠ h0 → (p0.val < putDonePh h ↔ p1.val < putDonePh h) := by
    intro h hne
    have hvalNe : h.val ≠ h0.val := fun heq => hne (Fin.ext heq)
    simp only [putDonePh] at hp1 hp01 ⊢; omega
  let st' : InvState N := { st with
    stR := fun r => if r = r0 then p1 else st.stR r
    xfer := fun r h => if r = r0 ∧ h = h0 then .inFlight c.history.length else st.xfer r h }
  exact {
    pcProd := fun r s q => by simp [Function.update_of_ne (prod_ne_ring r s r0 q), inv.pcProd, st']
    pcRing := fun r => by
      by_cases hr : r = r0
      · subst hr; simp [Function.update_self, hnext, st']
      · simp [Function.update_of_ne (fun h => hr (ring_inj h)), inv.pcRing, st', hr]
    pcOther := fun a hP hR => by simp [Function.update_of_ne (hR r0), inv.pcOther a hP hR]
    winnerSome := inv.winnerSome
    winnerNone := inv.winnerNone
    ringWaitIn := fun r k hk => by
      by_cases hr : r = r0
      · subst hr; exact inv.ringWaitIn r k (by rw [hp0]; exact hNoWI k (by simpa [st'] using hk))
      · exact inv.ringWaitIn r k (by simpa [st', hr] using hk)
    ringWaitRed := fun r k hk => by
      have hk0 : waitRedDonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoWR k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨sI, dI, hxf⟩ := inv.ringWaitRed r k hk0
      have hne : ¬ (fromRank r = r0 ∧ k = h0) := by
        rintro ⟨heq1, rfl⟩; rw [heq1, hns] at hxf; cases hxf
      exact ⟨sI, dI, by simpa [st', hne] using hxf⟩
    xferNotStarted := fun r h => by
      by_cases hm : r = r0 ∧ h = h0
      · obtain ⟨rfl, rfl⟩ := hm; simp [st', hp1]
      · by_cases hr : r = r0
        · subst hr
          have hhNe : h ≠ h0 := fun e => hm ⟨rfl, e⟩
          have orig := inv.xferNotStarted r h
          rw [hp0, hOtherPut h hhNe] at orig
          simpa [st', if_neg hhNe] using orig
        · simpa [st', hr, hm] using inv.xferNotStarted r h
    pendingMem := fun o => by
      simp only [List.mem_cons, inv.pendingMem, st', ringTransfer]
      constructor
      · rintro (rfl | ⟨r, h, sI, hxf, rfl⟩)
        · exact ⟨r0, h0, c.history.length, by simp, rfl⟩
        · have hne : ¬ (r = r0 ∧ h = h0) := by rintro ⟨rfl, rfl⟩; rw [hns] at hxf; cases hxf
          exact ⟨r, h, sI, by simp [hne, hxf], rfl⟩
      · rintro ⟨r, h, sI, hxf, rfl⟩
        by_cases hm : r = r0 ∧ h = h0
        · obtain ⟨rfl, rfl⟩ := hm; simp only [and_self, ↓reduceIte, XferStage.inFlight.injEq] at hxf
          subst hxf; exact Or.inl rfl
        · simp only [hm, ↓reduceIte] at hxf; exact Or.inr ⟨r, h, sI, hxf, rfl⟩
    pendingNodup := List.nodup_cons.mpr ⟨hNewNotIn, inv.pendingNodup⟩
    inCell := inv.inCell
    cntCell := inv.cntCell
    inFlagCell := inv.inFlagCell
    redFlagCell := fun r k => by
      by_cases hm : fromRank r = r0 ∧ k = h0
      · obtain ⟨h1, rfl⟩ := hm
        have hrf := inv.redFlagCell r k
        rw [h1, hns] at hrf
        simpa [st', h1] using hrf
      · simpa [st', hm] using inv.redFlagCell r k
    redFlagZero0 := inv.redFlagZero0
    redCellDeliv := fun r k q hd hlt => by
      obtain ⟨sI, dI, hxf⟩ := hd
      have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, rfl⟩; simp [st', h1] at hxf
      have hd0 : ∃ sI dI, st.xfer (fromRank r) k = .delivered sI dI := ⟨sI, dI, by simpa [st', hne] using hxf⟩
      by_cases hr : r = r0
      · subst hr; exact inv.redCellDeliv r k q hd0 (by rw [hp0]; simp [st'] at hlt; omega)
      · exact inv.redCellDeliv r k q hd0 (by simpa [st', hr] using hlt)
    redCellK21 := fun r k q hle => by
      by_cases hr : r = r0
      · subst hr; exact inv.redCellK21 r k q (by rw [hp0]; exact hNoK21 ⟨k.val, by omega⟩ (by simpa [st'] using hle))
      · exact inv.redCellK21 r k q (by simpa [st', hr] using hle)
    outCell := fun r q hle => by
      by_cases hr : r = r0
      · subst hr; exact inv.outCell r q (by rw [hp0]; exact hNoK21 ⟨N - 2, by omega⟩ (by simpa [st'] using hle))
      · exact inv.outCell r q (by simpa [st', hr] using hle)
    frameCell := inv.frameCell
    k21Env := inv.k21Env
    histAllowed := fun j occ hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0'⟩ | ⟨_, rfl⟩
      · exact inv.histAllowed j occ h0'
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, h0, rfl⟩))))))))
    histProdStore := fun r s q hst => by
      obtain ⟨i, hi⟩ := inv.histProdStore r s q hst
      exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
    histProdRmw := fun r s q hr => by
      obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
        fun p => hb_append (hhb p)⟩
    histWinnerRmw := fun r s q hw => by
      obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histPubSet := fun r s hp => by
      obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s hp
      exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histWaitIn := fun r k hk => by
      have hk0 : waitInDonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoWI k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk0
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histWaitRed := fun r k hk => by
      have hk0 : waitRedDonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoWR k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨j, sI, dI, hxf, hd, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk0
      have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, rfl⟩; rw [h1, hns] at hxf; cases hxf
      exact ⟨j, sI, dI, by simpa [st', hne] using hxf,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    histK21 := fun r k hk => by
      have hk0 : k21DonePh k ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; rw [hp0]; exact hNoK21 k (by simpa [st'] using hk)
        · simpa [st', hr] using hk
      obtain ⟨j, sI, dI, hxf, hj, hhb1, hhb2⟩ := inv.histK21 r k hk0
      have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, rfl⟩; rw [h1, hns] at hxf; cases hxf
      exact ⟨j, sI, dI, by simpa [st', hne] using hxf,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    histXferInit := fun r h sI hxf => by
      by_cases hm : r = r0 ∧ h = h0
      · obtain ⟨rfl, rfl⟩ := hm
        rcases hxf with h1 | ⟨_, h2⟩
        · simp only [st', and_self, ↓reduceIte, XferStage.inFlight.injEq] at h1; subst h1
          exact ⟨hjNew, hhbInit.1, hhbInit.2⟩
        · simp [st'] at h2
      · obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI (by simpa [st', hm] using hxf)
        refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
          hbFromRingPrefix_append hhb, fun k hk => ?_⟩
        obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
        exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
          fun p => hb_append (hhbK p)⟩
    histXferDeliv := fun r h sI dI hxf => by
      have hne : ¬ (r = r0 ∧ h = h0) := by rintro ⟨rfl, rfl⟩; simp [st'] at hxf
      obtain ⟨hd, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI (by simpa [st', hne] using hxf)
      exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    uniqProdStore := fun j r s q hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
      · exact inv.uniqProdStore j r s q h'
      · cases heq
    uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
        · cases heq2
      · cases heq1
    uniqK21 := fun j r k hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
      · have hle := inv.uniqK21 j r k h'
        by_cases hr : r = r0
        · subst hr; rw [hp0] at hle; simp [st']; omega
        · simpa [st', hr] using hle
      · cases heq
    uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqK21Eq j1 j2 r k h1 h2
        · cases heq2
      · cases heq1
    uniqInit := fun j r h hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨rfl, heq⟩
      · have hor := inv.uniqInit j r h h'
        have hne : ¬ (r = r0 ∧ h = h0) := by
          rintro ⟨rfl, rfl⟩; rcases hor with h1 | ⟨_, h2⟩ <;> rw [hns] at * <;> cases ‹_›
        simpa [st', hne] using hor
      · obtain ⟨ha, he⟩ := issued_inj heq
        have hrEq := ring_inj ha; subst hrEq
        have ht : ringTransfer r h = ringTransfer r h0 := by
          have := congrArg Emission.event he; simpa [putEmit] using this
        have hhEq := (ringTransfer_inj ht).2; subst hhEq
        exact Or.inl (by simp [st'])
    uniqDeliv := fun j sI r h hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
      · have hd := inv.uniqDeliv j sI r h h'
        have hne : ¬ (r = r0 ∧ h = h0) := by rintro ⟨rfl, rfl⟩; rw [hns] at hd; cases hd
        simpa [st', hne] using hd
      · cases heq
    uniqPubSet := fun j r s q hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
      · exact inv.uniqPubSet j r s q h'
      · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
    uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
        · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq2).1.symm | exact (seg_inj heq2).1 | exact (issued_inj heq2).1.symm | exact (issued_inj heq2).1)).elim
      · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq1).1.symm | exact (seg_inj heq1).1 | exact (issued_inj heq1).1.symm | exact (issued_inj heq1).1)).elim
  }

private theorem inv_step_ring_waitRed {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 : Fin N} {k0 : Fin (N - 1)} {p0 p1 : Fin (6 * N - 2)} {kCont : List (Option MemCell) → PC N}
    {final0 : Machine} {vs0 : List (Option MemCell)}
    (hp0 : st.stR r0 = p0) (hp1 : p1.val = waitRedDonePh k0) (hp01 : p0.val + 1 = p1.val)
    (hnext : ∀ v, some (.ready (kCont [v])) = ringPC hN r0 p1)
    (events : FireGroup (launch hN w vals) (ring r0) c.toMachine
      [waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩)] final0 vs0) :
    InvAt hN w vals init { st with stR := fun r => if r = r0 then p1 else st.stR r }
      { final0 with pc := Function.update c.pc (ring r0) (some (.ready (kCont vs0))) } := by
  obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
  cases hfire with
  | wait _ _ _ _ _ old hread henabled =>
    have hrfCell := inv.redFlagCell r0 k0
    rw [Machine.count?, hrfCell] at hread
    change some (match st.xfer (fromRank r0) k0 with | .delivered _ _ => 1 | _ => 0) = some old at hread
    cases hread
    simp only [Cmp.holds] at henabled
    cases hxf : st.xfer (fromRank r0) k0 with
    | notStarted => simp [hxf] at henabled
    | inFlight _ => simp [hxf] at henabled
    | delivered sIdx dIdx =>
      obtain ⟨hd, _, hhbDel⟩ := inv.histXferDeliv (fromRank r0) k0 sIdx dIdx hxf
      let hNew := c.history ++ [.issued (ring r0) (waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩))]
      have hdLt : dIdx < c.history.length := (List.getElem?_eq_some_iff.mp hd).1
      have hd' : hNew[dIdx]? = some (.delivered (ring (fromRank r0)) (ringTransfer (fromRank r0) k0) sIdx) := by
        rw [List.getElem?_append_left hdLt]; exact hd
      have hjNew : hNew[c.history.length]? =
          some (.issued (ring r0) (waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩))) := by simp [hNew]
      have hhbDelWR : ∀ p : Addr, RingHB (launch hN w vals) hNew p dIdx c.history.length := by
        intro p
        have hsync : SyncEdge (launch hN w vals).reach p
            (ring (fromRank r0), Event.complete (ringTransfer (fromRank r0) k0))
            (ring r0, (waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩)).event) := by
          refine ⟨.word (redFlagAddr r0 (segOf r0 ⟨k0.val + 1, by omega⟩)),
            .shmem .release, .shmem .acquire, ?_, rfl, ⟨rfl, rfl, Or.inl rfl⟩⟩
          simp [Event.releaseOf?, ringTransfer, toRank_fromRank, segOf_fromRank]
        have hrf : ReadsFrom hNew dIdx c.history.length
            (.word (redFlagAddr r0 (segOf r0 ⟨k0.val + 1, by omega⟩))) := by
          refine ⟨hdLt, ?_, by simp [Counter.IsBarrier]⟩
          intro k x h1 h2 hk
          rw [List.getElem?_append_left h2] at hk
          refine allowed_extendsRelease_redFlag (inv.histAllowed k x hk) (fun sI' heq => ?_)
          subst heq
          have hEq := inv.uniqDeliv k sI' (fromRank r0) k0 hk
          rw [hxf] at hEq; cases hEq; omega
        exact RingHB.rf hsync
          (by rw [hd']; rfl)
          (by rw [hjNew]; rfl)
          (by simp only [Event.releaseOf?, ringTransfer, toRank_fromRank, segOf_fromRank]; rfl)
          hrf
      have hhbPre : HBFromRingPrefix hN w vals hNew (segOf r0 ⟨k0.val + 1, by omega⟩) ⟨k0.val, by omega⟩ c.history.length := by
        rw [← segOf_fromRank r0 k0]
        exact hbFromRingPrefix_trans (hbFromRingPrefix_append hhbDel) hhbDelWR
      have hNoWI : ∀ k : Fin N, waitInDonePh k ≤ p1.val → waitInDonePh k ≤ p0.val := by
        intro k hk; simp only [waitRedDonePh, waitInDonePh] at hp1 hp01 hk ⊢; split_ifs at hk ⊢ <;> omega
      have hNoPut : ∀ h : Fin (N - 1), p0.val < putDonePh h ↔ p1.val < putDonePh h := by
        intro h; simp only [waitRedDonePh, putDonePh] at hp1 hp01 ⊢; omega
      have hOtherWR : ∀ k : Fin (N - 1), k ≠ k0 → (waitRedDonePh k ≤ p1.val → waitRedDonePh k ≤ p0.val) := by
        intro k hne hk
        have hvalNe : k.val ≠ k0.val := fun h => hne (Fin.ext h)
        simp only [waitRedDonePh] at hp1 hp01 hk ⊢; omega
      have hNoK21 : ∀ k : Fin (N - 1), k21DonePh k ≤ p1.val → k21DonePh k ≤ p0.val := by
        intro k hk; simp only [waitRedDonePh, k21DonePh] at hp1 hp01 hk ⊢; omega
      let st' : InvState N := { st with stR := fun r => if r = r0 then p1 else st.stR r }
      exact {
        pcProd := fun r s q => by simp [Function.update_of_ne (prod_ne_ring r s r0 q), inv.pcProd, st']
        pcRing := fun r => by
          by_cases hr : r = r0
          · subst hr; simp [Function.update_self, hnext, st']
          · simp [Function.update_of_ne (fun h => hr (ring_inj h)), inv.pcRing, st', hr]
        pcOther := fun a hP hR => by simp [Function.update_of_ne (hR r0), inv.pcOther a hP hR]
        winnerSome := inv.winnerSome
        winnerNone := inv.winnerNone
        ringWaitIn := fun r k hk => by
          by_cases hr : r = r0
          · subst hr; exact inv.ringWaitIn r k (by rw [hp0]; exact hNoWI k (by simpa [st'] using hk))
          · exact inv.ringWaitIn r k (by simpa [st', hr] using hk)
        ringWaitRed := fun r k hk => by
          by_cases hm : r = r0 ∧ k = k0
          · obtain ⟨rfl, rfl⟩ := hm; exact ⟨sIdx, dIdx, hxf⟩
          · by_cases hr : r = r0
            · subst hr; exact inv.ringWaitRed r k (by rw [hp0]; exact hOtherWR k (fun e => hm ⟨rfl, e⟩) (by simpa [st'] using hk))
            · exact inv.ringWaitRed r k (by simpa [st', hr] using hk)
        xferNotStarted := fun r h => by
          by_cases hr : r = r0
          · subst hr; simpa [st', hp0, ← hNoPut h] using inv.xferNotStarted r h
          · simpa [st', hr] using inv.xferNotStarted r h
        pendingMem := inv.pendingMem
        pendingNodup := inv.pendingNodup
        inCell := inv.inCell
        cntCell := inv.cntCell
        inFlagCell := inv.inFlagCell
        redFlagCell := inv.redFlagCell
        redFlagZero0 := inv.redFlagZero0
        redCellDeliv := fun r k q hd0 hlt => by
          by_cases hr : r = r0
          · subst hr; exact inv.redCellDeliv r k q hd0 (by rw [hp0]; simp [st'] at hlt; omega)
          · exact inv.redCellDeliv r k q hd0 (by simpa [st', hr] using hlt)
        redCellK21 := fun r k q hle => by
          by_cases hr : r = r0
          · subst hr; exact inv.redCellK21 r k q (by rw [hp0]; exact hNoK21 ⟨k.val, by omega⟩ (by simpa [st'] using hle))
          · exact inv.redCellK21 r k q (by simpa [st', hr] using hle)
        outCell := fun r q hle => by
          by_cases hr : r = r0
          · subst hr; exact inv.outCell r q (by rw [hp0]; exact hNoK21 ⟨N - 2, by omega⟩ (by simpa [st'] using hle))
          · exact inv.outCell r q (by simpa [st', hr] using hle)
        frameCell := inv.frameCell
        k21Env := inv.k21Env
        histAllowed := fun j occ hj => by
          rcases getElem?_append_singleton hj with ⟨_, h0'⟩ | ⟨_, rfl⟩
          · exact inv.histAllowed j occ h0'
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, k0, rfl⟩)))))))
        histProdStore := fun r s q hst => by
          obtain ⟨i, hi⟩ := inv.histProdStore r s q hst
          exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
        histProdRmw := fun r s q hr => by
          obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr
          exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
            fun p => hb_append (hhb p)⟩
        histWinnerRmw := fun r s q hw => by
          obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
          exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
        histPubSet := fun r s hp => by
          obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s hp
          exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
        histWaitIn := fun r k hk => by
          have hk0 : waitInDonePh k ≤ (st.stR r).val := by
            by_cases hr : r = r0
            · subst hr; rw [hp0]; exact hNoWI k (by simpa [st'] using hk)
            · simpa [st', hr] using hk
          obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk0
          exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            hbFromBothProds_append hhb⟩
        histWaitRed := fun r k hk => by
          by_cases hm : r = r0 ∧ k = k0
          · obtain ⟨rfl, rfl⟩ := hm
            exact ⟨c.history.length, sIdx, dIdx, hxf, hd', hjNew, hhbDelWR, hhbPre⟩
          · have hk0 : waitRedDonePh k ≤ (st.stR r).val := by
              by_cases hr : r = r0
              · subst hr; rw [hp0]; exact hOtherWR k (fun e => hm ⟨rfl, e⟩) (by simpa [st'] using hk)
              · simpa [st', hr] using hk
            obtain ⟨j, sI, dI, hxf', hd0, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk0
            exact ⟨j, sI, dI, hxf',
              by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd0).1]; exact hd0,
              by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
              fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        histK21 := fun r k hk => by
          have hk0 : k21DonePh k ≤ (st.stR r).val := by
            by_cases hr : r = r0
            · subst hr; rw [hp0]; exact hNoK21 k (by simpa [st'] using hk)
            · simpa [st', hr] using hk
          obtain ⟨j, sI, dI, hxf', hj, hhb1, hhb2⟩ := inv.histK21 r k hk0
          exact ⟨j, sI, dI, hxf',
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
            fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        histXferInit := fun r h sI hxf' => by
          obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxf'
          refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
            hbFromRingPrefix_append hhb, fun k hk => ?_⟩
          obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
          exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
            fun p => hb_append (hhbK p)⟩
        histXferDeliv := fun r h sI dI hxf' => by
          obtain ⟨hd0, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI hxf'
          exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd0).1]; exact hd0,
            fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
        uniqProdStore := fun j r s q hj => by
          rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
          · exact inv.uniqProdStore j r s q h'
          · cases heq
        uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
            · cases heq2
          · cases heq1
        uniqK21 := fun j r k hj => by
          rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
          · have hle := inv.uniqK21 j r k h'
            by_cases hr : r = r0
            · subst hr; rw [hp0] at hle; simp [st']; omega
            · simpa [st', hr] using hle
          · cases heq
        uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqK21Eq j1 j2 r k h1 h2
            · cases heq2
          · cases heq1
        uniqInit := fun j r h hj => by
          rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
          · exact inv.uniqInit j r h h'
          · have := (issued_inj heq).2; simp [waitRedEmit, putEmit] at this
        uniqDeliv := fun j sI r h hj => by
          rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
          · exact inv.uniqDeliv j sI r h h'
          · cases heq
        uniqPubSet := fun j r s q hj => by
          rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
          · exact inv.uniqPubSet j r s q h'
          · exact (prod_ne_ring _ _ _ _ (by first | exact (seg_inj heq).1.symm | exact (seg_inj heq).1 | exact (issued_inj heq).1.symm | exact (issued_inj heq).1)).elim
        uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
          rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
          · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
            · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
            · exact (prod_ne_ring _ _ _ _ (issued_inj heq2).1).elim
          · exact (prod_ne_ring _ _ _ _ (issued_inj heq1).1).elim
      }

private theorem inv_step_ring_fire {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {r0 : Fin N} {h0 t0 k0 final0 vs0}
    (atPC : c.pc (ring r0) = some (.waiting h0 t0 k0))
    (events : FireGroup (launch hN w vals) (ring r0) c.toMachine (h0 :: t0) final0 vs0) :
    ∃ st', InvAt hN w vals init st' { final0 with
      pc := Function.update c.pc (ring r0) (some (.ready (k0 vs0))) } := by
  have hpc := inv.pcRing r0
  rw [atPC] at hpc
  generalize hp0 : st.stR r0 = p0 at hpc
  have hp0Lt := p0.isLt
  by_cases h0z : p0.val = 0
  · have hpEq : p0 = ⟨0, by omega⟩ := Fin.ext h0z; rw [hpEq] at hpc; rw [ringPC_zero] at hpc; cases hpc
  · by_cases h1 : p0.val = 1
    · have hpEq : p0 = ⟨1, by omega⟩ := Fin.ext h1; rw [hpEq] at hp0 hpc; rw [ringPC_one] at hpc
      simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc; obtain ⟨rfl, rfl, rfl⟩ := hpc
      exact ⟨_, inv_step_ring_waitIn inv hp0 (k0 := ⟨0, by omega⟩) (p1 := ⟨2, by omega⟩)
        (kCont := fun _ => .ringPut0) rfl rfl (fun _ => (ringPC_two hN r0).symm) events⟩
    · by_cases h2 : p0.val = 2
      · have hpEq : p0 = ⟨2, by omega⟩ := Fin.ext h2; rw [hpEq] at hpc; rw [ringPC_two] at hpc; cases hpc
      · by_cases h3 : p0.val = 3
        · have hpEq : p0 = ⟨3, by omega⟩ := Fin.ext h3; rw [hpEq] at hp0 hpc; rw [ringPC_three] at hpc
          simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc; obtain ⟨rfl, rfl, rfl⟩ := hpc
          exact ⟨_, inv_step_ring_put inv hp0 (h0 := ⟨0, by omega⟩) (p1 := ⟨4, by omega⟩)
            (kCont := fun _ => .ringWaitIn ⟨1, by omega⟩) rfl rfl
            (fun _ => (ringPC_stage_waitIn hN r0 ⟨0, by omega⟩).symm) events⟩
        · by_cases hdone : p0.val = 6 * N - 3
          · have hpEq : p0 = ⟨6 * N - 3, by omega⟩ := Fin.ext hdone; rw [hpEq] at hpc; rw [ringPC_done] at hpc; cases hpc
          · let ks : Fin (N - 1) := ⟨(p0.val - 4) / 6, by omega⟩
            match hrem : (p0.val - 4) % 6 with
            | 0 =>
              have hpEq : p0 = ⟨6 * ks.val + 4, by omega⟩ := Fin.ext (by dsimp [ks]; omega)
              rw [hpEq] at hpc; rw [ringPC_stage_waitIn] at hpc; cases hpc
            | 1 =>
              have hpEq : p0 = ⟨6 * ks.val + 5, by omega⟩ := Fin.ext (by dsimp [ks]; omega)
              rw [hpEq] at hp0 hpc; rw [ringPC_stage_waitIn_wait] at hpc
              simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc; obtain ⟨rfl, rfl, rfl⟩ := hpc
              exact ⟨_, inv_step_ring_waitIn inv hp0 (k0 := ⟨ks.val + 1, by omega⟩) (p1 := ⟨6 * ks.val + 6, by omega⟩)
                (kCont := fun _ => .ringWaitRed ks) (by simp [waitInDonePh]; omega) rfl
                (fun _ => (ringPC_stage_waitRed hN r0 ks).symm) events⟩
            | 2 =>
              have hpEq : p0 = ⟨6 * ks.val + 6, by omega⟩ := Fin.ext (by dsimp [ks]; omega)
              rw [hpEq] at hpc; rw [ringPC_stage_waitRed] at hpc; cases hpc
            | 3 =>
              have hpEq : p0 = ⟨6 * ks.val + 7, by omega⟩ := Fin.ext (by dsimp [ks]; omega)
              rw [hpEq] at hp0 hpc; rw [ringPC_stage_waitRed_wait] at hpc
              simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc; obtain ⟨rfl, rfl, rfl⟩ := hpc
              exact ⟨_, inv_step_ring_waitRed inv hp0 (k0 := ks) (p1 := ⟨6 * ks.val + 8, by omega⟩)
                (kCont := fun _ => .ringRunK21 ks) (by simp [waitRedDonePh]) rfl
                (fun _ => (ringPC_stage_k21 hN r0 ks).symm) events⟩
            | 4 =>
              have hpEq : p0 = ⟨6 * ks.val + 8, by omega⟩ := Fin.ext (by dsimp [ks]; omega)
              rw [hpEq] at hpc; rw [ringPC_stage_k21] at hpc; cases hpc
            | 5 =>
              have hlt2 : ks.val + 2 < N := by dsimp [ks]; omega
              have hpEq : p0 = ⟨6 * ks.val + 9, by omega⟩ := Fin.ext (by dsimp [ks]; omega)
              rw [hpEq] at hp0 hpc
              have hEqPut := ringPC_stage_put hN r0 ⟨ks.val, by omega⟩
              rw [hEqPut] at hpc
              simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc; obtain ⟨rfl, rfl, rfl⟩ := hpc
              exact ⟨_, inv_step_ring_put inv hp0 (h0 := ⟨ks.val + 1, by omega⟩) (p1 := ⟨6 * ks.val + 10, by omega⟩)
                (kCont := fun _ => .ringWaitIn ⟨ks.val + 2, hlt2⟩) (by simp [putDonePh]; omega) rfl
                (fun _ => by
                  have hEqNext := ringPC_stage_waitIn hN r0 ⟨ks.val + 1, by omega⟩
                  simpa [Nat.mul_add, Nat.add_assoc] using hEqNext.symm) events⟩
            | _ + 6 => omega

/-! ## Case 5: Transfer `step.deliver` -/

private theorem inv_step_deliver {N : Nat} {hN : 2 ≤ N} {w vals init st c} (inv : InvAt hN w vals init st c)
    {pre post o b old}
    (outstanding : c.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b) :
    ∃ st', InvAt hN w vals init st' { c with
      mem :=
        let data := o.values.getD (o.transfer.src.map c.mem.cell)
        let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) c.mem
        match b.counter with
        | .word p => w.put copied p (.of .nat (b.op.apply old b.amount))
        | _ => copied
      pending := pre ++ post
      history := c.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hoMem : o ∈ c.pending := by rw [outstanding]; exact List.mem_append_right _ List.mem_cons_self
  obtain ⟨r0, h0, sIdx, hxf0, hoEq⟩ := (inv.pendingMem o).mp hoMem
  subst hoEq
  simp only [ringTransfer, Option.some.injEq] at bound
  subst bound
  let s0 := segOf r0 ⟨h0.val, by omega⟩
  let dst0 := toRank r0
  -- Compute source values read at delivery time
  have hgePut : putDonePh h0 ≤ (st.stR r0).val := by
    by_contra hlt; have := (inv.xferNotStarted r0 h0).mp (Nat.lt_of_not_ge hlt); rw [hxf0] at this; cases this
  have hsrcVals : ∀ q : Bool,
      c.mem.cell (if h0.val = 0 then inAddr r0 s0 q else redAddr r0 s0 q) =
        .of .bf16 (some (partialSum vals s0 ⟨h0.val, by omega⟩ q)) := by
    intro q
    by_cases h0z : h0.val = 0
    · have h0Eq : (⟨h0.val, by omega⟩ : Fin N) = ⟨0, by omega⟩ := Fin.ext h0z
      have hpub := inv.ringWaitIn r0 ⟨0, by omega⟩ (by simp [putDonePh, waitInDonePh, h0z] at hgePut ⊢; omega)
      obtain ⟨qw, hw, _⟩ := hpub
      have hws := inv.winnerSome r0 (segOf r0 ⟨0, by omega⟩) qw hw
      have hst0 : prodStored st r0 (segOf r0 ⟨0, by omega⟩) q := by
        by_cases hq : q = qw
        · subst hq; simp [prodStored]; omega
        · have : q = !qw := by cases q <;> cases qw <;> simp_all
          subst this; simp [prodStored]; omega
      have hcell := inv.inCell r0 (segOf r0 ⟨0, by omega⟩) q hst0
      have hrk : rankOf (segOf r0 ⟨0, by omega⟩) ⟨0, by omega⟩ = r0 := rankOf_segOf r0 ⟨0, by omega⟩
      simp only [h0z, ↓reduceIte, s0, partialSum_zero hN, hrk]; exact hcell
    · have hk21 := inv.redCellK21 r0 ⟨h0.val - 1, by omega⟩ q
        (by simp [putDonePh, k21DonePh] at hgePut ⊢; omega)
      have hidx : (⟨h0.val - 1 + 1, by omega⟩ : Fin N) = ⟨h0.val, by omega⟩ := Fin.ext (by dsimp; omega)
      simp only [h0z, ↓reduceIte]
      simpa [s0, hidx] using hk21
  let v0 : MemCell := .of .bf16 (some (partialSum vals s0 ⟨h0.val, by omega⟩ Bool.false))
  let v1 : MemCell := .of .bf16 (some (partialSum vals s0 ⟨h0.val, by omega⟩ Bool.true))
  let mem1 := w.put c.mem (redAddr dst0 s0 Bool.false) v0
  let mem2 := w.put mem1 (redAddr dst0 s0 Bool.true) v1
  let mem3 := w.put mem2 (redFlagAddr dst0 s0) (.of .nat 1)
  have hmemEq :
      (let data := (none : Option (List MemCell)).getD ((ringTransfer r0 h0).src.map c.mem.cell)
       let copied := ((ringTransfer r0 h0).dst.zip data).foldl (fun acc (p, v) => w.put acc p v) c.mem
       w.put copied (redFlagAddr dst0 s0) (.of .nat (SignalOp.set.apply old 1))) = mem3 := by
    have hs0 := hsrcVals Bool.false
    have hs1 := hsrcVals Bool.true
    by_cases h0z : h0.val = 0
    · simp only [h0z, ↓reduceIte] at hs0 hs1
      dsimp only [s0] at hs0 hs1
      simp only [h0z] at hs0 hs1
      dsimp only [ringTransfer, mem3, mem2, mem1, v0, v1, dst0, s0]
      simp only [h0z, ↓reduceIte, Option.getD_none, List.map_cons, List.map_nil,
        List.zip_cons_cons, List.zip_nil_right, List.foldl_cons, List.foldl_nil, SignalOp.apply]
      rw [hs0, hs1]
    · simp only [h0z, ↓reduceIte] at hs0 hs1
      dsimp only [s0] at hs0 hs1
      dsimp only [ringTransfer, mem3, mem2, mem1, v0, v1, dst0, s0]
      simp only [h0z, ↓reduceIte, Option.getD_none, List.map_cons, List.map_nil,
        List.zip_cons_cons, List.zip_nil_right, List.foldl_cons, List.foldl_nil, SignalOp.apply]
      rw [hs0, hs1]
  have hCellOther : ∀ p, p ≠ redAddr dst0 s0 Bool.false → p ≠ redAddr dst0 s0 Bool.true →
      p ≠ redFlagAddr dst0 s0 → mem3.cell p = c.mem.cell p := by
    intro p h1 h2 h3
    dsimp only [mem3, mem2, mem1]
    rw [w.read_other _ _ _ _ h3, w.read_other _ _ _ _ h2, w.read_other _ _ _ _ h1]
  -- HB for the new delivery at `dNew = c.history.length`
  obtain ⟨hsInit, hhbInit, _⟩ := inv.histXferInit r0 h0 sIdx (Or.inl hxf0)
  have hsLt : sIdx < c.history.length := (List.getElem?_eq_some_iff.mp hsInit).1
  let hNew := c.history ++ [.delivered (ring r0) (ringTransfer r0 h0) sIdx]
  have hsInit' : hNew[sIdx]? = some (.issued (ring r0) (putEmit r0 h0)) := by
    rw [List.getElem?_append_left hsLt]; exact hsInit
  have hdNew : hNew[c.history.length]? = some (.delivered (ring r0) (ringTransfer r0 h0) sIdx) := by
    dsimp only [hNew]; rw [List.getElem?_append_right (le_refl _)]; simp
  have hhbDel : ∀ p : Addr, RingHB (launch hN w vals) hNew p sIdx c.history.length := fun p =>
    hb_of_delivery hsInit' hdNew hsLt rfl
  have hhbDelPre : HBFromRingPrefix hN w vals hNew s0 ⟨h0.val, by omega⟩ c.history.length :=
    hbFromRingPrefix_trans (hbFromRingPrefix_append hhbInit) hhbDel
  have hdstNotWR : (st.stR dst0).val < waitRedDonePh h0 := by
    by_contra hge
    obtain ⟨_, _, hdel⟩ := inv.ringWaitRed dst0 h0 (Nat.le_of_not_lt hge)
    rw [fromRank_toRank, hxf0] at hdel; cases hdel
  have hdstNotK21 : (st.stR dst0).val < k21DonePh h0 := by
    simp only [waitRedDonePh, k21DonePh] at hdstNotWR ⊢; omega
  let st' : InvState N := { st with
    xfer := fun r h => if r = r0 ∧ h = h0 then .delivered sIdx c.history.length else st.xfer r h }
  have hnd' : (pre ++ post).Nodup := by
    have hnd := inv.pendingNodup; rw [outstanding] at hnd
    have h1 := List.nodup_append.mp hnd
    have h2 := List.nodup_cons.mp h1.2.1
    exact List.nodup_append.mpr ⟨h1.1, h2.2, fun a ha b hb => h1.2.2 a ha b (List.mem_cons_of_mem _ hb)⟩
  change ∃ st', InvAt hN w vals init st' { c with
    mem :=
      let data := (none : Option (List MemCell)).getD ((ringTransfer r0 h0).src.map c.mem.cell)
      let copied := ((ringTransfer r0 h0).dst.zip data).foldl (fun acc (p, v) => w.put acc p v) c.mem
      w.put copied (redFlagAddr dst0 s0) (.of .nat (SignalOp.set.apply old 1))
    pending := pre ++ post
    history := c.history ++ [.delivered (ring r0) (ringTransfer r0 h0) sIdx] }
  rw [hmemEq]
  refine ⟨st', {
    pcProd := inv.pcProd
    pcRing := inv.pcRing
    pcOther := inv.pcOther
    winnerSome := inv.winnerSome
    winnerNone := inv.winnerNone
    ringWaitIn := inv.ringWaitIn
    ringWaitRed := fun r k hk => by
      obtain ⟨sI, dI, hd0⟩ := inv.ringWaitRed r k hk
      have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, rfl⟩; rw [h1, hxf0] at hd0; cases hd0
      exact ⟨sI, dI, by simpa [st', hne] using hd0⟩
    xferNotStarted := fun r h => by
      by_cases hm : r = r0 ∧ h = h0
      · obtain ⟨rfl, rfl⟩ := hm; simp [st']; omega
      · simpa [st', hm] using inv.xferNotStarted r h
    pendingMem := pending_erase_iff inv outstanding rfl
    pendingNodup := hnd'
    inCell := fun r s q hst => by
      rw [hCellOther _ (inAddr_ne_redAddr _ _ _ _ _ _) (inAddr_ne_redAddr _ _ _ _ _ _) (inAddr_ne_redFlagAddr _ _ _ _ _)]
      exact inv.inCell r s q hst
    cntCell := fun r s => by
      rw [hCellOther _ (redAddr_ne_cntAddr _ _ _ _ _).symm (redAddr_ne_cntAddr _ _ _ _ _).symm (cntAddr_ne_redFlagAddr _ _ _ _)]
      exact inv.cntCell r s
    inFlagCell := fun r s => by
      rw [hCellOther _ (redAddr_ne_inFlagAddr _ _ _ _ _).symm (redAddr_ne_inFlagAddr _ _ _ _ _).symm (inFlagAddr_ne_redFlagAddr _ _ _ _)]
      exact inv.inFlagCell r s
    redFlagCell := fun r k => by
      by_cases hm : fromRank r = r0 ∧ k = h0
      · obtain ⟨h1, rfl⟩ := hm
        have hrEq : r = dst0 := by dsimp only [dst0]; rw [← h1, toRank_fromRank]
        subst hrEq
        have hsEq : segOf dst0 ⟨k.val + 1, by omega⟩ = s0 := by
          dsimp only [s0]; rw [← h1, segOf_fromRank]
        dsimp only; rw [hsEq]
        simp only [st', h1, and_self, ↓reduceIte]
        exact w.read_same _ _ _
      · have hneRF : redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩) ≠ redFlagAddr dst0 s0 := by
          intro heq
          obtain ⟨hrEq, hsEq⟩ := redFlagAddr_inj heq
          have hfr : fromRank r = r0 := by rw [hrEq]; exact fromRank_toRank r0
          rw [hrEq, ← segOf_fromRank dst0 k, fromRank_toRank] at hsEq
          have hst := congrArg (stageOf r0) hsEq
          rw [stageOf_segOf, stageOf_segOf] at hst
          exact hm ⟨hfr, Fin.ext (by simpa using congrArg Fin.val hst)⟩
        dsimp only
        rw [hCellOther _ (redAddr_ne_redFlagAddr _ _ _ _ _).symm (redAddr_ne_redFlagAddr _ _ _ _ _).symm hneRF]
        simpa [st', hm] using inv.redFlagCell r k
    redFlagZero0 := fun r => by
      have hneRF : redFlagAddr r (segOf r ⟨0, by omega⟩) ≠ redFlagAddr dst0 s0 := by
        intro heq; obtain ⟨hrEq, hsEq⟩ := redFlagAddr_inj heq
        have hst := congrArg (stageOf r) hsEq
        rw [stageOf_segOf, hrEq, stageOf_toRank r0 s0 h0 rfl] at hst
        have := congrArg Fin.val hst; simp at this
      rw [hCellOther _ (redAddr_ne_redFlagAddr _ _ _ _ _).symm (redAddr_ne_redFlagAddr _ _ _ _ _).symm hneRF]
      exact inv.redFlagZero0 r
    redCellDeliv := fun r k q hd hlt => by
      by_cases hm : fromRank r = r0 ∧ k = h0
      · obtain ⟨h1, rfl⟩ := hm
        have hrEq : r = dst0 := by dsimp only [dst0]; rw [← h1, toRank_fromRank]
        subst hrEq
        have hsEq : segOf dst0 ⟨k.val + 1, by omega⟩ = s0 := by
          dsimp only [s0]; rw [← h1, segOf_fromRank]
        rw [hsEq]
        cases q
        · dsimp only [mem3, mem2, mem1]
          rw [w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _),
              w.read_other _ _ _ _ (fun h => by cases (redAddr_inj h).2.2),
              w.read_same]
        · dsimp only [mem3, mem2, mem1]
          rw [w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _),
              w.read_same]
      · have hne0 : redAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ redAddr dst0 s0 Bool.false := by
          intro heq; obtain ⟨hrEq, hsEq, _⟩ := redAddr_inj heq
          have hfr : fromRank r = r0 := by rw [hrEq]; exact fromRank_toRank r0
          rw [hrEq, ← segOf_fromRank dst0 k, fromRank_toRank] at hsEq
          have hst := congrArg (stageOf r0) hsEq; rw [stageOf_segOf, stageOf_segOf] at hst
          exact hm ⟨hfr, Fin.ext (by simpa using congrArg Fin.val hst)⟩
        have hne1 : redAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ redAddr dst0 s0 Bool.true := by
          intro heq; obtain ⟨hrEq, hsEq, _⟩ := redAddr_inj heq
          have hfr : fromRank r = r0 := by rw [hrEq]; exact fromRank_toRank r0
          rw [hrEq, ← segOf_fromRank dst0 k, fromRank_toRank] at hsEq
          have hst := congrArg (stageOf r0) hsEq; rw [stageOf_segOf, stageOf_segOf] at hst
          exact hm ⟨hfr, Fin.ext (by simpa using congrArg Fin.val hst)⟩
        rw [hCellOther _ hne0 hne1 (redAddr_ne_redFlagAddr _ _ _ _ _)]
        exact inv.redCellDeliv r k q (by simpa [st', hm] using hd) hlt
    redCellK21 := fun r k q hle => by
      have hne : ∀ q', redAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ redAddr dst0 s0 q' := by
        intro q' heq; obtain ⟨hrEq, hsEq, _⟩ := redAddr_inj heq; subst hrEq
        have hkEq : (⟨k.val, by omega⟩ : Fin (N - 1)) = h0 := by
          rw [← segOf_fromRank dst0 ⟨k.val, by omega⟩, fromRank_toRank] at hsEq
          have hst := congrArg (stageOf r0) hsEq; rw [stageOf_segOf, stageOf_segOf] at hst
          exact Fin.ext (by simpa using congrArg Fin.val hst)
        rw [hkEq] at hle; dsimp only [st'] at hle; omega
      rw [hCellOther _ (hne Bool.false) (hne Bool.true) (redAddr_ne_redFlagAddr _ _ _ _ _)]
      exact inv.redCellK21 r k q hle
    outCell := fun r q hle => by
      rw [hCellOther _ (redAddr_ne_outAddr _ _ _ _ _).symm (redAddr_ne_outAddr _ _ _ _ _).symm (outAddr_ne_redFlagAddr _ _ _ _)]
      exact inv.outCell r q hle
    frameCell := fun p hnw => by
      have h1 : p ≠ redAddr dst0 s0 Bool.false := fun e => hnw (Or.inr (Or.inl ⟨dst0, s0, Bool.false, e⟩))
      have h2 : p ≠ redAddr dst0 s0 Bool.true := fun e => hnw (Or.inr (Or.inl ⟨dst0, s0, Bool.true, e⟩))
      have h3 : p ≠ redFlagAddr dst0 s0 := fun e => hnw (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨dst0, s0, e⟩)))))
      rw [hCellOther p h1 h2 h3]; exact inv.frameCell p hnw
    k21Env := ringK21Env_put w (ringK21Env_put w (ringK21Env_put w inv.k21Env _ _) _ _) _ _
    histAllowed := fun j occ hj => by
      rcases getElem?_append_singleton hj with ⟨_, h0'⟩ | ⟨_, rfl⟩
      · exact inv.histAllowed j occ h0'
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r0, h0, sIdx, rfl⟩))))))))
    histProdStore := fun r s q hst => by
      obtain ⟨i, hi⟩ := inv.histProdStore r s q hst
      exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
    histProdRmw := fun r s q hr => by
      obtain ⟨j, hj, i, hi, hhb⟩ := inv.histProdRmw r s q hr
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
        fun p => hb_append (hhb p)⟩
    histWinnerRmw := fun r s q hw => by
      obtain ⟨j, hj, hhb⟩ := inv.histWinnerRmw r s q hw
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histPubSet := fun r s hp => by
      obtain ⟨q, j, hj, hhb⟩ := inv.histPubSet r s hp
      exact ⟨q, j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histWaitIn := fun r k hk => by
      obtain ⟨j, hj, hhb⟩ := inv.histWaitIn r k hk
      exact ⟨j, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        hbFromBothProds_append hhb⟩
    histWaitRed := fun r k hk => by
      obtain ⟨j, sI, dI, hxf', hd0, hj, hhb1, hhb2⟩ := inv.histWaitRed r k hk
      have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, rfl⟩; rw [h1, hxf0] at hxf'; cases hxf'
      exact ⟨j, sI, dI, by simpa [st', hne] using hxf',
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd0).1]; exact hd0,
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    histK21 := fun r k hk => by
      obtain ⟨j, sI, dI, hxf', hj, hhb1, hhb2⟩ := inv.histK21 r k hk
      have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, rfl⟩; rw [h1, hxf0] at hxf'; cases hxf'
      exact ⟨j, sI, dI, by simpa [st', hne] using hxf',
        by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj,
        fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    histXferInit := fun r h sI hxf => by
      have hxfPrev : st.xfer r h = .inFlight sI ∨ ∃ dI, st.xfer r h = .delivered sI dI := by
        by_cases hm : r = r0 ∧ h = h0
        · obtain ⟨rfl, rfl⟩ := hm
          rcases hxf with h1 | ⟨_, h2⟩
          · simp [st'] at h1
          · simp only [st', and_self, ↓reduceIte, XferStage.delivered.injEq] at h2
            exact Or.inl (h2.1 ▸ hxf0)
        · simpa [st', hm] using hxf
      obtain ⟨hs, hhb, hk21⟩ := inv.histXferInit r h sI hxfPrev
      refine ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hs).1]; exact hs,
        hbFromRingPrefix_append hhb, fun k hk => ?_⟩
      obtain ⟨jK, hjK, hhbK⟩ := hk21 k hk
      exact ⟨jK, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hjK).1]; exact hjK,
        fun p => hb_append (hhbK p)⟩
    histXferDeliv := fun r h sI dI hxf => by
      by_cases hm : r = r0 ∧ h = h0
      · obtain ⟨rfl, rfl⟩ := hm
        simp only [st', and_self, ↓reduceIte, XferStage.delivered.injEq] at hxf
        obtain ⟨rfl, rfl⟩ := hxf
        exact ⟨hdNew, hhbDel, hhbDelPre⟩
      · obtain ⟨hd0, hhb1, hhb2⟩ := inv.histXferDeliv r h sI dI (by simpa [st', hm] using hxf)
        exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd0).1]; exact hd0,
          fun p => hb_append (hhb1 p), hbFromRingPrefix_append hhb2⟩
    uniqProdStore := fun j r s q hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
      · exact inv.uniqProdStore j r s q h'
      · cases heq
    uniqProdStoreEq := fun j1 j2 r s q hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqProdStoreEq j1 j2 r s q h1 h2
        · cases heq2
      · cases heq1
    uniqK21 := fun j r k hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
      · exact inv.uniqK21 j r k h'
      · cases heq
    uniqK21Eq := fun j1 j2 r k hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqK21Eq j1 j2 r k h1 h2
        · cases heq2
      · cases heq1
    uniqInit := fun j r h hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
      · have hor := inv.uniqInit j r h h'
        by_cases hm : r = r0 ∧ h = h0
        · obtain ⟨rfl, rfl⟩ := hm
          rcases hor with h1 | ⟨_, h2⟩
          · rw [hxf0] at h1; cases h1
            exact Or.inr ⟨c.history.length, by simp [st']⟩
          · rw [hxf0] at h2; cases h2
        · simpa [st', hm] using hor
      · cases heq
    uniqDeliv := fun j sI r h hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨rfl, heq⟩
      · have hd := inv.uniqDeliv j sI r h h'
        have hne : ¬ (r = r0 ∧ h = h0) := by rintro ⟨rfl, rfl⟩; rw [hxf0] at hd; cases hd
        simpa [st', hne] using hd
      · obtain ⟨ha, ht, hs⟩ := deliv_inj heq
        have hrEq := ring_inj ha; subst hrEq
        have hhEq := (ringTransfer_inj ht).2; subst hhEq
        subst hs; simp [st']
    uniqPubSet := fun j r s q hj => by
      rcases getElem?_append_singleton hj with ⟨_, h'⟩ | ⟨_, heq⟩
      · exact inv.uniqPubSet j r s q h'
      · cases heq
    uniqPubSetEq := fun j1 j2 r s q1 q2 hj1 hj2 => by
      rcases getElem?_append_singleton hj1 with ⟨_, h1⟩ | ⟨_, heq1⟩
      · rcases getElem?_append_singleton hj2 with ⟨_, h2⟩ | ⟨_, heq2⟩
        · exact inv.uniqPubSetEq j1 j2 r s q1 q2 h1 h2
        · cases heq2
      · cases heq1
  }⟩

/-! ## Master step and run theorems -/

/-- Every S4 step of `launch hN w vals` preserves `InvAt`. -/
theorem inv_step {N : Nat} {hN : 2 ≤ N} {w vals init st c ch c'} (inv : InvAt hN w vals init st c)
    (mv : step (launch hN w vals) c ch c') :
    ∃ st', InvAt hN w vals init st' c' := by
  cases mv with
  | @segment a pc seg mem atPC code _ _ success =>
    cases hp : prodLookup N a with
    | some t =>
      have hEq := prodLookup_eq_some hp; subst hEq
      exact inv_step_prod_segment inv atPC code success
    | none =>
      cases hr : ringLookup N a with
      | some r =>
        have hEq := ringLookup_eq_some hr; subst hEq
        exact inv_step_ring_segment inv atPC code success
      | none =>
        have hP : ∀ (r s : Fin N) (q : Bool), a ≠ prod r s q := fun r s q heq => by subst heq; rw [prodLookup_prod] at hp; cases hp
        have hR : ∀ (r : Fin N), a ≠ ring r := fun r heq => by subst heq; rw [ringLookup_ring] at hr; cases hr
        rw [inv.pcOther a hP hR] at atPC; cases atPC
  | @fire a h t k final vs atPC _ events =>
    cases hp : prodLookup N a with
    | some u =>
      have hEq := prodLookup_eq_some hp; subst hEq
      exact inv_step_prod_fire inv atPC events
    | none =>
      cases hr : ringLookup N a with
      | some r =>
        have hEq := ringLookup_eq_some hr; subst hEq
        exact inv_step_ring_fire inv atPC events
      | none =>
        have hP : ∀ (r s : Fin N) (q : Bool), a ≠ prod r s q := fun r s q heq => by subst heq; rw [prodLookup_prod] at hp; cases hp
        have hR : ∀ (r : Fin N), a ≠ ring r := fun r heq => by subst heq; rw [ringLookup_ring] at hr; cases hr
        rw [inv.pcOther a hP hR] at atPC; cases atPC
  | @deliver pre post o b old outstanding bound _ _ _ _ _ =>
    exact inv_step_deliver inv outstanding bound

/-- Every reachable configuration from `ClearedRingFlags init ∧ RingK21Env init` satisfies `InvAt`. -/
theorem run_inv {N : Nat} {hN : 2 ≤ N} {w vals init sched final}
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init)
    (run : Run (launch hN w vals) ((launch hN w vals).initial init) sched final) :
    ∃ st, InvAt hN w vals init st final := by
  have go {c1 c2 cs} (h : ∃ st, InvAt hN w vals init st c1) (r : Run (launch hN w vals) c1 cs c2) :
      ∃ st, InvAt hN w vals init st c2 := by
    induction r with
    | nil => exact h
    | cons stp _ ih =>
      obtain ⟨st, hinv⟩ := h
      exact ih (inv_step hinv stp)
  exact go ⟨initInvState hN, init_inv hN w vals init hClr hEnv⟩ run

#axiomsClean inv_step
#axiomsClean run_inv
#print_trust_assumptions run_inv

end
end VeriTile.Bench.T08.RingHandoffN
