import bench.dist.tutorials.T08.Proofs.K21RepairedRingInv

/-!
# Tutorial 08: Step Preservation (`rep_inv_step`, `rep_run_inv`) for Our Own Newly Written Single-CTA Fused Ring, Not the Upstream Form (#1859)

Proves that every S4 step (`step.segment`, `step.fire`, `step.deliver`) of
`repairedRingLaunch w vals` (`reach := .ownRank`) preserves `RepInvAt w vals init`,
yielding `rep_run_inv` for every reachable finite prefix from
`ClearedRingFlags init ∧ RepairedRingEnv init`.
-/

namespace VeriTile.Bench.T08.K21RepairedRingLaunch

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Bench.T08.K21RepairedRing
open VeriTile.Bench.Dist.GuardedFootprint

noncomputable section

/-! ## Common small helpers -/

private theorem prod_stP_update_eq {st : RepInvState} {r0 s0 : Fin 4} {q0 : Bool} {p' : Fin 6}
    (r s : Fin 4) (q : Bool) :
    (fun r' s' q' => if r' = r0 ∧ s' = s0 ∧ q' = q0 then p' else st.stP r' s' q') r s q =
      if r = r0 ∧ s = s0 ∧ q = q0 then p' else st.stP r s q := rfl

private theorem same_ring_pc_update_prod {c : Config RPC} {r0 s0 r : Fin 4} {q0 : Bool} {v} :
    Function.update c.pc (prod r0 s0 q0) v (ring r) = c.pc (ring r) :=
  Function.update_of_ne (Ne.symm (prod_ne_ring r0 s0 r q0)) _ _

private theorem same_prod_pc_update_ring {c : Config RPC} {r0 r s : Fin 4} {q : Bool} {v} :
    Function.update c.pc (ring r0) v (prod r s q) = c.pc (prod r s q) :=
  Function.update_of_ne (prod_ne_ring r s r0 q) _ _

private theorem same_other_pc_update {c : Config RPC} {a0 a : Agent} {v} (hne : a ≠ a0) :
    Function.update c.pc a0 v a = c.pc a :=
  Function.update_of_ne hne _ _

private theorem trace_append_seg (c : Config RPC) (mem' : DistState) (a : Agent) (r w : Set Addr)
    (pc' : Agent → Option (Cursor RPC)) :
    ({ c with mem := mem', history := c.history ++ [.segment a r w], pc := pc' } : Config RPC).trace = c.trace := by
  simp [Machine.trace, List.filterMap_append, Occurrence.event?]

private theorem hist_append_elem_lt {h : History} {x : Occurrence} {i : Nat} {y : Occurrence}
    (hi : h[i]? = some y) : (h ++ [x])[i]? = some y :=
  getElem?_append_left_of_some hi

private theorem getElem?_append_self {α : Type} (xs : List α) (x : α) :
    (xs ++ [x])[xs.length]? = some x := by simp

private theorem ringCta_inj {r1 r2 : Fin 4} (h : ringCta r1 = ringCta r2) : r1 = r2 :=
  Fin.ext (by injection h)

private theorem phase_counter_inj {r1 r2 : Fin 4}
    (h : Counter.phase (ringCta r1) 0 = Counter.phase (ringCta r2) 0) : r1 = r2 := by
  injection h with hc _; exact ringCta_inj hc

private theorem set_insert_ne_empty {α : Type} (a : α) (s : Set α) : insert a s ≠ ∅ := by
  intro h; have : a ∈ (∅ : Set α) := by rw [← h]; exact Or.inl rfl
  exact this

private theorem occ_seg_inj {a1 a2 : Agent} {r1 w1 r2 w2 : Set Addr}
    (h : Occurrence.segment a1 r1 w1 = Occurrence.segment a2 r2 w2) :
    a1 = a2 ∧ r1 = r2 ∧ w1 = w2 :=
  Occurrence.segment.inj h

private theorem occ_iss_inj {a1 a2 : Agent} {e1 e2 : Emission}
    (h : Occurrence.issued a1 e1 = Occurrence.issued a2 e2) :
    a1 = a2 ∧ e1 = e2 :=
  Occurrence.issued.inj h

private theorem occ_del_inj {a1 a2 : Agent} {t1 t2 : Transfer} {s1 s2 : Nat}
    (h : Occurrence.delivered a1 t1 s1 = Occurrence.delivered a2 t2 s2) :
    a1 = a2 ∧ t1 = t2 ∧ s1 = s2 :=
  Occurrence.delivered.inj h

private theorem ring_phase_of_even {r : Fin 4} {p : Fin 30} {st : RingStage}
    (h : repRingPC r p = some (.ready (.ring st))) :
    (p.val = 0 ∧ st = .s0WaitIn) ∨ (p.val = 2 ∧ st = .s0Put) ∨
    (p.val = 4 ∧ st = .s1WaitIn) ∨ (p.val = 6 ∧ st = .s1WaitRed) ∨
    (p.val = 8 ∧ st = .s1K21SyncBump) ∨ (p.val = 10 ∧ st = .s1SyncWait) ∨
    (p.val = 12 ∧ st = .s1Put) ∨ (p.val = 14 ∧ st = .s2WaitIn) ∨
    (p.val = 16 ∧ st = .s2WaitRed) ∨ (p.val = 18 ∧ st = .s2K21SyncBump) ∨
    (p.val = 20 ∧ st = .s2SyncWait) ∨ (p.val = 22 ∧ st = .s2Put) ∨
    (p.val = 24 ∧ st = .s3WaitIn) ∨ (p.val = 26 ∧ st = .s3WaitRed) ∨
    (p.val = 28 ∧ st = .s3K21Out) := by
  fin_cases p <;> simp [repRingPC] at h <;> subst h <;> simp

private theorem ring_guard_of_ready {r : Fin 4} {p : Fin 30} {st : RingStage} {b : BlockState}
    (hpc : repRingPC r p = some (.ready (.ring st))) (hg : repRingGuardAt r p b) :
    ringStageGuard r st b := by
  fin_cases p <;> simp [repRingPC] at hpc <;> subst hpc <;> exact hg

private theorem ring_guard_next_of_ready {r : Fin 4} {p : Fin 30} {st : RingStage} {b : BlockState}
    (hpc : repRingPC r p = some (.ready (.ring st))) (hpLt : p.val + 1 < 30)
    (hg : ringStageGuard r st.next b) :
    repRingGuardAt r ⟨p.val + 1, hpLt⟩ b := by
  fin_cases p <;> simp [repRingPC] at hpc <;> subst hpc <;>
    simp [repRingGuardAt, RingStage.next, ringStageGuard] at hg ⊢ <;> exact hg

private theorem repRingPC_ready_next {r : Fin 4} {p : Fin 30} {st : RingStage} {e : Emission}
    (hpc : repRingPC r p = some (.ready (.ring st))) (hpLt : p.val + 1 < 30)
    (he : ringStageEmit r st = some e) :
    repRingPC r ⟨p.val + 1, hpLt⟩ = some (.waiting e [] (fun _ => .ring st.next)) := by
  fin_cases p <;> simp [repRingPC] at hpc <;> subst hpc <;>
    simp [ringStageEmit] at he <;> subst he <;> rfl

private theorem phase_thresholds_same_of_even_nonK21 {p : Fin 30}
    (heven : p.val = 0 ∨ p.val = 2 ∨ p.val = 4 ∨ p.val = 6 ∨ p.val = 10 ∨ p.val = 12 ∨
      p.val = 14 ∨ p.val = 16 ∨ p.val = 20 ∨ p.val = 22 ∨ p.val = 24 ∨ p.val = 26)
    (hpLt : p.val + 1 < 30) :
    (∀ k : Fin 4, (repWaitInDonePh k ≤ p.val + 1 ↔ repWaitInDonePh k ≤ p.val)) ∧
    (∀ k : Fin 3, (repWaitRedDonePh k ≤ p.val + 1 ↔ repWaitRedDonePh k ≤ p.val)) ∧
    (∀ h : Fin 3, (p.val + 1 < repPutDonePh h ↔ p.val < repPutDonePh h)) ∧
    (∀ k : Fin 3, (repK21DonePh k ≤ p.val + 1 ↔ repK21DonePh k ≤ p.val)) ∧
    (repPhaseCount ⟨p.val + 1, hpLt⟩ = repPhaseCount p) := by
  rcases heven with h | h | h | h | h | h | h | h | h | h | h | h <;>
    refine ⟨fun k => by fin_cases k <;> simp [repWaitInDonePh, h],
      fun k => by fin_cases k <;> simp [repWaitRedDonePh, h],
      fun hh => by fin_cases hh <;> simp [repPutDonePh, h],
      fun k => by fin_cases k <;> simp [repK21DonePh, h],
      by simp [repPhaseCount, h]⟩

private theorem pending_erase_iff {c : Config RPC} {st : RepInvState} {w vals init}
    (inv : RepInvAt w vals init st c) {pre post : List Outstanding} {o : Outstanding}
    (hp : c.pending = pre ++ o :: post) {r0 : Fin 4} {h0 : Fin 3} {sIdx : Nat}
    (ho : o = ⟨ring r0, flatRingTransfer r0 h0, sIdx, none⟩) :
    ∀ x, x ∈ pre ++ post ↔
      ∃ (r : Fin 4) (h : Fin 3) (sI : Nat),
        (if r = r0 ∧ h = h0 then XferStage.delivered sIdx c.history.length else st.xfer r h) = .inFlight sI ∧
        x = ⟨ring r, flatRingTransfer r h, sI, none⟩ := by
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
      have hinf := (inv.pendingMem o).mp (by rw [hp]; exact List.mem_append_right _ List.mem_cons_self)
      obtain ⟨r', h', sI', hxf', ho'⟩ := hinf
      rw [ho] at ho'
      have hr' : ring r = ring r' := congrArg Outstanding.owner ho'
      have ht' : flatRingTransfer r h = flatRingTransfer r' h' := congrArg Outstanding.transfer ho'
      have hs' : sIdx = sI' := congrArg Outstanding.start ho'
      obtain rfl := ring_inj hr'
      obtain ⟨_, rfl⟩ := flatRingTransfer_inj ht'
      subst hs'
      rw [hxf] at hxf'; cases hxf'
      exact hoNotIn (by rw [ho]; exact hx)
    exact ⟨r, h, sI, by simp [hne, hxf], rfl⟩
  · rintro ⟨r, h, sI, hxf, rfl⟩
    by_cases heq : r = r0 ∧ h = h0
    · simp [heq] at hxf
    · simp only [heq, ↓reduceIte] at hxf
      have hxin : (⟨ring r, flatRingTransfer r h, sI, none⟩ : Outstanding) ∈ c.pending :=
        (inv.pendingMem _).mpr ⟨r, h, sI, hxf, rfl⟩
      rw [hp] at hxin
      rcases List.mem_append.mp hxin with h1 | h2
      · exact List.mem_append_left _ h1
      · rcases List.mem_cons.mp h2 with heqO | hpost
        · rw [ho] at heqO
          have h1 : ring r = ring r0 := congrArg Outstanding.owner heqO
          have h2 : flatRingTransfer r h = flatRingTransfer r0 h0 := congrArg Outstanding.transfer heqO
          exact (heq ⟨ring_inj h1, (flatRingTransfer_inj h2).2⟩).elim
        · exact List.mem_append_right _ hpost

private theorem pending_erase_nodup {c : Config RPC} {pre post : List Outstanding} {o : Outstanding}
    (hnd : c.pending.Nodup) (hp : c.pending = pre ++ o :: post) : (pre ++ post).Nodup := by
  rw [hp] at hnd
  have h1 := List.nodup_append.mp hnd
  have h2 := List.nodup_cons.mp h1.2.1
  exact List.nodup_append.mpr ⟨h1.1, h2.2, fun a ha b hb => h1.2.2 a ha b (List.mem_cons_of_mem _ hb)⟩

private theorem not_mem_pending_of_notStarted {w vals init st c} (inv : RepInvAt w vals init st c)
    {r0 : Fin 4} {h0 : Fin 3} (hns : st.xfer r0 h0 = .notStarted) (sIdx : Nat) :
    (⟨ring r0, flatRingTransfer r0 h0, sIdx, none⟩ : Outstanding) ∉ c.pending := by
  intro hm
  obtain ⟨r', h', sI', hxf, hEq⟩ := (inv.pendingMem _).mp hm
  have hr : r0 = r' := ring_inj (congrArg Outstanding.owner hEq)
  have hh : h0 = h' := (flatRingTransfer_inj (congrArg Outstanding.transfer hEq)).2
  subst hr; subst hh; rw [hns] at hxf; cases hxf

private theorem flatRingTransfer_src_vals {w vals init st c} (inv : RepInvAt w vals init st c)
    {r0 : Fin 4} {h0 : Fin 3} {sIdx : Nat} (hinf : st.xfer r0 h0 = .inFlight sIdx) :
    let s := segOf r0 ⟨h0.val, by omega⟩
    (flatRingTransfer r0 h0).src.map c.mem.cell =
      [.of .bf16 (some (partialSum vals s ⟨h0.val, by omega⟩ Bool.false)),
       .of .bf16 (some (partialSum vals s ⟨h0.val, by omega⟩ Bool.true))] := by
  intro s
  have hgeP : repPutDonePh h0 ≤ (st.stR r0).val := by
    by_contra hlt
    have hns := (inv.xferNotStarted r0 h0).mp (Nat.lt_of_not_le hlt)
    rw [hinf] at hns; cases hns
  fin_cases h0
  · -- stage 0: src is flatInAddr r0 (segOf r0 0)
    have hwi : repWaitInDonePh ⟨0, by decide⟩ ≤ (st.stR r0).val := by
      simp [repWaitInDonePh, repPutDonePh] at hgeP ⊢; omega
    obtain ⟨qW, hw, _⟩ := inv.ringWaitIn r0 ⟨0, by decide⟩ hwi
    have hws := inv.winnerSome r0 (segOf r0 ⟨0, by decide⟩) qW hw
    have hsF : repProdStored st r0 (segOf r0 ⟨0, by decide⟩) Bool.false := by
      cases qW <;> simp [repProdStored] at hws ⊢ <;> omega
    have hsT : repProdStored st r0 (segOf r0 ⟨0, by decide⟩) Bool.true := by
      cases qW <;> simp [repProdStored] at hws ⊢ <;> omega
    have hrank : rankOf (segOf r0 ⟨0, by decide⟩) ⟨0, by decide⟩ = r0 := rankOf_segOf r0 ⟨0, by decide⟩
    have hcF := inv.inCell r0 (segOf r0 ⟨0, by decide⟩) Bool.false hsF
    have hcT := inv.inCell r0 (segOf r0 ⟨0, by decide⟩) Bool.true hsT
    simp only [flatRingTransfer, List.map_cons, List.map_nil, ↓reduceIte, s]
    rw [hcF, hcT, partialSum, partialSum, hrank]
  · -- stage 1: src is flatRedAddr r0 (segOf r0 1) after K21 stage 1
    have hk21 : repK21DonePh ⟨0, by decide⟩ ≤ (st.stR r0).val := by
      simp [repK21DonePh, repPutDonePh] at hgeP ⊢; omega
    have hcF := inv.redCellK21 r0 ⟨0, by decide⟩ Bool.false hk21
    have hcT := inv.redCellK21 r0 ⟨0, by decide⟩ Bool.true hk21
    simpa [flatRingTransfer, s] using And.intro hcF hcT
  · -- stage 2: src is flatRedAddr r0 (segOf r0 2) after K21 stage 2
    have hk21 : repK21DonePh ⟨1, by decide⟩ ≤ (st.stR r0).val := by
      simp [repK21DonePh, repPutDonePh] at hgeP ⊢; omega
    have hcF := inv.redCellK21 r0 ⟨1, by decide⟩ Bool.false hk21
    have hcT := inv.redCellK21 r0 ⟨1, by decide⟩ Bool.true hk21
    simpa [flatRingTransfer, s] using And.intro hcF hcT

/-! ## Step 1: Producer segment transitions (`prodStore`, `prodSet`, `prodStop`) -/

private theorem step_prod_segment {w vals init st c r0 s0 q0 pc0 seg0 mem0}
    (inv : RepInvAt w vals init st c)
    (atPC : c.pc (prod r0 s0 q0) = some (.ready pc0))
    (code : seg0 = (flatProdProg vals r0 s0 q0).segment pc0)
    (hrun : seg0.run c.mem = some mem0) :
    ∃ st', RepInvAt w vals init st' { c with
      mem := mem0,
      history := c.history ++ [.segment (prod r0 s0 q0) (seg0.reads c.mem) (seg0.writes c.mem)],
      pc := Function.update c.pc (prod r0 s0 q0) ((flatProdProg vals r0 s0 q0).next pc0 c.mem).cursor } := by
  have hpc := inv.pcProd r0 s0 q0
  rw [atPC] at hpc
  generalize hp0 : st.stP r0 s0 q0 = p0 at hpc
  fin_cases p0 <;> simp [repProdPC] at hpc <;> dsimp only at hp0
  · -- phase 0 -> 1 (`prodStore`)
    subst hpc; subst code
    obtain ⟨σ', hrun', hreads, hwrites, hcell, hframe, hloc⟩ :=
      flatProdStoreSeg_run r0 s0 q0 (vals r0 s0 q0) c.mem
    dsimp [flatProdProg] at hrun; rw [hrun'] at hrun; cases hrun
    let st' : RepInvState := { st with stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨1, by decide⟩ else st.stP r s q }
    have hstP_ne : ∀ r s q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) → st'.stP r s q = st.stP r s q := fun _ _ _ h => by simp [st', h]
    have hstP_eq : st'.stP r0 s0 q0 = ⟨1, by decide⟩ := by simp [st']
    have hrmw_iff : ∀ r s q, repProdRmwed st' r s q ↔ repProdRmwed st r s q := by
      intro r s q; by_cases h : r = r0 ∧ s = s0 ∧ q = q0
      · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdRmwed, hstP_eq, hp0]
      · simp [repProdRmwed, hstP_ne _ _ _ h]
    have hpub_iff : ∀ r s, repPubDone st' r s ↔ repPubDone st r s := by
      intro r s; unfold repPubDone; simp only [st']
      constructor <;> rintro ⟨q, hw, h4⟩
      · refine ⟨q, hw, ?_⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; simp at h4
        · simpa [h] using h4
      · refine ⟨q, hw, ?_⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; have h1 := (inv.winnerSome r s q hw).1; simp [hp0] at h1
        · simpa [h] using h4
    have hcnt_eq : ∀ r s, repCntCount st' r s = repCntCount st r s := by
      intro r s
      by_cases h : r = r0 ∧ s = s0
      · rcases h with ⟨rfl, rfl⟩; cases q0 <;> simp [repCntCount, st', hp0]
      · exact repCntCount_other h
    have hinFlag_eq : ∀ r s, repInFlagVal st' r s = repInFlagVal st r s := by
      intro r s
      by_cases h : repPubDone st r s
      · rw [repInFlagVal_eq_one_iff.mpr ((hpub_iff r s).mpr h), repInFlagVal_eq_one_iff.mpr h]
      · rw [repInFlagVal_eq_zero_iff.mpr (fun h' => h ((hpub_iff r s).mp h')), repInFlagVal_eq_zero_iff.mpr h]
    refine ⟨st', ?_⟩
    refine {
      pcProd := fun r s q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [st', flatProdProg, Next.cursor, repProdPC]
        · have hne : prod r s q ≠ prod r0 s0 q0 := fun hEq => h (prod_inj hEq)
          dsimp only; rw [Function.update_of_ne hne, inv.pcProd, hstP_ne _ _ _ h]
      pcRing := fun r => by dsimp only; rw [same_ring_pc_update_prod]; exact inv.pcRing r
      pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hP r0 s0 q0)]; exact inv.pcOther a hP hR
      ringGuard := fun r => (sameLocal_repRingGuardAt r (st.stR r) (hloc (ring r) (Ne.symm (prod_ne_ring r0 s0 r q0)))).mp (inv.ringGuard r)
      winnerSome := fun r s q hw => by
        have hws := inv.winnerSome r s q hw
        have h1 : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := by rintro ⟨rfl, rfl, rfl⟩; have := hws.1; simp [hp0] at this
        have h2 : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := by
          rintro ⟨rfl, rfl, hq⟩; have := hws.2; rw [hq] at this; simp [hp0] at this
        exact ⟨by rw [hstP_ne _ _ _ h1]; exact hws.1, by rw [hstP_ne _ _ _ h2]; exact hws.2⟩
      winnerNone := fun r s hw q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; exact Or.inr (Or.inl (by simp [st']))
        · have hwn := inv.winnerNone r s hw q
          rw [hstP_ne _ _ _ h]
          rcases hwn with h0 | h1 | ⟨h4, hle⟩
          · exact Or.inl h0
          · exact Or.inr (Or.inl h1)
          · refine Or.inr (Or.inr ⟨h4, ?_⟩)
            by_cases h2 : r = r0 ∧ s = s0 ∧ (!q) = q0
            · rcases h2 with ⟨rfl, rfl, hq⟩; simp [st', hq]
            · rw [hstP_ne _ _ _ h2]; exact hle
      ringWaitIn := fun r k hk => (hpub_iff r _).mpr (inv.ringWaitIn r k hk)
      ringWaitRed := inv.ringWaitRed
      xferNotStarted := inv.xferNotStarted
      pendingMem := inv.pendingMem
      pendingNodup := inv.pendingNodup
      inCell := fun r s q hs => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; exact hcell
        · have hne : flatInAddr r s q ≠ flatInAddr r0 s0 q0 := fun hEq => h (flatInAddr_inj hEq)
          rw [hframe _ hne]
          exact inv.inCell r s q (by simpa [repProdStored, hstP_ne _ _ _ h] using hs)
      cntCell := fun r s => by rw [hframe _ (flatInAddr_ne_cntAddr r0 s0 r s q0).symm, hcnt_eq]; exact inv.cntCell r s
      inFlagCell := fun r s => by rw [hframe _ (flatInAddr_ne_inFlagAddr r0 s0 r s q0).symm, hinFlag_eq]; exact inv.inFlagCell r s
      redFlagCell := fun r k => by dsimp only; rw [hframe _ (flatInAddr_ne_redFlagAddr r0 s0 r _ q0).symm]; exact inv.redFlagCell r k
      redFlagZero0 := fun r => by rw [hframe _ (flatInAddr_ne_redFlagAddr r0 s0 r _ q0).symm]; exact inv.redFlagZero0 r
      redCellDeliv := fun r k q hd hlt => by rw [hframe _ (flatInAddr_ne_flatRedAddr r0 s0 r _ q0 q).symm]; exact inv.redCellDeliv r k q hd hlt
      redCellK21 := fun r k q hge => by rw [hframe _ (flatInAddr_ne_flatRedAddr r0 s0 r _ q0 q).symm]; exact inv.redCellK21 r k q hge
      outCell := fun r q hge => by rw [hframe _ (flatInAddr_ne_outAddr r0 s0 r q0 q).symm]; exact inv.outCell r q hge
      frameCell := fun p hnw => by
        have hne : p ≠ flatInAddr r0 s0 q0 := fun hEq => hnw (Or.inl ⟨r0, s0, q0, hEq⟩)
        rw [hframe p hne]; exact inv.frameCell p hnw
      phaseVal := fun r => by
        rw [trace_append_seg]; exact inv.phaseVal r
      histAllowed := fun j occ hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.histAllowed j occ hprev
        · subst hnew; dsimp [flatProdProg]; rw [hreads, hwrites]; exact Or.inl ⟨r0, s0, q0, rfl⟩
      histProdStore := fun r s q hs => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩
          exact ⟨c.history.length, by dsimp [flatProdProg]; rw [hreads, hwrites]; simp⟩
        · obtain ⟨i, hi⟩ := inv.histProdStore r s q (by simpa [repProdStored, hstP_ne _ _ _ h] using hs)
          exact ⟨i, hist_append_elem_lt hi⟩
      histProdRmw := fun r s q hr => by
        obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q ((hrmw_iff r s q).mp hr)
        exact ⟨i, hist_append_elem_lt hi,
          fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
          fun hw => repHBFromBothProds_append (hW hw)⟩
      histPubSet := fun r s q hw h4 => by
        have h4' : 4 ≤ (st.stP r s q).val := by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hstP_eq] at h4
          · simpa [hstP_ne _ _ _ h] using h4
        obtain ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4'
        exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
      histWaitIn := fun r k hk => by
        obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk
        exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
      histWaitRed := fun r k hk => by
        obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk
        exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
      histK21 := fun r k hk => by
        obtain ⟨i, hi⟩ := inv.histK21 r k hk; exact ⟨i, hist_append_elem_lt hi⟩
      histXferInit := fun r h sI hx => hist_append_elem_lt (inv.histXferInit r h sI hx)
      histXferDeliv := fun r h sI dI hx =>
        let ⟨hd, hlt⟩ := inv.histXferDeliv r h sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
      uniqProdStore := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · have hs := inv.uniqProdStore j r s q hprev
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hstP_eq]
          · simpa [repProdStored, hstP_ne _ _ _ h] using hs
        · obtain ⟨ha, _, _⟩ := occ_seg_inj hnew
          obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
          simp [repProdStored, hstP_eq]
      uniqProdRmw := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact (hrmw_iff r s q).mpr (inv.uniqProdRmw j r s q hprev)
        · cases hnew
      uniqProdSet := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · obtain ⟨hw, h4⟩ := inv.uniqProdSet j r s q hprev
          have hne : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := by rintro ⟨rfl, rfl, rfl⟩; simp [hp0] at h4
          exact ⟨hw, by simpa [hstP_ne _ _ _ hne] using h4⟩
        · cases hnew
      uniqWaitIn := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqWaitIn j r k hprev
        · cases hnew
      uniqWaitRed := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqWaitRed j r k hprev
        · cases hnew
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqK21 j r k hprev
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      uniqInit := fun j r h hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqInit j r h hprev
        · cases hnew
      uniqDeliv := fun j r h sI hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqDeliv j r h sI hprev
        · cases hnew
      ordWaitInBeforeInit0 := fun i j r hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
          · cases hnew
        · cases hnew
      ordWaitInBeforeK21 := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · cases hnew
      ordWaitRedBeforeK21 := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · cases hnew
      ordK21BeforeInit := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordK21BeforeInit i j r k hi' hj'
          · cases hnew
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      ordK21Unique := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordK21Unique i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      ordProdStoreUnique := fun i j r s q hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
          · exact inv.ordProdStoreUnique i j r s q hi' hj'
          · obtain ⟨ha, _, _⟩ := occ_seg_inj hnew; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
            have hs := inv.uniqProdStore i r0 s0 q0 hi'
            simp [repProdStored, hp0] at hs
        · obtain ⟨ha, _, _⟩ := occ_seg_inj hnew; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
          rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
          · have hs := inv.uniqProdStore j r0 s0 q0 hj'
            simp [repProdStored, hp0] at hs
          · rfl
      ordProdSetUnique := fun i j r s q hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordProdSetUnique i j r s q hi' hj'
          · cases hnew
        · cases hnew
    }
  · -- phase 2 -> 3 (`prodSet` idle)
    subst hpc; subst code
    simp [flatProdProg, idleSeg] at hrun; subst hrun
    let st' : RepInvState := { st with stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨3, by decide⟩ else st.stP r s q }
    have hstP_ne : ∀ r s q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) → st'.stP r s q = st.stP r s q := fun _ _ _ h => by simp [st', h]
    have hstP_eq : st'.stP r0 s0 q0 = ⟨3, by decide⟩ := by simp [st']
    have hst_iff : ∀ r s q, repProdStored st' r s q ↔ repProdStored st r s q := by
      intro r s q; by_cases h : r = r0 ∧ s = s0 ∧ q = q0
      · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hstP_eq, hp0]
      · simp [repProdStored, hstP_ne _ _ _ h]
    have hrmw_iff : ∀ r s q, repProdRmwed st' r s q ↔ repProdRmwed st r s q := by
      intro r s q; by_cases h : r = r0 ∧ s = s0 ∧ q = q0
      · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdRmwed, hstP_eq, hp0]
      · simp [repProdRmwed, hstP_ne _ _ _ h]
    have hpub_iff : ∀ r s, repPubDone st' r s ↔ repPubDone st r s := by
      intro r s; unfold repPubDone; simp only [st']
      constructor <;> rintro ⟨q, hw, h4⟩
      · refine ⟨q, hw, ?_⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; simp at h4
        · simpa [h] using h4
      · refine ⟨q, hw, ?_⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hp0] at h4
        · simpa [h] using h4
    have hcnt_eq : ∀ r s, repCntCount st' r s = repCntCount st r s := by
      intro r s; by_cases h : r = r0 ∧ s = s0
      · rcases h with ⟨rfl, rfl⟩; cases q0 <;> simp [repCntCount, st', hp0]
      · exact repCntCount_other h
    have hinFlag_eq : ∀ r s, repInFlagVal st' r s = repInFlagVal st r s := by
      intro r s; by_cases h : repPubDone st r s
      · rw [repInFlagVal_eq_one_iff.mpr ((hpub_iff r s).mpr h), repInFlagVal_eq_one_iff.mpr h]
      · rw [repInFlagVal_eq_zero_iff.mpr (fun h' => h ((hpub_iff r s).mp h')), repInFlagVal_eq_zero_iff.mpr h]
    refine ⟨st', ?_⟩
    refine {
      pcProd := fun r s q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [st', flatProdProg, Next.cursor, repProdPC]
        · dsimp only; rw [Function.update_of_ne (fun hEq => h (prod_inj hEq)), inv.pcProd, hstP_ne _ _ _ h]
      pcRing := fun r => by dsimp only; rw [same_ring_pc_update_prod]; exact inv.pcRing r
      pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hP r0 s0 q0)]; exact inv.pcOther a hP hR
      ringGuard := inv.ringGuard
      winnerSome := fun r s q hw => by
        have hws := inv.winnerSome r s q hw
        refine ⟨?_, ?_⟩
        · by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hstP_eq]
          · simpa [hstP_ne _ _ _ h] using hws.1
        · by_cases h : r = r0 ∧ s = s0 ∧ (!q) = q0
          · rcases h with ⟨rfl, rfl, hq⟩; have h2 := hws.2; rw [hq] at h2; simp [hp0] at h2
          · rw [hstP_ne _ _ _ h]; exact hws.2
      winnerNone := fun r s hw q => by
        have hwn := inv.winnerNone r s hw q
        have hne : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := by
          rintro ⟨rfl, rfl, rfl⟩; rcases hwn with h0 | h1 | ⟨h4, _⟩
          · simp [hp0] at h0
          · simp [hp0] at h1
          · simp [hp0] at h4
        have hne2 : ¬ (r = r0 ∧ s = s0 ∧ (!q) = q0) := by
          rintro ⟨rfl, rfl, hq⟩
          have hwn2 := inv.winnerNone r s hw (!q)
          rw [hq] at hwn2
          rcases hwn2 with h0 | h1 | ⟨h4, _⟩
          · simp [hp0] at h0
          · simp [hp0] at h1
          · simp [hp0] at h4
        rw [hstP_ne _ _ _ hne, hstP_ne _ _ _ hne2]; exact hwn
      ringWaitIn := fun r k hk => (hpub_iff r _).mpr (inv.ringWaitIn r k hk)
      ringWaitRed := inv.ringWaitRed
      xferNotStarted := inv.xferNotStarted
      pendingMem := inv.pendingMem
      pendingNodup := inv.pendingNodup
      inCell := fun r s q hs => inv.inCell r s q ((hst_iff r s q).mp hs)
      cntCell := fun r s => by rw [hcnt_eq]; exact inv.cntCell r s
      inFlagCell := fun r s => by rw [hinFlag_eq]; exact inv.inFlagCell r s
      redFlagCell := inv.redFlagCell
      redFlagZero0 := inv.redFlagZero0
      redCellDeliv := inv.redCellDeliv
      redCellK21 := inv.redCellK21
      outCell := inv.outCell
      frameCell := inv.frameCell
      phaseVal := fun r => by
        rw [trace_append_seg]; exact inv.phaseVal r
      histAllowed := fun j occ hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.histAllowed j occ hprev
        · subst hnew; exact Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩)
      histProdStore := fun r s q hs =>
        let ⟨i, hi⟩ := inv.histProdStore r s q ((hst_iff r s q).mp hs); ⟨i, hist_append_elem_lt hi⟩
      histProdRmw := fun r s q hr => by
        obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q ((hrmw_iff r s q).mp hr)
        exact ⟨i, hist_append_elem_lt hi,
          fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
          fun hw => repHBFromBothProds_append (hW hw)⟩
      histPubSet := fun r s q hw h4 => by
        have hne : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := by rintro ⟨rfl, rfl, rfl⟩; simp [hstP_eq] at h4
        obtain ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw (by simpa [hstP_ne _ _ _ hne] using h4)
        exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
      histWaitIn := fun r k hk => by
        obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk
        exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
      histWaitRed := fun r k hk => by
        obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk
        exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
      histK21 := fun r k hk => let ⟨i, hi⟩ := inv.histK21 r k hk; ⟨i, hist_append_elem_lt hi⟩
      histXferInit := fun r h sI hx => hist_append_elem_lt (inv.histXferInit r h sI hx)
      histXferDeliv := fun r h sI dI hx =>
        let ⟨hd, hlt⟩ := inv.histXferDeliv r h sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
      uniqProdStore := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact (hst_iff r s q).mpr (inv.uniqProdStore j r s q hprev)
        · exact (Set.singleton_ne_empty (flatInAddr r s q) (occ_seg_inj hnew).2.2.symm).elim
      uniqProdRmw := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact (hrmw_iff r s q).mpr (inv.uniqProdRmw j r s q hprev)
        · cases hnew
      uniqProdSet := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · obtain ⟨hw, h4⟩ := inv.uniqProdSet j r s q hprev
          have hne : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := by rintro ⟨rfl, rfl, rfl⟩; simp [hp0] at h4
          exact ⟨hw, by simpa [hstP_ne _ _ _ hne] using h4⟩
        · cases hnew
      uniqWaitIn := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqWaitIn j r k hprev
        · cases hnew
      uniqWaitRed := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqWaitRed j r k hprev
        · cases hnew
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqK21 j r k hprev
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      uniqInit := fun j r h hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqInit j r h hprev
        · cases hnew
      uniqDeliv := fun j r h sI hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqDeliv j r h sI hprev
        · cases hnew
      ordWaitInBeforeInit0 := fun i j r hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
          · cases hnew
        · cases hnew
      ordWaitInBeforeK21 := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · cases hnew
      ordWaitRedBeforeK21 := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · cases hnew
      ordK21BeforeInit := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordK21BeforeInit i j r k hi' hj'
          · cases hnew
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      ordK21Unique := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordK21Unique i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      ordProdStoreUnique := fun i j r s q hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordProdStoreUnique i j r s q hi' hj'
          · exact (Set.singleton_ne_empty _ (occ_seg_inj hnew).2.2.symm).elim
        · exact (Set.singleton_ne_empty _ (occ_seg_inj hnew).2.2.symm).elim
      ordProdSetUnique := fun i j r s q hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordProdSetUnique i j r s q hi' hj'
          · cases hnew
        · cases hnew
    }
  · -- phase 4 -> 5 (`prodStop` idle -> `none`)
    subst hpc; subst code
    simp [flatProdProg, idleSeg] at hrun; subst hrun
    let st' : RepInvState := { st with stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨5, by decide⟩ else st.stP r s q }
    have hstP_ne : ∀ r s q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) → st'.stP r s q = st.stP r s q := fun _ _ _ h => by simp [st', h]
    have hstP_eq : st'.stP r0 s0 q0 = ⟨5, by decide⟩ := by simp [st']
    have hst_iff : ∀ r s q, repProdStored st' r s q ↔ repProdStored st r s q := by
      intro r s q; by_cases h : r = r0 ∧ s = s0 ∧ q = q0
      · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hstP_eq, hp0]
      · simp [repProdStored, hstP_ne _ _ _ h]
    have hrmw_iff : ∀ r s q, repProdRmwed st' r s q ↔ repProdRmwed st r s q := by
      intro r s q; by_cases h : r = r0 ∧ s = s0 ∧ q = q0
      · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdRmwed, hstP_eq, hp0]
      · simp [repProdRmwed, hstP_ne _ _ _ h]
    have hpub_iff : ∀ r s, repPubDone st' r s ↔ repPubDone st r s := by
      intro r s; unfold repPubDone; simp only [st']
      constructor <;> rintro ⟨q, hw, h4⟩
      · refine ⟨q, hw, ?_⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hp0]
        · simpa [h] using h4
      · refine ⟨q, hw, ?_⟩
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; simp
        · simpa [h] using h4
    have hcnt_eq : ∀ r s, repCntCount st' r s = repCntCount st r s := by
      intro r s; by_cases h : r = r0 ∧ s = s0
      · rcases h with ⟨rfl, rfl⟩; cases q0 <;> simp [repCntCount, st', hp0]
      · exact repCntCount_other h
    have hinFlag_eq : ∀ r s, repInFlagVal st' r s = repInFlagVal st r s := by
      intro r s; by_cases h : repPubDone st r s
      · rw [repInFlagVal_eq_one_iff.mpr ((hpub_iff r s).mpr h), repInFlagVal_eq_one_iff.mpr h]
      · rw [repInFlagVal_eq_zero_iff.mpr (fun h' => h ((hpub_iff r s).mp h')), repInFlagVal_eq_zero_iff.mpr h]
    refine ⟨st', ?_⟩
    refine {
      pcProd := fun r s q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [st', flatProdProg, Next.cursor, repProdPC]
        · dsimp only; rw [Function.update_of_ne (fun hEq => h (prod_inj hEq)), inv.pcProd, hstP_ne _ _ _ h]
      pcRing := fun r => by dsimp only; rw [same_ring_pc_update_prod]; exact inv.pcRing r
      pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hP r0 s0 q0)]; exact inv.pcOther a hP hR
      ringGuard := inv.ringGuard
      winnerSome := fun r s q hw => by
        have hws := inv.winnerSome r s q hw
        refine ⟨?_, ?_⟩
        · by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hstP_eq]
          · simpa [hstP_ne _ _ _ h] using hws.1
        · by_cases h : r = r0 ∧ s = s0 ∧ (!q) = q0
          · rcases h with ⟨rfl, rfl, hq⟩; rw [hq]; simp [hstP_eq]
          · rw [hstP_ne _ _ _ h]; exact hws.2
      winnerNone := fun r s hw q => by
        by_cases h : r = r0 ∧ s = s0 ∧ q = q0
        · rcases h with ⟨rfl, rfl, rfl⟩
          have hwn := inv.winnerNone r s hw q
          rcases hwn with h0 | h1 | ⟨_, hle⟩
          · simp [hp0] at h0
          · simp [hp0] at h1
          · refine Or.inr (Or.inr ⟨by simp [hstP_eq], ?_⟩)
            have hne : ¬ (r = r ∧ s = s ∧ (!q) = q) := by cases q <;> simp
            rw [hstP_ne _ _ _ hne]; exact hle
        · have hwn := inv.winnerNone r s hw q
          rw [hstP_ne _ _ _ h]
          rcases hwn with h0 | h1 | ⟨h4, hle⟩
          · exact Or.inl h0
          · exact Or.inr (Or.inl h1)
          · refine Or.inr (Or.inr ⟨h4, ?_⟩)
            by_cases h2 : r = r0 ∧ s = s0 ∧ (!q) = q0
            · rcases h2 with ⟨rfl, rfl, hq⟩; rw [hq] at hle; simp [hp0] at hle
            · rw [hstP_ne _ _ _ h2]; exact hle
      ringWaitIn := fun r k hk => (hpub_iff r _).mpr (inv.ringWaitIn r k hk)
      ringWaitRed := inv.ringWaitRed
      xferNotStarted := inv.xferNotStarted
      pendingMem := inv.pendingMem
      pendingNodup := inv.pendingNodup
      inCell := fun r s q hs => inv.inCell r s q ((hst_iff r s q).mp hs)
      cntCell := fun r s => by rw [hcnt_eq]; exact inv.cntCell r s
      inFlagCell := fun r s => by rw [hinFlag_eq]; exact inv.inFlagCell r s
      redFlagCell := inv.redFlagCell
      redFlagZero0 := inv.redFlagZero0
      redCellDeliv := inv.redCellDeliv
      redCellK21 := inv.redCellK21
      outCell := inv.outCell
      frameCell := inv.frameCell
      phaseVal := fun r => by
        rw [trace_append_seg]; exact inv.phaseVal r
      histAllowed := fun j occ hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.histAllowed j occ hprev
        · subst hnew; exact Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩)
      histProdStore := fun r s q hs =>
        let ⟨i, hi⟩ := inv.histProdStore r s q ((hst_iff r s q).mp hs); ⟨i, hist_append_elem_lt hi⟩
      histProdRmw := fun r s q hr => by
        obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q ((hrmw_iff r s q).mp hr)
        exact ⟨i, hist_append_elem_lt hi,
          fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
          fun hw => repHBFromBothProds_append (hW hw)⟩
      histPubSet := fun r s q hw h4 => by
        have h4' : 4 ≤ (st.stP r s q).val := by
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hp0]
          · simpa [hstP_ne _ _ _ h] using h4
        obtain ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4'
        exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
      histWaitIn := fun r k hk => by
        obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk
        exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
      histWaitRed := fun r k hk => by
        obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk
        exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
      histK21 := fun r k hk => let ⟨i, hi⟩ := inv.histK21 r k hk; ⟨i, hist_append_elem_lt hi⟩
      histXferInit := fun r h sI hx => hist_append_elem_lt (inv.histXferInit r h sI hx)
      histXferDeliv := fun r h sI dI hx =>
        let ⟨hd, hlt⟩ := inv.histXferDeliv r h sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
      uniqProdStore := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact (hst_iff r s q).mpr (inv.uniqProdStore j r s q hprev)
        · exact (Set.singleton_ne_empty (flatInAddr r s q) (occ_seg_inj hnew).2.2.symm).elim
      uniqProdRmw := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact (hrmw_iff r s q).mpr (inv.uniqProdRmw j r s q hprev)
        · cases hnew
      uniqProdSet := fun j r s q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · obtain ⟨hw, h4⟩ := inv.uniqProdSet j r s q hprev
          refine ⟨hw, ?_⟩
          by_cases h : r = r0 ∧ s = s0 ∧ q = q0
          · rcases h with ⟨rfl, rfl, rfl⟩; simp [hstP_eq]
          · simpa [hstP_ne _ _ _ h] using h4
        · cases hnew
      uniqWaitIn := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqWaitIn j r k hprev
        · cases hnew
      uniqWaitRed := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqWaitRed j r k hprev
        · cases hnew
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqK21 j r k hprev
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      uniqInit := fun j r h hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqInit j r h hprev
        · cases hnew
      uniqDeliv := fun j r h sI hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqDeliv j r h sI hprev
        · cases hnew
      ordWaitInBeforeInit0 := fun i j r hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
          · cases hnew
        · cases hnew
      ordWaitInBeforeK21 := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · cases hnew
      ordWaitRedBeforeK21 := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · cases hnew
      ordK21BeforeInit := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordK21BeforeInit i j r k hi' hj'
          · cases hnew
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      ordK21Unique := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordK21Unique i j r k hi' hj'
          · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
        · exact (prod_ne_ring r0 s0 r q0 (occ_seg_inj hnew).1).elim
      ordProdStoreUnique := fun i j r s q hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordProdStoreUnique i j r s q hi' hj'
          · exact (Set.singleton_ne_empty _ (occ_seg_inj hnew).2.2.symm).elim
        · exact (Set.singleton_ne_empty _ (occ_seg_inj hnew).2.2.symm).elim
      ordProdSetUnique := fun i j r s q hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordProdSetUnique i j r s q hi' hj'
          · cases hnew
        · cases hnew
    }

/-! ## Step 2: Ring consumer segment transitions (all 12 non-K21 + 2 in-place K21 + 1 out-of-place K21) -/

private theorem step_ring_nonK21 {w vals init st c r0 st0 seg0 mem0}
    (inv : RepInvAt w vals init st c)
    (atPC : c.pc (ring r0) = some (.ready (.ring st0)))
    (code : seg0 = (repairedRingProg r0).segment (.ring st0))
    (hrun : seg0.run c.mem = some mem0)
    (hNonK21 : st0 ≠ .s1K21SyncBump ∧ st0 ≠ .s2K21SyncBump ∧ st0 ≠ .s3K21Out) :
    ∃ st', RepInvAt w vals init st' { c with
      mem := mem0,
      history := c.history ++ [.segment (ring r0) (seg0.reads c.mem) (seg0.writes c.mem)],
      pc := Function.update c.pc (ring r0) ((repairedRingProg r0).next (.ring st0) c.mem).cursor } := by
  have hpc := inv.pcRing r0
  rw [atPC] at hpc
  have hg : ringStageGuard r0 st0 (c.mem.view (ring r0)) := ring_guard_of_ready hpc.symm (inv.ringGuard r0)
  obtain ⟨σ', hrun', hreads, hwrites, hcells, hg', hloc⟩ :=
    repairedRingProg_nonK21_run r0 st0 c.mem hNonK21 hg
  subst code; rw [hrun'] at hrun; cases hrun
  have heven : (st.stR r0).val = 0 ∨ (st.stR r0).val = 2 ∨ (st.stR r0).val = 4 ∨
      (st.stR r0).val = 6 ∨ (st.stR r0).val = 10 ∨ (st.stR r0).val = 12 ∨
      (st.stR r0).val = 14 ∨ (st.stR r0).val = 16 ∨ (st.stR r0).val = 20 ∨
      (st.stR r0).val = 22 ∨ (st.stR r0).val = 24 ∨ (st.stR r0).val = 26 := by
    have hcases := ring_phase_of_even hpc.symm
    rcases hcases with ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _⟩ | ⟨_, rfl⟩ | ⟨h, _⟩ | ⟨h, _⟩ |
      ⟨h, _⟩ | ⟨h, _⟩ | ⟨_, rfl⟩ | ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _⟩ | ⟨_, rfl⟩
    all_goals first | simp [h] | exact (hNonK21.1 rfl).elim | exact (hNonK21.2.1 rfl).elim | exact (hNonK21.2.2 rfl).elim
  have hpLt : (st.stR r0).val + 1 < 30 := by omega
  obtain ⟨hWI, hWR, hPut, hK21, hPh⟩ := phase_thresholds_same_of_even_nonK21 heven hpLt
  have hem : ∃ e, ringStageEmit r0 st0 = some e := by
    cases st0 with
    | s3K21Out => exact (hNonK21.2.2 rfl).elim
    | _ => exact ⟨_, rfl⟩
  obtain ⟨em, hemEq⟩ := hem
  have hnext : ((repairedRingProg r0).next (.ring st0) c.mem).cursor =
      some (.waiting em [] (fun _ => .ring st0.next)) := by
    rw [repairedRingProg_next_eq r0 st0 c.mem hg, hemEq]; rfl
  let st' : RepInvState := { st with stR := fun r => if r = r0 then ⟨(st.stR r0).val + 1, hpLt⟩ else st.stR r }
  refine ⟨st', ?_⟩
  refine {
    pcProd := fun r s q => by dsimp only; rw [same_prod_pc_update_ring]; exact inv.pcProd r s q
    pcRing := fun r => by
      by_cases h : r = r0
      · subst h; simp only [Function.update_self, hnext, st', ↓reduceIte]
        exact (repRingPC_ready_next hpc.symm hpLt hemEq).symm
      · dsimp only; rw [Function.update_of_ne (fun hEq => h (ring_inj hEq)), inv.pcRing]; simp [st', h]
    pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hR r0)]; exact inv.pcOther a hP hR
    ringGuard := fun r => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte]
        exact ring_guard_next_of_ready hpc.symm hpLt hg'
      · simp only [st', h, ↓reduceIte]
        exact (sameLocal_repRingGuardAt r (st.stR r) (hloc (ring r) (fun hEq => h (ring_inj hEq)))).mp (inv.ringGuard r)
    winnerSome := inv.winnerSome
    winnerNone := inv.winnerNone
    ringWaitIn := fun r k hk => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte] at hk; exact inv.ringWaitIn r k ((hWI k).mp hk)
      · simp only [st', h, ↓reduceIte] at hk; exact inv.ringWaitIn r k hk
    ringWaitRed := fun r k hk => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte] at hk; exact inv.ringWaitRed r k ((hWR k).mp hk)
      · simp only [st', h, ↓reduceIte] at hk; exact inv.ringWaitRed r k hk
    xferNotStarted := fun r hh => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte]; rw [hPut hh]; exact inv.xferNotStarted r hh
      · simp only [st', h, ↓reduceIte]; exact inv.xferNotStarted r hh
    pendingMem := inv.pendingMem
    pendingNodup := inv.pendingNodup
    inCell := fun r s q hs => by rw [hcells]; exact inv.inCell r s q hs
    cntCell := fun r s => by rw [hcells]; exact inv.cntCell r s
    inFlagCell := fun r s => by rw [hcells]; exact inv.inFlagCell r s
    redFlagCell := fun r k => by dsimp only; rw [hcells]; exact inv.redFlagCell r k
    redFlagZero0 := fun r => by rw [hcells]; exact inv.redFlagZero0 r
    redCellDeliv := fun r k q hd hlt => by
      rw [hcells]
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte] at hlt
        exact inv.redCellDeliv r k q hd (by have := hK21 k; omega)
      · simp only [st', h, ↓reduceIte] at hlt; exact inv.redCellDeliv r k q hd hlt
    redCellK21 := fun r k q hge => by
      rw [hcells]
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte] at hge
        exact inv.redCellK21 r k q ((hK21 ⟨k.val, by omega⟩).mp hge)
      · simp only [st', h, ↓reduceIte] at hge; exact inv.redCellK21 r k q hge
    outCell := fun r q hge => by
      rw [hcells]
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte] at hge
        exact inv.outCell r q ((hK21 ⟨2, by decide⟩).mp hge)
      · simp only [st', h, ↓reduceIte] at hge; exact inv.outCell r q hge
    frameCell := fun p hnw => by rw [hcells]; exact inv.frameCell p hnw
    phaseVal := fun r => by
      rw [trace_append_seg, inv.phaseVal r]
      by_cases h : r = r0
      · subst h; simp [st', hPh]
      · simp [st', h]
    histAllowed := fun j occ hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.histAllowed j occ hprev
      · subst hnew; rw [hreads, hwrites]; exact by simp [RepAllowedOcc]
    histProdStore := fun r s q hs => let ⟨i, hi⟩ := inv.histProdStore r s q hs; ⟨i, hist_append_elem_lt hi⟩
    histProdRmw := fun r s q hr => by
      obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q hr
      exact ⟨i, hist_append_elem_lt hi,
        fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
        fun hw => repHBFromBothProds_append (hW hw)⟩
    histPubSet := fun r s q hw h4 =>
      let ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4; ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
    histWaitIn := fun r k hk => by
      have hk' : repWaitInDonePh k ≤ (st.stR r).val := by
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte] at hk; exact (hWI k).mp hk
        · simpa [st', h] using hk
      obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk'
      exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
    histWaitRed := fun r k hk => by
      have hk' : repWaitRedDonePh k ≤ (st.stR r).val := by
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte] at hk; exact (hWR k).mp hk
        · simpa [st', h] using hk
      obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk'
      exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
    histK21 := fun r k hk => by
      have hk' : repK21DonePh k ≤ (st.stR r).val := by
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte] at hk; exact (hK21 k).mp hk
        · simpa [st', h] using hk
      obtain ⟨i, hi⟩ := inv.histK21 r k hk'; exact ⟨i, hist_append_elem_lt hi⟩
    histXferInit := fun r hh sI hx => hist_append_elem_lt (inv.histXferInit r hh sI hx)
    histXferDeliv := fun r hh sI dI hx =>
      let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
    uniqProdStore := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdStore j r s q hprev
      · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
    uniqProdRmw := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdRmw j r s q hprev
      · cases hnew
    uniqProdSet := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdSet j r s q hprev
      · cases hnew
    uniqWaitIn := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqWaitIn j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; exact (hWI k).mpr h0
        · simp [st', h, h0]
      · cases hnew
    uniqWaitRed := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqWaitRed j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; exact (hWR k).mpr h0
        · simp [st', h, h0]
      · cases hnew
    uniqK21 := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqK21 j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; exact (hK21 k).mpr h0
        · simp [st', h, h0]
      · have hr := (occ_seg_inj hnew).2.1; rw [hreads] at hr; exact (set_insert_ne_empty _ _ hr.symm).elim
    uniqInit := fun j r hh hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqInit j r hh hprev
      · cases hnew
    uniqDeliv := fun j r hh sI hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqDeliv j r hh sI hprev
      · cases hnew
    ordWaitInBeforeInit0 := fun i j r hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
        · cases hnew
      · cases hnew
    ordWaitInBeforeK21 := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
        · have hr := (occ_seg_inj hnew).2.1; rw [hreads] at hr; exact (set_insert_ne_empty _ _ hr.symm).elim
      · cases hnew
    ordWaitRedBeforeK21 := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
        · have hr := (occ_seg_inj hnew).2.1; rw [hreads] at hr; exact (set_insert_ne_empty _ _ hr.symm).elim
      · cases hnew
    ordK21BeforeInit := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordK21BeforeInit i j r k hi' hj'
        · cases hnew
      · have hr := (occ_seg_inj hnew).2.1; rw [hreads] at hr; exact (set_insert_ne_empty _ _ hr.symm).elim
    ordK21Unique := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordK21Unique i j r k hi' hj'
        · have hr := (occ_seg_inj hnew).2.1; rw [hreads] at hr; exact (set_insert_ne_empty _ _ hr.symm).elim
      · have hr := (occ_seg_inj hnew).2.1; rw [hreads] at hr; exact (set_insert_ne_empty _ _ hr.symm).elim
    ordProdStoreUnique := fun i j r s q hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordProdStoreUnique i j r s q hi' hj'
        · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
      · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
    ordProdSetUnique := fun i j r s q hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordProdSetUnique i j r s q hi' hj'
        · cases hnew
      · cases hnew
  }

private theorem step_ring_k21InPlace {w vals init st c r0 seg0 mem0} (k0 : Fin 2)
    (inv : RepInvAt w vals init st c)
    (atPC : c.pc (ring r0) = some (.ready (.ring (if k0.val = 0 then .s1K21SyncBump else .s2K21SyncBump))))
    (code : seg0 = (repairedRingProg r0).segment (.ring (if k0.val = 0 then .s1K21SyncBump else .s2K21SyncBump)))
    (hrun : seg0.run c.mem = some mem0) :
    ∃ st', RepInvAt w vals init st' { c with
      mem := mem0,
      history := c.history ++ [.segment (ring r0) (seg0.reads c.mem) (seg0.writes c.mem)],
      pc := Function.update c.pc (ring r0)
        ((repairedRingProg r0).next (.ring (if k0.val = 0 then .s1K21SyncBump else .s2K21SyncBump)) c.mem).cursor } := by
  let st0 : RingStage := if k0.val = 0 then .s1K21SyncBump else .s2K21SyncBump
  let seg := segOf r0 ⟨k0.val + 1, by omega⟩
  have hpc := inv.pcRing r0
  rw [atPC] at hpc
  have hpVal : (st.stR r0).val = if k0.val = 0 then 8 else 18 := by
    fin_cases k0
    · have hc := ring_phase_of_even hpc.symm
      rcases hc with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨h, _⟩ | ⟨_, h⟩ | ⟨_, h⟩ |
        ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      all_goals first | exact h | cases h
    · have hc := ring_phase_of_even hpc.symm
      rcases hc with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ |
        ⟨_, h⟩ | ⟨_, h⟩ | ⟨h, _⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      all_goals first | exact h | cases h
  have hg : ringStageGuard r0 st0 (c.mem.view (ring r0)) := ring_guard_of_ready hpc.symm (inv.ringGuard r0)
  -- Values in flatIn and flatRed are ready because waitIn and waitRed have passed
  have hwi : repWaitInDonePh ⟨k0.val + 1, by omega⟩ ≤ (st.stR r0).val := by
    fin_cases k0 <;> simp [repWaitInDonePh, hpVal]
  obtain ⟨qW, hw, _⟩ := inv.ringWaitIn r0 ⟨k0.val + 1, by omega⟩ hwi
  have hws := inv.winnerSome r0 seg qW hw
  have hsF : repProdStored st r0 seg Bool.false := by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega
  have hsT : repProdStored st r0 seg Bool.true := by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega
  have hwr : repWaitRedDonePh ⟨k0.val, by omega⟩ ≤ (st.stR r0).val := by
    fin_cases k0 <;> simp [repWaitRedDonePh, hpVal]
  have hdel := inv.ringWaitRed r0 ⟨k0.val, by omega⟩ hwr
  have hltK : (st.stR r0).val < repK21DonePh ⟨k0.val, by omega⟩ := by
    fin_cases k0 <;> simp [repK21DonePh, hpVal]
  have ha0 := inv.inCell r0 seg Bool.false hsF
  have ha1 := inv.inCell r0 seg Bool.true hsT
  have hb0 := inv.redCellDeliv r0 ⟨k0.val, by omega⟩ Bool.false hdel hltK
  have hb1 := inv.redCellDeliv r0 ⟨k0.val, by omega⟩ Bool.true hdel hltK
  obtain ⟨σ', hrun', hreads, hwrites, hdst0, hdst1, hframe, hg', hloc⟩ :=
    repairedRingProg_k21InPlace_run r0 k0 c.mem _ _ _ _ hg ha0 ha1 hb0 hb1
  subst code; rw [hrun'] at hrun; cases hrun
  have hrank : rankOf seg ⟨k0.val + 1, by omega⟩ = r0 := rankOf_segOf r0 ⟨k0.val + 1, by omega⟩
  have hsum0 : vals r0 seg Bool.false + partialSum vals seg ⟨k0.val, by omega⟩ Bool.false =
      partialSum vals seg ⟨k0.val + 1, by omega⟩ Bool.false := by
    rw [← hrank]; exact partialSum_step vals seg ⟨k0.val, by omega⟩ Bool.false
  have hsum1 : vals r0 seg Bool.true + partialSum vals seg ⟨k0.val, by omega⟩ Bool.true =
      partialSum vals seg ⟨k0.val + 1, by omega⟩ Bool.true := by
    rw [← hrank]; exact partialSum_step vals seg ⟨k0.val, by omega⟩ Bool.true
  rw [hsum0] at hdst0; rw [hsum1] at hdst1
  have hpLt : (st.stR r0).val + 1 < 30 := by fin_cases k0 <;> simp at hpVal <;> omega
  have hnext : ((repairedRingProg r0).next (.ring st0) c.mem).cursor =
      some (.waiting (syncBumpEmit r0) [] (fun _ => .ring st0.next)) := by
    rw [repairedRingProg_next_eq r0 st0 c.mem hg]
    fin_cases k0 <;> rfl
  let st' : RepInvState := { st with stR := fun r => if r = r0 then ⟨(st.stR r0).val + 1, hpLt⟩ else st.stR r }
  have hWI : ∀ k : Fin 4, repWaitInDonePh k ≤ (st.stR r0).val + 1 ↔ repWaitInDonePh k ≤ (st.stR r0).val := by
    intro k; fin_cases k0 <;> fin_cases k <;> simp [repWaitInDonePh, hpVal]
  have hWR : ∀ k : Fin 3, repWaitRedDonePh k ≤ (st.stR r0).val + 1 ↔ repWaitRedDonePh k ≤ (st.stR r0).val := by
    intro k; fin_cases k0 <;> fin_cases k <;> simp [repWaitRedDonePh, hpVal]
  have hPut : ∀ hh : Fin 3, (st.stR r0).val + 1 < repPutDonePh hh ↔ (st.stR r0).val < repPutDonePh hh := by
    intro hh; fin_cases k0 <;> fin_cases hh <;> simp [repPutDonePh, hpVal]
  refine ⟨st', ?_⟩
  refine {
    pcProd := fun r s q => by dsimp only; rw [same_prod_pc_update_ring]; exact inv.pcProd r s q
    pcRing := fun r => by
      by_cases h : r = r0
      · subst h; dsimp only [st']; dsimp only [st0] at hnext
        simp only [Function.update_self, hnext]
        have hstep := repRingPC_ready_next hpc.symm hpLt (by fin_cases k0 <;> rfl)
        exact hstep.symm
      · dsimp only; rw [Function.update_of_ne (fun hEq => h (ring_inj hEq)), inv.pcRing]; simp [st', h]
    pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hR r0)]; exact inv.pcOther a hP hR
    ringGuard := fun r => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte]; exact ring_guard_next_of_ready hpc.symm hpLt hg'
      · simp only [st', h, ↓reduceIte]
        exact (sameLocal_repRingGuardAt r (st.stR r) (hloc (ring r) (fun hEq => h (ring_inj hEq)))).mp (inv.ringGuard r)
    winnerSome := inv.winnerSome
    winnerNone := inv.winnerNone
    ringWaitIn := fun r k hk => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte] at hk; exact inv.ringWaitIn r k ((hWI k).mp hk)
      · simp only [st', h, ↓reduceIte] at hk; exact inv.ringWaitIn r k hk
    ringWaitRed := fun r k hk => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte] at hk; exact inv.ringWaitRed r k ((hWR k).mp hk)
      · simp only [st', h, ↓reduceIte] at hk; exact inv.ringWaitRed r k hk
    xferNotStarted := fun r hh => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte]; rw [hPut hh]; exact inv.xferNotStarted r hh
      · simp only [st', h, ↓reduceIte]; exact inv.xferNotStarted r hh
    pendingMem := inv.pendingMem
    pendingNodup := inv.pendingNodup
    inCell := fun r s q hs => by
      rw [hframe _ (flatInAddr_ne_flatRedAddr r s r0 seg q Bool.false) (flatInAddr_ne_flatRedAddr r s r0 seg q Bool.true)]
      exact inv.inCell r s q hs
    cntCell := fun r s => by
      rw [hframe _ (flatRedAddr_ne_cntAddr r0 seg r s Bool.false).symm (flatRedAddr_ne_cntAddr r0 seg r s Bool.true).symm]
      exact inv.cntCell r s
    inFlagCell := fun r s => by
      rw [hframe _ (flatRedAddr_ne_inFlagAddr r0 seg r s Bool.false).symm (flatRedAddr_ne_inFlagAddr r0 seg r s Bool.true).symm]
      exact inv.inFlagCell r s
    redFlagCell := fun r k => by
      dsimp only
      rw [hframe _ (flatRedAddr_ne_redFlagAddr r0 seg r _ Bool.false).symm (flatRedAddr_ne_redFlagAddr r0 seg r _ Bool.true).symm]
      exact inv.redFlagCell r k
    redFlagZero0 := fun r => by
      rw [hframe _ (flatRedAddr_ne_redFlagAddr r0 seg r _ Bool.false).symm (flatRedAddr_ne_redFlagAddr r0 seg r _ Bool.true).symm]
      exact inv.redFlagZero0 r
    redCellDeliv := fun r k q hd hlt => by
      by_cases h : r = r0 ∧ k.val = k0.val
      · rcases h with ⟨rfl, hkEq⟩
        simp only [st', ↓reduceIte] at hlt
        fin_cases k0 <;> fin_cases k <;> simp [repK21DonePh, hpVal] at hkEq hlt
      · have hne : ∀ q', flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ flatRedAddr r0 seg q' := by
          intro q' hEq
          obtain ⟨rfl, hsEq, _⟩ := flatRedAddr_inj hEq
          have := congrArg (stageOf r) hsEq
          rw [stageOf_segOf, stageOf_segOf] at this
          have hve := congrArg Fin.val this; simp at hve
          exact h ⟨rfl, hve⟩
        rw [hframe _ (hne Bool.false) (hne Bool.true)]
        have hlt' : (st.stR r).val < repK21DonePh k := by
          by_cases hr : r = r0
          · subst hr; simp only [st', ↓reduceIte] at hlt; omega
          · simpa [st', hr] using hlt
        exact inv.redCellDeliv r k q hd hlt'
    redCellK21 := fun r k q hge => by
      by_cases h : r = r0 ∧ k.val = k0.val
      · rcases h with ⟨rfl, hkEq⟩
        have hk : k = k0 := Fin.ext hkEq; subst hk
        cases q
        · exact hdst0
        · exact hdst1
      · have hne : ∀ q', flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ flatRedAddr r0 seg q' := by
          intro q' hEq
          obtain ⟨rfl, hsEq, _⟩ := flatRedAddr_inj hEq
          have := congrArg (stageOf r) hsEq
          rw [stageOf_segOf, stageOf_segOf] at this
          have hve := congrArg Fin.val this; simp at hve
          exact h ⟨rfl, hve⟩
        rw [hframe _ (hne Bool.false) (hne Bool.true)]
        have hge' : repK21DonePh ⟨k.val, by omega⟩ ≤ (st.stR r).val := by
          by_cases hr : r = r0
          · subst hr; simp only [st', ↓reduceIte] at hge
            fin_cases k0 <;> fin_cases k <;> simp [repK21DonePh, hpVal] at h hge ⊢
          · simpa [st', hr] using hge
        exact inv.redCellK21 r k q hge'
    outCell := fun r q hge => by
      rw [hframe _ (flatRedAddr_ne_outAddr r0 seg r Bool.false q).symm (flatRedAddr_ne_outAddr r0 seg r Bool.true q).symm]
      have hge' : repK21DonePh ⟨2, by decide⟩ ≤ (st.stR r).val := by
        by_cases hr : r = r0
        · subst hr; simp only [st', ↓reduceIte] at hge
          fin_cases k0 <;> simp [repK21DonePh, hpVal] at hge
        · simpa [st', hr] using hge
      exact inv.outCell r q hge'
    frameCell := fun p hnw => by
      rw [hframe p (fun hEq => hnw (Or.inr (Or.inl ⟨r0, seg, Bool.false, hEq⟩)))
        (fun hEq => hnw (Or.inr (Or.inl ⟨r0, seg, Bool.true, hEq⟩)))]
      exact inv.frameCell p hnw
    phaseVal := fun r => by
      rw [trace_append_seg, inv.phaseVal r]
      by_cases h : r = r0
      · subst h; fin_cases k0 <;> simp [st', repPhaseCount, hpVal]
      · simp [st', h]
    histAllowed := fun j occ hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.histAllowed j occ hprev
      · subst hnew; rw [hreads, hwrites]
        right; right; right; right; right; left
        refine ⟨r0, ⟨k0.val, by omega⟩, ?_⟩
        have hne2 : ¬ (k0.val = 2) := by omega
        simp [hne2]
    histProdStore := fun r s q hs => let ⟨i, hi⟩ := inv.histProdStore r s q hs; ⟨i, hist_append_elem_lt hi⟩
    histProdRmw := fun r s q hr => by
      obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q hr
      exact ⟨i, hist_append_elem_lt hi,
        fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
        fun hw => repHBFromBothProds_append (hW hw)⟩
    histPubSet := fun r s q hw h4 =>
      let ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4; ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
    histWaitIn := fun r k hk => by
      have hk' : repWaitInDonePh k ≤ (st.stR r).val := by
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte] at hk; exact (hWI k).mp hk
        · simpa [st', h] using hk
      obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk'
      exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
    histWaitRed := fun r k hk => by
      have hk' : repWaitRedDonePh k ≤ (st.stR r).val := by
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte] at hk; exact (hWR k).mp hk
        · simpa [st', h] using hk
      obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk'
      exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
    histK21 := fun r k hk => by
      by_cases h : r = r0 ∧ k.val = k0.val
      · rcases h with ⟨rfl, hkEq⟩
        have hk2 : ¬ (k.val = 2) := by omega
        refine ⟨c.history.length, ?_⟩
        simp only [hk2, ↓reduceIte, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero]
        rw [hreads, hwrites]; congr 2 <;> simp [hkEq]
      · have hk' : repK21DonePh k ≤ (st.stR r).val := by
          by_cases hr : r = r0
          · subst hr; simp only [st', ↓reduceIte] at hk
            fin_cases k0 <;> fin_cases k <;> simp [repK21DonePh, hpVal] at h hk ⊢
          · simpa [st', hr] using hk
        obtain ⟨i, hi⟩ := inv.histK21 r k hk'; exact ⟨i, hist_append_elem_lt hi⟩
    histXferInit := fun r hh sI hx => hist_append_elem_lt (inv.histXferInit r hh sI hx)
    histXferDeliv := fun r hh sI dI hx =>
      let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
    uniqProdStore := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdStore j r s q hprev
      · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
    uniqProdRmw := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdRmw j r s q hprev
      · cases hnew
    uniqProdSet := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdSet j r s q hprev
      · cases hnew
    uniqWaitIn := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqWaitIn j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; exact (hWI k).mpr h0
        · simp [st', h, h0]
      · cases hnew
    uniqWaitRed := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqWaitRed j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; exact (hWR k).mpr h0
        · simp [st', h, h0]
      · cases hnew
    uniqK21 := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqK21 j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; omega
        · simp [st', h, h0]
      · obtain ⟨ha, _, hw⟩ := occ_seg_inj hnew
        have hrEq : r0 = r := ring_inj ha
        subst hrEq
        rw [hwrites] at hw
        have hmem : flatRedAddr r0 seg Bool.false ∈ (if k.val = 2 then ({outAddr r0 Bool.false, outAddr r0 Bool.true} : Set Addr)
            else {flatRedAddr r0 (segOf r0 ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩) Bool.false, flatRedAddr r0 (segOf r0 ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩) Bool.true}) := by
          rw [← hw]; exact Or.inl rfl
        split at hmem
        · rcases hmem with h1 | h2
          · exact (flatRedAddr_ne_outAddr _ _ _ _ _ h1).elim
          · exact (flatRedAddr_ne_outAddr _ _ _ _ _ h2).elim
        · rcases hmem with h1 | h2
          · have hsEq := (flatRedAddr_inj h1).2.1
            have := congrArg (stageOf r0) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
            have hkEq : k0.val = k.val := by simpa using congrArg Fin.val this
            fin_cases k0 <;> fin_cases k <;> simp [st', repK21DonePh, hpVal] at hkEq ⊢
          · have hsEq := (flatRedAddr_inj h2).2.1
            have := congrArg (stageOf r0) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
            have hkEq : k0.val = k.val := by simpa using congrArg Fin.val this
            fin_cases k0 <;> fin_cases k <;> simp [st', repK21DonePh, hpVal] at hkEq ⊢
    uniqInit := fun j r hh hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqInit j r hh hprev
      · cases hnew
    uniqDeliv := fun j r hh sI hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqDeliv j r hh sI hprev
      · cases hnew
    ordWaitInBeforeInit0 := fun i j r hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
        · cases hnew
      · cases hnew
    ordWaitInBeforeK21 := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
        · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
        · exact hlt
      · cases hnew
    ordWaitRedBeforeK21 := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
        · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
        · exact hlt
      · cases hnew
    ordK21BeforeInit := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordK21BeforeInit i j r k hi' hj'
        · cases hnew
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew2⟩
        · obtain ⟨ha, _, hw⟩ := occ_seg_inj hnew
          have hrEq : r0 = r := ring_inj ha; subst hrEq
          rw [hwrites] at hw
          have hmem : flatRedAddr r0 seg Bool.false ∈ ({flatRedAddr r0 (segOf r0 ⟨k.val + 1, Nat.succ_lt_succ (Nat.lt_trans k.isLt (by decide))⟩) Bool.false,
              flatRedAddr r0 (segOf r0 ⟨k.val + 1, Nat.succ_lt_succ (Nat.lt_trans k.isLt (by decide))⟩) Bool.true} : Set Addr) := by
            rw [← hw]; exact Or.inl rfl
          have hkEq : k0.val = k.val := by
            rcases hmem with h1 | h2
            · have := congrArg (stageOf r0) (flatRedAddr_inj h1).2.1; rw [stageOf_segOf, stageOf_segOf] at this
              simpa using congrArg Fin.val this
            · have := congrArg (stageOf r0) (flatRedAddr_inj h2).2.1; rw [stageOf_segOf, stageOf_segOf] at this
              simpa using congrArg Fin.val this
          have hns : st.xfer r0 ⟨k.val + 1, by omega⟩ = .notStarted :=
            (inv.xferNotStarted r0 ⟨k.val + 1, by omega⟩).mp (by fin_cases k0 <;> fin_cases k <;> simp [repPutDonePh, hpVal] at hkEq ⊢)
          rcases inv.uniqInit j r0 ⟨k.val + 1, by omega⟩ hj' with h1 | ⟨_, h1⟩ <;> (rw [hns] at h1; cases h1)
        · cases hnew2
    ordK21Unique := fun i j r k hi hj => by
      have hnotBefore : ∀ idx : Nat, c.history[idx]? = some (.segment (ring r0)
          {flatInAddr r0 seg Bool.false, flatInAddr r0 seg Bool.true,
           flatRedAddr r0 seg Bool.false, flatRedAddr r0 seg Bool.true}
          {flatRedAddr r0 seg Bool.false, flatRedAddr r0 seg Bool.true}) → False := by
        intro idx hidx
        have hge := inv.uniqK21 idx r0 ⟨k0.val, by omega⟩ (by
          have hne2 : ¬ (k0.val = 2) := by omega
          simpa [hne2, seg] using hidx)
        omega
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
        · exact inv.ordK21Unique i j r k hi' hj'
        · rw [← hnew, hreads, hwrites] at hi'
          exact (hnotBefore i hi').elim
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
        · rw [← hnew, hreads, hwrites] at hj'
          exact (hnotBefore j hj').elim
        · rfl
    ordProdStoreUnique := fun i j r s q hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordProdStoreUnique i j r s q hi' hj'
        · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
      · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
    ordProdSetUnique := fun i j r s q hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordProdSetUnique i j r s q hi' hj'
        · cases hnew
      · cases hnew
  }

private theorem step_ring_k21Out {w vals init st c r0 seg0 mem0}
    (inv : RepInvAt w vals init st c)
    (atPC : c.pc (ring r0) = some (.ready (.ring .s3K21Out)))
    (code : seg0 = (repairedRingProg r0).segment (.ring .s3K21Out))
    (hrun : seg0.run c.mem = some mem0) :
    ∃ st', RepInvAt w vals init st' { c with
      mem := mem0,
      history := c.history ++ [.segment (ring r0) (seg0.reads c.mem) (seg0.writes c.mem)],
      pc := Function.update c.pc (ring r0) ((repairedRingProg r0).next (.ring .s3K21Out) c.mem).cursor } := by
  have hpc := inv.pcRing r0
  rw [atPC] at hpc
  have hpVal : (st.stR r0).val = 28 := by
    have hc := ring_phase_of_even hpc.symm
    rcases hc with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ |
      ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨h, _⟩
    all_goals first | exact h | cases h
  have hg : ringStageGuard r0 .s3K21Out (c.mem.view (ring r0)) := ring_guard_of_ready hpc.symm (inv.ringGuard r0)
  have hseg3 : segOf r0 ⟨3, by decide⟩ = r0 := segOf_last r0
  have hwi : repWaitInDonePh ⟨3, by decide⟩ ≤ (st.stR r0).val := by simp [repWaitInDonePh, hpVal]
  obtain ⟨qW, hw, _⟩ := inv.ringWaitIn r0 ⟨3, by decide⟩ hwi
  rw [hseg3] at hw
  have hws := inv.winnerSome r0 r0 qW hw
  have hsF : repProdStored st r0 r0 Bool.false := by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega
  have hsT : repProdStored st r0 r0 Bool.true := by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega
  have hwr : repWaitRedDonePh ⟨2, by decide⟩ ≤ (st.stR r0).val := by simp [repWaitRedDonePh, hpVal]
  have hdel := inv.ringWaitRed r0 ⟨2, by decide⟩ hwr
  have hltK : (st.stR r0).val < repK21DonePh ⟨2, by decide⟩ := by simp [repK21DonePh, hpVal]
  have ha0 := inv.inCell r0 r0 Bool.false hsF
  have ha1 := inv.inCell r0 r0 Bool.true hsT
  have hb0 : c.mem.cell (flatRedAddr r0 r0 Bool.false) = .of .bf16 (some (partialSum vals r0 ⟨2, by decide⟩ Bool.false)) := by
    have h0 := inv.redCellDeliv r0 ⟨2, by decide⟩ Bool.false hdel hltK
    dsimp only at h0; rwa [hseg3] at h0
  have hb1 : c.mem.cell (flatRedAddr r0 r0 Bool.true) = .of .bf16 (some (partialSum vals r0 ⟨2, by decide⟩ Bool.true)) := by
    have h1 := inv.redCellDeliv r0 ⟨2, by decide⟩ Bool.true hdel hltK
    dsimp only at h1; rwa [hseg3] at h1
  obtain ⟨σ', hrun', hreads, hwrites, hdst0, hdst1, hframe, hloc⟩ :=
    repairedRingProg_k21Out_run r0 c.mem _ _ _ _ hg ha0 ha1 hb0 hb1
  subst code; rw [hrun'] at hrun; cases hrun
  have hrank : rankOf r0 ⟨3, by decide⟩ = r0 := by
    have h := rankOf_segOf r0 ⟨3, by decide⟩; rwa [hseg3] at h
  have hsum0 : vals r0 r0 Bool.false + partialSum vals r0 ⟨2, by decide⟩ Bool.false =
      partialSum vals r0 ⟨3, by decide⟩ Bool.false := by
    have h := partialSum_step vals r0 ⟨2, by decide⟩ Bool.false
    dsimp only at h; rwa [hrank] at h
  have hsum1 : vals r0 r0 Bool.true + partialSum vals r0 ⟨2, by decide⟩ Bool.true =
      partialSum vals r0 ⟨3, by decide⟩ Bool.true := by
    have h := partialSum_step vals r0 ⟨2, by decide⟩ Bool.true
    dsimp only at h; rwa [hrank] at h
  rw [hsum0] at hdst0; rw [hsum1] at hdst1
  have hnext : ((repairedRingProg r0).next (.ring .s3K21Out) c.mem).cursor = none := by
    rw [repairedRingProg_next_eq r0 .s3K21Out c.mem hg]; rfl
  let st' : RepInvState := { st with stR := fun r => if r = r0 then ⟨29, by decide⟩ else st.stR r }
  refine ⟨st', ?_⟩
  refine {
    pcProd := fun r s q => by dsimp only; rw [same_prod_pc_update_ring]; exact inv.pcProd r s q
    pcRing := fun r => by
      by_cases h : r = r0
      · subst h; simp [Function.update_self, hnext, st', repRingPC]
      · dsimp only; rw [Function.update_of_ne (fun hEq => h (ring_inj hEq)), inv.pcRing]; simp [st', h]
    pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hR r0)]; exact inv.pcOther a hP hR
    ringGuard := fun r => by
      by_cases h : r = r0
      · subst h; simp [st', repRingGuardAt]
      · simp only [st', h, ↓reduceIte]
        exact (sameLocal_repRingGuardAt r (st.stR r) (hloc (ring r) (fun hEq => h (ring_inj hEq)))).mp (inv.ringGuard r)
    winnerSome := inv.winnerSome
    winnerNone := inv.winnerNone
    ringWaitIn := fun r k hk => by
      by_cases h : r = r0
      · subst h; exact inv.ringWaitIn r k (by fin_cases k <;> simp [repWaitInDonePh, hpVal])
      · simp only [st', h, ↓reduceIte] at hk; exact inv.ringWaitIn r k hk
    ringWaitRed := fun r k hk => by
      by_cases h : r = r0
      · subst h; exact inv.ringWaitRed r k (by fin_cases k <;> simp [repWaitRedDonePh, hpVal])
      · simp only [st', h, ↓reduceIte] at hk; exact inv.ringWaitRed r k hk
    xferNotStarted := fun r hh => by
      by_cases h : r = r0
      · subst h; simp only [st', ↓reduceIte]
        have h1 : ¬ (29 < repPutDonePh hh) := by fin_cases hh <;> simp [repPutDonePh]
        have h2 : ¬ ((st.stR r).val < repPutDonePh hh) := by fin_cases hh <;> simp [repPutDonePh, hpVal]
        simpa [h1, h2] using inv.xferNotStarted r hh
      · simp only [st', h, ↓reduceIte]; exact inv.xferNotStarted r hh
    pendingMem := inv.pendingMem
    pendingNodup := inv.pendingNodup
    inCell := fun r s q hs => by
      rw [hframe _ (flatInAddr_ne_outAddr r s r0 q Bool.false) (flatInAddr_ne_outAddr r s r0 q Bool.true)]
      exact inv.inCell r s q hs
    cntCell := fun r s => by
      rw [hframe _ (outAddr_ne_cntAddr r0 r s Bool.false).symm (outAddr_ne_cntAddr r0 r s Bool.true).symm]
      exact inv.cntCell r s
    inFlagCell := fun r s => by
      rw [hframe _ (outAddr_ne_inFlagAddr r0 r s Bool.false).symm (outAddr_ne_inFlagAddr r0 r s Bool.true).symm]
      exact inv.inFlagCell r s
    redFlagCell := fun r k => by
      dsimp only
      rw [hframe _ (outAddr_ne_redFlagAddr r0 r _ Bool.false).symm (outAddr_ne_redFlagAddr r0 r _ Bool.true).symm]
      exact inv.redFlagCell r k
    redFlagZero0 := fun r => by
      rw [hframe _ (outAddr_ne_redFlagAddr r0 r _ Bool.false).symm (outAddr_ne_redFlagAddr r0 r _ Bool.true).symm]
      exact inv.redFlagZero0 r
    redCellDeliv := fun r k q hd hlt => by
      rw [hframe _ (flatRedAddr_ne_outAddr r _ r0 q Bool.false) (flatRedAddr_ne_outAddr r _ r0 q Bool.true)]
      have hlt' : (st.stR r).val < repK21DonePh k := by
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte] at hlt; fin_cases k <;> simp [repK21DonePh] at hlt
        · simpa [st', h] using hlt
      exact inv.redCellDeliv r k q hd hlt'
    redCellK21 := fun r k q hge => by
      rw [hframe _ (flatRedAddr_ne_outAddr r _ r0 q Bool.false) (flatRedAddr_ne_outAddr r _ r0 q Bool.true)]
      have hge' : repK21DonePh ⟨k.val, by omega⟩ ≤ (st.stR r).val := by
        by_cases h : r = r0
        · subst h; fin_cases k <;> simp [repK21DonePh, hpVal]
        · simpa [st', h] using hge
      exact inv.redCellK21 r k q hge'
    outCell := fun r q hge => by
      by_cases h : r = r0
      · subst h; cases q
        · exact hdst0
        · exact hdst1
      · rw [hframe _ (fun hEq => h (outAddr_inj hEq).1) (fun hEq => h (outAddr_inj hEq).1)]
        exact inv.outCell r q (by simpa [st', h] using hge)
    frameCell := fun p hnw => by
      rw [hframe p (fun hEq => hnw (Or.inr (Or.inr (Or.inl ⟨r0, Bool.false, hEq⟩))))
        (fun hEq => hnw (Or.inr (Or.inr (Or.inl ⟨r0, Bool.true, hEq⟩))))]
      exact inv.frameCell p hnw
    phaseVal := fun r => by
      rw [trace_append_seg, inv.phaseVal r]
      by_cases h : r = r0
      · subst h; simp [st', repPhaseCount, hpVal]
      · simp [st', h]
    histAllowed := fun j occ hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.histAllowed j occ hprev
      · subst hnew; rw [hreads, hwrites]
        right; right; right; right; right; left
        refine ⟨r0, ⟨2, by decide⟩, ?_⟩
        dsimp only; rw [hseg3]; rfl
    histProdStore := fun r s q hs => let ⟨i, hi⟩ := inv.histProdStore r s q hs; ⟨i, hist_append_elem_lt hi⟩
    histProdRmw := fun r s q hr => by
      obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q hr
      exact ⟨i, hist_append_elem_lt hi,
        fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
        fun hw => repHBFromBothProds_append (hW hw)⟩
    histPubSet := fun r s q hw h4 =>
      let ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4; ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
    histWaitIn := fun r k hk => by
      have hk' : repWaitInDonePh k ≤ (st.stR r).val := by
        by_cases h : r = r0
        · subst h; fin_cases k <;> simp [repWaitInDonePh, hpVal]
        · simpa [st', h] using hk
      obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk'
      exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
    histWaitRed := fun r k hk => by
      have hk' : repWaitRedDonePh k ≤ (st.stR r).val := by
        by_cases h : r = r0
        · subst h; fin_cases k <;> simp [repWaitRedDonePh, hpVal]
        · simpa [st', h] using hk
      obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk'
      exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
    histK21 := fun r k hk => by
      by_cases h : r = r0 ∧ k.val = 2
      · rcases h with ⟨rfl, hkEq⟩
        have hk2 : k = ⟨2, by decide⟩ := Fin.ext hkEq; subst hk2
        refine ⟨c.history.length, ?_⟩
        simp only [↓reduceIte, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero]
        rw [hreads, hwrites, hseg3]
      · have hk' : repK21DonePh k ≤ (st.stR r).val := by
          by_cases hr : r = r0
          · subst hr; fin_cases k <;> simp [repK21DonePh, hpVal] at h ⊢
          · simpa [st', hr] using hk
        obtain ⟨i, hi⟩ := inv.histK21 r k hk'; exact ⟨i, hist_append_elem_lt hi⟩
    histXferInit := fun r hh sI hx => hist_append_elem_lt (inv.histXferInit r hh sI hx)
    histXferDeliv := fun r hh sI dI hx =>
      let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
    uniqProdStore := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdStore j r s q hprev
      · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
    uniqProdRmw := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdRmw j r s q hprev
      · cases hnew
    uniqProdSet := fun j r s q hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqProdSet j r s q hprev
      · cases hnew
    uniqWaitIn := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqWaitIn j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; omega
        · simp [st', h, h0]
      · cases hnew
    uniqWaitRed := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqWaitRed j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; omega
        · simp [st', h, h0]
      · cases hnew
    uniqK21 := fun j r k hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · have h0 := inv.uniqK21 j r k hprev
        by_cases h : r = r0
        · subst h; simp only [st', ↓reduceIte]; omega
        · simp [st', h, h0]
      · obtain ⟨ha, _, _⟩ := occ_seg_inj hnew
        have hrEq : r0 = r := ring_inj ha; subst hrEq
        simp only [st', ↓reduceIte]; fin_cases k <;> simp [repK21DonePh]
    uniqInit := fun j r hh hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqInit j r hh hprev
      · cases hnew
    uniqDeliv := fun j r hh sI hj => by
      rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
      · exact inv.uniqDeliv j r hh sI hprev
      · cases hnew
    ordWaitInBeforeInit0 := fun i j r hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
        · cases hnew
      · cases hnew
    ordWaitInBeforeK21 := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
        · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
        · exact hlt
      · cases hnew
    ordWaitRedBeforeK21 := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
        · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
        · exact hlt
      · cases hnew
    ordK21BeforeInit := fun i j r k hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordK21BeforeInit i j r k hi' hj'
        · cases hnew
      · obtain ⟨_, _, hw⟩ := occ_seg_inj hnew
        rw [hwrites] at hw
        have hmem : outAddr r0 Bool.false ∈ ({flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
            flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true} : Set Addr) := by
          rw [← hw]; simp
        rcases hmem with h1 | h2
        · exact (flatRedAddr_ne_outAddr _ _ _ _ _ h1.symm).elim
        · exact (flatRedAddr_ne_outAddr _ _ _ _ _ h2.symm).elim
    ordK21Unique := fun i j r k hi hj => by
      have hnotBefore : ∀ idx : Nat, c.history[idx]? = some (.segment (ring r0)
          {flatInAddr r0 r0 Bool.false, flatInAddr r0 r0 Bool.true,
           flatRedAddr r0 r0 Bool.false, flatRedAddr r0 r0 Bool.true}
          {outAddr r0 Bool.false, outAddr r0 Bool.true}) → False := by
        intro idx hidx
        have hge := inv.uniqK21 idx r0 ⟨2, by decide⟩ (by
          dsimp only; rw [hseg3]; exact hidx)
        omega
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
        · exact inv.ordK21Unique i j r k hi' hj'
        · rw [← hnew, hreads, hwrites] at hi'
          exact (hnotBefore i hi').elim
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
        · rw [← hnew, hreads, hwrites] at hj'
          exact (hnotBefore j hj').elim
        · rfl
    ordProdStoreUnique := fun i j r s q hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordProdStoreUnique i j r s q hi' hj'
        · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
      · exact (prod_ne_ring r s r0 q (occ_seg_inj hnew).1.symm).elim
    ordProdSetUnique := fun i j r s q hi hj => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
        · exact inv.ordProdSetUnique i j r s q hi' hj'
        · cases hnew
      · cases hnew
  }

/-! ## Step 3: Producer fire transitions (`prodRmwEmit`, `prodSetEmit`) -/

private theorem step_prod_fire {w vals init st c r0 s0 q0 e0 es0 k0 m1 vs}
    (inv : RepInvAt w vals init st c)
    (atPC : c.pc (prod r0 s0 q0) = some (.waiting e0 es0 k0))
    (events : FireGroup (repairedRingLaunch w vals) (prod r0 s0 q0) c.toMachine (e0 :: es0) m1 vs) :
    ∃ st', RepInvAt w vals init st' { c with
      mem := m1.mem, history := m1.history, pending := m1.pending,
      pc := Function.update c.pc (prod r0 s0 q0) (some (.ready (k0 vs))) } := by
  have hpc := inv.pcProd r0 s0 q0
  rw [atPC] at hpc
  generalize hp0 : st.stP r0 s0 q0 = p0 at hpc
  fin_cases p0 <;> simp [repProdPC] at hpc <;> dsimp only at hp0
  · -- phase 1 (`prodRmwEmit`) -> phase 2 (winner, old = 1) or phase 4 (first, old = 0)
    obtain ⟨rfl, rfl, rfl⟩ := hpc
    cases events with
    | cons _ _ _ hfire rest =>
      cases rest with
      | nil =>
        cases hfire with
        | update _ _ _ _ =>
          have hcnt0 := inv.cntCell r0 s0
          have hwn : st.winner r0 s0 = none := by
            cases hw : st.winner r0 s0 with
            | none => rfl
            | some qW =>
              have hws := inv.winnerSome r0 s0 qW hw
              cases qW <;> cases q0 <;> simp [hp0] at hws
          have hoth := inv.winnerNone r0 s0 hwn (!q0)
          have hcntVal : repCntCount st r0 s0 = 0 ∨ repCntCount st r0 s0 = 1 := by
            rcases hoth with h0 | h1 | ⟨h4, _⟩
            · left; cases q0 <;> simp [repCntCount, hp0] at h0 ⊢ <;> omega
            · left; cases q0 <;> simp [repCntCount, hp0] at h1 ⊢ <;> omega
            · right; cases q0 <;> simp [repCntCount, hp0] at h4 ⊢ <;> omega
          have htr : ∀ (mem' : DistState) (pc' : Agent → Option (Cursor RPC)),
              ({ c with mem := mem', history := c.history ++ [.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)], pending := c.pending, pc := pc' } : Config RPC).trace =
              c.trace ++ [(prod r0 s0 q0, (prodRmwEmit r0 s0 q0).event)] := fun _ _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, prodRmwEmit]
          have hph : ∀ r, Counter.value (repairedRingLaunch w vals).initialCount
              (c.trace ++ [(prod r0 s0 q0, (prodRmwEmit r0 s0 q0).event)]) (.phase (ringCta r) 0) =
              repPhaseCount (st.stR r) := fun r => by
            rw [trace_phase_append_no_bump _ _ r (by simp [prodRmwEmit, Event.bump?]), inv.phaseVal r]
          have hloc : ∀ r, DistState.SameLocal (ring r) c.mem
              (w.put c.mem (cntAddr r0 s0) (addOne (c.mem.cell (cntAddr r0 s0)))) :=
            fun r => w.local_frame c.mem _ _ (ring r)
          -- Obtain own producer store index for PO
          obtain ⟨iS0, hiS0⟩ := inv.histProdStore r0 s0 q0 (by simp [repProdStored, hp0])
          have hpoSelf : ∀ p, RingHB (repairedRingLaunch w vals)
              (c.history ++ [.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)]) p iS0 c.history.length := fun p =>
            hb_of_programOrder (hist_append_elem_lt hiS0) (getElem?_append_self _ _) (lt_len_of_getElem?_some hiS0) rfl rfl
          rcases hcntVal with h0 | h1
          · -- First arriver (`old = 0`): phase 1 -> 4, winner stays `none`
            have hcell0 : c.mem.cell (cntAddr r0 s0) = .of .nat 0 := by rw [hcnt0, h0]
            have hnextPC : flatProdAfterRmw [some (c.mem.cell (cntAddr r0 s0))] = .prodStop := by
              rw [hcell0]; rfl
            have hothLe1 : (st.stP r0 s0 (!q0)).val ≤ 1 := by
              cases q0 <;> simp [repCntCount, hp0] at h0 ⊢ <;> omega
            let st' : RepInvState := { st with stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨4, by decide⟩ else st.stP r s q }
            have hstP_ne : ∀ r s q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) → st'.stP r s q = st.stP r s q := fun _ _ _ h => by simp [st', h]
            have hstP_eq : st'.stP r0 s0 q0 = ⟨4, by decide⟩ := by simp [st']
            have hpub_iff : ∀ r s, repPubDone st' r s ↔ repPubDone st r s := by
              intro r s; unfold repPubDone; simp only [st']
              constructor <;> rintro ⟨q, hw, h4⟩
              · refine ⟨q, hw, ?_⟩
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; rw [hwn] at hw; cases hw
                · simpa [h] using h4
              · refine ⟨q, hw, ?_⟩
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; rw [hwn] at hw; cases hw
                · simpa [h] using h4
            refine ⟨st', ?_⟩
            refine {
              pcProd := fun r s q => by
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [Function.update_self, hnextPC, st', repProdPC]
                · dsimp only; rw [Function.update_of_ne (fun hEq => h (prod_inj hEq)), inv.pcProd, hstP_ne _ _ _ h]
              pcRing := fun r => by dsimp only; rw [same_ring_pc_update_prod]; exact inv.pcRing r
              pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hP r0 s0 q0)]; exact inv.pcOther a hP hR
              ringGuard := fun r => (sameLocal_repRingGuardAt r (st.stR r) (hloc r)).mp (inv.ringGuard r)
              winnerSome := fun r s q hw => by
                have hws := inv.winnerSome r s q hw
                have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hwn] at hw; cases hw
                exact ⟨by simpa [hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩)] using hws.1,
                  by simpa [hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩)] using hws.2⟩
              winnerNone := fun r s hw q => by
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩
                  have hne2 : ¬ (r = r ∧ s = s ∧ (!q) = q) := by cases q <;> simp
                  exact Or.inr (Or.inr ⟨by simp [hstP_eq], by rw [hstP_ne _ _ _ hne2]; exact hothLe1⟩)
                · by_cases h2 : r = r0 ∧ s = s0 ∧ (!q) = q0
                  · rcases h2 with ⟨rfl, rfl, hq⟩
                    have hq' : q = !q0 := by cases q <;> cases q0 <;> simp at hq ⊢
                    subst hq'; rw [hstP_ne _ _ _ h]
                    rcases hoth with ha | hb | ⟨h4, _⟩
                    · exact Or.inl ha
                    · exact Or.inr (Or.inl hb)
                    · omega
                  · rw [hstP_ne _ _ _ h, hstP_ne _ _ _ h2]; exact inv.winnerNone r s hw q
              ringWaitIn := fun r k hk => (hpub_iff r _).mpr (inv.ringWaitIn r k hk)
              ringWaitRed := inv.ringWaitRed
              xferNotStarted := inv.xferNotStarted
              pendingMem := inv.pendingMem
              pendingNodup := inv.pendingNodup
              inCell := fun r s q hs => by
                dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (flatInAddr_ne_cntAddr r s r0 s0 q)]
                exact inv.inCell r s q (by
                  by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                  · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hp0]
                  · simpa [repProdStored, hstP_ne _ _ _ h] using hs)
              cntCell := fun r s => by
                dsimp only [repairedRingLaunch]
                by_cases h : r = r0 ∧ s = s0
                · rcases h with ⟨rfl, rfl⟩
                  rw [w.read_same, hcell0]
                  have h1' : repCntCount st' r s = 1 := by
                    cases q0 <;> simp [repCntCount, st'] at hothLe1 ⊢ <;> omega
                  rw [h1']; rfl
                · rw [w.read_other _ _ _ _ (fun hEq => h (cntAddr_inj hEq)), repCntCount_other h]
                  exact inv.cntCell r s
              inFlagCell := fun r s => by
                dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (cntAddr_ne_inFlagAddr r0 s0 r s).symm]
                by_cases h : repPubDone st r s
                · rw [repInFlagVal_eq_one_iff.mpr ((hpub_iff r s).mpr h), ← repInFlagVal_eq_one_iff.mpr h]; exact inv.inFlagCell r s
                · rw [repInFlagVal_eq_zero_iff.mpr (fun h' => h ((hpub_iff r s).mp h')), ← repInFlagVal_eq_zero_iff.mpr h]; exact inv.inFlagCell r s
              redFlagCell := fun r k => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r0 s0 r _).symm]; exact inv.redFlagCell r k
              redFlagZero0 := fun r => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r0 s0 r _).symm]; exact inv.redFlagZero0 r
              redCellDeliv := fun r k q hd hlt => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (flatRedAddr_ne_cntAddr r _ r0 s0 q)]; exact inv.redCellDeliv r k q hd hlt
              redCellK21 := fun r k q hge => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (flatRedAddr_ne_cntAddr r _ r0 s0 q)]; exact inv.redCellK21 r k q hge
              outCell := fun r q hge => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (outAddr_ne_cntAddr r r0 s0 q)]; exact inv.outCell r q hge
              frameCell := fun p hnw => by
                dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (fun hEq => hnw (Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, s0, hEq⟩)))))]
                exact inv.frameCell p hnw
              phaseVal := fun r => by rw [htr _ _]; exact hph r
              histAllowed := fun j occ hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.histAllowed j occ hprev
                · subst hnew; exact Or.inr (Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩))
              histProdStore := fun r s q hs => by
                have hs' : repProdStored st r s q := by
                  by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                  · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hp0]
                  · simpa [repProdStored, hstP_ne _ _ _ h] using hs
                obtain ⟨i, hi⟩ := inv.histProdStore r s q hs'; exact ⟨i, hist_append_elem_lt hi⟩
              histProdRmw := fun r s q hr => by
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩
                  exact ⟨c.history.length, by simp, fun p => ⟨iS0, hist_append_elem_lt hiS0, hpoSelf p⟩,
                    fun hw => by rw [hwn] at hw; cases hw⟩
                · obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q (by simpa [repProdRmwed, hstP_ne _ _ _ h] using hr)
                  exact ⟨i, hist_append_elem_lt hi,
                    fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
                    fun hw => repHBFromBothProds_append (hW hw)⟩
              histPubSet := fun r s q hw h4 => by
                have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hwn] at hw; cases hw
                obtain ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw (by simpa [hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩)] using h4)
                exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
              histWaitIn := fun r k hk => by
                obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk
                exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
              histWaitRed := fun r k hk => by
                obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk
                exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
              histK21 := fun r k hk => let ⟨i, hi⟩ := inv.histK21 r k hk; ⟨i, hist_append_elem_lt hi⟩
              histXferInit := fun r hh sI hx => hist_append_elem_lt (inv.histXferInit r hh sI hx)
              histXferDeliv := fun r hh sI dI hx =>
                let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
              uniqProdStore := fun j r s q hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · have hs := inv.uniqProdStore j r s q hprev
                  by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                  · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hstP_eq]
                  · simpa [repProdStored, hstP_ne _ _ _ h] using hs
                · cases hnew
              uniqProdRmw := fun j r s q hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · have hr := inv.uniqProdRmw j r s q hprev
                  by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                  · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdRmwed, hstP_eq]
                  · simpa [repProdRmwed, hstP_ne _ _ _ h] using hr
                · obtain ⟨ha, _⟩ := occ_iss_inj hnew; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
                  simp [repProdRmwed, hstP_eq]
              uniqProdSet := fun j r s q hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · obtain ⟨hw, h4⟩ := inv.uniqProdSet j r s q hprev
                  have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hwn] at hw; cases hw
                  exact ⟨hw, by simpa [hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩)] using h4⟩
                · have he := (occ_iss_inj hnew).2; simp [prodRmwEmit, prodSetEmit] at he
              uniqWaitIn := fun j r k hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqWaitIn j r k hprev
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              uniqWaitRed := fun j r k hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqWaitRed j r k hprev
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              uniqK21 := fun j r k hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqK21 j r k hprev
                · cases hnew
              uniqInit := fun j r hh hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqInit j r hh hprev
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              uniqDeliv := fun j r hh sI hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqDeliv j r hh sI hprev
                · cases hnew
              ordWaitInBeforeInit0 := fun i j r hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
                  · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              ordWaitInBeforeK21 := fun i j r k hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
                  · cases hnew
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              ordWaitRedBeforeK21 := fun i j r k hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
                  · cases hnew
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              ordK21BeforeInit := fun i j r k hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordK21BeforeInit i j r k hi' hj'
                  · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
                · cases hnew
              ordK21Unique := fun i j r k hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordK21Unique i j r k hi' hj'
                  · cases hnew
                · cases hnew
              ordProdStoreUnique := fun i j r s q hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordProdStoreUnique i j r s q hi' hj'
                  · cases hnew
                · cases hnew
              ordProdSetUnique := fun i j r s q hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordProdSetUnique i j r s q hi' hj'
                  · have he := (occ_iss_inj hnew).2; simp [prodRmwEmit, prodSetEmit] at he
                · have he := (occ_iss_inj hnew).2; simp [prodRmwEmit, prodSetEmit] at he
            }
          · -- Second arriver (`old = 1`): phase 1 -> 2, winner becomes `some q0`!
            have hcell1 : c.mem.cell (cntAddr r0 s0) = .of .nat 1 := by rw [hcnt0, h1]
            have hnextPC : flatProdAfterRmw [some (c.mem.cell (cntAddr r0 s0))] = .prodSet := by
              rw [hcell1]; rfl
            have hothGe4 : 4 ≤ (st.stP r0 s0 (!q0)).val := by
              rcases hoth with ha | hb | ⟨h4, _⟩
              · cases q0 <;> simp [repCntCount, hp0] at ha h1 <;> omega
              · cases q0 <;> simp [repCntCount, hp0] at hb h1 <;> omega
              · exact h4
            -- Build RingHB from the other producer's RMW to this RMW via `acqRel` ReadsFrom on `cntAddr r0 s0`!
            obtain ⟨iRmwOth, hiRmwOth, hSOth, _⟩ := inv.histProdRmw r0 s0 (!q0) (by simp [repProdRmwed]; omega)
            have hRF : ReadsFrom (c.history ++ [.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)])
                iRmwOth c.history.length (.word (cntAddr r0 s0)) := by
              refine ⟨lt_len_of_getElem?_some hiRmwOth, fun k x h1k h2k hk => ?_, fun h => h⟩
              rw [List.getElem?_append_left h2k] at hk
              exact allowedOcc_extendsRelease_cnt (inv.histAllowed k x hk) r0 s0
            have hSync : ∀ p : Addr, SyncEdge (repairedRingLaunch w vals).reach p
                (prod r0 s0 (!q0), (prodRmwEmit r0 s0 (!q0)).event)
                (prod r0 s0 q0, (prodRmwEmit r0 s0 q0).event) := fun p =>
              ⟨.word (cntAddr r0 s0), .atomic .gpu .acqRel, .atomic .gpu .acqRel,
                by simp only [prodRmwEmit, Event.releaseOf?]; rfl,
                by simp only [prodRmwEmit, Event.acquireOf?]; rfl,
                ⟨rfl, rfl, rfl, rfl⟩⟩
            have hBothHB : RepHBFromBothProds w vals
                (c.history ++ [.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)]) r0 s0 c.history.length := by
              intro q
              by_cases hq : q = q0
              · subst hq; exact ⟨iS0, hist_append_elem_lt hiS0, hpoSelf⟩
              · have hq' : q = !q0 := by cases q <;> cases q0 <;> simp at hq ⊢
                subst hq'
                obtain ⟨iS1, hiS1⟩ := inv.histProdStore r0 s0 (!q0) (by simp [repProdStored]; omega)
                refine ⟨iS1, hist_append_elem_lt hiS1, fun p => ?_⟩
                obtain ⟨iS1', hiS1', hHB1⟩ := hSOth p
                have heqI := inv.ordProdStoreUnique iS1 iS1' r0 s0 (!q0) hiS1 hiS1'
                subst heqI
                have hStep : RingHB (repairedRingLaunch w vals)
                    (c.history ++ [.issued (prod r0 s0 q0) (prodRmwEmit r0 s0 q0)]) p iRmwOth c.history.length :=
                  .rf (hSync p) (by rw [hist_append_elem_lt hiRmwOth]; rfl) (by rw [getElem?_append_self]; rfl)
                    (by simp only [prodRmwEmit, Event.releaseOf?]; rfl) hRF
                exact (hb_append hHB1).trans hStep
            let st' : RepInvState :=
              { st with
                stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨2, by decide⟩ else st.stP r s q
                winner := fun r s => if r = r0 ∧ s = s0 then some q0 else st.winner r s }
            have hstP_ne : ∀ r s q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) → st'.stP r s q = st.stP r s q := fun _ _ _ h => by simp [st', h]
            have hstP_eq : st'.stP r0 s0 q0 = ⟨2, by decide⟩ := by simp [st']
            have hpub_iff : ∀ r s, repPubDone st' r s ↔ repPubDone st r s := by
              intro r s; unfold repPubDone; simp only [st']
              by_cases h : r = r0 ∧ s = s0
              · rcases h with ⟨rfl, rfl⟩
                simp only [true_and, ↓reduceIte, Option.some.injEq, exists_eq_left', hwn]
                simp
              · have hne : ∀ q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun _ h' => h ⟨h'.1, h'.2.1⟩
                simp only [h, hne, ↓reduceIte]
            refine ⟨st', ?_⟩
            refine {
              pcProd := fun r s q => by
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [Function.update_self, hnextPC, st', repProdPC]
                · dsimp only; rw [Function.update_of_ne (fun hEq => h (prod_inj hEq)), inv.pcProd, hstP_ne _ _ _ h]
              pcRing := fun r => by dsimp only; rw [same_ring_pc_update_prod]; exact inv.pcRing r
              pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hP r0 s0 q0)]; exact inv.pcOther a hP hR
              ringGuard := fun r => (sameLocal_repRingGuardAt r (st.stR r) (hloc r)).mp (inv.ringGuard r)
              winnerSome := fun r s q hw => by
                by_cases h : r = r0 ∧ s = s0
                · rcases h with ⟨rfl, rfl⟩
                  simp only [st', true_and, ↓reduceIte] at hw; cases hw
                  have hne2 : ¬ (r = r ∧ s = s ∧ (!q0) = q0) := by cases q0 <;> simp
                  exact ⟨by simp [st'], by rw [hstP_ne _ _ _ hne2]; exact hothGe4⟩
                · simp only [st', h, ↓reduceIte] at hw
                  have hws := inv.winnerSome r s q hw
                  exact ⟨by simpa [hstP_ne _ _ _ (fun h' => h ⟨h'.1, h'.2.1⟩)] using hws.1,
                    by simpa [hstP_ne _ _ _ (fun h' => h ⟨h'.1, h'.2.1⟩)] using hws.2⟩
              winnerNone := fun r s hw q => by
                have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; simp [st'] at hw
                simp only [st', hne, ↓reduceIte] at hw
                rw [hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩), hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩)]
                exact inv.winnerNone r s hw q
              ringWaitIn := fun r k hk => (hpub_iff r _).mpr (inv.ringWaitIn r k hk)
              ringWaitRed := inv.ringWaitRed
              xferNotStarted := inv.xferNotStarted
              pendingMem := inv.pendingMem
              pendingNodup := inv.pendingNodup
              inCell := fun r s q hs => by
                dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (flatInAddr_ne_cntAddr r s r0 s0 q)]
                exact inv.inCell r s q (by
                  by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                  · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hp0]
                  · simpa [repProdStored, hstP_ne _ _ _ h] using hs)
              cntCell := fun r s => by
                dsimp only [repairedRingLaunch]
                by_cases h : r = r0 ∧ s = s0
                · rcases h with ⟨rfl, rfl⟩
                  rw [w.read_same, hcell1]
                  have h2' : repCntCount st' r s = 2 := by
                    have hF : 2 ≤ (st'.stP r s Bool.false).val := by
                      cases q0
                      · simp [hstP_eq]
                      · simp only [Bool.not_true] at hothGe4
                        rw [hstP_ne r s Bool.false (by simp)]; omega
                    have hT : 2 ≤ (st'.stP r s Bool.true).val := by
                      cases q0
                      · simp only [Bool.not_false] at hothGe4
                        rw [hstP_ne r s Bool.true (by simp)]; omega
                      · simp [hstP_eq]
                    simp [repCntCount, hF, hT]
                  rw [h2']; rfl
                · have hne : ∀ q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun _ h' => h ⟨h'.1, h'.2.1⟩
                  have hco : repCntCount st' r s = repCntCount st r s := by
                    simp only [repCntCount, st', hne, ↓reduceIte]
                  rw [w.read_other _ _ _ _ (fun hEq => h (cntAddr_inj hEq)), hco]
                  exact inv.cntCell r s
              inFlagCell := fun r s => by
                dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (cntAddr_ne_inFlagAddr r0 s0 r s).symm]
                by_cases h : repPubDone st r s
                · rw [repInFlagVal_eq_one_iff.mpr ((hpub_iff r s).mpr h), ← repInFlagVal_eq_one_iff.mpr h]; exact inv.inFlagCell r s
                · rw [repInFlagVal_eq_zero_iff.mpr (fun h' => h ((hpub_iff r s).mp h')), ← repInFlagVal_eq_zero_iff.mpr h]; exact inv.inFlagCell r s
              redFlagCell := fun r k => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r0 s0 r _).symm]; exact inv.redFlagCell r k
              redFlagZero0 := fun r => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r0 s0 r _).symm]; exact inv.redFlagZero0 r
              redCellDeliv := fun r k q hd hlt => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (flatRedAddr_ne_cntAddr r _ r0 s0 q)]; exact inv.redCellDeliv r k q hd hlt
              redCellK21 := fun r k q hge => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (flatRedAddr_ne_cntAddr r _ r0 s0 q)]; exact inv.redCellK21 r k q hge
              outCell := fun r q hge => by dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (outAddr_ne_cntAddr r r0 s0 q)]; exact inv.outCell r q hge
              frameCell := fun p hnw => by
                dsimp only [repairedRingLaunch]; rw [w.read_other _ _ _ _ (fun hEq => hnw (Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, s0, hEq⟩)))))]
                exact inv.frameCell p hnw
              phaseVal := fun r => by rw [htr _ _]; exact hph r
              histAllowed := fun j occ hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.histAllowed j occ hprev
                · subst hnew; exact Or.inr (Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩))
              histProdStore := fun r s q hs => by
                have hs' : repProdStored st r s q := by
                  by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                  · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hp0]
                  · simpa [repProdStored, hstP_ne _ _ _ h] using hs
                obtain ⟨i, hi⟩ := inv.histProdStore r s q hs'; exact ⟨i, hist_append_elem_lt hi⟩
              histProdRmw := fun r s q hr => by
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩
                  exact ⟨c.history.length, by simp, fun p => ⟨iS0, hist_append_elem_lt hiS0, hpoSelf p⟩,
                    fun _ => hBothHB⟩
                · obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q (by simpa [repProdRmwed, hstP_ne _ _ _ h] using hr)
                  exact ⟨i, hist_append_elem_lt hi,
                    fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
                    fun hw => by
                      have hne : ¬ (r = r0 ∧ s = s0) := by
                        rintro ⟨rfl, rfl⟩; simp only [st', true_and, ↓reduceIte, Option.some.injEq] at hw; exact h ⟨rfl, rfl, hw.symm⟩
                      simp only [st', hne, ↓reduceIte] at hw
                      exact repHBFromBothProds_append (hW hw)⟩
              histPubSet := fun r s q hw h4 => by
                have hne : ¬ (r = r0 ∧ s = s0) := by
                  rintro ⟨rfl, rfl⟩; simp only [st', true_and, ↓reduceIte, Option.some.injEq] at hw; subst hw; simp [hstP_eq] at h4
                simp only [st', hne, ↓reduceIte] at hw
                obtain ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw (by simpa [hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩)] using h4)
                exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
              histWaitIn := fun r k hk => by
                obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk
                exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
              histWaitRed := fun r k hk => by
                obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk
                exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
              histK21 := fun r k hk => let ⟨i, hi⟩ := inv.histK21 r k hk; ⟨i, hist_append_elem_lt hi⟩
              histXferInit := fun r hh sI hx => hist_append_elem_lt (inv.histXferInit r hh sI hx)
              histXferDeliv := fun r hh sI dI hx =>
                let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
              uniqProdStore := fun j r s q hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · have hs := inv.uniqProdStore j r s q hprev
                  by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                  · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hstP_eq]
                  · simpa [repProdStored, hstP_ne _ _ _ h] using hs
                · cases hnew
              uniqProdRmw := fun j r s q hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · have hr := inv.uniqProdRmw j r s q hprev
                  by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                  · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdRmwed, hstP_eq]
                  · simpa [repProdRmwed, hstP_ne _ _ _ h] using hr
                · obtain ⟨ha, _⟩ := occ_iss_inj hnew; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
                  simp [repProdRmwed, hstP_eq]
              uniqProdSet := fun j r s q hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · obtain ⟨hw, h4⟩ := inv.uniqProdSet j r s q hprev
                  have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hwn] at hw; cases hw
                  exact ⟨by simp [st', hne, hw], by simpa [hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩)] using h4⟩
                · have he := (occ_iss_inj hnew).2; simp [prodRmwEmit, prodSetEmit] at he
              uniqWaitIn := fun j r k hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqWaitIn j r k hprev
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              uniqWaitRed := fun j r k hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqWaitRed j r k hprev
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              uniqK21 := fun j r k hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqK21 j r k hprev
                · cases hnew
              uniqInit := fun j r hh hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqInit j r hh hprev
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              uniqDeliv := fun j r hh sI hj => by
                rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
                · exact inv.uniqDeliv j r hh sI hprev
                · cases hnew
              ordWaitInBeforeInit0 := fun i j r hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
                  · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              ordWaitInBeforeK21 := fun i j r k hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
                  · cases hnew
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              ordWaitRedBeforeK21 := fun i j r k hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
                  · cases hnew
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              ordK21BeforeInit := fun i j r k hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordK21BeforeInit i j r k hi' hj'
                  · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
                · cases hnew
              ordK21Unique := fun i j r k hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordK21Unique i j r k hi' hj'
                  · cases hnew
                · cases hnew
              ordProdStoreUnique := fun i j r s q hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordProdStoreUnique i j r s q hi' hj'
                  · cases hnew
                · cases hnew
              ordProdSetUnique := fun i j r s q hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                  · exact inv.ordProdSetUnique i j r s q hi' hj'
                  · have he := (occ_iss_inj hnew).2; simp [prodRmwEmit, prodSetEmit] at he
                · have he := (occ_iss_inj hnew).2; simp [prodRmwEmit, prodSetEmit] at he
            }
  · -- phase 3 (`prodSetEmit`) -> phase 4
    obtain ⟨rfl, rfl, rfl⟩ := hpc
    cases events with
    | cons _ _ _ hfire rest =>
      cases rest with
      | nil =>
        cases hfire with
        | bump _ _ old hcnt =>
          have hwin : st.winner r0 s0 = some q0 := by
            cases hw : st.winner r0 s0 with
            | none =>
              rcases inv.winnerNone r0 s0 hw q0 with h0 | h1 | ⟨h4, _⟩
              · simp [hp0] at h0
              · simp [hp0] at h1
              · simp [hp0] at h4
            | some qW =>
              by_cases hq : qW = q0
              · subst hq; rfl
              · have hws := (inv.winnerSome r0 s0 qW hw).2
                have hq' : (!qW) = q0 := by cases qW <;> cases q0 <;> simp at hq ⊢
                rw [hq'] at hws; simp [hp0] at hws
          obtain ⟨iRmw, hiRmw, _, hBothRmw⟩ := inv.histProdRmw r0 s0 q0 (by simp [repProdRmwed, hp0])
          have hBothSet : RepHBFromBothProds w vals
              (c.history ++ [.issued (prod r0 s0 q0) (prodSetEmit r0 s0 q0)]) r0 s0 c.history.length :=
            repHBFromBothProds_trans (repHBFromBothProds_append (hBothRmw hwin)) (fun p =>
              hb_of_programOrder (hist_append_elem_lt hiRmw) (getElem?_append_self _ _) (lt_len_of_getElem?_some hiRmw) rfl rfl)
          have htr : ∀ (mem' : DistState) (pc' : Agent → Option (Cursor RPC)),
              ({ c with mem := mem', history := c.history ++ [.issued (prod r0 s0 q0) (prodSetEmit r0 s0 q0)], pending := c.pending, pc := pc' } : Config RPC).trace =
              c.trace ++ [(prod r0 s0 q0, (prodSetEmit r0 s0 q0).event)] := fun _ _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, prodSetEmit]
          have hph : ∀ r, Counter.value (repairedRingLaunch w vals).initialCount
              (c.trace ++ [(prod r0 s0 q0, (prodSetEmit r0 s0 q0).event)]) (.phase (ringCta r) 0) =
              repPhaseCount (st.stR r) := fun r => by
            rw [trace_phase_append_no_bump _ _ r (by simp [prodSetEmit, Event.bump?]), inv.phaseVal r]
          have hloc : ∀ r, DistState.SameLocal (ring r) c.mem (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)) :=
            fun r => w.local_frame c.mem _ _ (ring r)
          let st' : RepInvState := { st with stP := fun r s q => if r = r0 ∧ s = s0 ∧ q = q0 then ⟨4, by decide⟩ else st.stP r s q }
          have hstP_ne : ∀ r s q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) → st'.stP r s q = st.stP r s q := fun _ _ _ h => by simp [st', h]
          have hstP_eq : st'.stP r0 s0 q0 = ⟨4, by decide⟩ := by simp [st']
          have hcnt_eq : ∀ r s, repCntCount st' r s = repCntCount st r s := by
            intro r s; by_cases h : r = r0 ∧ s = s0
            · rcases h with ⟨rfl, rfl⟩; cases q0 <;> simp [repCntCount, st', hp0]
            · exact repCntCount_other h
          have hpub_imp : ∀ r s, repPubDone st r s → repPubDone st' r s := by
            rintro r s ⟨q, hw, h4⟩
            refine ⟨q, hw, ?_⟩
            by_cases h : r = r0 ∧ s = s0 ∧ q = q0
            · rcases h with ⟨rfl, rfl, rfl⟩; simp [hstP_eq]
            · simpa [hstP_ne _ _ _ h] using h4
          refine ⟨st', ?_⟩
          refine {
            pcProd := fun r s q => by
              by_cases h : r = r0 ∧ s = s0 ∧ q = q0
              · rcases h with ⟨rfl, rfl, rfl⟩; simp [Function.update_self, st', repProdPC]
              · dsimp only; rw [Function.update_of_ne (fun hEq => h (prod_inj hEq)), inv.pcProd, hstP_ne _ _ _ h]
            pcRing := fun r => by dsimp only; rw [same_ring_pc_update_prod]; exact inv.pcRing r
            pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hP r0 s0 q0)]; exact inv.pcOther a hP hR
            ringGuard := fun r => (sameLocal_repRingGuardAt r (st.stR r) (hloc r)).mp (inv.ringGuard r)
            winnerSome := fun r s q hw => by
              have hws := inv.winnerSome r s q hw
              refine ⟨?_, ?_⟩
              · by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [hstP_eq]
                · simpa [hstP_ne _ _ _ h] using hws.1
              · by_cases h : r = r0 ∧ s = s0 ∧ (!q) = q0
                · rcases h with ⟨rfl, rfl, hq⟩; rw [hq]; simp [hstP_eq]
                · rw [hstP_ne _ _ _ h]; exact hws.2
            winnerNone := fun r s hw q => by
              have hne : ¬ (r = r0 ∧ s = s0) := by rintro ⟨rfl, rfl⟩; rw [hwin] at hw; cases hw
              rw [hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩), hstP_ne _ _ _ (fun h => hne ⟨h.1, h.2.1⟩)]
              exact inv.winnerNone r s hw q
            ringWaitIn := fun r k hk => hpub_imp r _ (inv.ringWaitIn r k hk)
            ringWaitRed := inv.ringWaitRed
            xferNotStarted := inv.xferNotStarted
            pendingMem := inv.pendingMem
            pendingNodup := inv.pendingNodup
            inCell := fun r s q hs => by
              change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
              rw [w.read_other _ _ _ _ (flatInAddr_ne_inFlagAddr r s r0 s0 q)]
              exact inv.inCell r s q (by
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hp0]
                · simpa [repProdStored, hstP_ne _ _ _ h] using hs)
            cntCell := fun r s => by
              change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
              rw [w.read_other _ _ _ _ (cntAddr_ne_inFlagAddr r s r0 s0), hcnt_eq]; exact inv.cntCell r s
            inFlagCell := fun r s => by
              change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
              by_cases h : r = r0 ∧ s = s0
              · rcases h with ⟨rfl, rfl⟩
                rw [w.read_same]; simp [repInFlagVal, st', hwin]
              · rw [w.read_other _ _ _ _ (fun hEq => h (inFlagAddr_inj hEq))]
                have hif : repInFlagVal st' r s = repInFlagVal st r s := by
                  unfold repInFlagVal; simp only [st']
                  cases st.winner r s with
                  | none => rfl
                  | some q =>
                    have hne : ¬ (r = r0 ∧ s = s0 ∧ q = q0) := fun h' => h ⟨h'.1, h'.2.1⟩
                    simp only [hne, ↓reduceIte]
                rw [hif]; exact inv.inFlagCell r s
            redFlagCell := fun r k => by change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _; rw [w.read_other _ _ _ _ (inFlagAddr_ne_redFlagAddr r0 s0 r _).symm]; exact inv.redFlagCell r k
            redFlagZero0 := fun r => by change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _; rw [w.read_other _ _ _ _ (inFlagAddr_ne_redFlagAddr r0 s0 r _).symm]; exact inv.redFlagZero0 r
            redCellDeliv := fun r k q hd hlt => by change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _; rw [w.read_other _ _ _ _ (flatRedAddr_ne_inFlagAddr r _ r0 s0 q)]; exact inv.redCellDeliv r k q hd hlt
            redCellK21 := fun r k q hge => by change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _; rw [w.read_other _ _ _ _ (flatRedAddr_ne_inFlagAddr r _ r0 s0 q)]; exact inv.redCellK21 r k q hge
            outCell := fun r q hge => by change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _; rw [w.read_other _ _ _ _ (outAddr_ne_inFlagAddr r r0 s0 q)]; exact inv.outCell r q hge
            frameCell := fun p hnw => by
              change (w.put c.mem (inFlagAddr r0 s0) (.of .nat 1)).cell _ = _
              rw [w.read_other _ _ _ _ (fun hEq => hnw (by simp [WrittenByRepairedRing, hEq]))]
              exact inv.frameCell p hnw
            phaseVal := fun r => by
              change Counter.value _ ({ c with mem := w.put c.mem (inFlagAddr r0 s0) (.of .nat 1), history := c.history ++ [.issued (prod r0 s0 q0) (prodSetEmit r0 s0 q0)], pending := c.pending, pc := _ } : Config RPC).trace _ = _
              rw [htr _ _]; exact hph r
            histAllowed := fun j occ hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.histAllowed j occ hprev
              · subst hnew; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r0, s0, q0, rfl⟩)))
            histProdStore := fun r s q hs => by
              have hs' : repProdStored st r s q := by
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hp0]
                · simpa [repProdStored, hstP_ne _ _ _ h] using hs
              obtain ⟨i, hi⟩ := inv.histProdStore r s q hs'; exact ⟨i, hist_append_elem_lt hi⟩
            histProdRmw := fun r s q hr => by
              have hr' : repProdRmwed st r s q := by
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdRmwed, hp0]
                · simpa [repProdRmwed, hstP_ne _ _ _ h] using hr
              obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q hr'
              exact ⟨i, hist_append_elem_lt hi,
                fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
                fun hw => repHBFromBothProds_append (hW hw)⟩
            histPubSet := fun r s q hw h4 => by
              by_cases h : r = r0 ∧ s = s0 ∧ q = q0
              · rcases h with ⟨rfl, rfl, rfl⟩; exact ⟨c.history.length, by simp, hBothSet⟩
              · obtain ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw (by simpa [hstP_ne _ _ _ h] using h4)
                exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
            histWaitIn := fun r k hk => by
              obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk
              exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
            histWaitRed := fun r k hk => by
              obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk
              exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
            histK21 := fun r k hk => let ⟨i, hi⟩ := inv.histK21 r k hk; ⟨i, hist_append_elem_lt hi⟩
            histXferInit := fun r hh sI hx => hist_append_elem_lt (inv.histXferInit r hh sI hx)
            histXferDeliv := fun r hh sI dI hx =>
              let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
            uniqProdStore := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have hs := inv.uniqProdStore j r s q hprev
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdStored, hstP_eq]
                · simpa [repProdStored, hstP_ne _ _ _ h] using hs
              · cases hnew
            uniqProdRmw := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have hr := inv.uniqProdRmw j r s q hprev
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [repProdRmwed, hstP_eq]
                · simpa [repProdRmwed, hstP_ne _ _ _ h] using hr
              · have he := (occ_iss_inj hnew).2; simp [prodSetEmit, prodRmwEmit] at he
            uniqProdSet := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · obtain ⟨hw, h4⟩ := inv.uniqProdSet j r s q hprev
                refine ⟨hw, ?_⟩
                by_cases h : r = r0 ∧ s = s0 ∧ q = q0
                · rcases h with ⟨rfl, rfl, rfl⟩; simp [hstP_eq]
                · simpa [hstP_ne _ _ _ h] using h4
              · obtain ⟨ha, _⟩ := occ_iss_inj hnew; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
                exact ⟨hwin, by simp [hstP_eq]⟩
            uniqWaitIn := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqWaitIn j r k hprev
              · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
            uniqWaitRed := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqWaitRed j r k hprev
              · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
            uniqK21 := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqK21 j r k hprev
              · cases hnew
            uniqInit := fun j r hh hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqInit j r hh hprev
              · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
            uniqDeliv := fun j r hh sI hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqDeliv j r hh sI hprev
              · cases hnew
            ordWaitInBeforeInit0 := fun i j r hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
            ordWaitInBeforeK21 := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
                · cases hnew
              · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
            ordWaitRedBeforeK21 := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
                · cases hnew
              · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
            ordK21BeforeInit := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordK21BeforeInit i j r k hi' hj'
                · exact (prod_ne_ring r0 s0 r q0 (occ_iss_inj hnew).1).elim
              · cases hnew
            ordK21Unique := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordK21Unique i j r k hi' hj'
                · cases hnew
              · cases hnew
            ordProdStoreUnique := fun i j r s q hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordProdStoreUnique i j r s q hi' hj'
                · cases hnew
              · cases hnew
            ordProdSetUnique := fun i j r s q hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, hnew⟩
                · exact inv.ordProdSetUnique i j r s q hi' hj'
                · obtain ⟨ha, _⟩ := occ_iss_inj hnew; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
                  obtain ⟨_, h4⟩ := inv.uniqProdSet i r0 s0 q0 hi'; simp [hp0] at h4
              · obtain ⟨ha, _⟩ := occ_iss_inj hnew; obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · obtain ⟨_, h4⟩ := inv.uniqProdSet j r0 s0 q0 hj'; simp [hp0] at h4
                · rfl
          }

/-! ## Step 4: Ring consumer fire transitions (`waitIn`, `waitRed`, `flatPut`, `syncBump`, `syncWait`) -/

private theorem step_ring_fire {w vals init st c r0 e0 es0 cont m1 vs}
    (inv : RepInvAt w vals init st c)
    (atPC : c.pc (ring r0) = some (.waiting e0 es0 cont))
    (events : FireGroup (repairedRingLaunch w vals) (ring r0) c.toMachine (e0 :: es0) m1 vs) :
    ∃ st', RepInvAt w vals init st' { c with
      mem := m1.mem, history := m1.history, pending := m1.pending,
      pc := Function.update c.pc (ring r0) (some (.ready (cont vs))) } := by
  have hpc := inv.pcRing r0
  rw [atPC] at hpc
  -- Helper for all 4 `waitIn` phases
  have hWaitIn : ∀ (k0 : Fin 4) (p0 : Fin 30) (nextSt : RingStage),
      st.stR r0 = p0 →
      (hDone : p0.val + 1 = repWaitInDonePh k0) →
      e0 = waitInEmit r0 (segOf r0 k0) →
      es0 = [] →
      (∀ vs', repRingPC r0 ⟨p0.val + 1, by fin_cases k0 <;> simp [repWaitInDonePh] at hDone <;> omega⟩ = some (.ready (cont vs'))) →
      ∃ st', RepInvAt w vals init st' { c with
        mem := m1.mem, history := m1.history, pending := m1.pending,
        pc := Function.update c.pc (ring r0) (some (.ready (cont vs))) } := by
    intro k0 p0 nextSt hp0 hDone he0 hes0 hNextPC
    subst he0; subst hes0
    cases events with
    | cons _ _ _ hfire rest =>
      cases rest with
      | nil =>
        cases hfire with
        | wait _ _ _ _ _ old hread henabled =>
          have hif := inv.inFlagCell r0 (segOf r0 k0)
          rw [Machine.count?, hif] at hread
          change some (repInFlagVal st r0 (segOf r0 k0)) = some old at hread
          cases hread
          have hval1 : repInFlagVal st r0 (segOf r0 k0) = 1 := by simpa [Cmp.holds] using henabled
          have hpub : repPubDone st r0 (segOf r0 k0) := repInFlagVal_eq_one_iff.mp hval1
          obtain ⟨qW, hwin, h4⟩ := hpub
          obtain ⟨iSet, hiSet, hBothSet⟩ := inv.histPubSet r0 (segOf r0 k0) qW hwin h4
          have hRF : ReadsFrom (c.history ++ [.issued (ring r0) (waitInEmit r0 (segOf r0 k0))])
              iSet c.history.length (.word (inFlagAddr r0 (segOf r0 k0))) := by
            refine ⟨lt_len_of_getElem?_some hiSet, fun j x h1j h2j hj => ?_, fun h => h⟩
            rw [List.getElem?_append_left h2j] at hj
            apply allowedOcc_noWrite_inFlag (inv.histAllowed j x hj) r0 (segOf r0 k0)
            intro q' hEq; subst hEq
            obtain ⟨hw', _⟩ := inv.uniqProdSet j r0 (segOf r0 k0) q' hj
            rw [hwin] at hw'; cases hw'
            have := inv.ordProdSetUnique iSet j r0 (segOf r0 k0) qW hiSet hj
            omega
          have hSync : ∀ p : Addr, SyncEdge (repairedRingLaunch w vals).reach p
              (prod r0 (segOf r0 k0) qW, (prodSetEmit r0 (segOf r0 k0) qW).event)
              (ring r0, (waitInEmit r0 (segOf r0 k0)).event) := fun p =>
            ⟨.word (inFlagAddr r0 (segOf r0 k0)), .atomic .gpu .release, .atomic .gpu .acquire,
              by simp [prodSetEmit, Event.releaseOf?], by simp [waitInEmit, Event.acquireOf?],
              ⟨rfl, rfl, rfl, rfl⟩⟩
          have hBothWI : RepHBFromBothProds w vals
              (c.history ++ [.issued (ring r0) (waitInEmit r0 (segOf r0 k0))]) r0 (segOf r0 k0) c.history.length :=
            repHBFromBothProds_trans (repHBFromBothProds_append hBothSet) (fun p =>
              .rf (hSync p) (by rw [hist_append_elem_lt hiSet]; rfl) (by rw [getElem?_append_self]; rfl)
                (by simp only [prodSetEmit, Event.releaseOf?]; rfl) hRF)
          have hpLt : p0.val + 1 < 30 := by fin_cases k0 <;> simp [repWaitInDonePh] at hDone <;> omega
          have htr : ∀ (pc' : Agent → Option (Cursor RPC)),
              ({ c with history := c.history ++ [.issued (ring r0) (waitInEmit r0 (segOf r0 k0))], pc := pc' } : Config RPC).trace =
              c.trace ++ [(ring r0, (waitInEmit r0 (segOf r0 k0)).event)] := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, waitInEmit]
          let st' : RepInvState := { st with stR := fun r => if r = r0 then ⟨p0.val + 1, hpLt⟩ else st.stR r }
          have hp0Val : p0.val = 1 ∨ p0.val = 5 ∨ p0.val = 15 ∨ p0.val = 25 := by
            fin_cases k0 <;> simp [repWaitInDonePh] at hDone <;> omega
          refine ⟨st', ?_⟩
          refine {
            pcProd := fun r s q => by dsimp only; rw [same_prod_pc_update_ring]; exact inv.pcProd r s q
            pcRing := fun r => by
              by_cases h : r = r0
              · subst h; simp only [Function.update_self, st', ↓reduceIte]; exact (hNextPC _).symm
              · dsimp only; rw [Function.update_of_ne (fun hEq => h (ring_inj hEq)), inv.pcRing]; simp [st', h]
            pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hR r0)]; exact inv.pcOther a hP hR
            ringGuard := fun r => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte]
                have hg0 := inv.ringGuard r; rw [hp0] at hg0
                rcases hp0Val with h1 | h1 | h1 | h1 <;> simpa [repRingGuardAt, h1] using hg0
              · simp only [st', h, ↓reduceIte]; exact inv.ringGuard r
            winnerSome := inv.winnerSome
            winnerNone := inv.winnerNone
            ringWaitIn := fun r k hk => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hk
                by_cases hkEq : k = k0
                · subst hkEq; exact ⟨qW, hwin, h4⟩
                · exact inv.ringWaitIn r k (by
                    rw [hp0]; fin_cases k0 <;> fin_cases k <;> simp [repWaitInDonePh] at hDone hkEq hk ⊢ <;> omega)
              · exact inv.ringWaitIn r k (by simpa [st', h] using hk)
            ringWaitRed := fun r k hk => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hk
                exact inv.ringWaitRed r k (by rw [hp0]; rcases hp0Val with h1 | h1 | h1 | h1 <;> fin_cases k <;> simp [repWaitRedDonePh, h1] at hk ⊢)
              · exact inv.ringWaitRed r k (by simpa [st', h] using hk)
            xferNotStarted := fun r hh => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte]
                have hiff : p0.val + 1 < repPutDonePh hh ↔ (st.stR r).val < repPutDonePh hh := by
                  rw [hp0]; rcases hp0Val with h1 | h1 | h1 | h1 <;> fin_cases hh <;> simp [repPutDonePh, h1]
                rw [hiff]; exact inv.xferNotStarted r hh
              · simp only [st', h, ↓reduceIte]; exact inv.xferNotStarted r hh
            pendingMem := inv.pendingMem
            pendingNodup := inv.pendingNodup
            inCell := inv.inCell
            cntCell := inv.cntCell
            inFlagCell := inv.inFlagCell
            redFlagCell := inv.redFlagCell
            redFlagZero0 := inv.redFlagZero0
            redCellDeliv := fun r k q hd hlt => inv.redCellDeliv r k q hd (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hlt; rw [hp0]; omega
              · simpa [st', h] using hlt)
            redCellK21 := fun r k q hge => inv.redCellK21 r k q (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hge; rw [hp0]
                rcases hp0Val with h1 | h1 | h1 | h1 <;> fin_cases k <;> simp [repK21DonePh, h1] at hge ⊢
              · simpa [st', h] using hge)
            outCell := fun r q hge => inv.outCell r q (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hge; rw [hp0]
                rcases hp0Val with h1 | h1 | h1 | h1 <;> simp [repK21DonePh, h1] at hge
              · simpa [st', h] using hge)
            frameCell := inv.frameCell
            phaseVal := fun r => by
              change Counter.value _ ({ c with history := _ } : Config RPC).trace _ = _
              rw [htr, trace_phase_append_no_bump _ _ r (by simp [waitInEmit, Event.bump?]), inv.phaseVal r]
              by_cases h : r = r0
              · subst h; rw [hp0]; rcases hp0Val with h1 | h1 | h1 | h1 <;> simp [st', repPhaseCount, h1]
              · simp [st', h]
            histAllowed := fun j occ hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.histAllowed j occ hprev
              · subst hnew; right; right; right; right; right; right; left; exact ⟨r0, k0, rfl⟩
            histProdStore := fun r s q hs => let ⟨i, hi⟩ := inv.histProdStore r s q hs; ⟨i, hist_append_elem_lt hi⟩
            histProdRmw := fun r s q hr => by
              obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q hr
              exact ⟨i, hist_append_elem_lt hi,
                fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
                fun hw => repHBFromBothProds_append (hW hw)⟩
            histPubSet := fun r s q hw h4 =>
              let ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4; ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
            histWaitIn := fun r k hk => by
              by_cases h : r = r0 ∧ k = k0
              · rcases h with ⟨rfl, rfl⟩; exact ⟨c.history.length, by simp, hBothWI⟩
              · have hk' : repWaitInDonePh k ≤ (st.stR r).val := by
                  by_cases hr : r = r0
                  · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                    have hneK : k ≠ k0 := fun hEq => h ⟨rfl, hEq⟩
                    fin_cases k0 <;> fin_cases k <;> simp [repWaitInDonePh] at hDone hneK hk ⊢ <;> omega
                  · simpa [st', hr] using hk
                obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk'
                exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
            histWaitRed := fun r k hk => by
              have hk' : repWaitRedDonePh k ≤ (st.stR r).val := by
                by_cases hr : r = r0
                · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                  rcases hp0Val with h1 | h1 | h1 | h1 <;> fin_cases k <;> simp [repWaitRedDonePh, h1] at hk ⊢
                · simpa [st', hr] using hk
              obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk'
              exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
            histK21 := fun r k hk => by
              have hk' : repK21DonePh k ≤ (st.stR r).val := by
                by_cases hr : r = r0
                · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                  rcases hp0Val with h1 | h1 | h1 | h1 <;> fin_cases k <;> simp [repK21DonePh, h1] at hk ⊢
                · simpa [st', hr] using hk
              obtain ⟨i, hi⟩ := inv.histK21 r k hk'; exact ⟨i, hist_append_elem_lt hi⟩
            histXferInit := fun r hh sI hx => hist_append_elem_lt (inv.histXferInit r hh sI hx)
            histXferDeliv := fun r hh sI dI hx =>
              let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
            uniqProdStore := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdStore j r s q hprev
              · cases hnew
            uniqProdRmw := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdRmw j r s q hprev
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
            uniqProdSet := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdSet j r s q hprev
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
            uniqWaitIn := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0 := inv.uniqWaitIn j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0; omega
                · simp [st', h, h0]
              · obtain ⟨ha, he⟩ := occ_iss_inj hnew
                have hrEq : r0 = r := ring_inj ha; subst hrEq
                have hsEq : segOf r0 k0 = segOf r0 k := by
                  simp only [waitInEmit, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at he
                  exact (inFlagAddr_inj he.2.1.1).2
                have hkEq : k0 = k := by rw [← stageOf_segOf r0 k0, ← stageOf_segOf r0 k, hsEq]
                subst hkEq; simp [st', hDone]
            uniqWaitRed := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0 := inv.uniqWaitRed j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0; omega
                · simp [st', h, h0]
              · have he := (occ_iss_inj hnew).2; simp [waitInEmit, waitRedEmit] at he
            uniqK21 := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0 := inv.uniqK21 j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0; omega
                · simp [st', h, h0]
              · cases hnew
            uniqInit := fun j r hh hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqInit j r hh hprev
              · have he := (occ_iss_inj hnew).2; simp [waitInEmit, flatPutEmit] at he
            uniqDeliv := fun j r hh sI hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqDeliv j r hh sI hprev
              · cases hnew
            ordWaitInBeforeInit0 := fun i j r hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
                · have he := (occ_iss_inj hnew).2; simp [waitInEmit, flatPutEmit] at he
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew2⟩
                · obtain ⟨ha, he⟩ := occ_iss_inj hnew
                  have hrEq : r0 = r := ring_inj ha; subst hrEq
                  have hsEq : segOf r0 k0 = segOf r0 ⟨0, by decide⟩ := by
                    simp only [waitInEmit, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at he
                    exact (inFlagAddr_inj he.2.1.1).2
                  have hkEq : k0 = ⟨0, by decide⟩ := by rw [← stageOf_segOf r0 k0, ← stageOf_segOf r0 ⟨0, by decide⟩, hsEq]
                  subst hkEq
                  have hns : st.xfer r0 ⟨0, by decide⟩ = .notStarted :=
                    (inv.xferNotStarted r0 ⟨0, by decide⟩).mp (by simp [repWaitInDonePh, repPutDonePh] at hDone ⊢; rw [hp0]; omega)
                  rcases inv.uniqInit j r0 ⟨0, by decide⟩ hj' with h1 | ⟨_, h1⟩ <;> (rw [hns] at h1; cases h1)
                · have he := (occ_iss_inj hnew2).2; simp [waitInEmit, flatPutEmit] at he
            ordWaitInBeforeK21 := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
                · cases hnew
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew2⟩
                · obtain ⟨ha, he⟩ := occ_iss_inj hnew
                  have hrEq : r0 = r := ring_inj ha; subst hrEq
                  have hsEq : segOf r0 k0 = segOf r0 ⟨k.val + 1, by omega⟩ := by
                    simp only [waitInEmit, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at he
                    exact (inFlagAddr_inj he.2.1.1).2
                  have hkEq : k0 = ⟨k.val + 1, by omega⟩ := by rw [← stageOf_segOf r0 k0, ← stageOf_segOf r0 ⟨k.val + 1, by omega⟩, hsEq]
                  rw [hkEq] at hDone
                  have hge := inv.uniqK21 j r0 k hj'
                  rw [hp0] at hge; fin_cases k <;> simp [repWaitInDonePh, repK21DonePh] at hDone hge <;> omega
                · cases hnew2
            ordWaitRedBeforeK21 := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
                · cases hnew
              · have he := (occ_iss_inj hnew).2; simp [waitInEmit, waitRedEmit] at he
            ordK21BeforeInit := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordK21BeforeInit i j r k hi' hj'
                · have he := (occ_iss_inj hnew).2; simp [waitInEmit, flatPutEmit] at he
              · cases hnew
            ordK21Unique := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordK21Unique i j r k hi' hj'
                · cases hnew
              · cases hnew
            ordProdStoreUnique := fun i j r s q hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordProdStoreUnique i j r s q hi' hj'
                · cases hnew
              · cases hnew
            ordProdSetUnique := fun i j r s q hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordProdSetUnique i j r s q hi' hj'
                · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
          }
  -- Helper for all 3 `waitRed` phases
  have hWaitRed : ∀ (k0 : Fin 3) (p0 : Fin 30),
      st.stR r0 = p0 →
      (hDone : p0.val + 1 = repWaitRedDonePh k0) →
      e0 = waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩) →
      es0 = [] →
      (∀ vs', repRingPC r0 ⟨p0.val + 1, by fin_cases k0 <;> simp [repWaitRedDonePh] at hDone <;> omega⟩ = some (.ready (cont vs'))) →
      ∃ st', RepInvAt w vals init st' { c with
        mem := m1.mem, history := m1.history, pending := m1.pending,
        pc := Function.update c.pc (ring r0) (some (.ready (cont vs))) } := by
    intro k0 p0 hp0 hDone he0 hes0 hNextPC
    subst he0; subst hes0
    cases events with
    | cons _ _ _ hfire rest =>
      cases rest with
      | nil =>
        cases hfire with
        | wait _ _ _ _ _ old hread henabled =>
          have hrf := inv.redFlagCell r0 k0
          rw [Machine.count?, hrf] at hread
          change some (match st.xfer (fromRank r0) k0 with | .delivered _ _ => 1 | _ => 0) = some old at hread
          cases hread
          have hdel : ∃ sIdx dIdx, st.xfer (fromRank r0) k0 = .delivered sIdx dIdx := by
            cases hx : st.xfer (fromRank r0) k0 with
            | delivered sI dI => exact ⟨sI, dI, rfl⟩
            | notStarted => rw [hx] at henabled; simp [Cmp.holds] at henabled
            | inFlight _ => rw [hx] at henabled; simp [Cmp.holds] at henabled
          obtain ⟨sIdx, dIdx, hxDel⟩ := hdel
          obtain ⟨hdGet, _⟩ := inv.histXferDeliv (fromRank r0) k0 sIdx dIdx hxDel
          have hRF : ReadsFrom (c.history ++ [.issued (ring r0) (waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩))])
              dIdx c.history.length (.word (redFlagAddr r0 (segOf r0 ⟨k0.val + 1, by omega⟩))) := by
            refine ⟨lt_len_of_getElem?_some hdGet, fun j x h1j h2j hj => ?_, fun h => h⟩
            rw [List.getElem?_append_left h2j] at hj
            apply allowedOcc_noWrite_redFlag (inv.histAllowed j x hj) r0 k0
            intro sI' hEq; subst hEq
            have hx2 := inv.uniqDeliv j (fromRank r0) k0 sI' hj
            rw [hxDel] at hx2; cases hx2; omega
          have hSync : ∀ p : Addr, p.space = .global r0.val →
              SyncEdge (repairedRingLaunch w vals).reach p
                (ring (fromRank r0), .complete (flatRingTransfer (fromRank r0) k0))
                (ring r0, (waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩)).event) := by
            intro p hpSpace
            have hto : toRank (fromRank r0) = r0 := toRank_fromRank r0
            have hseg : segOf (fromRank r0) ⟨k0.val, by omega⟩ = segOf r0 ⟨k0.val + 1, by omega⟩ := segOf_fromRank r0 k0
            refine ⟨.word (redFlagAddr r0 (segOf r0 ⟨k0.val + 1, by omega⟩)), .shmem .release, .shmem .acquire,
              ?_, by simp [waitRedEmit, Event.acquireOf?], ⟨rfl, rfl, Or.inr hpSpace⟩⟩
            simp [flatRingTransfer, Event.releaseOf?, hto, hseg]
          have hHBDel : ∀ p : Addr, p.space = .global r0.val →
              RingHB (repairedRingLaunch w vals)
                (c.history ++ [.issued (ring r0) (waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩))])
                p dIdx c.history.length := fun p hpSpace =>
            .rf (hSync p hpSpace) (by rw [hist_append_elem_lt hdGet]; rfl) (by rw [getElem?_append_self]; rfl)
              (by simp only [flatRingTransfer, Event.releaseOf?, toRank_fromRank, segOf_fromRank]; rfl) hRF
          have hpLt : p0.val + 1 < 30 := by fin_cases k0 <;> simp [repWaitRedDonePh] at hDone <;> omega
          have htr : ∀ (pc' : Agent → Option (Cursor RPC)),
              ({ c with history := c.history ++ [.issued (ring r0) (waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩))], pc := pc' } : Config RPC).trace =
              c.trace ++ [(ring r0, (waitRedEmit r0 (segOf r0 ⟨k0.val + 1, by omega⟩)).event)] := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, waitRedEmit]
          let st' : RepInvState := { st with stR := fun r => if r = r0 then ⟨p0.val + 1, hpLt⟩ else st.stR r }
          have hp0Val : p0.val = 7 ∨ p0.val = 17 ∨ p0.val = 27 := by
            fin_cases k0 <;> simp [repWaitRedDonePh] at hDone <;> omega
          refine ⟨st', ?_⟩
          refine {
            pcProd := fun r s q => by dsimp only; rw [same_prod_pc_update_ring]; exact inv.pcProd r s q
            pcRing := fun r => by
              by_cases h : r = r0
              · subst h; simp only [Function.update_self, st', ↓reduceIte]; exact (hNextPC _).symm
              · dsimp only; rw [Function.update_of_ne (fun hEq => h (ring_inj hEq)), inv.pcRing]; simp [st', h]
            pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hR r0)]; exact inv.pcOther a hP hR
            ringGuard := fun r => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte]
                have hg0 := inv.ringGuard r; rw [hp0] at hg0
                rcases hp0Val with h1 | h1 | h1 <;> simpa [repRingGuardAt, h1] using hg0
              · simp only [st', h, ↓reduceIte]; exact inv.ringGuard r
            winnerSome := inv.winnerSome
            winnerNone := inv.winnerNone
            ringWaitIn := fun r k hk => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hk
                exact inv.ringWaitIn r k (by rw [hp0]; rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repWaitInDonePh, h1] at hk ⊢)
              · exact inv.ringWaitIn r k (by simpa [st', h] using hk)
            ringWaitRed := fun r k hk => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hk
                by_cases hkEq : k = k0
                · subst hkEq; exact ⟨sIdx, dIdx, hxDel⟩
                · exact inv.ringWaitRed r k (by rw [hp0]; fin_cases k0 <;> fin_cases k <;> simp [repWaitRedDonePh] at hDone hkEq hk ⊢ <;> omega)
              · exact inv.ringWaitRed r k (by simpa [st', h] using hk)
            xferNotStarted := fun r hh => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte]
                have hiff : p0.val + 1 < repPutDonePh hh ↔ (st.stR r).val < repPutDonePh hh := by
                  rw [hp0]; rcases hp0Val with h1 | h1 | h1 <;> fin_cases hh <;> simp [repPutDonePh, h1]
                rw [hiff]; exact inv.xferNotStarted r hh
              · simp only [st', h, ↓reduceIte]; exact inv.xferNotStarted r hh
            pendingMem := inv.pendingMem
            pendingNodup := inv.pendingNodup
            inCell := inv.inCell
            cntCell := inv.cntCell
            inFlagCell := inv.inFlagCell
            redFlagCell := inv.redFlagCell
            redFlagZero0 := inv.redFlagZero0
            redCellDeliv := fun r k q hd hlt => inv.redCellDeliv r k q hd (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hlt; rw [hp0]; omega
              · simpa [st', h] using hlt)
            redCellK21 := fun r k q hge => inv.redCellK21 r k q (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hge; rw [hp0]
                rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repK21DonePh, h1] at hge ⊢
              · simpa [st', h] using hge)
            outCell := fun r q hge => inv.outCell r q (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hge; rw [hp0]
                rcases hp0Val with h1 | h1 | h1 <;> simp [repK21DonePh, h1] at hge
              · simpa [st', h] using hge)
            frameCell := inv.frameCell
            phaseVal := fun r => by
              change Counter.value _ ({ c with history := _ } : Config RPC).trace _ = _
              rw [htr, trace_phase_append_no_bump _ _ r (by simp [waitRedEmit, Event.bump?]), inv.phaseVal r]
              by_cases h : r = r0
              · subst h; rw [hp0]; rcases hp0Val with h1 | h1 | h1 <;> simp [st', repPhaseCount, h1]
              · simp [st', h]
            histAllowed := fun j occ hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.histAllowed j occ hprev
              · subst hnew; right; right; right; right; right; right; right; left; exact ⟨r0, k0, rfl⟩
            histProdStore := fun r s q hs => let ⟨i, hi⟩ := inv.histProdStore r s q hs; ⟨i, hist_append_elem_lt hi⟩
            histProdRmw := fun r s q hr => by
              obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q hr
              exact ⟨i, hist_append_elem_lt hi,
                fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
                fun hw => repHBFromBothProds_append (hW hw)⟩
            histPubSet := fun r s q hw h4 =>
              let ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4; ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
            histWaitIn := fun r k hk => by
              have hk' : repWaitInDonePh k ≤ (st.stR r).val := by
                by_cases hr : r = r0
                · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                  rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repWaitInDonePh, h1] at hk ⊢
                · simpa [st', hr] using hk
              obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk'
              exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
            histWaitRed := fun r k hk => by
              by_cases h : r = r0 ∧ k = k0
              · rcases h with ⟨rfl, rfl⟩
                exact ⟨c.history.length, sIdx, dIdx, hxDel, by simp, hHBDel⟩
              · have hk' : repWaitRedDonePh k ≤ (st.stR r).val := by
                  by_cases hr : r = r0
                  · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                    have hneK : k ≠ k0 := fun hEq => h ⟨rfl, hEq⟩
                    fin_cases k0 <;> fin_cases k <;> simp [repWaitRedDonePh] at hDone hneK hk ⊢ <;> omega
                  · simpa [st', hr] using hk
                obtain ⟨i, sI, dI, hxf, hi, hHB⟩ := inv.histWaitRed r k hk'
                exact ⟨i, sI, dI, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
            histK21 := fun r k hk => by
              have hk' : repK21DonePh k ≤ (st.stR r).val := by
                by_cases hr : r = r0
                · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                  rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repK21DonePh, h1] at hk ⊢
                · simpa [st', hr] using hk
              obtain ⟨i, hi⟩ := inv.histK21 r k hk'; exact ⟨i, hist_append_elem_lt hi⟩
            histXferInit := fun r hh sI hx => hist_append_elem_lt (inv.histXferInit r hh sI hx)
            histXferDeliv := fun r hh sI dI hx =>
              let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; ⟨hist_append_elem_lt hd, hlt⟩
            uniqProdStore := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdStore j r s q hprev
              · cases hnew
            uniqProdRmw := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdRmw j r s q hprev
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
            uniqProdSet := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdSet j r s q hprev
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
            uniqWaitIn := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0 := inv.uniqWaitIn j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0; omega
                · simp [st', h, h0]
              · have he := (occ_iss_inj hnew).2; simp [waitRedEmit, waitInEmit] at he
            uniqWaitRed := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0 := inv.uniqWaitRed j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0; omega
                · simp [st', h, h0]
              · obtain ⟨ha, he⟩ := occ_iss_inj hnew
                have hrEq : r0 = r := ring_inj ha; subst hrEq
                have hsEq : segOf r0 ⟨k0.val + 1, by omega⟩ = segOf r0 ⟨k.val + 1, by omega⟩ := by
                  simp only [waitRedEmit, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at he
                  exact (redFlagAddr_inj he.2.1.1).2
                have hkEq : k0 = k := by
                  have := congrArg (stageOf r0) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
                  exact Fin.ext (by simpa using congrArg Fin.val this)
                subst hkEq; simp [st', hDone]
            uniqK21 := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0 := inv.uniqK21 j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0; omega
                · simp [st', h, h0]
              · cases hnew
            uniqInit := fun j r hh hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqInit j r hh hprev
              · have he := (occ_iss_inj hnew).2; simp [waitRedEmit, flatPutEmit] at he
            uniqDeliv := fun j r hh sI hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqDeliv j r hh sI hprev
              · cases hnew
            ordWaitInBeforeInit0 := fun i j r hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
                · have he := (occ_iss_inj hnew).2; simp [waitRedEmit, flatPutEmit] at he
              · have he := (occ_iss_inj hnew).2; simp [waitRedEmit, waitInEmit] at he
            ordWaitInBeforeK21 := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
                · cases hnew
              · have he := (occ_iss_inj hnew).2; simp [waitRedEmit, waitInEmit] at he
            ordWaitRedBeforeK21 := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
                · cases hnew
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew2⟩
                · obtain ⟨ha, he⟩ := occ_iss_inj hnew
                  have hrEq : r0 = r := ring_inj ha; subst hrEq
                  have hsEq : segOf r0 ⟨k0.val + 1, by omega⟩ = segOf r0 ⟨k.val + 1, by omega⟩ := by
                    simp only [waitRedEmit, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at he
                    exact (redFlagAddr_inj he.2.1.1).2
                  have hkEq : k0 = k := by
                    have := congrArg (stageOf r0) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
                    exact Fin.ext (by simpa using congrArg Fin.val this)
                  subst hkEq
                  have hge := inv.uniqK21 j r0 k0 hj'
                  rw [hp0] at hge; fin_cases k0 <;> simp [repWaitRedDonePh, repK21DonePh] at hDone hge <;> omega
                · cases hnew2
            ordK21BeforeInit := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordK21BeforeInit i j r k hi' hj'
                · have he := (occ_iss_inj hnew).2; simp [waitRedEmit, flatPutEmit] at he
              · cases hnew
            ordK21Unique := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordK21Unique i j r k hi' hj'
                · cases hnew
              · cases hnew
            ordProdStoreUnique := fun i j r s q hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordProdStoreUnique i j r s q hi' hj'
                · cases hnew
              · cases hnew
            ordProdSetUnique := fun i j r s q hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordProdSetUnique i j r s q hi' hj'
                · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
          }
  -- Helper for all 3 `flatPut` phases
  have hPut : ∀ (h0 : Fin 3) (p0 : Fin 30),
      st.stR r0 = p0 →
      (hDone : p0.val + 1 = repPutDonePh h0) →
      e0 = flatPutEmit r0 h0 →
      es0 = [] →
      (∀ vs', repRingPC r0 ⟨p0.val + 1, by fin_cases h0 <;> simp [repPutDonePh] at hDone <;> omega⟩ = some (.ready (cont vs'))) →
      ∃ st', RepInvAt w vals init st' { c with
        mem := m1.mem, history := m1.history, pending := m1.pending,
        pc := Function.update c.pc (ring r0) (some (.ready (cont vs))) } := by
    intro h0 p0 hp0 hDone he0 hes0 hNextPC
    subst he0; subst hes0
    cases events with
    | cons _ _ _ hfire rest =>
      cases rest with
      | nil =>
        cases hfire with
        | initiate _ _ _ =>
          have hpLt : p0.val + 1 < 30 := by fin_cases h0 <;> simp [repPutDonePh] at hDone <;> omega
          have hp0Val : p0.val = 3 ∨ p0.val = 13 ∨ p0.val = 23 := by
            fin_cases h0 <;> simp [repPutDonePh] at hDone <;> omega
          have hns : st.xfer r0 h0 = .notStarted :=
            (inv.xferNotStarted r0 h0).mp (by rw [hp0]; omega)
          have hnotMem := not_mem_pending_of_notStarted inv hns c.history.length
          have htr : ∀ (pc' : Agent → Option (Cursor RPC)),
              ({ c with history := c.history ++ [.issued (ring r0) (flatPutEmit r0 h0)], pending := ⟨ring r0, flatRingTransfer r0 h0, c.history.length, none⟩ :: c.pending, pc := pc' } : Config RPC).trace =
              c.trace ++ [(ring r0, (flatPutEmit r0 h0).event)] := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, flatPutEmit]
          let st' : RepInvState :=
            { st with
              stR := fun r => if r = r0 then ⟨p0.val + 1, hpLt⟩ else st.stR r
              xfer := fun r h => if r = r0 ∧ h = h0 then .inFlight c.history.length else st.xfer r h }
          refine ⟨st', ?_⟩
          refine {
            pcProd := fun r s q => by dsimp only; rw [same_prod_pc_update_ring]; exact inv.pcProd r s q
            pcRing := fun r => by
              by_cases h : r = r0
              · subst h; simp only [Function.update_self, st', ↓reduceIte]; exact (hNextPC _).symm
              · dsimp only; rw [Function.update_of_ne (fun hEq => h (ring_inj hEq)), inv.pcRing]; simp [st', h]
            pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hR r0)]; exact inv.pcOther a hP hR
            ringGuard := fun r => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte]
                have hg0 := inv.ringGuard r; rw [hp0] at hg0
                rcases hp0Val with h1 | h1 | h1 <;> simpa [repRingGuardAt, h1] using hg0
              · simp only [st', h, ↓reduceIte]; exact inv.ringGuard r
            winnerSome := inv.winnerSome
            winnerNone := inv.winnerNone
            ringWaitIn := fun r k hk => by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hk
                exact inv.ringWaitIn r k (by rw [hp0]; rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repWaitInDonePh, h1] at hk ⊢)
              · exact inv.ringWaitIn r k (by simpa [st', h] using hk)
            ringWaitRed := fun r k hk => by
              have hk' : repWaitRedDonePh k ≤ (st.stR r).val := by
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte] at hk; rw [hp0]
                  rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repWaitRedDonePh, h1] at hk ⊢
                · simpa [st', h] using hk
              obtain ⟨sI, dI, hd⟩ := inv.ringWaitRed r k hk'
              have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨rfl, rfl⟩; rw [hns] at hd; cases hd
              exact ⟨sI, dI, by simp [st', hne, hd]⟩
            xferNotStarted := fun r hh => by
              by_cases h : r = r0 ∧ hh = h0
              · rcases h with ⟨rfl, rfl⟩; simp [st', hDone]
              · have hiff : (st'.stR r).val < repPutDonePh hh ↔ (st.stR r).val < repPutDonePh hh := by
                  by_cases hr : r = r0
                  · subst hr; simp only [st', ↓reduceIte]; rw [hp0]
                    have hneH : hh ≠ h0 := fun hEq => h ⟨rfl, hEq⟩
                    fin_cases h0 <;> fin_cases hh <;> simp [repPutDonePh] at hDone hneH ⊢ <;> omega
                  · simp [st', hr]
                rw [hiff]; simp only [st', h, ↓reduceIte]; exact inv.xferNotStarted r hh
            pendingMem := fun o => by
              dsimp only [flatPutEmit, flatRingTransfer]
              constructor
              · intro ho
                rcases List.mem_cons.mp ho with rfl | hprev
                · exact ⟨r0, h0, c.history.length, by simp [st'], rfl⟩
                · obtain ⟨r, hh, sI, hxf, rfl⟩ := (inv.pendingMem o).mp hprev
                  have hne : ¬ (r = r0 ∧ hh = h0) := by rintro ⟨rfl, rfl⟩; rw [hns] at hxf; cases hxf
                  exact ⟨r, hh, sI, by simp [st', hne, hxf], rfl⟩
              · rintro ⟨r, hh, sI, hxf, rfl⟩
                by_cases h : r = r0 ∧ hh = h0
                · rcases h with ⟨rfl, rfl⟩
                  simp only [st'] at hxf; cases hxf
                  exact List.mem_cons_self
                · simp only [st', h, ↓reduceIte] at hxf
                  exact List.mem_cons_of_mem _ ((inv.pendingMem _).mpr ⟨r, hh, sI, hxf, rfl⟩)
            pendingNodup := List.nodup_cons.mpr ⟨hnotMem, inv.pendingNodup⟩
            inCell := inv.inCell
            cntCell := inv.cntCell
            inFlagCell := inv.inFlagCell
            redFlagCell := fun r k => by
              by_cases h : fromRank r = r0 ∧ k = h0
              · rcases h with ⟨hfr, rfl⟩
                have hrf := inv.redFlagCell r k
                rw [hfr, hns] at hrf; simpa [st', hfr] using hrf
              · simpa [st', h] using inv.redFlagCell r k
            redFlagZero0 := inv.redFlagZero0
            redCellDeliv := fun r k q hd hlt => by
              obtain ⟨sI, dI, hxd⟩ := hd
              have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, h2⟩; simp [st', h1, h2] at hxd
              simp only [st', hne, ↓reduceIte] at hxd
              exact inv.redCellDeliv r k q ⟨sI, dI, hxd⟩ (by
                by_cases hr : r = r0
                · subst hr; simp only [st', ↓reduceIte] at hlt; rw [hp0]; omega
                · simpa [st', hr] using hlt)
            redCellK21 := fun r k q hge => inv.redCellK21 r k q (by
              by_cases hr : r = r0
              · subst hr; simp only [st', ↓reduceIte] at hge; rw [hp0]
                rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repK21DonePh, h1] at hge ⊢
              · simpa [st', hr] using hge)
            outCell := fun r q hge => inv.outCell r q (by
              by_cases hr : r = r0
              · subst hr; simp only [st', ↓reduceIte] at hge; rw [hp0]
                rcases hp0Val with h1 | h1 | h1 <;> simp [repK21DonePh, h1] at hge
              · simpa [st', hr] using hge)
            frameCell := inv.frameCell
            phaseVal := fun r => by
              have htr' : ∀ pc', ({ c with history := c.history ++ [.issued (ring r0) (flatPutEmit r0 h0)], pending := ⟨ring r0, flatRingTransfer r0 h0, c.history.length, if (flatRingTransfer r0 h0).nbi then none else some ((flatRingTransfer r0 h0).src.map c.mem.cell)⟩ :: c.pending, pc := pc' } : Config RPC).trace =
                  c.trace ++ [(ring r0, (flatPutEmit r0 h0).event)] := fun _ => by
                simp [Machine.trace, List.filterMap_append, Occurrence.event?, flatPutEmit]
              rw [htr' _, trace_phase_append_no_bump _ _ r (by simp [flatPutEmit, Event.bump?]), inv.phaseVal r]
              by_cases h : r = r0
              · subst h; rw [hp0]; rcases hp0Val with h1 | h1 | h1 <;> simp [st', repPhaseCount, h1]
              · simp [st', h]
            histAllowed := fun j occ hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.histAllowed j occ hprev
              · subst hnew; right; right; right; right; right; right; right; right; left; exact ⟨r0, h0, rfl⟩
            histProdStore := fun r s q hs => let ⟨i, hi⟩ := inv.histProdStore r s q hs; ⟨i, hist_append_elem_lt hi⟩
            histProdRmw := fun r s q hr => by
              obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q hr
              exact ⟨i, hist_append_elem_lt hi,
                fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
                fun hw => repHBFromBothProds_append (hW hw)⟩
            histPubSet := fun r s q hw h4 =>
              let ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4; ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
            histWaitIn := fun r k hk => by
              have hk' : repWaitInDonePh k ≤ (st.stR r).val := by
                by_cases hr : r = r0
                · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                  rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repWaitInDonePh, h1] at hk ⊢
                · simpa [st', hr] using hk
              obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk'
              exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
            histWaitRed := fun r k hk => by
              have hk' : repWaitRedDonePh k ≤ (st.stR r).val := by
                by_cases hr : r = r0
                · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                  rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repWaitRedDonePh, h1] at hk ⊢
                · simpa [st', hr] using hk
              obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk'
              have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, h2⟩; rw [h1, h2, hns] at hxf; cases hxf
              exact ⟨i, sIdx, dIdx, by simp [st', hne, hxf], hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
            histK21 := fun r k hk => by
              have hk' : repK21DonePh k ≤ (st.stR r).val := by
                by_cases hr : r = r0
                · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                  rcases hp0Val with h1 | h1 | h1 <;> fin_cases k <;> simp [repK21DonePh, h1] at hk ⊢
                · simpa [st', hr] using hk
              obtain ⟨i, hi⟩ := inv.histK21 r k hk'; exact ⟨i, hist_append_elem_lt hi⟩
            histXferInit := fun r hh sI hx => by
              by_cases h : r = r0 ∧ hh = h0
              · rcases h with ⟨rfl, rfl⟩
                simp only [st'] at hx
                rcases hx with hx1 | ⟨_, hx2⟩
                · cases hx1; simp
                · cases hx2
              · simp only [st', h, ↓reduceIte] at hx; exact hist_append_elem_lt (inv.histXferInit r hh sI hx)
            histXferDeliv := fun r hh sI dI hx => by
              have hne : ¬ (r = r0 ∧ hh = h0) := by rintro ⟨rfl, rfl⟩; simp [st'] at hx
              simp only [st', hne, ↓reduceIte] at hx
              let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; exact ⟨hist_append_elem_lt hd, hlt⟩
            uniqProdStore := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdStore j r s q hprev
              · cases hnew
            uniqProdRmw := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdRmw j r s q hprev
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
            uniqProdSet := fun j r s q hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · exact inv.uniqProdSet j r s q hprev
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
            uniqWaitIn := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0' := inv.uniqWaitIn j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0'; omega
                · simp [st', h, h0']
              · have he := (occ_iss_inj hnew).2; simp [flatPutEmit, waitInEmit] at he
            uniqWaitRed := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0' := inv.uniqWaitRed j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0'; omega
                · simp [st', h, h0']
              · have he := (occ_iss_inj hnew).2; simp [flatPutEmit, waitRedEmit] at he
            uniqK21 := fun j r k hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0' := inv.uniqK21 j r k hprev
                by_cases h : r = r0
                · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0'; omega
                · simp [st', h, h0']
              · cases hnew
            uniqInit := fun j r hh hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨rfl, hnew⟩
              · have h0' := inv.uniqInit j r hh hprev
                have hne : ¬ (r = r0 ∧ hh = h0) := by rintro ⟨rfl, rfl⟩; rcases h0' with h1 | ⟨_, h1⟩ <;> (rw [hns] at h1; cases h1)
                simpa [st', hne] using h0'
              · obtain ⟨ha, he⟩ := occ_iss_inj hnew
                have hrEq : r0 = r := ring_inj ha; subst hrEq
                have htEq : flatRingTransfer r0 h0 = flatRingTransfer r0 hh := by
                  simp only [flatPutEmit, Emission.mk.injEq, Event.initiate.injEq] at he; exact he.2.1
                have hhEq : h0 = hh := (flatRingTransfer_inj htEq).2
                subst hhEq; left; simp [st']
            uniqDeliv := fun j r hh sI hj => by
              rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
              · have h0' := inv.uniqDeliv j r hh sI hprev
                have hne : ¬ (r = r0 ∧ hh = h0) := by rintro ⟨rfl, rfl⟩; rw [hns] at h0'; cases h0'
                simpa [st', hne] using h0'
              · cases hnew
            ordWaitInBeforeInit0 := fun i j r hi hj => by
              rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
                · exact hlt
              · have he := (occ_iss_inj hnew).2; simp [flatPutEmit, waitInEmit] at he
            ordWaitInBeforeK21 := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
                · cases hnew
              · have he := (occ_iss_inj hnew).2; simp [flatPutEmit, waitInEmit] at he
            ordWaitRedBeforeK21 := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
                · cases hnew
              · have he := (occ_iss_inj hnew).2; simp [flatPutEmit, waitRedEmit] at he
            ordK21BeforeInit := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · exact inv.ordK21BeforeInit i j r k hi' hj'
                · exact hlt
              · cases hnew
            ordK21Unique := fun i j r k hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordK21Unique i j r k hi' hj'
                · cases hnew
              · cases hnew
            ordProdStoreUnique := fun i j r s q hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordProdStoreUnique i j r s q hi' hj'
                · cases hnew
              · cases hnew
            ordProdSetUnique := fun i j r s q hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
                · exact inv.ordProdSetUnique i j r s q hi' hj'
                · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
              · exact (prod_ne_ring r s r0 q (occ_iss_inj hnew).1.symm).elim
          }
  -- Helper for both `syncBump` (phases 9, 19) and both `syncWait` (phases 11, 21)
  have hSyncOp : ∀ (p0 : Fin 30) (isBump : Bool) (round : Nat),
      st.stR r0 = p0 →
      (hSpec : if isBump then (p0.val = 9 ∨ p0.val = 19) ∧ e0 = syncBumpEmit r0
       else ((p0.val = 11 ∧ round = 1) ∨ (p0.val = 21 ∧ round = 2)) ∧ e0 = syncWaitEmit r0 round) →
      es0 = [] →
      (∀ vs', repRingPC r0 ⟨p0.val + 1, by cases isBump <;> simp at hSpec <;> rcases hSpec.1 with h1 | h1 <;> omega⟩ = some (.ready (cont vs'))) →
      ∃ st', RepInvAt w vals init st' { c with
        mem := m1.mem, history := m1.history, pending := m1.pending,
        pc := Function.update c.pc (ring r0) (some (.ready (cont vs))) } := by
    intro p0 isBump round hp0 hSpec hes0 hNextPC
    subst hes0
    have hpLt : p0.val + 1 < 30 := by
      cases isBump <;> simp at hSpec <;> rcases hSpec.1 with h1 | h1 <;> omega
    have hcases : (p0.val = 9 ∧ isBump = Bool.true ∧ e0 = syncBumpEmit r0) ∨
        (p0.val = 19 ∧ isBump = Bool.true ∧ e0 = syncBumpEmit r0) ∨
        (p0.val = 11 ∧ isBump = Bool.false ∧ round = 1 ∧ e0 = syncWaitEmit r0 1) ∨
        (p0.val = 21 ∧ isBump = Bool.false ∧ round = 2 ∧ e0 = syncWaitEmit r0 2) := by
      cases isBump
      · simp at hSpec; rcases hSpec.1 with ⟨h1, rfl⟩ | ⟨h1, rfl⟩
        · exact Or.inr (Or.inr (Or.inl ⟨h1, rfl, rfl, hSpec.2⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨h1, rfl, rfl, hSpec.2⟩))
      · simp at hSpec; rcases hSpec.1 with h1 | h1
        · exact Or.inl ⟨h1, rfl, hSpec.2⟩
        · exact Or.inr (Or.inl ⟨h1, rfl, hSpec.2⟩)
    cases events with
    | @cons _ _ mem1 pend1 _ _ _ _ _ _ _ hfire rest =>
      cases rest with
      | nil =>
        let m1 : Machine := ⟨mem1, c.history ++ [.issued (ring r0) e0], pend1⟩
        have hmemEq : m1.mem = c.mem ∧ m1.pending = c.pending ∧ m1.history = c.history ++ [.issued (ring r0) e0] := by
          rcases hcases with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩
          · cases hfire with | bump _ _ _ _ => exact ⟨rfl, rfl, rfl⟩
          · cases hfire with | bump _ _ _ _ => exact ⟨rfl, rfl, rfl⟩
          · cases hfire with | wait _ _ _ _ _ _ _ _ => exact ⟨rfl, rfl, rfl⟩
          · cases hfire with | wait _ _ _ _ _ _ _ _ => exact ⟨rfl, rfl, rfl⟩
        obtain ⟨hmEq, hpEq, hhEq⟩ := hmemEq
        have htr : m1.trace = c.trace ++ [(e0.actor, e0.event)] := by
          simp [Machine.trace, hhEq, List.filterMap_append, Occurrence.event?]
        let st' : RepInvState := { st with stR := fun r => if r = r0 then ⟨p0.val + 1, hpLt⟩ else st.stR r }
        have hNoEmit : (∀ r s q, e0 ≠ prodRmwEmit r s q) ∧ (∀ r s q, e0 ≠ prodSetEmit r s q) ∧
            (∀ r k, e0 ≠ waitInEmit r k) ∧ (∀ r k, e0 ≠ waitRedEmit r k) ∧ (∀ r h, e0 ≠ flatPutEmit r h) := by
          rcases hcases with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;>
            exact ⟨fun _ _ _ h => by simp [syncBumpEmit, syncWaitEmit, prodRmwEmit] at h,
              fun _ _ _ h => by simp [syncBumpEmit, syncWaitEmit, prodSetEmit] at h,
              fun _ _ h => by simp [syncBumpEmit, syncWaitEmit, waitInEmit] at h,
              fun _ _ h => by simp [syncBumpEmit, syncWaitEmit, waitRedEmit] at h,
              fun _ _ h => by simp [syncBumpEmit, syncWaitEmit, flatPutEmit] at h⟩
        refine ⟨st', ?_⟩
        refine {
          pcProd := fun r s q => by dsimp only; rw [same_prod_pc_update_ring]; exact inv.pcProd r s q
          pcRing := fun r => by
            by_cases h : r = r0
            · subst h; simp only [Function.update_self, st', ↓reduceIte]; exact (hNextPC _).symm
            · dsimp only; rw [Function.update_of_ne (fun hEq => h (ring_inj hEq)), inv.pcRing]; simp [st', h]
          pcOther := fun a hP hR => by dsimp only; rw [same_other_pc_update (hR r0)]; exact inv.pcOther a hP hR
          ringGuard := fun r => by
            rw [hmEq]
            by_cases h : r = r0
            · subst h; simp only [st', ↓reduceIte]
              have hg0 := inv.ringGuard r; rw [hp0] at hg0
              rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;>
                simpa [repRingGuardAt, h1] using hg0
            · simp only [st', h, ↓reduceIte]; exact inv.ringGuard r
          winnerSome := inv.winnerSome
          winnerNone := inv.winnerNone
          ringWaitIn := fun r k hk => by
            by_cases h : r = r0
            · subst h; simp only [st', ↓reduceIte] at hk
              exact inv.ringWaitIn r k (by rw [hp0]; rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;> fin_cases k <;> simp [repWaitInDonePh, h1] at hk ⊢)
            · exact inv.ringWaitIn r k (by simpa [st', h] using hk)
          ringWaitRed := fun r k hk => by
            by_cases h : r = r0
            · subst h; simp only [st', ↓reduceIte] at hk
              exact inv.ringWaitRed r k (by rw [hp0]; rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;> fin_cases k <;> simp [repWaitRedDonePh, h1] at hk ⊢)
            · exact inv.ringWaitRed r k (by simpa [st', h] using hk)
          xferNotStarted := fun r hh => by
            by_cases h : r = r0
            · subst h; simp only [st', ↓reduceIte]
              have hiff : p0.val + 1 < repPutDonePh hh ↔ (st.stR r).val < repPutDonePh hh := by
                rw [hp0]; rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;> fin_cases hh <;> simp [repPutDonePh, h1]
              rw [hiff]; exact inv.xferNotStarted r hh
            · simp only [st', h, ↓reduceIte]; exact inv.xferNotStarted r hh
          pendingMem := by rw [hpEq]; exact inv.pendingMem
          pendingNodup := by rw [hpEq]; exact inv.pendingNodup
          inCell := by rw [hmEq]; exact inv.inCell
          cntCell := by rw [hmEq]; exact inv.cntCell
          inFlagCell := by rw [hmEq]; exact inv.inFlagCell
          redFlagCell := by rw [hmEq]; exact inv.redFlagCell
          redFlagZero0 := by rw [hmEq]; exact inv.redFlagZero0
          redCellDeliv := fun r k q hd hlt => by
            rw [hmEq]; exact inv.redCellDeliv r k q hd (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hlt; rw [hp0]; omega
              · simpa [st', h] using hlt)
          redCellK21 := fun r k q hge => by
            rw [hmEq]; exact inv.redCellK21 r k q (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hge; rw [hp0]
                rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;> fin_cases k <;> simp [repK21DonePh, h1] at hge ⊢
              · simpa [st', h] using hge)
          outCell := fun r q hge => by
            rw [hmEq]; exact inv.outCell r q (by
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte] at hge; rw [hp0]
                rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;> simp [repK21DonePh, h1] at hge
              · simpa [st', h] using hge)
          frameCell := by rw [hmEq]; exact inv.frameCell
          phaseVal := fun r => by
            change Counter.value _ m1.trace _ = _
            rw [htr]
            rcases hcases with ⟨h1, _, rfl⟩ | ⟨h1, _, rfl⟩ | ⟨h1, _, _, rfl⟩ | ⟨h1, _, _, rfl⟩
            · by_cases h : r = r0
              · subst h; change Counter.value _ (c.trace ++ [(ring r, (syncBumpEmit r).event)]) _ = _
                rw [trace_phase_append_add1, inv.phaseVal r, hp0]; simp [st', repPhaseCount, h1]
              · rw [trace_phase_append_no_bump _ _ r (by simp [syncBumpEmit, Event.bump?]; intro hEq; exact h (ringCta_inj hEq.symm)), inv.phaseVal r]
                simp [st', h]
            · by_cases h : r = r0
              · subst h; change Counter.value _ (c.trace ++ [(ring r, (syncBumpEmit r).event)]) _ = _
                rw [trace_phase_append_add1, inv.phaseVal r, hp0]; simp [st', repPhaseCount, h1]
              · rw [trace_phase_append_no_bump _ _ r (by simp [syncBumpEmit, Event.bump?]; intro hEq; exact h (ringCta_inj hEq.symm)), inv.phaseVal r]
                simp [st', h]
            · rw [trace_phase_append_no_bump _ _ r (by simp [syncWaitEmit, Event.bump?]), inv.phaseVal r]
              by_cases h : r = r0
              · subst h; rw [hp0]; simp [st', repPhaseCount, h1]
              · simp [st', h]
            · rw [trace_phase_append_no_bump _ _ r (by simp [syncWaitEmit, Event.bump?]), inv.phaseVal r]
              by_cases h : r = r0
              · subst h; rw [hp0]; simp [st', repPhaseCount, h1]
              · simp [st', h]
          histAllowed := fun j occ hj => by
            rw [hhEq] at hj
            rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · exact inv.histAllowed j occ hprev
            · subst hnew
              rcases hcases with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩
              · right; right; right; right; right; right; right; right; right; left; exact ⟨r0, rfl⟩
              · right; right; right; right; right; right; right; right; right; left; exact ⟨r0, rfl⟩
              · right; right; right; right; right; right; right; right; right; right; left; exact ⟨r0, 1, rfl⟩
              · right; right; right; right; right; right; right; right; right; right; left; exact ⟨r0, 2, rfl⟩
          histProdStore := fun r s q hs => by rw [hhEq]; let ⟨i, hi⟩ := inv.histProdStore r s q hs; exact ⟨i, hist_append_elem_lt hi⟩
          histProdRmw := fun r s q hr => by
            rw [hhEq]; obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s q hr
            exact ⟨i, hist_append_elem_lt hi,
              fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
              fun hw => repHBFromBothProds_append (hW hw)⟩
          histPubSet := fun r s q hw h4 => by
            rw [hhEq]; let ⟨i, hi, hHB⟩ := inv.histPubSet r s q hw h4
            exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
          histWaitIn := fun r k hk => by
            rw [hhEq]
            have hk' : repWaitInDonePh k ≤ (st.stR r).val := by
              by_cases hr : r = r0
              · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;> fin_cases k <;> simp [repWaitInDonePh, h1] at hk ⊢
              · simpa [st', hr] using hk
            obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk'
            exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
          histWaitRed := fun r k hk => by
            rw [hhEq]
            have hk' : repWaitRedDonePh k ≤ (st.stR r).val := by
              by_cases hr : r = r0
              · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;> fin_cases k <;> simp [repWaitRedDonePh, h1] at hk ⊢
              · simpa [st', hr] using hk
            obtain ⟨i, sIdx, dIdx, hxf, hi, hHB⟩ := inv.histWaitRed r k hk'
            exact ⟨i, sIdx, dIdx, hxf, hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
          histK21 := fun r k hk => by
            rw [hhEq]
            have hk' : repK21DonePh k ≤ (st.stR r).val := by
              by_cases hr : r = r0
              · subst hr; simp only [st', ↓reduceIte] at hk; rw [hp0]
                rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _, _⟩ | ⟨h1, _, _, _⟩ <;> fin_cases k <;> simp [repK21DonePh, h1] at hk ⊢
              · simpa [st', hr] using hk
            obtain ⟨i, hi⟩ := inv.histK21 r k hk'; exact ⟨i, hist_append_elem_lt hi⟩
          histXferInit := fun r hh sI hx => by rw [hhEq]; exact hist_append_elem_lt (inv.histXferInit r hh sI hx)
          histXferDeliv := fun r hh sI dI hx => by
            rw [hhEq]; let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; exact ⟨hist_append_elem_lt hd, hlt⟩
          uniqProdStore := fun j r s q hj => by
            rw [hhEq] at hj; rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · exact inv.uniqProdStore j r s q hprev
            · cases hnew
          uniqProdRmw := fun j r s q hj => by
            rw [hhEq] at hj; rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · exact inv.uniqProdRmw j r s q hprev
            · exact (hNoEmit.1 r s q (occ_iss_inj hnew).2).elim
          uniqProdSet := fun j r s q hj => by
            rw [hhEq] at hj; rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · exact inv.uniqProdSet j r s q hprev
            · exact (hNoEmit.2.1 r s q (occ_iss_inj hnew).2).elim
          uniqWaitIn := fun j r k hj => by
            rw [hhEq] at hj; rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · have h0' := inv.uniqWaitIn j r k hprev
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0'; omega
              · simp [st', h, h0']
            · exact (hNoEmit.2.2.1 r (segOf r k) (occ_iss_inj hnew).2).elim
          uniqWaitRed := fun j r k hj => by
            rw [hhEq] at hj; rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · have h0' := inv.uniqWaitRed j r k hprev
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0'; omega
              · simp [st', h, h0']
            · exact (hNoEmit.2.2.2.1 r (segOf r ⟨k.val + 1, by omega⟩) (occ_iss_inj hnew).2).elim
          uniqK21 := fun j r k hj => by
            rw [hhEq] at hj; rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · have h0' := inv.uniqK21 j r k hprev
              by_cases h : r = r0
              · subst h; simp only [st', ↓reduceIte]; rw [hp0] at h0'; omega
              · simp [st', h, h0']
            · cases hnew
          uniqInit := fun j r hh hj => by
            rw [hhEq] at hj; rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · exact inv.uniqInit j r hh hprev
            · exact (hNoEmit.2.2.2.2 r hh (occ_iss_inj hnew).2).elim
          uniqDeliv := fun j r hh sI hj => by
            rw [hhEq] at hj; rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
            · exact inv.uniqDeliv j r hh sI hprev
            · cases hnew
          ordWaitInBeforeInit0 := fun i j r hi hj => by
            rw [hhEq] at hi hj
            rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
            · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
              · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
              · exact (hNoEmit.2.2.2.2 r ⟨0, by decide⟩ (occ_iss_inj hnew).2).elim
            · exact (hNoEmit.2.2.1 r _ (occ_iss_inj hnew).2).elim
          ordWaitInBeforeK21 := fun i j r k hi hj => by
            rw [hhEq] at hi hj
            rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
            · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
              · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
              · cases hnew
            · exact (hNoEmit.2.2.1 r _ (occ_iss_inj hnew).2).elim
          ordWaitRedBeforeK21 := fun i j r k hi hj => by
            rw [hhEq] at hi hj
            rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
            · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
              · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
              · cases hnew
            · exact (hNoEmit.2.2.2.1 r _ (occ_iss_inj hnew).2).elim
          ordK21BeforeInit := fun i j r k hi hj => by
            rw [hhEq] at hi hj
            rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
            · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
              · exact inv.ordK21BeforeInit i j r k hi' hj'
              · exact (hNoEmit.2.2.2.2 r _ (occ_iss_inj hnew).2).elim
            · cases hnew
          ordK21Unique := fun i j r k hi hj => by
            rw [hhEq] at hi hj
            rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
            · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
              · exact inv.ordK21Unique i j r k hi' hj'
              · cases hnew
            · cases hnew
          ordProdStoreUnique := fun i j r s q hi hj => by
            rw [hhEq] at hi hj
            rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
            · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
              · exact inv.ordProdStoreUnique i j r s q hi' hj'
              · cases hnew
            · cases hnew
          ordProdSetUnique := fun i j r s q hi hj => by
            rw [hhEq] at hi hj
            rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
            · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
              · exact inv.ordProdSetUnique i j r s q hi' hj'
              · exact (hNoEmit.2.1 r s q (occ_iss_inj hnew).2).elim
            · exact (hNoEmit.2.1 r s q (occ_iss_inj hnew).2).elim
        }
  -- Dispatch all 14 waiting phases of `st.stR r0 : Fin 30`
  generalize hp0 : st.stR r0 = p0 at hpc
  fin_cases p0 <;> simp [repRingPC] at hpc
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hWaitIn ⟨0, by decide⟩ ⟨1, by decide⟩ .s0Put hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hPut ⟨0, by decide⟩ ⟨3, by decide⟩ hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hWaitIn ⟨1, by decide⟩ ⟨5, by decide⟩ .s1WaitRed hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hWaitRed ⟨0, by decide⟩ ⟨7, by decide⟩ hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hSyncOp ⟨9, by decide⟩ Bool.true 0 hp0 ⟨Or.inl rfl, rfl⟩ rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hSyncOp ⟨11, by decide⟩ Bool.false 1 hp0 ⟨Or.inl ⟨rfl, rfl⟩, rfl⟩ rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hPut ⟨1, by decide⟩ ⟨13, by decide⟩ hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hWaitIn ⟨2, by decide⟩ ⟨15, by decide⟩ .s2WaitRed hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hWaitRed ⟨1, by decide⟩ ⟨17, by decide⟩ hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hSyncOp ⟨19, by decide⟩ Bool.true 0 hp0 ⟨Or.inr rfl, rfl⟩ rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hSyncOp ⟨21, by decide⟩ Bool.false 2 hp0 ⟨Or.inr ⟨rfl, rfl⟩, rfl⟩ rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hPut ⟨2, by decide⟩ ⟨23, by decide⟩ hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hWaitIn ⟨3, by decide⟩ ⟨25, by decide⟩ .s3WaitRed hp0 rfl rfl rfl (fun _ => rfl)
  · obtain ⟨rfl, rfl, rfl⟩ := hpc; exact hWaitRed ⟨2, by decide⟩ ⟨27, by decide⟩ hp0 rfl rfl rfl (fun _ => rfl)

/-! ## Step 5: NBI transfer delivery (`step.deliver`) -/

private theorem step_deliver {w vals init st c pre o post b old}
    (inv : RepInvAt w vals init st c)
    (hpend : c.pending = pre ++ o :: post)
    (hbound : o.transfer.completion = some b) :
    ∃ st', RepInvAt w vals init st' { c with
      mem :=
        let data := o.values.getD (o.transfer.src.map c.mem.cell)
        let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) c.mem
        match b.counter with
        | .word p => w.put copied p (.of .nat (b.op.apply old b.amount))
        | _ => copied,
      history := c.history ++ [.delivered o.owner o.transfer o.start],
      pending := pre ++ post } := by
  have hoMem : o ∈ c.pending := by rw [hpend]; simp
  obtain ⟨r0, h0, sIdx, hinf, hoEq⟩ := (inv.pendingMem o).mp hoMem
  subst hoEq
  simp only [flatRingTransfer, Option.some.injEq] at hbound
  subst hbound
  have hsrc := flatRingTransfer_src_vals inv hinf
  let s := segOf r0 ⟨h0.val, by omega⟩
  let rDst := toRank r0
  have hsegDst : segOf rDst ⟨h0.val + 1, by omega⟩ = s := by
    have := segOf_fromRank rDst h0
    rw [fromRank_toRank r0] at this; exact this.symm
  let mA := w.put c.mem (flatRedAddr rDst s Bool.false) (.of .bf16 (some (partialSum vals s ⟨h0.val, by omega⟩ Bool.false)))
  let mB := w.put mA (flatRedAddr rDst s Bool.true) (.of .bf16 (some (partialSum vals s ⟨h0.val, by omega⟩ Bool.true)))
  let mC := w.put mB (redFlagAddr rDst s) (.of .nat 1)
  have hmem1 :
      (let data := (none : Option (List MemCell)).getD ((flatRingTransfer r0 h0).src.map c.mem.cell)
       let copied := ((flatRingTransfer r0 h0).dst.zip data).foldl (fun acc (p, v) => w.put acc p v) c.mem
       w.put copied (redFlagAddr rDst s) (.of .nat (SignalOp.set.apply old 1))) = mC := by
    dsimp only [Option.getD_none]
    rw [hsrc]
    rfl
  have hloc : ∀ r, DistState.SameLocal (ring r) c.mem mC := fun r =>
    sameLocal_trans (w.local_frame c.mem _ _ (ring r))
      (sameLocal_trans (w.local_frame mA _ _ (ring r)) (w.local_frame mB _ _ (ring r)))
  have htr : ∀ (mem' : DistState),
      ({ c with mem := mem', history := c.history ++ [.delivered (ring r0) (flatRingTransfer r0 h0) sIdx], pending := pre ++ post } : Config RPC).trace =
      c.trace ++ [(ring r0, .complete (flatRingTransfer r0 h0))] := fun _ => by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hph : ∀ r, Counter.value (repairedRingLaunch w vals).initialCount
      (c.trace ++ [(ring r0, .complete (flatRingTransfer r0 h0))]) (.phase (ringCta r) 0) =
      repPhaseCount (st.stR r) := fun r => by
    rw [trace_phase_append_no_bump _ _ r (by simp [flatRingTransfer, Event.bump?]), inv.phaseVal r]
  have hsIdxLt : sIdx < c.history.length :=
    lt_len_of_getElem?_some (inv.histXferInit r0 h0 sIdx (Or.inl hinf))
  let st' : RepInvState :=
    { st with xfer := fun r h => if r = r0 ∧ h = h0 then .delivered sIdx c.history.length else st.xfer r h }
  refine ⟨st', ?_⟩
  refine {
      pcProd := inv.pcProd
      pcRing := inv.pcRing
      pcOther := inv.pcOther
      ringGuard := fun r => by dsimp only; rw [hmem1]; exact (sameLocal_repRingGuardAt r (st.stR r) (hloc r)).mp (inv.ringGuard r)
      winnerSome := inv.winnerSome
      winnerNone := inv.winnerNone
      ringWaitIn := inv.ringWaitIn
      ringWaitRed := fun r k hk => by
        obtain ⟨sI, dI, hxd⟩ := inv.ringWaitRed r k hk
        have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, h2⟩; rw [h1, h2, hinf] at hxd; cases hxd
        exact ⟨sI, dI, by simp [st', hne, hxd]⟩
      xferNotStarted := fun r hh => by
        by_cases h : r = r0 ∧ hh = h0
        · rcases h with ⟨rfl, rfl⟩
          have hnotLt : ¬ ((st.stR r).val < repPutDonePh hh) := fun hlt => by
            have := (inv.xferNotStarted r hh).mp hlt; rw [hinf] at this; cases this
          simp [st', hnotLt]
        · simp only [st', h, ↓reduceIte]; exact inv.xferNotStarted r hh
      pendingMem := pending_erase_iff inv hpend rfl
      pendingNodup := pending_erase_nodup inv.pendingNodup hpend
      inCell := fun r s' q hs => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        rw [w.read_other _ _ _ _ (flatInAddr_ne_redFlagAddr r s' rDst s q),
            w.read_other _ _ _ _ (flatInAddr_ne_flatRedAddr r s' rDst s q Bool.true),
            w.read_other _ _ _ _ (flatInAddr_ne_flatRedAddr r s' rDst s q Bool.false)]
        exact inv.inCell r s' q hs
      cntCell := fun r s' => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr r s' rDst s),
            w.read_other _ _ _ _ (flatRedAddr_ne_cntAddr rDst s r s' Bool.true).symm,
            w.read_other _ _ _ _ (flatRedAddr_ne_cntAddr rDst s r s' Bool.false).symm]
        exact inv.cntCell r s'
      inFlagCell := fun r s' => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        rw [w.read_other _ _ _ _ (inFlagAddr_ne_redFlagAddr r s' rDst s),
            w.read_other _ _ _ _ (flatRedAddr_ne_inFlagAddr rDst s r s' Bool.true).symm,
            w.read_other _ _ _ _ (flatRedAddr_ne_inFlagAddr rDst s r s' Bool.false).symm]
        exact inv.inFlagCell r s'
      redFlagCell := fun r k => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        by_cases h : fromRank r = r0 ∧ k = h0
        · rcases h with ⟨hfr, rfl⟩
          have hrEq : r = rDst := by rw [← toRank_fromRank r, hfr]
          subst hrEq; simp only [st', hfr, true_and, ↓reduceIte, hsegDst]
          exact w.read_same _ _ _
        · have hne : redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩) ≠ redFlagAddr rDst s := by
            intro hEq
            obtain ⟨rfl, hsEq⟩ := redFlagAddr_inj hEq
            have hfr : fromRank rDst = r0 := fromRank_toRank r0
            have hkEq : k = h0 := by
              rw [← hsegDst] at hsEq
              have := congrArg (stageOf rDst) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
              exact Fin.ext (by simpa using congrArg Fin.val this)
            exact h ⟨hfr, hkEq⟩
          rw [w.read_other _ _ _ _ hne,
              w.read_other _ _ _ _ (flatRedAddr_ne_redFlagAddr rDst s r _ Bool.true).symm,
              w.read_other _ _ _ _ (flatRedAddr_ne_redFlagAddr rDst s r _ Bool.false).symm]
          simpa [st', h] using inv.redFlagCell r k
      redFlagZero0 := fun r => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        have hne : redFlagAddr r (segOf r ⟨0, by decide⟩) ≠ redFlagAddr rDst s := by
          intro hEq
          obtain ⟨rfl, hsEq⟩ := redFlagAddr_inj hEq
          rw [← hsegDst] at hsEq
          have := congrArg (stageOf rDst) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
          have := congrArg Fin.val this; simp at this
        rw [w.read_other _ _ _ _ hne,
            w.read_other _ _ _ _ (flatRedAddr_ne_redFlagAddr rDst s r _ Bool.true).symm,
            w.read_other _ _ _ _ (flatRedAddr_ne_redFlagAddr rDst s r _ Bool.false).symm]
        exact inv.redFlagZero0 r
      redCellDeliv := fun r k q hd hlt => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        by_cases h : fromRank r = r0 ∧ k = h0
        · rcases h with ⟨hfr, rfl⟩
          have hrEq : r = rDst := by rw [← toRank_fromRank r, hfr]
          subst hrEq; simp only [hsegDst]
          rw [w.read_other _ _ _ _ (flatRedAddr_ne_redFlagAddr rDst s rDst s q)]
          cases q
          · rw [w.read_other _ _ _ _ (fun hEq => by cases (flatRedAddr_inj hEq).2.2), w.read_same]
          · exact w.read_same _ _ _
        · have hne : ∀ q', flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ flatRedAddr rDst s q' := by
            intro q' hEq
            obtain ⟨rfl, hsEq, _⟩ := flatRedAddr_inj hEq
            rw [← hsegDst] at hsEq
            have := congrArg (stageOf rDst) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
            exact h ⟨fromRank_toRank r0, Fin.ext (by simpa using congrArg Fin.val this)⟩
          rw [w.read_other _ _ _ _ (flatRedAddr_ne_redFlagAddr r _ rDst s q),
              w.read_other _ _ _ _ (hne Bool.true), w.read_other _ _ _ _ (hne Bool.false)]
          obtain ⟨sI, dI, hxd⟩ := hd
          simp only [st', h, ↓reduceIte] at hxd
          exact inv.redCellDeliv r k q ⟨sI, dI, hxd⟩ hlt
      redCellK21 := fun r k q hge => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        have hne : ∀ q', flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) q ≠ flatRedAddr rDst s q' := by
          intro q' hEq
          obtain ⟨hrEq, hsEq, _⟩ := flatRedAddr_inj hEq
          rw [hrEq] at hsEq hge
          rw [← hsegDst] at hsEq
          have := congrArg (stageOf rDst) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
          have hkEq : h0 = ⟨k.val, by omega⟩ := Fin.ext (by simpa using (congrArg Fin.val this).symm)
          have hwr : repWaitRedDonePh ⟨k.val, by omega⟩ ≤ (st.stR rDst).val := by
            dsimp only [st', rDst] at hge ⊢
            have hk01 : k.val = 0 ∨ k.val = 1 := by omega
            rcases hk01 with hk | hk <;> simp [repWaitRedDonePh, repK21DonePh, hk] at hge ⊢ <;> omega
          obtain ⟨_, _, hxd⟩ := inv.ringWaitRed rDst ⟨k.val, by omega⟩ hwr
          rw [fromRank_toRank r0, ← hkEq, hinf] at hxd; cases hxd
        rw [w.read_other _ _ _ _ (flatRedAddr_ne_redFlagAddr r _ rDst s q),
            w.read_other _ _ _ _ (hne Bool.true), w.read_other _ _ _ _ (hne Bool.false)]
        exact inv.redCellK21 r k q hge
      outCell := fun r q hge => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        rw [w.read_other _ _ _ _ (outAddr_ne_redFlagAddr r rDst s q),
            w.read_other _ _ _ _ (flatRedAddr_ne_outAddr rDst s r Bool.true q).symm,
            w.read_other _ _ _ _ (flatRedAddr_ne_outAddr rDst s r Bool.false q).symm]
        exact inv.outCell r q hge
      frameCell := fun p hnw => by
        dsimp only; rw [hmem1]; dsimp only [mC, mB, mA]
        rw [w.read_other _ _ _ _ (fun hEq => hnw (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rDst, s, hEq⟩)))))),
            w.read_other _ _ _ _ (fun hEq => hnw (Or.inr (Or.inl ⟨rDst, s, Bool.true, hEq⟩))),
            w.read_other _ _ _ _ (fun hEq => hnw (Or.inr (Or.inl ⟨rDst, s, Bool.false, hEq⟩)))]
        exact inv.frameCell p hnw
      phaseVal := fun r => by rw [htr]; exact hph r
      histAllowed := fun j occ hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.histAllowed j occ hprev
        · subst hnew; right; right; right; right; right; right; right; right; right; right; right
          exact ⟨r0, h0, sIdx, rfl⟩
      histProdStore := fun r s' q hs => let ⟨i, hi⟩ := inv.histProdStore r s' q hs; ⟨i, hist_append_elem_lt hi⟩
      histProdRmw := fun r s' q hr => by
        obtain ⟨i, hi, hS, hW⟩ := inv.histProdRmw r s' q hr
        exact ⟨i, hist_append_elem_lt hi,
          fun p => by obtain ⟨iS, hiS, hHB⟩ := hS p; exact ⟨iS, hist_append_elem_lt hiS, hb_append hHB⟩,
          fun hw => repHBFromBothProds_append (hW hw)⟩
      histPubSet := fun r s' q hw h4 =>
        let ⟨i, hi, hHB⟩ := inv.histPubSet r s' q hw h4; ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
      histWaitIn := fun r k hk => by
        obtain ⟨i, hi, hHB⟩ := inv.histWaitIn r k hk
        exact ⟨i, hist_append_elem_lt hi, repHBFromBothProds_append hHB⟩
      histWaitRed := fun r k hk => by
        obtain ⟨i, sI, dI, hxf, hi, hHB⟩ := inv.histWaitRed r k hk
        have hne : ¬ (fromRank r = r0 ∧ k = h0) := by rintro ⟨h1, h2⟩; rw [h1, h2, hinf] at hxf; cases hxf
        exact ⟨i, sI, dI, by simp [st', hne, hxf], hist_append_elem_lt hi, fun p hp => hb_append (hHB p hp)⟩
      histK21 := fun r k hk => let ⟨i, hi⟩ := inv.histK21 r k hk; ⟨i, hist_append_elem_lt hi⟩
      histXferInit := fun r hh sI hx => by
        by_cases h : r = r0 ∧ hh = h0
        · rcases h with ⟨rfl, rfl⟩
          simp only [st'] at hx
          rcases hx with hx1 | ⟨_, hx2⟩
          · cases hx1
          · cases hx2; exact hist_append_elem_lt (inv.histXferInit r hh sIdx (Or.inl hinf))
        · simp only [st', h, ↓reduceIte] at hx; exact hist_append_elem_lt (inv.histXferInit r hh sI hx)
      histXferDeliv := fun r hh sI dI hx => by
        by_cases h : r = r0 ∧ hh = h0
        · rcases h with ⟨rfl, rfl⟩
          simp only [st'] at hx
          cases hx
          exact ⟨by simp, hsIdxLt⟩
        · simp only [st', h, ↓reduceIte] at hx
          let ⟨hd, hlt⟩ := inv.histXferDeliv r hh sI dI hx; exact ⟨hist_append_elem_lt hd, hlt⟩
      uniqProdStore := fun j r s' q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqProdStore j r s' q hprev
        · cases hnew
      uniqProdRmw := fun j r s' q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqProdRmw j r s' q hprev
        · cases hnew
      uniqProdSet := fun j r s' q hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqProdSet j r s' q hprev
        · cases hnew
      uniqWaitIn := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqWaitIn j r k hprev
        · cases hnew
      uniqWaitRed := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqWaitRed j r k hprev
        · cases hnew
      uniqK21 := fun j r k hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · exact inv.uniqK21 j r k hprev
        · cases hnew
      uniqInit := fun j r hh hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨_, hnew⟩
        · have h0' := inv.uniqInit j r hh hprev
          by_cases h : r = r0 ∧ hh = h0
          · rcases h with ⟨rfl, rfl⟩
            rcases h0' with h1 | ⟨_, h1⟩
            · rw [hinf] at h1; cases h1; exact Or.inr ⟨c.history.length, by simp [st']⟩
            · rw [hinf] at h1; cases h1
          · simpa [st', h] using h0'
        · cases hnew
      uniqDeliv := fun j r hh sI hj => by
        rcases getElem?_append_cases hj with ⟨_, hprev⟩ | ⟨rfl, hnew⟩
        · have h0' := inv.uniqDeliv j r hh sI hprev
          have hne : ¬ (r = r0 ∧ hh = h0) := by rintro ⟨rfl, rfl⟩; rw [hinf] at h0'; cases h0'
          simpa [st', hne] using h0'
        · obtain ⟨ha, ht, hs⟩ := occ_del_inj hnew
          have hrEq : r0 = r := ring_inj ha; subst hrEq
          have hhEq : h0 = hh := (flatRingTransfer_inj ht).2; subst hhEq
          subst hs; simp [st']
      ordWaitInBeforeInit0 := fun i j r hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitInBeforeInit0 i j r hi' hj'
          · cases hnew
        · cases hnew
      ordWaitInBeforeK21 := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitInBeforeK21 i j r k hi' hj'
          · cases hnew
        · cases hnew
      ordWaitRedBeforeK21 := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordWaitRedBeforeK21 i j r k hi' hj'
          · cases hnew
        · cases hnew
      ordK21BeforeInit := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordK21BeforeInit i j r k hi' hj'
          · cases hnew
        · cases hnew
      ordK21Unique := fun i j r k hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordK21Unique i j r k hi' hj'
          · cases hnew
        · cases hnew
      ordProdStoreUnique := fun i j r s' q hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordProdStoreUnique i j r s' q hi' hj'
          · cases hnew
        · cases hnew
      ordProdSetUnique := fun i j r s' q hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hnew⟩
          · exact inv.ordProdSetUnique i j r s' q hi' hj'
          · cases hnew
        · cases hnew
    }

/-! ## Master step preservation & reachable-prefix theorem (`rep_inv_step`, `rep_run_inv`) -/

theorem rep_inv_step {w vals init st c ch c'}
    (inv : RepInvAt w vals init st c)
    (stp : step (repairedRingLaunch w vals) c ch c') :
    ∃ st', RepInvAt w vals init st' c' := by
  cases stp with
  | @segment a0 pc0 seg0 mem0 atPC code _ _ hrun =>
    cases hp : prodLookup a0 with
    | some t =>
      have haEq := prodLookup_eq_some hp; subst haEq
      rw [launch_prog_prod] at code ⊢
      exact step_prod_segment inv atPC code hrun
    | none =>
      cases hr : ringLookup a0 with
      | some r0 =>
        have haEq := ringLookup_eq_some hr; subst haEq
        rw [launch_prog_ring] at code ⊢
        have hpc := inv.pcRing r0; rw [atPC] at hpc
        cases pc0 with
        | ring st0 =>
          cases st0 with
          | s1K21SyncBump => exact step_ring_k21InPlace ⟨0, by decide⟩ inv atPC code hrun
          | s2K21SyncBump => exact step_ring_k21InPlace ⟨1, by decide⟩ inv atPC code hrun
          | s3K21Out => exact step_ring_k21Out inv atPC code hrun
          | _ => exact step_ring_nonK21 inv atPC code hrun ⟨by decide, by decide, by decide⟩
        | _ =>
          generalize hp0 : st.stR r0 = p0 at hpc
          fin_cases p0 <;> simp [repRingPC] at hpc
      | none =>
        have hnone := inv.pcOther a0
          (fun r s q hEq => by subst hEq; rw [prodLookup_prod] at hp; cases hp)
          (fun r hEq => by subst hEq; rw [ringLookup_ring] at hr; cases hr)
        rw [hnone] at atPC; cases atPC
  | @fire a0 e0 es0 k0 m1 vs atPC _ events =>
    cases hp : prodLookup a0 with
    | some t =>
      have haEq := prodLookup_eq_some hp; subst haEq
      exact step_prod_fire inv atPC events
    | none =>
      cases hr : ringLookup a0 with
      | some r0 =>
        have haEq := ringLookup_eq_some hr; subst haEq
        exact step_ring_fire inv atPC events
      | none =>
        have hnone := inv.pcOther a0
          (fun r s q hEq => by subst hEq; rw [prodLookup_prod] at hp; cases hp)
          (fun r hEq => by subst hEq; rw [ringLookup_ring] at hr; cases hr)
        rw [hnone] at atPC; cases atPC
  | @deliver pre post o b old hpend hbound _ _ _ _ _ =>
    exact step_deliver inv hpend hbound

theorem rep_run_inv {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init)
    (run : Run (repairedRingLaunch w vals) ((repairedRingLaunch w vals).initial init) sched final) :
    ∃ st, RepInvAt w vals init st final := by
  have go {c1 c2 cs st1} (inv : RepInvAt w vals init st1 c1)
      (r : Run (repairedRingLaunch w vals) c1 cs c2) : ∃ st2, RepInvAt w vals init st2 c2 := by
    induction r generalizing st1 with
    | nil => exact ⟨st1, inv⟩
    | cons stp _ ih =>
      obtain ⟨stMid, invMid⟩ := rep_inv_step inv stp
      exact ih invMid
  exact go (rep_inv_init hClr hEnv) run

end
end VeriTile.Bench.T08.K21RepairedRingLaunch
