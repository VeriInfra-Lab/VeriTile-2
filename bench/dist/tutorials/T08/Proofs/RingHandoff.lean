import bench.dist.tutorials.T08.Proofs.RingHandoffStep
import VeriTile.Dist.Spec.ReduceScatter

/-!
# Tutorial 08: Single-Node `N = 4` Repaired Ring — Main Theorems

Proves all distributed correctness, race-freedom, fault-freedom, happens-before,
deadlock-freedom (`CanCompleteFromEveryPrefix`), signed S7 `gemmReduceScatter`,
and negative early-start / stale-flag witnesses for the 36-actor single-node
`N = 4` repaired ring (`putmem_signal_nbi_block` + NVSHMEM acquire + verbatim
S3 `K21.segment`) under owner Q6 (a) (one call starting from cleared flags).

Arithmetic note: S3 `bf16` cells store exact mathematical reals (dtype-erased S3
semantics); no floating-point rounding claim is made.

Every headline theorem passes `#axiomsClean` (standard base
`[propext, Quot.sound, Classical.choice]`) with `Trust assumptions: none` and
zero `CountingEdge`s.

Signed (K-T08.2, #165, 2026-12-10): `ring_gemm_reduce_scatter`, `ring_implements_all`, `ring_completes`, `ring_can_complete_from_every_prefix`, `no_early_ring_before_counter`, `no_early_k21_before_delivery` and `stale_inFlag_allows_early_ring`.
-/

namespace VeriTile.Bench.T08.RingHandoff

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08
open scoped BigOperators

noncomputable section

/-! ## General history-prefix and `InFlight` helpers -/

private theorem fireGroup_history_prefix {P} {l : Launch P} {a : Agent} {m1 m2 : Machine}
    {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m1 es m2 vs) :
    ∃ extra, m2.history = m1.history ++ extra := by
  induction fg with
  | nil => exact ⟨[], by simp⟩
  | cons _ _ _ _ _ ih =>
    obtain ⟨extra, hEq⟩ := ih
    exact ⟨_ :: extra, by simpa [List.append_assoc] using hEq⟩

private theorem step_history_prefix {P} {l : Launch P} {c1 c2 : Config P} {ch : Choice}
    (mv : step l c1 ch c2) : ∃ extra, c2.history = c1.history ++ extra := by
  cases mv with
  | segment _ _ _ _ _ => exact ⟨_, rfl⟩
  | fire _ _ events => exact fireGroup_history_prefix events
  | deliver _ _ _ _ _ _ _ => exact ⟨_, rfl⟩

private theorem run_history_prefix {P} {l : Launch P} {c1 c2 : Config P} {cs : Schedule}
    (r : Run l c1 cs c2) : ∃ extra, c2.history = c1.history ++ extra := by
  induction r with
  | nil => exact ⟨[], by simp⟩
  | cons stp _ ih =>
    obtain ⟨e1, h1⟩ := step_history_prefix stp
    obtain ⟨e2, h2⟩ := ih
    exact ⟨e1 ++ e2, by rw [h2, h1, List.append_assoc]⟩

private theorem countP_le_one_of_unique {α : Type} (p : α → Bool) (xs : List α)
    (huniq : ∀ i j : Nat, ∀ a b, xs[i]? = some a → xs[j]? = some b → p a = Bool.true → p b = Bool.true → i = j) :
    xs.countP p ≤ 1 := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    rw [List.countP_cons]
    by_cases hx : p x = Bool.true
    · rw [hx]; simp only [↓reduceIte]
      have hrest : rest.countP p = 0 := by
        rw [List.countP_eq_zero]
        intro y hy
        obtain ⟨k, hk, hget⟩ := List.mem_iff_getElem.mp hy
        intro hpy
        have h0 := huniq 0 (k + 1) x y rfl (by simp [List.getElem?_eq_getElem hk, hget]) hx hpy
        omega
      omega
    · have hx' : p x = Bool.false := Bool.eq_false_iff.mpr hx
      rw [hx']; simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact ih (fun i j a b hi hj pa pb => by
        have := huniq (i + 1) (j + 1) a b (by simpa using hi) (by simpa using hj) pa pb
        omega)

private theorem countP_filterMap_le_countP {α β : Type} (f : α → Option β) (p : β → Bool) (xs : List α) :
    (xs.filterMap f).countP p ≤ xs.countP (fun a => match f a with | some b => p b | none => Bool.false) := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    cases hfx : f x with
    | none => simp [hfx]; exact ih
    | some b =>
      simp only [List.filterMap_cons, hfx, List.countP_cons]
      cases p b <;> simp <;> omega

private theorem countP_filterMap_pos_of_mem {α β : Type} (f : α → Option β) (p : β → Bool)
    {xs : List α} {i : Nat} {a : α} {b : β}
    (hi : xs[i]? = some a) (hfa : f a = some b) (hpb : p b = Bool.true) :
    1 ≤ (xs.filterMap f).countP p := by
  have hmem : b ∈ xs.filterMap f :=
    List.mem_filterMap.mpr ⟨a, List.mem_of_getElem? hi, hfa⟩
  exact List.countP_pos_iff.mpr ⟨b, hmem, hpb⟩

private theorem ringTransfer_inj' {r1 r2 : Fin 4} {h1 h2 : Fin 3}
    (heq : ringTransfer r1 h1 = ringTransfer r2 h2) : r1 = r2 ∧ h1 = h2 := by
  have hdst := congrArg Transfer.dst heq
  simp only [ringTransfer, List.cons.injEq] at hdst
  obtain ⟨hr, hs, _⟩ := redAddr_inj hdst.1
  have hrEq : r1 = r2 := by rw [← fromRank_toRank r1, ← fromRank_toRank r2, hr]
  subst hrEq
  have hst := congrArg (stageOf r1) hs
  rw [stageOf_segOf, stageOf_segOf] at hst
  exact ⟨rfl, Fin.ext (by simpa using congrArg Fin.val hst)⟩

/-- A cell `p` is not `InFlight` whenever no currently `inFlight` transfer targets `p`. -/
theorem not_inFlight_of_xfer {w vals init st c} (inv : InvAt w vals init st c) {p : Addr}
    (hfree : ∀ (r : Fin 4) (h' : Fin 3) (sIdx : Nat),
      st.xfer r h' = .inFlight sIdx → p ∉ (ringTransfer r h').dst) :
    ¬ InFlight c.trace p := by
  rintro ⟨t, hpos, hpDst⟩
  have hinitPos : 0 < c.trace.countP (fun x => decide (x.2 = .initiate t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨ae, haeMem, haeEq⟩ := List.countP_pos_iff.mp hinitPos
  have htEq : ae.2 = .initiate t := of_decide_eq_true haeEq
  obtain ⟨occ, hoccMem, hoccEv⟩ := List.mem_filterMap.mp haeMem
  obtain ⟨j, hjLt, hjGet⟩ := List.mem_iff_getElem.mp hoccMem
  have hj : c.history[j]? = some occ := by rw [List.getElem?_eq_getElem hjLt, hjGet]
  rcases inv.histAllowed j occ hj with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', s', q', rfl⟩ | ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ |
      ⟨r', h', rfl⟩ | ⟨r', h', sI, rfl⟩
  · simp [Occurrence.event?] at hoccEv
  · simp [Occurrence.event?] at hoccEv
  · simp [Occurrence.event?, prodRmwEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?, prodSetEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?] at hoccEv
  · simp [Occurrence.event?] at hoccEv
  · simp [Occurrence.event?, waitInEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?, waitRedEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?, putEmit] at hoccEv
    rw [← hoccEv] at htEq; cases htEq
    rcases inv.uniqInit j r' h' hj with hinf | ⟨dIdx, hdel⟩
    · exact hfree r' h' j hinf hpDst
    · have hle1 : c.trace.countP (fun x => decide (x.2 = .initiate (ringTransfer r' h'))) ≤ 1 := by
        refine Nat.le_trans (countP_filterMap_le_countP Occurrence.event? _ c.history) ?_
        apply countP_le_one_of_unique
        intro i1 i2 a1 a2 hi1 hi2 hp1 hp2
        have hmatch : ∀ (idx : Nat) (x : Occurrence), c.history[idx]? = some x →
            (∃ b, x.event? = some b ∧ b.2 = .initiate (ringTransfer r' h')) →
            idx = j := by
          intro idx x hidx ⟨b, hxb, hbEq⟩
          rcases inv.histAllowed idx x hidx with ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ |
              ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨r2, h2, rfl⟩ | ⟨_, _, _, rfl⟩
          · simp [Occurrence.event?] at hxb
          · simp [Occurrence.event?] at hxb
          · simp [Occurrence.event?, prodRmwEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?, prodSetEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?] at hxb
          · simp [Occurrence.event?] at hxb
          · simp [Occurrence.event?, waitInEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?, waitRedEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?, putEmit] at hxb; subst hxb
            have hteq : ringTransfer r2 h2 = ringTransfer r' h' := Event.initiate.inj hbEq
            obtain ⟨rfl, rfl⟩ := ringTransfer_inj' hteq
            rcases inv.uniqInit idx r2 h2 hidx with hinf' | ⟨_, hdel'⟩
            · rw [hdel] at hinf'; cases hinf'
            · rw [hdel] at hdel'; cases hdel'; rfl
          · simp [Occurrence.event?] at hxb; subst hxb; cases hbEq
        have hex1 : ∃ b, a1.event? = some b ∧ b.2 = .initiate (ringTransfer r' h') := by
          cases h : a1.event? with
          | none => simp [h] at hp1
          | some b => simp [h] at hp1; exact ⟨b, rfl, hp1⟩
        have hex2 : ∃ b, a2.event? = some b ∧ b.2 = .initiate (ringTransfer r' h') := by
          cases h : a2.event? with
          | none => simp [h] at hp2
          | some b => simp [h] at hp2; exact ⟨b, rfl, hp2⟩
        exact (hmatch i1 a1 hi1 hex1).trans (hmatch i2 a2 hi2 hex2).symm
      obtain ⟨hdGet, _, _⟩ := inv.histXferDeliv r' h' j dIdx hdel
      have hcomp1 : 1 ≤ c.trace.countP (fun x => decide (x.2 = .complete (ringTransfer r' h'))) :=
        countP_filterMap_pos_of_mem Occurrence.event? _ hdGet rfl (by simp)
      unfold Transfer.pending at hpos
      omega
  · simp [Occurrence.event?] at hoccEv; rw [← hoccEv] at htEq; cases htEq

/-! ## Negative early-start impossibility theorems -/

/-- Signed (K-T08.2, #165). Before both K19 producers on `(r, s)` have incremented `cntAddr r s` to 2,
`inFlagAddr r s` stays 0, `waitInEmit r s` cannot fire, `ring r` has not
executed K21 for `s` (stages 1–3) nor initiated `ringTransfer r h` for `s`
(stages 0–2, including stage 0 `s = segOf r 0`), and when `s = segOf r 0`,
`ring r` has not advanced past stage 0's `waitIn` cursor. -/
theorem no_early_ring_before_counter {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launch w vals) ((launch w vals).initial init) sched final)
    (r s : Fin 4) {n : Nat}
    (hcnt : (final.mem.cell (cntAddr r s)).readAs .nat = some n) (hlt : n < 2) :
    final.mem.cell (inFlagAddr r s) = .of .nat 0 ∧
    (¬ ∃ mem' pend' v, Fire (launch w vals) final.toMachine (waitInEmit r s) mem' pend' v) ∧
    (∀ (k : Fin 3), segOf r ⟨k.val + 1, by omega⟩ = s →
      ∀ (j : Nat), final.history[j]? ≠
        some (.segment (ring r)
          {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
          (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
           else {redAddr r s Bool.false, redAddr r s Bool.true}))) ∧
    (∀ (h : Fin 3), segOf r ⟨h.val, by omega⟩ = s →
      ∀ x ∈ final.history, x.event? ≠ some (ring r, .initiate (ringTransfer r h))) ∧
    (segOf r ⟨0, by decide⟩ = s →
      final.pc (ring r) = some (.ready (.ringWaitIn ⟨0, by decide⟩)) ∨
      final.pc (ring r) = some (.waiting (waitInEmit r s) [] (fun _ => .ringPut0))) := by
  obtain ⟨st, inv⟩ := run_inv hClr hEnv run
  have hcntEq := inv.cntCell r s
  rw [hcntEq] at hcnt
  change some (cntCount st r s) = some n at hcnt
  cases hcnt
  have hnotPub : ¬ pubDone st r s := by
    rintro ⟨q, hw, _⟩
    have hws := inv.winnerSome r s q hw
    have h2 : cntCount st r s = 2 := by
      cases q <;> simp only [cntCount, Bool.not_false, Bool.not_true] at hws ⊢ <;> split_ifs <;> omega
    omega
  have hflag0 : final.mem.cell (inFlagAddr r s) = .of .nat 0 := by
    rw [inv.inFlagCell r s, inFlagVal_eq_zero_iff.mpr hnotPub]
  refine ⟨hflag0, ?_, ?_, ?_, ?_⟩
  · rintro ⟨_, _, _, hfire⟩
    cases hfire with
    | wait _ _ _ _ _ old hread henabled =>
      rw [Machine.count?, hflag0] at hread
      change some 0 = some old at hread; cases hread
      simp [Cmp.holds] at henabled
  · intro k hs j hj
    rw [← hs] at hj hnotPub
    have hk21 := inv.uniqK21 j r k hj
    have hwi : waitInDonePh ⟨k.val + 1, by omega⟩ ≤ (st.stR r).val := by
      fin_cases k <;> simp [waitInDonePh, k21DonePh] at hk21 ⊢ <;> omega
    exact hnotPub (inv.ringWaitIn r ⟨k.val + 1, by omega⟩ hwi)
  · intro h hs x hx hEv
    rw [← hs] at hnotPub
    have hltW : (st.stR r).val < waitInDonePh ⟨h.val, by omega⟩ := by
      by_contra hge
      exact hnotPub (inv.ringWaitIn r ⟨h.val, by omega⟩ (Nat.le_of_not_lt hge))
    have hltP : (st.stR r).val < putDonePh h := by
      fin_cases h <;> simp [waitInDonePh, putDonePh] at hltW ⊢ <;> omega
    have hnotSt : st.xfer r h = .notStarted := (inv.xferNotStarted r h).mp hltP
    obtain ⟨j, hjLt, rfl⟩ := List.mem_iff_getElem.mp hx
    have hj : final.history[j]? = some final.history[j] := List.getElem?_eq_getElem hjLt
    rcases inv.histAllowed j final.history[j] hj with
      ⟨_, _, _, hEq⟩ | ⟨_, _, _, hEq⟩ | ⟨_, _, _, hEq⟩ | ⟨_, _, _, hEq⟩ | ⟨_, hEq⟩ |
      ⟨_, _, hEq⟩ | ⟨_, _, hEq⟩ | ⟨_, _, hEq⟩ | ⟨r2, h2, hEq⟩ | ⟨_, _, _, hEq⟩
    · rw [hEq] at hEv; simp [Occurrence.event?] at hEv
    · rw [hEq] at hEv; simp [Occurrence.event?] at hEv
    · rw [hEq] at hEv; simp [Occurrence.event?, prodRmwEmit] at hEv
    · rw [hEq] at hEv; simp [Occurrence.event?, prodSetEmit] at hEv
    · rw [hEq] at hEv; simp [Occurrence.event?] at hEv
    · rw [hEq] at hEv; simp [Occurrence.event?] at hEv
    · rw [hEq] at hEv; simp [Occurrence.event?, waitInEmit] at hEv
    · rw [hEq] at hEv; simp [Occurrence.event?, waitRedEmit] at hEv
    · rw [hEq] at hEv
      simp only [Occurrence.event?, putEmit, Option.some.injEq, Prod.mk.injEq, Event.initiate.injEq] at hEv
      obtain ⟨rfl, rfl⟩ := ringTransfer_inj' hEv.2
      rw [hEq] at hj
      rcases inv.uniqInit j r2 h2 hj with hinf | ⟨_, hdel⟩
      · rw [hnotSt] at hinf; cases hinf
      · rw [hnotSt] at hdel; cases hdel
    · rw [hEq] at hEv; simp [Occurrence.event?] at hEv
  · intro hs
    rw [← hs] at hnotPub
    have hltW : (st.stR r).val < waitInDonePh ⟨0, by decide⟩ := by
      by_contra hge
      exact hnotPub (inv.ringWaitIn r ⟨0, by decide⟩ (Nat.le_of_not_lt hge))
    simp only [waitInDonePh] at hltW
    rw [inv.pcRing r, ← hs]
    generalize hstR : st.stR r = pR at hltW ⊢
    fin_cases pR <;> simp [ringPC] at hltW ⊢

/-- Signed (K-T08.2, #165). While `redFlagAddr r s = 0` (`s = segOf r (k + 1)`), `waitRedEmit r s` cannot
fire and `ring r` has not executed its stage-`(k + 1)` K21 segment. -/
theorem no_early_k21_before_delivery {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launch w vals) ((launch w vals).initial init) sched final)
    (r : Fin 4) (k : Fin 3)
    (hflag0 : final.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 0) :
    (¬ ∃ mem' pend' v, Fire (launch w vals) final.toMachine
      (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) mem' pend' v) ∧
    (∀ (j : Nat), final.history[j]? ≠
      some (.segment (ring r)
        {inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
         inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true,
         redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
         redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
               redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}))) := by
  obtain ⟨st, inv⟩ := run_inv hClr hEnv run
  have hrf := inv.redFlagCell r k
  dsimp only at hrf
  rw [hflag0] at hrf
  have hnotDel : ∀ sI dI, st.xfer (fromRank r) k ≠ .delivered sI dI := by
    intro sI dI heq; rw [heq] at hrf; cases hrf
  refine ⟨?_, ?_⟩
  · rintro ⟨_, _, _, hfire⟩
    cases hfire with
    | wait _ _ _ _ _ old hread henabled =>
      rw [Machine.count?, hflag0] at hread
      change some 0 = some old at hread; cases hread
      simp [Cmp.holds] at henabled
  · intro j hj
    have hk21 := inv.uniqK21 j r k hj
    have hwr : waitRedDonePh k ≤ (st.stR r).val := by
      fin_cases k <;> simp [waitRedDonePh, k21DonePh] at hk21 ⊢ <;> omega
    obtain ⟨sI, dI, hdel⟩ := inv.ringWaitRed r k hwr
    exact hnotDel sI dI hdel

/-! ## All-schedule cross-rank `HB` theorem -/

/-- On every completed schedule of `launch w vals`, every producer CTA's store
(`prod r' s q`) happens-before `ring s`'s final K21 output write for every cell `p`. -/
theorem ring_hb {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launch w vals) ((launch w vals).initial init) sched final)
    (done_ : Complete final) :
    ∀ (s r' : Fin 4) (q : Bool),
      ∃ (iProd iOut : Nat),
        iProd < iOut ∧
        final.history[iProd]? = some (.segment (prod r' s q) ∅ {inAddr r' s q}) ∧
        final.history[iOut]? = some (.segment (ring s)
          {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true}
          {outAddr s Bool.false, outAddr s Bool.true}) ∧
        ∀ p : Addr, HB (launch w vals) final.history p iProd iOut := by
  obtain ⟨st, inv⟩ := run_inv hClr hEnv run
  intro s r' q
  have hpcS := inv.pcRing s
  rw [done_.1 (ring s)] at hpcS
  have hph21 : (st.stR s).val = 21 := by
    generalize hstS : st.stR s = pS at hpcS
    fin_cases pS <;> simp [ringPC] at hpcS ⊢
  obtain ⟨jOut, _, _, _, hjOut, _, hhbPre⟩ := inv.histK21 s ⟨2, by decide⟩ (by simp [k21DonePh, hph21])
  have hs3 : segOf s ⟨(⟨2, by decide⟩ : Fin 3).val + 1, by omega⟩ = s := segOf_three s
  simp only [hs3, ↓reduceIte] at hjOut
  have hboth := hhbPre (stageOf r' s) (by have := (stageOf r' s).isLt; dsimp; omega)
  rw [hs3, rankOf_stageOf] at hboth
  obtain ⟨iProd, hiProd, hHB⟩ := hboth q
  exact ⟨iProd, jOut, (hHB (outAddr s q)).toHB.lt, hiProd, hjOut, fun p => (hHB p).toHB⟩

/-! ## Race-freedom (`DRF`) across all 36 actors and 12 NBI transfers -/

private theorem mem_complete_ringTransfer_accesses' {r' : Fin 4} {h' : Fin 3} {ak : AccessKind}
    {p : Addr} {m : Mode} (h : (ak, p, m) ∈ (Event.complete (ringTransfer r' h')).accesses) :
    (ak = .store ∧ m = .plain ∧
      (p = redAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩) Bool.false ∨
       p = redAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩) Bool.true)) ∨
    (ak = .load ∧ m = .plain ∧
      ((h'.val = 0 ∧ (p = inAddr r' (segOf r' ⟨0, by decide⟩) Bool.false ∨
                      p = inAddr r' (segOf r' ⟨0, by decide⟩) Bool.true)) ∨
       (h'.val ≠ 0 ∧ (p = redAddr r' (segOf r' ⟨h'.val, by omega⟩) Bool.false ∨
                      p = redAddr r' (segOf r' ⟨h'.val, by omega⟩) Bool.true)))) ∨
    (ak = .store ∧ m = .shmem .release ∧
      p = redFlagAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩)) := by
  simp only [Event.accesses, ringTransfer, List.mem_append, List.mem_map,
    List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with (⟨p', hp', rfl, rfl, rfl⟩ | hsrc) | hcomp
  · exact Or.inl ⟨rfl, rfl, hp'⟩
  · simp only [↓reduceIte, List.mem_map, Prod.mk.injEq] at hsrc
    by_cases h0 : h'.val = 0
    · simp only [h0, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hsrc
      obtain ⟨p', hp', rfl, rfl, rfl⟩ := hsrc
      exact Or.inr (Or.inl ⟨rfl, rfl, Or.inl ⟨h0, by simpa [h0] using hp'⟩⟩)
    · simp only [h0, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hsrc
      obtain ⟨p', hp', rfl, rfl, rfl⟩ := hsrc
      exact Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨h0, hp'⟩⟩)
  · simp [Bump.accesses] at hcomp
    obtain ⟨rfl, rfl, rfl⟩ := hcomp
    exact Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)

private theorem or5 {A B C D E : Prop} (h : E) : A ∨ B ∨ C ∨ D ∨ E := by tauto

/-- Exact access classification of any `AllowedOcc` at any cell `p`. -/
private theorem allowed_access_cases {occ : Occurrence} {p : Addr} {ak : AccessKind} {m : Mode}
    (hall : AllowedOcc occ) (hacc : occ.access p ak m) :
    (∃ (r s : Fin 4) (q : Bool), p = inAddr r s q ∧ ak = .store ∧ m = .plain ∧
      occ = .segment (prod r s q) ∅ {inAddr r s q}) ∨
    (∃ (r s : Fin 4) (q : Bool) (k : Fin 3), p = inAddr r s q ∧ s = segOf r ⟨k.val + 1, by omega⟩ ∧
      ak = .load ∧ m = .plain ∧
      occ = .segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r s Bool.false, redAddr r s Bool.true})) ∨
    (∃ (r s : Fin 4) (q : Bool) (sIdx : Nat), p = inAddr r s q ∧ s = segOf r ⟨0, by decide⟩ ∧
      ak = .load ∧ m = .plain ∧
      occ = .delivered (ring r) (ringTransfer r ⟨0, by decide⟩) sIdx) ∨
    (∃ (r s : Fin 4) (q : Bool) (k : Fin 3) (sIdx : Nat), p = redAddr r s q ∧ s = segOf r ⟨k.val + 1, by omega⟩ ∧
      ak = .store ∧ m = .plain ∧
      occ = .delivered (ring (fromRank r)) (ringTransfer (fromRank r) k) sIdx) ∨
    (∃ (r s : Fin 4) (q : Bool) (k : Fin 3), p = redAddr r s q ∧ s = segOf r ⟨k.val + 1, by omega⟩ ∧
      (ak = .load ∨ (ak = .store ∧ k.val ≠ 2)) ∧ m = .plain ∧
      occ = .segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r s Bool.false, redAddr r s Bool.true})) ∨
    (∃ (r s : Fin 4) (q : Bool) (k : Fin 2) (sIdx : Nat), p = redAddr r s q ∧ s = segOf r ⟨k.val + 1, by omega⟩ ∧
      ak = .load ∧ m = .plain ∧
      occ = .delivered (ring r) (ringTransfer r ⟨k.val + 1, by omega⟩) sIdx) ∨
    (∃ (r : Fin 4) (q : Bool), p = outAddr r q ∧ ak = .store ∧ m = .plain ∧
      occ = .segment (ring r)
        {inAddr r r Bool.false, inAddr r r Bool.true, redAddr r r Bool.false, redAddr r r Bool.true}
        {outAddr r Bool.false, outAddr r Bool.true}) ∨
    (∃ r s o, (p = cntAddr r s ∨ p = inFlagAddr r s) ∧ m = .atomic .gpu o ∧ occ.owner.rankOf = r.val) ∨
    (∃ r s o, p = redFlagAddr r s ∧ m = .shmem o) := by
  rcases hall with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ | ⟨r', h', sI, rfl⟩
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
    exact Or.inl ⟨r', s', q', hacc, rfl, rfl, rfl⟩
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  · simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', s', .acqRel, Or.inl rfl, rfl, rfl⟩)))))))
  · simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', s', .release, Or.inr rfl, rfl, rfl⟩)))))))
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
    · rcases hacc with rfl | rfl | rfl | rfl
      · exact Or.inr (Or.inl ⟨r', _, Bool.false, k', rfl, rfl, rfl, rfl, rfl⟩)
      · exact Or.inr (Or.inl ⟨r', _, Bool.true, k', rfl, rfl, rfl, rfl, rfl⟩)
      · exact or5 (Or.inl ⟨r', _, Bool.false, k', rfl, rfl, Or.inl rfl, rfl, rfl⟩)
      · exact or5 (Or.inl ⟨r', _, Bool.true, k', rfl, rfl, Or.inl rfl, rfl, rfl⟩)
    · by_cases hk2 : k'.val = 2
      · have hkEq : k' = ⟨2, by decide⟩ := Fin.ext hk2
        subst hkEq
        have hs3 : segOf r' 3 = r' := segOf_three r'
        simp only [↓reduceIte, Set.mem_insert_iff, Set.mem_singleton_iff] at hacc
        rcases hacc with rfl | rfl
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', Bool.false, rfl, rfl, rfl, by simp [hs3]⟩))))))
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', Bool.true, rfl, rfl, rfl, by simp [hs3]⟩))))))
      · rw [if_neg hk2] at hacc
        rcases hacc with rfl | rfl
        · exact or5 (Or.inl ⟨r', _, Bool.false, k', rfl, rfl, Or.inr ⟨rfl, hk2⟩, rfl, rfl⟩)
        · exact or5 (Or.inl ⟨r', _, Bool.true, k', rfl, rfl, Or.inr ⟨rfl, hk2⟩, rfl, rfl⟩)
  · simp [Occurrence.access, waitInEmit, Event.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', segOf r' k', .acquire, Or.inr rfl, rfl, rfl⟩)))))))
  · simp [Occurrence.access, waitRedEmit, Event.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', _, .acquire, rfl, rfl⟩)))))))
  · simp [Occurrence.access, putEmit, ringTransfer, Event.accesses] at hacc
  · rcases mem_complete_ringTransfer_accesses' hacc with
        ⟨rfl, rfl, rfl | rfl⟩ | ⟨rfl, rfl, ⟨h0, rfl | rfl⟩ | ⟨hne0, rfl | rfl⟩⟩ | ⟨rfl, rfl, rfl⟩
    · have hfr : fromRank (toRank r') = r' := fromRank_toRank r'
      have hsEq : segOf r' ⟨h'.val, by omega⟩ = segOf (toRank r') ⟨h'.val + 1, by omega⟩ := by
        rw [← segOf_fromRank (toRank r') h', hfr]
      exact Or.inr (Or.inr (Or.inr (Or.inl ⟨toRank r', segOf r' ⟨h'.val, by omega⟩, Bool.false, h', sI,
        rfl, hsEq, rfl, rfl, by rw [hfr]⟩)))
    · have hfr : fromRank (toRank r') = r' := fromRank_toRank r'
      have hsEq : segOf r' ⟨h'.val, by omega⟩ = segOf (toRank r') ⟨h'.val + 1, by omega⟩ := by
        rw [← segOf_fromRank (toRank r') h', hfr]
      exact Or.inr (Or.inr (Or.inr (Or.inl ⟨toRank r', segOf r' ⟨h'.val, by omega⟩, Bool.true, h', sI,
        rfl, hsEq, rfl, rfl, by rw [hfr]⟩)))
    · have hh0 : h' = ⟨0, by decide⟩ := Fin.ext h0; subst hh0
      exact Or.inr (Or.inr (Or.inl ⟨r', _, Bool.false, sI, rfl, rfl, rfl, rfl, rfl⟩))
    · have hh0 : h' = ⟨0, by decide⟩ := Fin.ext h0; subst hh0
      exact Or.inr (Or.inr (Or.inl ⟨r', _, Bool.true, sI, rfl, rfl, rfl, rfl, rfl⟩))
    · have hkLt : h'.val - 1 < 2 := by have := h'.isLt; omega
      let k2 : Fin 2 := ⟨h'.val - 1, hkLt⟩
      have hhEq : h' = ⟨k2.val + 1, by omega⟩ := Fin.ext (by dsimp [k2]; omega)
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', _, Bool.false, k2, sI, rfl,
        by congr 1; exact Fin.ext (by dsimp [k2]; omega), rfl, rfl, by rw [← hhEq]⟩)))))
    · have hkLt : h'.val - 1 < 2 := by have := h'.isLt; omega
      let k2 : Fin 2 := ⟨h'.val - 1, hkLt⟩
      have hhEq : h' = ⟨k2.val + 1, by omega⟩ := Fin.ext (by dsimp [k2]; omega)
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', _, Bool.true, k2, sI, rfl,
        by congr 1; exact Fin.ext (by dsimp [k2]; omega), rfl, rfl, by rw [← hhEq]⟩)))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨toRank r', _, .release, rfl, rfl⟩)))))))

/-- Every reachable prefix of `launch w vals` from `ClearedRingFlags ∧ RingK21Env` is race-free
(including NBI source-lifetime safety across all 12 transfers and 36 actors). -/
theorem ring_drf {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    DRF (launch w vals) init := by
  intro sched final run
  obtain ⟨st, inv⟩ := run_inv hClr hEnv run
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, hnotAt, hnotHB⟩
  have hcx := allowed_access_cases (inv.histAllowed i x hi) hax
  have hcy := allowed_access_cases (inv.histAllowed j y hj) hay
  -- Helper: any plain write to `inAddr r s q` is at the unique producer store, which is HB-before any read
  have hInProdBeforeK21 : ∀ (r s : Fin 4) (q : Bool) (k2 : Fin 3) (i1 i2 : Nat),
      s = segOf r ⟨k2.val + 1, by omega⟩ →
      final.history[i1]? = some (.segment (prod r s q) ∅ {inAddr r s q}) →
      final.history[i2]? = some (.segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        (if k2.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r s Bool.false, redAddr r s Bool.true})) →
      HB (launch w vals) final.history p i1 i2 := by
    intro r s q k2 i1 i2 hs h1 h2
    subst hs
    have hle := inv.uniqK21 i2 r k2 h2
    obtain ⟨jK, _, _, _, hjK, _, hpre⟩ := inv.histK21 r k2 hle
    have heq2 : i2 = jK := inv.uniqK21Eq i2 jK r k2 h2 hjK
    subst heq2
    have hboth := hpre ⟨k2.val + 1, by omega⟩ (le_refl _)
    rw [rankOf_segOf] at hboth
    obtain ⟨iP, hiP, hHB⟩ := hboth q
    have heq1 : i1 = iP := inv.uniqProdStoreEq i1 iP r _ q h1 hiP
    subst heq1; exact (hHB p).toHB
  have hInProdBeforeDel0 : ∀ (r s : Fin 4) (q : Bool) (sIdx i1 i2 : Nat),
      s = segOf r ⟨0, by decide⟩ →
      final.history[i1]? = some (.segment (prod r s q) ∅ {inAddr r s q}) →
      final.history[i2]? = some (.delivered (ring r) (ringTransfer r ⟨0, by decide⟩) sIdx) →
      HB (launch w vals) final.history p i1 i2 := by
    intro r s q sIdx i1 i2 hs h1 h2
    subst hs
    have hdel := inv.uniqDeliv i2 sIdx r ⟨0, by decide⟩ h2
    obtain ⟨_, _, hpre⟩ := inv.histXferDeliv r ⟨0, by decide⟩ sIdx i2 hdel
    have hboth := hpre ⟨0, by decide⟩ (le_refl _)
    rw [rankOf_segOf] at hboth
    obtain ⟨iP, hiP, hHB⟩ := hboth q
    have heq1 : i1 = iP := inv.uniqProdStoreEq i1 iP r _ q h1 hiP
    subst heq1; exact (hHB p).toHB
  have hRedDelBeforeK21 : ∀ (r s : Fin 4) (k2 : Fin 3) (sIdx i1 i2 : Nat),
      s = segOf r ⟨k2.val + 1, by omega⟩ →
      final.history[i1]? = some (.delivered (ring (fromRank r)) (ringTransfer (fromRank r) k2) sIdx) →
      final.history[i2]? = some (.segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        (if k2.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r s Bool.false, redAddr r s Bool.true})) →
      HB (launch w vals) final.history p i1 i2 := by
    intro r s k2 sIdx i1 i2 hs h1 h2
    subst hs
    have hdel1 := inv.uniqDeliv i1 sIdx (fromRank r) k2 h1
    have hle2 := inv.uniqK21 i2 r k2 h2
    obtain ⟨jK, sI, dI, hxf, hjK, hHB, _⟩ := inv.histK21 r k2 hle2
    rw [hdel1] at hxf; cases hxf
    have heq2 : i2 = jK := inv.uniqK21Eq i2 jK r k2 h2 hjK
    subst heq2; exact (hHB p).toHB
  have hRedK21BeforeDelOut : ∀ (r s : Fin 4) (k2 : Fin 2) (sIdx i1 i2 : Nat),
      s = segOf r ⟨k2.val + 1, by omega⟩ →
      final.history[i1]? = some (.segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        {redAddr r s Bool.false, redAddr r s Bool.true}) →
      final.history[i2]? = some (.delivered (ring r) (ringTransfer r ⟨k2.val + 1, by omega⟩) sIdx) →
      HB (launch w vals) final.history p i1 i2 := by
    intro r s k2 sIdx i1 i2 hs h1 h2
    subst hs
    have hdel2 := inv.uniqDeliv i2 sIdx r ⟨k2.val + 1, by omega⟩ h2
    obtain ⟨_, hInitDel, _⟩ := inv.histXferDeliv r ⟨k2.val + 1, by omega⟩ sIdx i2 hdel2
    obtain ⟨_, _, hk21⟩ := inv.histXferInit r ⟨k2.val + 1, by omega⟩ sIdx (Or.inr ⟨i2, hdel2⟩)
    obtain ⟨jK, hjK, hKInit⟩ := hk21 k2 rfl
    have hk2Ne2 : (⟨k2.val, by omega⟩ : Fin 3).val ≠ 2 := by have := k2.isLt; dsimp; omega
    have heq1 : i1 = jK := inv.uniqK21Eq i1 jK r ⟨k2.val, by omega⟩
      (by simpa [hk2Ne2] using h1) (by simpa [hk2Ne2] using hjK)
    subst heq1; exact ((hKInit p).trans (hInitDel p)).toHB
  have hRedStageEq : ∀ (r : Fin 4) (k1 k2 : Fin 3),
      segOf r ⟨k1.val + 1, by omega⟩ = segOf r ⟨k2.val + 1, by omega⟩ → k1 = k2 := by
    intro r k1 k2 hs
    have hst := congrArg (stageOf r) hs
    rw [stageOf_segOf, stageOf_segOf] at hst
    exact Fin.ext (by have := congrArg Fin.val hst; simp at this; omega)
  -- Dispatch on the 9 access cases of `x` (at `i`) and `y` (at `j`)
  rcases hcx with ⟨rx, sx, qx, hpX, rfl, rfl, rfl⟩ | ⟨rx, sx, qx, kx, hpX, hsX, rfl, rfl, rfl⟩ |
      ⟨rx, sx, qx, sIx, hpX, hsX, rfl, rfl, rfl⟩ | ⟨rx, sx, qx, kx, sIx, hpX, hsX, rfl, rfl, rfl⟩ |
      ⟨rx, sx, qx, kx, hpX, hsX, hakX, rfl, rfl⟩ | ⟨rx, sx, qx, kx, sIx, hpX, hsX, rfl, rfl, rfl⟩ |
      ⟨rx, qx, hpX, rfl, rfl, rfl⟩ | ⟨rx, sx, ox, hpX, rfl, hownX⟩ | ⟨rx, sx, ox, hpX, rfl⟩
  -- Case 1: `x` is prodStore (`inAddr`)
  · rcases hcy with ⟨ry, sy, qy, hpY, rfl, rfl, rfl⟩ | ⟨ry, sy, qy, ky, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨ry, sy, qy, sIy, hpY, hsY, rfl, rfl, rfl⟩ | ⟨ry, sy, qy, _, _, hpY, _, _, _, _⟩ |
        ⟨ry, sy, qy, _, hpY, _, _, _, _⟩ | ⟨ry, sy, qy, _, _, hpY, _, _, _, _⟩ |
        ⟨ry, qy, hpY, _, _, _⟩ | ⟨ry, sy, _, hpY, _, _⟩ | ⟨ry, sy, _, hpY, _⟩
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      exact Nat.ne_of_lt hlt (inv.uniqProdStoreEq i j rx sx qx hi hj)
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      exact hnotHB (hInProdBeforeK21 rx sx qx ky i j hsY hi hj)
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      exact hnotHB (hInProdBeforeDel0 rx sx qx sIy i j hsY hi hj)
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 2: `x` is K21 load of `inAddr` (must conflict with a write -> prodStore, contradicting `i < j`!)
  · rcases hcy with ⟨ry, sy, qy, hpY, rfl, rfl, rfl⟩ | ⟨_, _, _, _, _, _, rfl, _, _⟩ |
        ⟨_, _, _, _, _, _, rfl, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      have hji := (hInProdBeforeK21 rx sx qx kx j i hsX hj hi).lt; omega
    · simp [AccessKind.writes] at hwr
    · simp [AccessKind.writes] at hwr
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 3: `x` is stage-0 delivery load of `inAddr`
  · rcases hcy with ⟨ry, sy, qy, hpY, rfl, rfl, rfl⟩ | ⟨_, _, _, _, _, _, rfl, _, _⟩ |
        ⟨_, _, _, _, _, _, rfl, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      have hji := (hInProdBeforeDel0 rx sx qx sIx j i hsX hj hi).lt; omega
    · simp [AccessKind.writes] at hwr
    · simp [AccessKind.writes] at hwr
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 4: `x` is incoming delivery store to `redAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨ry, sy, qy, ky, hpY, hsY, _, rfl, rfl⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq := hRedStageEq rx kx ky (hsX.symm.trans hsY); subst hkEq
      have hd1 := inv.uniqDeliv i sIx (fromRank rx) kx hi
      have hd2 := inv.uniqDeliv j sIy (fromRank rx) kx hj
      rw [hd1] at hd2; cases hd2; omega
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq := hRedStageEq rx kx ky (hsX.symm.trans hsY); subst hkEq
      exact hnotHB (hRedDelBeforeK21 rx sx kx sIx i j hsX hi hj)
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq : kx = ⟨ky.val, by omega⟩ := hRedStageEq rx kx ⟨ky.val, by omega⟩ (hsX.symm.trans hsY)
      rw [hkEq] at hi hsX
      have hdel2 := inv.uniqDeliv j sIy rx ⟨ky.val + 1, by omega⟩ hj
      obtain ⟨_, _, hk21⟩ := inv.histXferInit rx ⟨ky.val + 1, by omega⟩ sIy (Or.inr ⟨j, hdel2⟩)
      obtain ⟨jK, hjK, _⟩ := hk21 ky rfl
      have hk2Ne2 : (⟨ky.val, by omega⟩ : Fin 3).val ≠ 2 := by have := ky.isLt; dsimp; omega
      have h1K := hRedDelBeforeK21 rx sx ⟨ky.val, by omega⟩ sIx i jK hsX hi (by simpa [hsX, hk2Ne2] using hjK)
      have hK2 := hRedK21BeforeDelOut rx sx ky sIy jK j hsY (by simpa [hsY] using hjK) hj
      exact hnotHB (h1K.trans hK2)
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 5: `x` is K21 access (read or write) to `redAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨ry, sy, qy, ky, hpY, hsY, _, rfl, rfl⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq := hRedStageEq rx kx ky (hsX.symm.trans hsY); subst hkEq
      have hji := (hRedDelBeforeK21 rx sx kx sIy j i hsX hj hi).lt; omega
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq := hRedStageEq rx kx ky (hsX.symm.trans hsY); subst hkEq
      subst hsX
      exact Nat.ne_of_lt hlt (inv.uniqK21Eq i j rx kx hi hj)
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq : kx = ⟨ky.val, by omega⟩ := hRedStageEq rx kx ⟨ky.val, by omega⟩ (hsX.symm.trans hsY)
      rw [hkEq] at hi hsX
      have hk2Ne2 : (⟨ky.val, by omega⟩ : Fin 3).val ≠ 2 := by have := ky.isLt; dsimp; omega
      exact hnotHB (hRedK21BeforeDelOut rx sx ky sIy i j hsY (by simpa [hk2Ne2] using hi) hj)
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 6: `x` is outgoing delivery load of `redAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨ry, sy, qy, ky, hpY, hsY, _, rfl, rfl⟩ | ⟨_, _, _, _, _, _, _, rfl, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq : ky = ⟨kx.val, by omega⟩ := hRedStageEq rx ky ⟨kx.val, by omega⟩ (hsY.symm.trans hsX)
      rw [hkEq] at hj hsY
      have hdel1 := inv.uniqDeliv i sIx rx ⟨kx.val + 1, by omega⟩ hi
      obtain ⟨_, _, hk21⟩ := inv.histXferInit rx ⟨kx.val + 1, by omega⟩ sIx (Or.inr ⟨i, hdel1⟩)
      obtain ⟨jK, hjK, _⟩ := hk21 kx rfl
      have hk2Ne2 : (⟨kx.val, by omega⟩ : Fin 3).val ≠ 2 := by have := kx.isLt; dsimp; omega
      have h2K := hRedDelBeforeK21 rx sx ⟨kx.val, by omega⟩ sIy j jK hsY hj (by simpa [hsY, hk2Ne2] using hjK)
      have hK1 := hRedK21BeforeDelOut rx sx kx sIx jK i hsX (by simpa [hsX] using hjK) hi
      have hji := (h2K.trans hK1).lt; omega
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq : ky = ⟨kx.val, by omega⟩ := hRedStageEq rx ky ⟨kx.val, by omega⟩ (hsY.symm.trans hsX)
      rw [hkEq] at hj hsY
      have hk2Ne2 : (⟨kx.val, by omega⟩ : Fin 3).val ≠ 2 := by have := kx.isLt; dsimp; omega
      have hji := (hRedK21BeforeDelOut rx sx kx sIx j i hsX (by simpa [hk2Ne2] using hj) hi).lt; omega
    · simp [AccessKind.writes] at hwr
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 7: `x` is stage-3 K21 store to `outAddr` (unique!)
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨ry, qy, hpY, rfl, rfl, rfl⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · obtain ⟨rfl, rfl⟩ := outAddr_inj (hpX.symm.trans hpY)
      have hs3 : segOf rx 3 = rx := segOf_three rx
      have heq := inv.uniqK21Eq i j rx ⟨2, by decide⟩
        (by simpa [hs3] using hi) (by simpa [hs3] using hj)
      omega
    · rcases hpY with h1 | h2
      · exact (outAddr_ne_cntAddr _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (outAddr_ne_inFlagAddr _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (outAddr_ne_redFlagAddr _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 8: `x` is GPU atomic access to `cntAddr` or `inFlagAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨ry, sy, oy, hpY, rfl, hownY⟩ | ⟨_, _, _, hpY, _⟩
    · rcases hpX with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (outAddr_ne_cntAddr _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (outAddr_ne_inFlagAddr _ _ _ _ (hpY.symm.trans h2)).elim
    · have hrEq : rx = ry := by
        rcases hpX with h1 | h2 <;> rcases hpY with h3 | h4
        · exact (cntAddr_inj (h1.symm.trans h3)).1
        · exact (cntAddr_ne_inFlagAddr _ _ _ _ (h1.symm.trans h4)).elim
        · exact (cntAddr_ne_inFlagAddr _ _ _ _ (h3.symm.trans h2)).elim
        · exact (inFlagAddr_inj (h2.symm.trans h4)).1
      subst hrEq
      exact hnotAt ⟨by simp [Scope.covers, hownX, hownY], by simp [Scope.covers, hownX, hownY]⟩
    · rcases hpX with h1 | h2
      · exact (cntAddr_ne_redFlagAddr _ _ _ _ (h1.symm.trans hpY)).elim
      · exact (inFlagAddr_ne_redFlagAddr _ _ _ _ (h2.symm.trans hpY)).elim
  -- Case 9: `x` is SHMEM access to `redFlagAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, _, rfl⟩
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (outAddr_ne_redFlagAddr _ _ _ _ (hpY.symm.trans hpX)).elim
    · rcases hpY with h1 | h2
      · exact (cntAddr_ne_redFlagAddr _ _ _ _ (h1.symm.trans hpX)).elim
      · exact (inFlagAddr_ne_redFlagAddr _ _ _ _ (h2.symm.trans hpX)).elim
    · exact hnotAt trivial

/-! ## Step constructors & Fault-freedom (`ring_no_fault`) -/

private theorem accessibleAt_local (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt isSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

private theorem accessibleAt_symm (a : Agent) (p : Addr) (hsp : ∃ r, p.space = .global r)
    (hsym : isSymm p.region = Bool.true) :
    AccessibleAt isSymm a p := by
  obtain ⟨r, hr⟩ := hsp
  exact ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inr hsym⟩

private theorem complete_ringTransfer_accessible (r : Fin 4) (h : Fin 3) :
    (Event.complete (ringTransfer r h)).AccessibleBy isSymm (ring r) := by
  intro ak p m hmem
  rcases mem_complete_ringTransfer_accesses' hmem with
      ⟨_, _, rfl | rfl⟩ | ⟨_, _, ⟨_, rfl | rfl⟩ | ⟨_, rfl | rfl⟩⟩ | ⟨_, _, rfl⟩
  · exact accessibleAt_symm _ _ ⟨_, rfl⟩ (redAddr_symm _ _ _)
  · exact accessibleAt_symm _ _ ⟨_, rfl⟩ (redAddr_symm _ _ _)
  · exact accessibleAt_local _ _ rfl
  · exact accessibleAt_local _ _ rfl
  · exact accessibleAt_local _ _ rfl
  · exact accessibleAt_local _ _ rfl
  · exact accessibleAt_symm _ _ ⟨_, rfl⟩ (redFlagAddr_symm _ _)

/-- Helper: step a ready idle segment for any actor `a` whose segment is `idleSeg a`. -/
private theorem step_idle_segment {w vals c} {a : Agent} {pc : PC}
    (atPC : c.pc a = some (.ready pc))
    (hseg : ((launch w vals).program a).segment pc = idleSeg a) :
    ∃ next, step (launch w vals) c (.agent a) next :=
  ⟨_, step.segment atPC hseg.symm rfl (fun _ hp => by simp [idleSeg] at hp) rfl⟩

/-- Helper: step a ready K21 segment for `ring r` at stage `k : Fin 3`. -/
private theorem step_ring_k21 {w vals init st c} (inv : InvAt w vals init st c)
    {r : Fin 4} {k : Fin 3} (atPC : c.pc (ring r) = some (.ready (.ringRunK21 k)))
    (hph : (st.stR r).val = waitRedDonePh k) :
    ∃ next, step (launch w vals) c (.agent (ring r)) next := by
  let s0 := segOf r ⟨k.val + 1, by omega⟩
  let outRName := if k.val = 2 then outReg else redReg s0
  have hwiPh : waitInDonePh ⟨k.val + 1, by omega⟩ ≤ (st.stR r).val := by
    fin_cases k <;> simp [waitInDonePh, waitRedDonePh] at hph ⊢ <;> omega
  have hpub : pubDone st r s0 := inv.ringWaitIn r ⟨k.val + 1, by omega⟩ hwiPh
  have hbothStored : ∀ q : Bool, prodStored st r s0 q := by
    obtain ⟨qw, hw, _⟩ := hpub; have hws := inv.winnerSome r s0 qw hw
    intro q; by_cases hq : q = qw
    · subst hq; simp [prodStored]; omega
    · have : q = !qw := by cases q <;> cases qw <;> first | rfl | exact (hq rfl).elim
      subst this; simp [prodStored]; omega
  have hdeliv := inv.ringWaitRed r k (by rw [hph])
  have hk21Lt : (st.stR r).val < k21DonePh k := by
    fin_cases k <;> simp [waitRedDonePh, k21DonePh] at hph ⊢ <;> omega
  have hOutAddr : ∀ i : Nat, ViewName.address (ring r) outRName i = ⟨.global r.val, outRName, i⟩ := by
    intro i; dsimp only [outRName]; split_ifs
    · exact viewAddr_outReg r i
    · exact viewAddr_redReg r s0 i
  obtain ⟨σ', hrunK, hreadsK, hwritesK, _, _, _, _, _, _, _⟩ :=
    K21.k21_run_two (ringCta r) (inReg s0) (redReg s0) outRName
      (viewAddr_inReg r s0) (viewAddr_redReg r s0) hOutAddr c.mem
      (vals r s0 Bool.false) (vals r s0 Bool.true)
      (partialSum vals s0 ⟨k.val, by omega⟩ Bool.false)
      (partialSum vals s0 ⟨k.val, by omega⟩ Bool.true)
      (inv.k21Env.pidZero r) (inv.k21Env.numPidOne r) (inv.k21Env.nTwo r)
      (inv.inCell r s0 Bool.false (hbothStored Bool.false))
      (inv.inCell r s0 Bool.true (hbothStored Bool.true))
      (inv.redCellDeliv r k Bool.false hdeliv hk21Lt)
      (inv.redCellDeliv r k Bool.true hdeliv hk21Lt)
  refine ⟨_, step.segment atPC (by rw [launch_prog_ring]; rfl) rfl ?_ hrunK⟩
  intro p hp
  rw [Set.mem_union] at hp
  change p ∈ (ringK21Seg r k).reads c.mem ∨ p ∈ (ringK21Seg r k).writes c.mem at hp
  have hReadsEq : (ringK21Seg r k).reads c.mem =
      {inAddr r s0 Bool.false, inAddr r s0 Bool.true, redAddr r s0 Bool.false, redAddr r s0 Bool.true} := hreadsK
  have hWritesEq : (ringK21Seg r k).writes c.mem =
      if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
      else {redAddr r s0 Bool.false, redAddr r s0 Bool.true} := by
    change (K21.segment (ringCta r) (inReg s0) (redReg s0) outRName 2).writes c.mem = _
    rw [hwritesK]; dsimp only [outRName]; split_ifs <;> rfl
  rw [hReadsEq, hWritesEq] at hp
  have hnotInF_red : ∀ q : Bool, ¬ InFlight c.trace (redAddr r s0 q) := by
    intro q
    apply not_inFlight_of_xfer inv
    intro r' h' sI hinf hmem
    simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hmem
    have hmatch : toRank r' = r ∧ segOf r' ⟨h'.val, by omega⟩ = s0 := by
      rcases hmem with h1 | h2
      · exact ⟨(redAddr_inj h1).1.symm, (redAddr_inj h1).2.1.symm⟩
      · exact ⟨(redAddr_inj h2).1.symm, (redAddr_inj h2).2.1.symm⟩
    have hr' : r' = fromRank r := by rw [← fromRank_toRank r', hmatch.1]
    subst hr'
    have hh' : h' = k := by
      have h2 : segOf (fromRank r) ⟨h'.val, by omega⟩ = segOf (fromRank r) ⟨k.val, by omega⟩ :=
        hmatch.2.trans (segOf_fromRank r k).symm
      have hst := congrArg (stageOf (fromRank r)) h2
      rw [stageOf_segOf, stageOf_segOf] at hst
      exact Fin.ext (by simpa using congrArg Fin.val hst)
    subst hh'
    obtain ⟨_, _, hdel⟩ := hdeliv
    rw [hdel] at hinf; cases hinf
  have hnotInF_in : ∀ q : Bool, ¬ InFlight c.trace (inAddr r s0 q) := fun q =>
    not_inFlight_of_xfer inv (fun _ _ _ _ hm => by
      simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with h1 | h1 <;> exact inAddr_ne_redAddr _ _ _ _ _ _ h1)
  have hnotInF_out : ∀ q : Bool, ¬ InFlight c.trace (outAddr r q) := fun q =>
    not_inFlight_of_xfer inv (fun _ _ _ _ hm => by
      simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with h1 | h1 <;> exact redAddr_ne_outAddr _ _ _ _ _ h1.symm)
  rcases hp with hR | hW
  · rcases hR with rfl | rfl | rfl | rfl
    · exact ⟨accessibleAt_local _ _ rfl, hnotInF_in Bool.false⟩
    · exact ⟨accessibleAt_local _ _ rfl, hnotInF_in Bool.true⟩
    · exact ⟨accessibleAt_local _ _ rfl, hnotInF_red Bool.false⟩
    · exact ⟨accessibleAt_local _ _ rfl, hnotInF_red Bool.true⟩
  · by_cases hk2 : k.val = 2
    · rw [if_pos hk2] at hW
      rcases hW with rfl | rfl
      · exact ⟨accessibleAt_local _ _ rfl, hnotInF_out Bool.false⟩
      · exact ⟨accessibleAt_local _ _ rfl, hnotInF_out Bool.true⟩
    · rw [if_neg hk2] at hW
      rcases hW with rfl | rfl
      · exact ⟨accessibleAt_local _ _ rfl, hnotInF_red Bool.false⟩
      · exact ⟨accessibleAt_local _ _ rfl, hnotInF_red Bool.true⟩

private theorem not_inFlight_nonRed {w vals init st c} (inv : InvAt w vals init st c) {p : Addr}
    (hne : ∀ r s q, p ≠ redAddr r s q) : ¬ InFlight c.trace p :=
  not_inFlight_of_xfer inv (fun r' h' _ _ hm => by
    simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with h1 | h1 <;> exact hne _ _ _ h1)

private theorem ringTransfer_len (r : Fin 4) (h : Fin 3) :
    (ringTransfer r h).src.length = (ringTransfer r h).dst.length := by
  fin_cases h <;> simp [ringTransfer]

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem fire_singleton_step {w vals c} {a : Agent} {e : Emission} {k : List (Option MemCell) → PC}
    {mem' pend' v} (atPC : c.pc a = some (.waiting e [] k)) (hown : e.actor = a)
    (hacc : e.event.AccessibleBy isSymm e.actor)
    (hfree : ∀ ak p m, (ak, p, m) ∈ e.event.accesses → ¬ InFlight c.trace p)
    (hord : ¬ PendingFence c.toMachine e)
    (hfire : Fire (launch w vals) c.toMachine e mem' pend' v) :
    ∃ next, step (launch w vals) c (.agent a) next :=
  ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; rw [hown]; exact actor_within_self a)
    (.cons hacc hfree hord hfire (.nil _))⟩

/-- Every reachable prefix of `launch w vals` is fault-free (no stuck segment,
no unblocked non-wait group, and no `PendingFault`). -/
theorem ring_no_fault {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launch w vals) ((launch w vals).initial init) sched final) :
    ¬ Fault (launch w vals) final := by
  obtain ⟨st, inv⟩ := run_inv hClr hEnv run
  rintro (⟨a, cursor, hpc, hnoStep, hbody⟩ | ⟨o, hoMem, hpf⟩)
  · -- Disjunct 1: stuck actor cursor
    cases hp : prodLookup a with
    | some u =>
      rcases u with ⟨r, s, q⟩
      have haEq := prodLookup_eq_some hp; subst haEq
      have hpcP := inv.pcProd r s q; rw [hpc] at hpcP
      generalize hstP : st.stP r s q = p0 at hpcP
      fin_cases p0 <;> dsimp at hstP
      · simp [prodPC] at hpcP; subst hpcP
        obtain ⟨σ', hrun, hreads, hwrites, _, _, _⟩ := prodStoreSeg_run r s q (vals r s q) final.mem
        refine hnoStep ⟨_, step.segment hpc (by rw [launch_prog_prod]; rfl) rfl ?_ hrun⟩
        intro p hpMem
        rw [hreads, hwrites, Set.empty_union] at hpMem
        cases hpMem
        exact ⟨accessibleAt_local _ _ rfl, not_inFlight_nonRed inv (fun _ _ _ h => inAddr_ne_redAddr _ _ _ _ _ _ h)⟩
      · simp [prodPC] at hpcP; subst hpcP
        refine hnoStep (fire_singleton_step hpc rfl ?_ ?_ ?_ (Fire.update (prod r s q) (cntAddr r s) (.atomic .gpu .acqRel) addOne))
        · intro _ _ _ hm; simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl
        · intro _ _ _ hm; simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact not_inFlight_nonRed inv (fun _ _ _ h => redAddr_ne_cntAddr _ _ _ _ _ h.symm)
        · simp [PendingFence, prodRmwEmit]
      · simp [prodPC] at hpcP; subst hpcP
        exact hnoStep (step_idle_segment hpc (by rw [launch_prog_prod]; rfl))
      · simp [prodPC] at hpcP; subst hpcP
        refine hnoStep (fire_singleton_step hpc rfl ?_ ?_ ?_
          (Fire.bump (prod r s q) ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩ 0 (fun h => by cases h)))
        · intro _ _ _ hm; simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl
        · intro _ _ _ hm; simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact not_inFlight_nonRed inv (fun _ _ _ h => redAddr_ne_inFlagAddr _ _ _ _ _ h.symm)
        · simp [PendingFence, prodSetEmit]
      · simp [prodPC] at hpcP; subst hpcP
        exact hnoStep (step_idle_segment hpc (by rw [launch_prog_prod]; rfl))
      · simp [prodPC] at hpcP
    | none =>
      cases hr : ringLookup a with
      | some r =>
        have haEq := ringLookup_eq_some hr; subst haEq
        have hpcR := inv.pcRing r; rw [hpc] at hpcR
        generalize hstR : st.stR r = p0 at hpcR
        have hWaitInCase : ∀ (k : Fin 4) (kCont : List (Option MemCell) → PC),
            cursor = .waiting (waitInEmit r (segOf r k)) [] kCont → False := by
          intro k kCont hcur; subst hcur
          have hfl := inv.inFlagCell r (segOf r k)
          have hacc : (waitInEmit r (segOf r k)).event.AccessibleBy isSymm (ring r) := by
            intro _ _ _ hm; simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl
          have hfree : ∀ ak p m, (ak, p, m) ∈ (waitInEmit r (segOf r k)).event.accesses → ¬ InFlight final.trace p := by
            intro _ _ _ hm; simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
            exact not_inFlight_nonRed inv (fun _ _ _ h => redAddr_ne_inFlagAddr _ _ _ _ _ h.symm)
          have hread : final.toMachine.count? (launch w vals).initialCount (.word (inFlagAddr r (segOf r k))) =
              some (inFlagVal st r (segOf r k)) := by
            rw [Machine.count?, hfl]; rfl
          by_cases h1 : inFlagVal st r (segOf r k) = 1
          · exact hnoStep (fire_singleton_step hpc rfl hacc hfree (by simp [PendingFence, waitInEmit])
              (Fire.wait (ring r) (.word (inFlagAddr r (segOf r k))) .eq 1 (.atomic .gpu .acquire) 1
                (by rw [hread, h1]) (by simp [Cmp.holds])))
          · refine hbody ⟨fun x hx => by simp at hx; subst hx; exact actor_within_self _,
              [], waitInEmit r (segOf r k), [], final.toMachine, [], rfl, .nil _,
              hacc, hfree, Or.inr ⟨.word (inFlagAddr r (segOf r k)), .eq, 1, .atomic .gpu .acquire,
                inFlagVal st r (segOf r k), rfl, rfl, hread, by simp [Cmp.holds, h1]⟩⟩
        have hWaitRedCase : ∀ (k : Fin 3) (kCont : List (Option MemCell) → PC),
            cursor = .waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] kCont → False := by
          intro k kCont hcur; subst hcur
          have hrf := inv.redFlagCell r k
          have hacc : (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)).event.AccessibleBy isSymm (ring r) := by
            intro _ _ _ hm; simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl
          have hfree : ∀ ak p m, (ak, p, m) ∈ (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)).event.accesses → ¬ InFlight final.trace p := by
            intro _ _ _ hm; simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
            exact not_inFlight_nonRed inv (fun _ _ _ h => redAddr_ne_redFlagAddr _ _ _ _ _ h.symm)
          let curVal := match st.xfer (fromRank r) k with | .delivered _ _ => 1 | _ => 0
          have hread : final.toMachine.count? (launch w vals).initialCount
              (.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) = some curVal := by
            rw [Machine.count?, hrf]; rfl
          by_cases h1 : curVal = 1
          · exact hnoStep (fire_singleton_step hpc rfl hacc hfree (by simp [PendingFence, waitRedEmit])
              (Fire.wait (ring r) (.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) .eq 1 (.shmem .acquire) 1
                (by rw [hread, h1]) (by simp [Cmp.holds])))
          · refine hbody ⟨fun x hx => by simp at hx; subst hx; exact actor_within_self _,
              [], waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩), [], final.toMachine, [], rfl, .nil _,
              hacc, hfree, Or.inr ⟨.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)), .eq, 1, .shmem .acquire,
                curVal, rfl, rfl, hread, by simp [Cmp.holds, h1]⟩⟩
        have hPutCase : ∀ (h : Fin 3) (kCont : List (Option MemCell) → PC),
            cursor = .waiting (putEmit r h) [] kCont → False := by
          intro h kCont hcur; subst hcur
          exact hnoStep (fire_singleton_step hpc rfl
            (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
            (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
            (by simp [PendingFence, putEmit])
            (Fire.initiate (ring r) (ringTransfer r h) (ringTransfer_len r h)))
        fin_cases p0 <;> dsimp at hstR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_idle_segment hpc (by rw [launch_prog_ring]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hWaitInCase ⟨0, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_idle_segment hpc (by rw [launch_prog_ring]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hPutCase ⟨0, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_idle_segment hpc (by rw [launch_prog_ring]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hWaitInCase ⟨1, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_idle_segment hpc (by rw [launch_prog_ring]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hWaitRedCase ⟨0, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_ring_k21 inv hpc (by rw [hstR]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hPutCase ⟨1, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_idle_segment hpc (by rw [launch_prog_ring]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hWaitInCase ⟨2, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_idle_segment hpc (by rw [launch_prog_ring]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hWaitRedCase ⟨1, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_ring_k21 inv hpc (by rw [hstR]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hPutCase ⟨2, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_idle_segment hpc (by rw [launch_prog_ring]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hWaitInCase ⟨3, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_idle_segment hpc (by rw [launch_prog_ring]; rfl))
        · simp only [ringPC, Option.some.injEq] at hpcR; exact hWaitRedCase ⟨2, by decide⟩ _ hpcR
        · simp [ringPC] at hpcR; subst hpcR; exact hnoStep (step_ring_k21 inv hpc (by rw [hstR]; rfl))
        · simp [ringPC] at hpcR
      | none =>
        have hP : ∀ r s q, a ≠ prod r s q := fun r s q heq => by subst heq; rw [prodLookup_prod] at hp; cases hp
        have hR : ∀ r, a ≠ ring r := fun r heq => by subst heq; rw [ringLookup_ring] at hr; cases hr
        rw [inv.pcOther a hP hR] at hpc; cases hpc
  · -- Disjunct 2: `PendingFault`
    obtain ⟨r, h, sI, _, rfl⟩ := (inv.pendingMem o).mp hoMem
    rcases hpf with hAcc | ⟨ak, p, m, hm, hLive⟩ | ⟨b, hb, hop, _⟩ | ⟨b, p, hb, hcnt, hdst⟩
    · exact hAcc (complete_ringTransfer_accessible r h)
    · rcases mem_complete_ringTransfer_accesses' hm with
          ⟨_, _, rfl | rfl⟩ | ⟨_, _, ⟨_, rfl | rfl⟩ | ⟨_, rfl | rfl⟩⟩ | ⟨_, _, rfl⟩ <;>
        exact hLive trivial
    · simp [ringTransfer] at hb; subst hb; cases hop
    · simp [ringTransfer] at hb; subst hb; simp only [Counter.word.injEq] at hcnt; subst hcnt
      simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hdst
      rcases hdst with h1 | h1 <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm

/-! ## All-schedule postcondition & signed S7 `gemmReduceScatter` -/

/-- Column index helper (`false ↦ 0`, `true ↦ 1`) matching `colOff`. -/
def colFin (q : Bool) : Fin 2 := if q then ⟨1, by decide⟩ else ⟨0, by decide⟩

/-- On every completed schedule of `launch w vals`, every rank `r` holds its
ring-ordered real sum `(ringOrder r).eval (fun p => vals p r q)` in the S3
`bf16` cell `outAddr r q` (dtype-erased S3 real semantics; no floating-point
claim), and every untouched cell preserves `init.cell p`. -/
theorem ring_post {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launch w vals) ((launch w vals).initial init) sched final)
    (done_ : Complete final) :
    (∀ (r : Fin 4) (q : Bool),
      final.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => vals p r q)))) ∧
    (∀ p, ¬ WrittenByRing p → final.mem.cell p = init.cell p) := by
  obtain ⟨st, inv⟩ := run_inv hClr hEnv run
  refine ⟨fun r q => ?_, inv.frameCell⟩
  have hpcR := inv.pcRing r; rw [done_.1 (ring r)] at hpcR
  have hph21 : (st.stR r).val = 21 := by
    generalize hstR : st.stR r = pR at hpcR
    fin_cases pR <;> simp [ringPC] at hpcR ⊢
  rw [inv.outCell r q (by simp [k21DonePh, hph21]), partialSum_three_eq_ringOrder]

/-- Signed (K-T08.2, #165). Direct signed S7 `gemmReduceScatter` theorem: when each producer `prod p s q`
stores its local GEMM entry `gemm (A p) (B p) (finProdFinEquiv (s, 0), colFin q, ())`,
every completed schedule of `launch w vals` produces the signed S7 real-valued
`gemmReduceScatter (fun r _ => ringOrder r) A B` (equal to the cross-rank sum of
local matrix products by `ringOrder_covers`) in the S3 `bf16` output cells on all
4 ranks and both columns (dtype-erased S3 real semantics; no floating-point claim). -/
theorem ring_gemm_reduce_scatter {K : Nat} (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, K]))
    (B : RankTensor 4 (TileIndex [K, 2]))
    (init : DistState)
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    {sched final}
    (run : Run (launch w (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)))
      ((launch w (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit))).initial init)
      sched final)
    (done_ : Complete final) :
    (∀ (r : Fin 4) (q : Bool),
      final.mem.cell (outAddr r q) =
        .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r (⟨0, by decide⟩, colFin q, PUnit.unit))) ∧
      final.mem.cell (outAddr r q) =
        .of .bf16 (some (∑ p : Fin 4, ∑ k : Fin K,
          A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
            B p (k, colFin q, PUnit.unit)))) ∧
    (∀ p, ¬ WrittenByRing p → final.mem.cell p = init.cell p) := by
  obtain ⟨hOut, hFrame⟩ := ring_post hClr hEnv run done_
  refine ⟨fun r q => ?_, hFrame⟩
  have h1 := hOut r q
  have hEqRS : (ringOrder r).eval (fun p => gemm (A p) (B p) (finProdFinEquiv (r, ⟨0, by decide⟩), colFin q, PUnit.unit)) =
      gemmReduceScatter (fun r' _ => ringOrder r') A B r (⟨0, by decide⟩, colFin q, PUnit.unit) := rfl
  rw [hEqRS] at h1
  refine ⟨h1, h1.trans ?_⟩
  rw [gemmReduceScatter_eq_sum_of_covers _ A B r ⟨0, by decide⟩ (colFin q) (ringOrder_covers r)]

/-! ## Deadlock freedom from every reachable prefix (`CanCompleteFromEveryPrefix`) -/

private theorem ringPC_inj {r : Fin 4} {a b : Fin 22} (h : ringPC r a = ringPC r b) : a = b := by
  fin_cases a <;> fin_cases b <;>
    first
    | rfl
    | (simp [ringPC, waitInEmit, waitRedEmit, putEmit] at h;
       try (have hfn := congrFun h.2 []; simp at hfn))

private theorem prodPC_inj {r s : Fin 4} {q : Bool} {a b : Fin 6}
    (h : prodPC r s q a = prodPC r s q b) : a = b := by
  fin_cases a <;> fin_cases b <;>
    first
    | rfl
    | simp [prodPC, prodRmwEmit, prodSetEmit] at h

private theorem run_append {P} {l : Launch P} {c1 c2 c3 : Config P} {s1 s2 : Schedule}
    (r1 : Run l c1 s1 c2) (r2 : Run l c2 s2 c3) : Run l c1 (s1 ++ s2) c3 := by
  induction r1 with
  | nil => exact r2
  | cons stp _ ih => exact .cons stp (ih r2)

/-- Retire a single producer `prod r s q` from any reachable state (never blocks!). -/
private theorem retire_prod {w vals init st c} (inv : InvAt w vals init st c)
    (r s : Fin 4) (q : Bool) :
    ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
      (st'.stP r s q).val = 5 ∧
      (∀ r' s' q', (st.stP r' s' q').val ≤ (st'.stP r' s' q').val) ∧
      (∀ r', st'.stR r' = st.stR r') ∧ (∀ r' h', st'.xfer r' h' = st.xfer r' h') := by
  -- Induction on remaining producer steps `5 - (st.stP r s q).val`
  suffices ∀ (fuel : Nat) {st c}, InvAt w vals init st c → 5 - (st.stP r s q).val ≤ fuel →
      ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
        (st'.stP r s q).val = 5 ∧
        (∀ r' s' q', (st.stP r' s' q').val ≤ (st'.stP r' s' q').val) ∧
        (∀ r', st'.stR r' = st.stR r') ∧ (∀ r' h', st'.xfer r' h' = st.xfer r' h') by
    exact this 5 inv (by omega)
  intro fuel
  induction fuel with
  | zero =>
    intro st c inv hle
    have h5 : (st.stP r s q).val = 5 := by have := (st.stP r s q).isLt; omega
    exact ⟨[], c, st, .nil _, inv, h5, fun _ _ _ => le_refl _, fun _ => rfl, fun _ _ => rfl⟩
  | succ fuel ih =>
    intro st c inv hle
    by_cases h5 : (st.stP r s q).val = 5
    · exact ⟨[], c, st, .nil _, inv, h5, fun _ _ _ => le_refl _, fun _ => rfl, fun _ _ => rfl⟩
    · have hpc := inv.pcProd r s q
      -- Construct one step of `prod r s q`
      have hstep : ∃ c1, step (launch w vals) c (.agent (prod r s q)) c1 := by
        generalize hp0 : st.stP r s q = p0 at hpc h5
        fin_cases p0 <;> dsimp at hp0 h5
        · obtain ⟨σ', hrun, hreads, hwrites, _, _, _⟩ := prodStoreSeg_run r s q (vals r s q) c.mem
          refine ⟨_, step.segment hpc (by rw [launch_prog_prod]; rfl) rfl ?_ hrun⟩
          intro p hpMem; rw [hreads, hwrites, Set.empty_union] at hpMem; cases hpMem
          exact ⟨accessibleAt_local _ _ rfl, not_inFlight_nonRed inv (fun _ _ _ h => inAddr_ne_redAddr _ _ _ _ _ _ h)⟩
        · exact fire_singleton_step hpc rfl
            (fun _ _ _ hm => by simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl)
            (fun _ _ _ hm => by simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
                                exact not_inFlight_nonRed inv (fun _ _ _ h => redAddr_ne_cntAddr _ _ _ _ _ h.symm))
            (by simp [PendingFence, prodRmwEmit])
            (Fire.update (prod r s q) (cntAddr r s) (.atomic .gpu .acqRel) addOne)
        · exact step_idle_segment hpc (by rw [launch_prog_prod]; rfl)
        · exact fire_singleton_step hpc rfl
            (fun _ _ _ hm => by simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl)
            (fun _ _ _ hm => by simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
                                exact not_inFlight_nonRed inv (fun _ _ _ h => redAddr_ne_inFlagAddr _ _ _ _ _ h.symm))
            (by simp [PendingFence, prodSetEmit])
            (Fire.bump (prod r s q) ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩ 0 (fun h => by cases h))
        · exact step_idle_segment hpc (by rw [launch_prog_prod]; rfl)
        · exact absurd rfl h5
      obtain ⟨c1, stp⟩ := hstep
      obtain ⟨st1, inv1⟩ := inv_step inv stp
      -- Show `st1.stP r s q` strictly increased, other producers unchanged, rings & xfers unchanged
      have hprogress : (st.stP r s q).val < (st1.stP r s q).val ∧
          (∀ r' s' q', (st.stP r' s' q').val ≤ (st1.stP r' s' q').val) ∧
          (∀ r', st1.stR r' = st.stR r') ∧ (∀ r' h', st1.xfer r' h' = st.xfer r' h') := by
        -- Read off from `c1.pc` and `c1.pending` via `inv1`!
        have hpcSameRing : ∀ r', c1.pc (ring r') = c.pc (ring r') := by
          intro r'; cases stp <;> simp [Function.update_of_ne (prod_ne_ring r s r' q).symm]
        have hstREq : ∀ r', st1.stR r' = st.stR r' := fun r' =>
          ringPC_inj ((inv1.pcRing r').symm.trans ((hpcSameRing r').trans (inv.pcRing r')))
        have hpendSame : c1.pending = c.pending := by
          cases stp with
          | segment _ _ _ _ _ => rfl
          | @fire _ _ rest _ _ _ atPC _ events =>
            have hrest : rest = ([] : List Emission) := by
              have hpc0 := inv.pcProd r s q
              rw [atPC] at hpc0
              generalize hp0 : st.stP r s q = p0 at hpc0
              fin_cases p0 <;> simp [prodPC] at hpc0
              · exact hpc0.2.1
              · exact hpc0.2.1
            subst hrest
            cases events with
            | cons _ _ _ hfire tail =>
              cases tail
              cases hfire with
              | load _ _ _ => rfl
              | store _ _ _ _ => rfl
              | discardAdd _ _ _ _ => rfl
              | update _ _ _ _ => rfl
              | bump _ _ _ _ => rfl
              | wait _ _ _ _ _ _ _ _ => rfl
              | fence _ _ => rfl
              | initiate _ _ _ =>
                have hpc0 := inv.pcProd r s q; rw [atPC] at hpc0
                generalize hp0 : st.stP r s q = p0 at hpc0
                fin_cases p0 <;> simp [prodPC, prodRmwEmit, prodSetEmit] at hpc0
        have hxfEq : ∀ r' h', st1.xfer r' h' = st.xfer r' h' := by
          intro r' h'
          cases hxf0 : st.xfer r' h' with
          | notStarted =>
            have hlt0 := (inv.xferNotStarted r' h').mpr hxf0
            rw [← hstREq r'] at hlt0
            exact (inv1.xferNotStarted r' h').mp hlt0
          | inFlight sI =>
            have hmem : (⟨ring r', ringTransfer r' h', sI, none⟩ : Outstanding) ∈ c1.pending := by
              rw [hpendSame]; exact (inv.pendingMem _).mpr ⟨r', h', sI, hxf0, rfl⟩
            obtain ⟨r2, h2, sI2, hxf1, heq⟩ := (inv1.pendingMem _).mp hmem
            have hr2 := ring_inj (congrArg Outstanding.owner heq)
            subst hr2
            have hh2 := (ringTransfer_inj' (congrArg Outstanding.transfer heq)).2
            subst hh2
            have hsI2 : sI2 = sI := (congrArg Outstanding.start heq).symm
            subst hsI2
            exact hxf1
          | delivered sI dI =>
            obtain ⟨hd, _, _⟩ := inv.histXferDeliv r' h' sI dI hxf0
            obtain ⟨extra, hEq⟩ := step_history_prefix stp
            have hd1 : c1.history[dI]? = some (.delivered (ring r') (ringTransfer r' h') sI) := by
              rw [hEq, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd
            exact inv1.uniqDeliv dI sI r' h' hd1
        have hpcOtherProd : ∀ r' s' q', ¬ (r' = r ∧ s' = s ∧ q' = q) → st1.stP r' s' q' = st.stP r' s' q' := by
          intro r' s' q' hne
          have hneA : prod r' s' q' ≠ prod r s q := fun h => hne (prod_inj h)
          have hpc1 : c1.pc (prod r' s' q') = c.pc (prod r' s' q') := by
            cases stp <;> simp [Function.update_of_ne hneA]
          exact prodPC_inj ((inv1.pcProd r' s' q').symm.trans (hpc1.trans (inv.pcProd r' s' q')))
        have hselfInc : (st.stP r s q).val < (st1.stP r s q).val := by
          have hpc1 := inv1.pcProd r s q
          cases stp with
          | segment atPC _ _ _ _ =>
            dsimp only at hpc1
            rw [Function.update_self, launch_prog_prod] at hpc1
            rw [atPC] at hpc
            generalize hp0 : st.stP r s q = p0 at hpc h5
            fin_cases p0 <;> dsimp at hp0 h5 <;> simp [prodPC] at hpc
            · subst hpc; have h1 := prodPC_inj (hpc1.symm.trans rfl : prodPC r s q (st1.stP r s q) = prodPC r s q ⟨1, by decide⟩); rw [h1]; decide
            · subst hpc; have h1 := prodPC_inj (hpc1.symm.trans rfl : prodPC r s q (st1.stP r s q) = prodPC r s q ⟨3, by decide⟩); rw [h1]; decide
            · subst hpc; have h1 := prodPC_inj (hpc1.symm.trans rfl : prodPC r s q (st1.stP r s q) = prodPC r s q ⟨5, by decide⟩); rw [h1]; decide
          | fire atPC _ _ =>
            dsimp only at hpc1
            rw [Function.update_self] at hpc1
            rw [atPC] at hpc
            generalize hp0 : st.stP r s q = p0 at hpc h5
            fin_cases p0 <;> dsimp at hp0 h5 <;> simp [prodPC] at hpc
            · obtain ⟨_, _, rfl⟩ := hpc
              simp only [prodAfterRmw] at hpc1
              split at hpc1
              · have h1 := prodPC_inj (hpc1.symm.trans rfl : prodPC r s q (st1.stP r s q) = prodPC r s q ⟨2, by decide⟩); rw [h1]; decide
              · have h1 := prodPC_inj (hpc1.symm.trans rfl : prodPC r s q (st1.stP r s q) = prodPC r s q ⟨4, by decide⟩); rw [h1]; decide
            · obtain ⟨_, _, rfl⟩ := hpc
              have h1 := prodPC_inj (hpc1.symm.trans rfl : prodPC r s q (st1.stP r s q) = prodPC r s q ⟨4, by decide⟩); rw [h1]; decide
        refine ⟨hselfInc, fun r' s' q' => ?_, hstREq, hxfEq⟩
        by_cases hm : r' = r ∧ s' = s ∧ q' = q
        · obtain ⟨rfl, rfl, rfl⟩ := hm; exact Nat.le_of_lt hselfInc
        · rw [hpcOtherProd r' s' q' hm]
      obtain ⟨rest, c', st', hrun, inv', h5', hmono, hR', hxf'⟩ := ih inv1 (by omega)
      exact ⟨.agent (prod r s q) :: rest, c', st', .cons stp hrun, inv', h5',
        fun r' s' q' => Nat.le_trans (hprogress.2.1 r' s' q') (hmono r' s' q'),
        fun r' => (hR' r').trans (hprogress.2.2.1 r'),
        fun r' h' => (hxf' r' h').trans (hprogress.2.2.2 r' h')⟩

/-- Advance all 32 producers to phase 5 (`done`). -/
private theorem retire_all_prods {w vals init st c} (inv : InvAt w vals init st c) :
    ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
      (∀ r s q, (st'.stP r s q).val = 5) ∧
      (∀ r s, pubDone st' r s) := by
  -- Retire all 32 `(r, s, q)` in list order
  let allProds : List (Fin 4 × Fin 4 × Bool) :=
    (List.finRange 4).flatMap fun r => (List.finRange 4).flatMap fun s => [(r, s, Bool.false), (r, s, Bool.true)]
  have go : ∀ (xs : List (Fin 4 × Fin 4 × Bool)) {st c}, InvAt w vals init st c →
      ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
        (∀ t ∈ xs, (st'.stP t.1 t.2.1 t.2.2).val = 5) ∧
        (∀ r s q, (st.stP r s q).val ≤ (st'.stP r s q).val) := by
    intro xs
    induction xs with
    | nil => intro st c inv; exact ⟨[], c, st, .nil _, inv, (fun _ h => by cases h), fun _ _ _ => le_refl _⟩
    | cons t rest ih =>
      intro st c inv
      obtain ⟨s1, c1, st1, r1, inv1, h5, hm1, _, _⟩ := retire_prod inv t.1 t.2.1 t.2.2
      obtain ⟨s2, c2, st2, r2, inv2, hrest, hm2⟩ := ih inv1
      refine ⟨s1 ++ s2, c2, st2, run_append r1 r2, inv2, fun x hx => ?_,
        fun r s q => Nat.le_trans (hm1 r s q) (hm2 r s q)⟩
      rcases List.mem_cons.mp hx with rfl | hmem
      · have hle := hm2 x.1 x.2.1 x.2.2; have hlt := (st2.stP x.1 x.2.1 x.2.2).isLt; omega
      · exact hrest x hmem
  obtain ⟨rest, c', st', hrun, inv', hall, _⟩ := go allProds inv
  have h5all : ∀ r s q, (st'.stP r s q).val = 5 := by
    intro r s q
    apply hall (r, s, q)
    simp only [allProds, List.mem_flatMap, List.mem_finRange, true_and, List.mem_cons, List.not_mem_nil, or_false]
    exact ⟨r, s, by cases q <;> simp⟩
  have hpubAll : ∀ r s, pubDone st' r s := by
    intro r s
    cases hw : st'.winner r s with
    | some q => exact ⟨q, hw, by rw [h5all]; decide⟩
    | none =>
      rcases inv'.winnerNone r s hw Bool.false with h0 | h1 | ⟨_, hle⟩
      · rw [h5all] at h0; omega
      · rw [h5all] at h1; omega
      · rw [h5all] at hle; omega
  exact ⟨rest, c', st', hrun, inv', h5all, hpubAll⟩

/-- Deliver transfer `(r, h)` if it is currently `inFlight`. -/
private theorem deliver_if_inFlight {w vals init st c} (inv : InvAt w vals init st c)
    (r : Fin 4) (h : Fin 3) (hstarted : putDonePh h ≤ (st.stR r).val) :
    ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
      (∃ sI dI, st'.xfer r h = .delivered sI dI) ∧
      (∀ r' s' q', st'.stP r' s' q' = st.stP r' s' q') ∧
      (∀ r' s', pubDone st' r' s' ↔ pubDone st r' s') ∧
      (∀ r', st'.stR r' = st.stR r') ∧
      (∀ r' h' sI dI, st.xfer r' h' = .delivered sI dI → st'.xfer r' h' = .delivered sI dI) := by
  cases hxf : st.xfer r h with
  | notStarted =>
    have hlt := (inv.xferNotStarted r h).mpr hxf; omega
  | delivered sI dI =>
    exact ⟨[], c, st, .nil _, inv, ⟨sI, dI, hxf⟩, fun _ _ _ => rfl, fun _ _ => Iff.rfl,
      fun _ => rfl, fun _ _ _ _ hd => hd⟩
  | inFlight sIdx =>
    have hmem : (⟨ring r, ringTransfer r h, sIdx, none⟩ : Outstanding) ∈ c.pending :=
      (inv.pendingMem _).mpr ⟨r, h, sIdx, hxf, rfl⟩
    obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hmem
    have hstp : step (launch w vals) c (.delivery sIdx) _ :=
      step.deliver (old := 0) hsplit rfl (fun hop => by cases hop)
        (fun prior _ hfb => by
          have hnbi := hfb.2.1; simp [ringTransfer] at hnbi)
        (fun p hp => by
          simp only [Counter.word.injEq] at hp; subst hp
          simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false]
          rintro (h1 | h1) <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm)
        (complete_ringTransfer_accessible r h)
        (fun ak p m hm other hother hpDst => by
          have hotherMem : other ∈ c.pending := by
            rw [hsplit]; rcases List.mem_append.mp hother with h1 | h2
            · exact List.mem_append_left _ h1
            · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
          obtain ⟨r2, h2, sI2, hxf2, rfl⟩ := (inv.pendingMem other).mp hotherMem
          have hnePair : ¬ (r2 = r ∧ h2 = h) := by
            rintro ⟨rfl, rfl⟩
            rw [hxf] at hxf2; cases hxf2
            have hnd := inv.pendingNodup; rw [hsplit] at hnd
            have h1 := List.nodup_append.mp hnd; have h2 := List.nodup_cons.mp h1.2.1
            rcases List.mem_append.mp hother with hpre | hpost
            · exact h1.2.2 _ hpre _ List.mem_cons_self rfl
            · exact h2.1 hpost
          simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
          rcases mem_complete_ringTransfer_accesses' hm with
              ⟨_, _, rfl | rfl⟩ | ⟨_, _, ⟨_, rfl | rfl⟩ | ⟨hne0, rfl | rfl⟩⟩ | ⟨_, _, rfl⟩
          · rcases hpDst with h1 | h2
            · obtain ⟨hr, hs, _⟩ := redAddr_inj h1
              have hrEq : r2 = r := by rw [← fromRank_toRank r2, ← fromRank_toRank r, hr.symm]
              subst hrEq
              have hst := congrArg (stageOf r2) hs; rw [stageOf_segOf, stageOf_segOf] at hst
              exact hnePair ⟨rfl, Fin.ext (by simpa using (congrArg Fin.val hst).symm)⟩
            · exact absurd (redAddr_inj h2).2.2 (by decide)
          · rcases hpDst with h1 | h2
            · exact absurd (redAddr_inj h1).2.2 (by decide)
            · obtain ⟨hr, hs, _⟩ := redAddr_inj h2
              have hrEq : r2 = r := by rw [← fromRank_toRank r2, ← fromRank_toRank r, hr.symm]
              subst hrEq
              have hst := congrArg (stageOf r2) hs; rw [stageOf_segOf, stageOf_segOf] at hst
              exact hnePair ⟨rfl, Fin.ext (by simpa using (congrArg Fin.val hst).symm)⟩
          · rcases hpDst with h1 | h1 <;> exact inAddr_ne_redAddr _ _ _ _ _ _ h1
          · rcases hpDst with h1 | h1 <;> exact inAddr_ne_redAddr _ _ _ _ _ _ h1
          · -- `src = redAddr r (segOf r h)` for `h ≥ 1`: incoming transfer already delivered!
            have hmatch : toRank r2 = r ∧ segOf r2 ⟨h2.val, by omega⟩ = segOf r ⟨h.val, by omega⟩ := by
              rcases hpDst with h1 | h1 <;> exact ⟨(redAddr_inj h1).1.symm, (redAddr_inj h1).2.1.symm⟩
            have hr2 : r2 = fromRank r := by rw [← fromRank_toRank r2, hmatch.1]
            subst hr2
            have hwr : waitRedDonePh ⟨h.val - 1, by omega⟩ ≤ (st.stR r).val := by
              fin_cases h <;> simp [putDonePh, waitRedDonePh] at hne0 hstarted ⊢ <;> omega
            obtain ⟨_, _, hdelIn⟩ := inv.ringWaitRed r ⟨h.val - 1, by omega⟩ hwr
            have hh2 : h2 = ⟨h.val - 1, by omega⟩ := by
              have hs1 : segOf (fromRank r) ⟨h2.val, by omega⟩ = segOf (fromRank r) ⟨h.val - 1, by omega⟩ := by
                rw [hmatch.2, segOf_fromRank r ⟨h.val - 1, by omega⟩]; congr 1; exact Fin.ext (by dsimp; omega)
              have hst := congrArg (stageOf (fromRank r)) hs1; rw [stageOf_segOf, stageOf_segOf] at hst
              exact Fin.ext (by simpa using congrArg Fin.val hst)
            rw [hh2] at hxf2; rw [hdelIn] at hxf2; cases hxf2
          · have hmatch : toRank r2 = r ∧ segOf r2 ⟨h2.val, by omega⟩ = segOf r ⟨h.val, by omega⟩ := by
              rcases hpDst with h1 | h1 <;> exact ⟨(redAddr_inj h1).1.symm, (redAddr_inj h1).2.1.symm⟩
            have hr2 : r2 = fromRank r := by rw [← fromRank_toRank r2, hmatch.1]
            subst hr2
            have hwr : waitRedDonePh ⟨h.val - 1, by omega⟩ ≤ (st.stR r).val := by
              fin_cases h <;> simp [putDonePh, waitRedDonePh] at hne0 hstarted ⊢ <;> omega
            obtain ⟨_, _, hdelIn⟩ := inv.ringWaitRed r ⟨h.val - 1, by omega⟩ hwr
            have hh2 : h2 = ⟨h.val - 1, by omega⟩ := by
              have hs1 : segOf (fromRank r) ⟨h2.val, by omega⟩ = segOf (fromRank r) ⟨h.val - 1, by omega⟩ := by
                rw [hmatch.2, segOf_fromRank r ⟨h.val - 1, by omega⟩]; congr 1; exact Fin.ext (by dsimp; omega)
              have hst := congrArg (stageOf (fromRank r)) hs1; rw [stageOf_segOf, stageOf_segOf] at hst
              exact Fin.ext (by simpa using congrArg Fin.val hst)
            rw [hh2] at hxf2; rw [hdelIn] at hxf2; cases hxf2
          · rcases hpDst with h1 | h1 <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm)
    obtain ⟨st1, inv1⟩ := inv_step inv hstp
    have hdel1 : st1.xfer r h = .delivered sIdx c.history.length :=
      inv1.uniqDeliv c.history.length sIdx r h (by simp)
    have hstPEq : ∀ r' s' q', st1.stP r' s' q' = st.stP r' s' q' := fun r' s' q' =>
      prodPC_inj ((inv1.pcProd r' s' q').symm.trans (inv.pcProd r' s' q'))
    have hstREq : ∀ r', st1.stR r' = st.stR r' := fun r' =>
      ringPC_inj ((inv1.pcRing r').symm.trans (inv.pcRing r'))
    have hpubEq : ∀ r' s', pubDone st1 r' s' ↔ pubDone st r' s' := by
      intro r' s'; constructor
      · intro hp; obtain ⟨q, j, hj, _⟩ := inv1.histPubSet r' s' hp
        rcases getElem?_append_singleton hj with ⟨_, hj0⟩ | ⟨_, heq⟩
        · obtain ⟨hw, h4⟩ := inv.uniqPubSet j r' s' q hj0; exact ⟨q, hw, h4⟩
        · cases heq
      · intro hp; obtain ⟨q, j, hj, _⟩ := inv.histPubSet r' s' hp
        have hj1 : (c.history ++ [.delivered (ring r) (ringTransfer r h) sIdx])[j]? =
            some (.issued (prod r' s' q) (prodSetEmit r' s' q)) := by
          rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj
        obtain ⟨hw, h4⟩ := inv1.uniqPubSet j r' s' q hj1; exact ⟨q, hw, h4⟩
    have hdelMono : ∀ r' h' sI dI, st.xfer r' h' = .delivered sI dI → st1.xfer r' h' = .delivered sI dI := by
      intro r' h' sI dI hd0
      obtain ⟨hdGet, _, _⟩ := inv.histXferDeliv r' h' sI dI hd0
      have hd1 : (c.history ++ [.delivered (ring r) (ringTransfer r h) sIdx])[dI]? =
          some (.delivered (ring r') (ringTransfer r' h') sI) := by
        rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hdGet).1]; exact hdGet
      exact inv1.uniqDeliv dI sI r' h' hd1
    exact ⟨[.delivery sIdx], _, st1, .cons hstp (.nil _), inv1, ⟨sIdx, c.history.length, hdel1⟩,
      hstPEq, hpubEq, hstREq, hdelMono⟩

/-- Advance `ring r` up to target phase `tgt` whenever all `pubDone` hold and
every incoming delivery needed before `tgt` is already `.delivered`. -/
private theorem advance_ring {w vals init st c} (inv : InvAt w vals init st c)
    (r : Fin 4) (tgt : Nat) (htgt : tgt ≤ 21)
    (hpub : ∀ r' s', pubDone st r' s')
    (hdelNeed : ∀ k : Fin 3, waitRedDonePh k ≤ tgt → ∃ sI dI, st.xfer (fromRank r) k = .delivered sI dI) :
    ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
      tgt ≤ (st'.stR r).val ∧
      (∀ r' s' q', st'.stP r' s' q' = st.stP r' s' q') ∧
      (∀ r' s', pubDone st' r' s') ∧
      (∀ r', (st.stR r').val ≤ (st'.stR r').val) ∧
      (∀ r' h' sI dI, st.xfer r' h' = .delivered sI dI → st'.xfer r' h' = .delivered sI dI) := by
  suffices ∀ (fuel : Nat) {st c}, InvAt w vals init st c → tgt - (st.stR r).val ≤ fuel →
      (∀ r' s', pubDone st r' s') →
      (∀ k : Fin 3, waitRedDonePh k ≤ tgt → ∃ sI dI, st.xfer (fromRank r) k = .delivered sI dI) →
      ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
        tgt ≤ (st'.stR r).val ∧
        (∀ r' s' q', st'.stP r' s' q' = st.stP r' s' q') ∧
        (∀ r' s', pubDone st' r' s') ∧
        (∀ r', (st.stR r').val ≤ (st'.stR r').val) ∧
        (∀ r' h' sI dI, st.xfer r' h' = .delivered sI dI → st'.xfer r' h' = .delivered sI dI) by
    exact this 21 inv (by omega) hpub hdelNeed
  intro fuel
  induction fuel with
  | zero =>
    intro st c inv hle hpub _
    exact ⟨[], c, st, .nil _, inv, by omega, fun _ _ _ => rfl, hpub, fun _ => le_refl _, fun _ _ _ _ h => h⟩
  | succ fuel ih =>
    intro st c inv hle hpub hdelNeed
    by_cases hdone : tgt ≤ (st.stR r).val
    · exact ⟨[], c, st, .nil _, inv, hdone, fun _ _ _ => rfl, hpub, fun _ => le_refl _, fun _ _ _ _ h => h⟩
    · have hltTgt : (st.stR r).val < tgt := Nat.lt_of_not_ge hdone
      have hpc := inv.pcRing r
      have hstep : ∃ c1, step (launch w vals) c (.agent (ring r)) c1 := by
        have hWI : ∀ (k : Fin 4) (kCont : List (Option MemCell) → PC),
            c.pc (ring r) = some (.waiting (waitInEmit r (segOf r k)) [] kCont) →
            ∃ c1, step (launch w vals) c (.agent (ring r)) c1 := by
          intro k kCont hpcW
          have hfl := inv.inFlagCell r (segOf r k)
          rw [inFlagVal_eq_one_iff.mpr (hpub r (segOf r k))] at hfl
          exact fire_singleton_step hpcW rfl
            (fun _ _ _ hm => by simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl)
            (fun _ _ _ hm => by simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
                                exact not_inFlight_nonRed inv (fun _ _ _ h => redAddr_ne_inFlagAddr _ _ _ _ _ h.symm))
            (by simp [PendingFence, waitInEmit])
            (Fire.wait (ring r) (.word (inFlagAddr r (segOf r k))) .eq 1 (.atomic .gpu .acquire) 1
              (by rw [Machine.count?, hfl]; rfl) (by simp [Cmp.holds]))
        have hWR : ∀ (k : Fin 3) (kCont : List (Option MemCell) → PC),
            waitRedDonePh k ≤ tgt →
            c.pc (ring r) = some (.waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] kCont) →
            ∃ c1, step (launch w vals) c (.agent (ring r)) c1 := by
          intro k kCont hneed hpcW
          obtain ⟨sI, dI, hdel⟩ := hdelNeed k hneed
          have hrf := inv.redFlagCell r k; rw [hdel] at hrf
          exact fire_singleton_step hpcW rfl
            (fun _ _ _ hm => by simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl)
            (fun _ _ _ hm => by simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
                                exact not_inFlight_nonRed inv (fun _ _ _ h => redAddr_ne_redFlagAddr _ _ _ _ _ h.symm))
            (by simp [PendingFence, waitRedEmit])
            (Fire.wait (ring r) (.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) .eq 1 (.shmem .acquire) 1
              (by rw [Machine.count?, hrf]; rfl) (by simp [Cmp.holds]))
        have hPut : ∀ (h : Fin 3) (kCont : List (Option MemCell) → PC),
            c.pc (ring r) = some (.waiting (putEmit r h) [] kCont) →
            ∃ c1, step (launch w vals) c (.agent (ring r)) c1 := fun h kCont hpcW =>
          fire_singleton_step hpcW rfl
            (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
            (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
            (by simp [PendingFence, putEmit])
            (Fire.initiate (ring r) (ringTransfer r h) (ringTransfer_len r h))
        generalize hp0 : st.stR r = p0 at hpc hltTgt
        fin_cases p0 <;> dsimp at hp0 hltTgt
        · exact step_idle_segment hpc (by rw [launch_prog_ring]; rfl)
        · exact hWI ⟨0, by decide⟩ _ hpc
        · exact step_idle_segment hpc (by rw [launch_prog_ring]; rfl)
        · exact hPut ⟨0, by decide⟩ _ hpc
        · exact step_idle_segment hpc (by rw [launch_prog_ring]; rfl)
        · exact hWI ⟨1, by decide⟩ _ hpc
        · exact step_idle_segment hpc (by rw [launch_prog_ring]; rfl)
        · exact hWR ⟨0, by decide⟩ _ (by simp [waitRedDonePh]; omega) hpc
        · exact step_ring_k21 inv hpc (by rw [hp0]; rfl)
        · exact hPut ⟨1, by decide⟩ _ hpc
        · exact step_idle_segment hpc (by rw [launch_prog_ring]; rfl)
        · exact hWI ⟨2, by decide⟩ _ hpc
        · exact step_idle_segment hpc (by rw [launch_prog_ring]; rfl)
        · exact hWR ⟨1, by decide⟩ _ (by simp [waitRedDonePh]; omega) hpc
        · exact step_ring_k21 inv hpc (by rw [hp0]; rfl)
        · exact hPut ⟨2, by decide⟩ _ hpc
        · exact step_idle_segment hpc (by rw [launch_prog_ring]; rfl)
        · exact hWI ⟨3, by decide⟩ _ hpc
        · exact step_idle_segment hpc (by rw [launch_prog_ring]; rfl)
        · exact hWR ⟨2, by decide⟩ _ (by simp [waitRedDonePh]; omega) hpc
        · exact step_ring_k21 inv hpc (by rw [hp0]; rfl)
        · omega
      obtain ⟨c1, stp⟩ := hstep
      obtain ⟨st1, inv1⟩ := inv_step inv stp
      have hstPEq : ∀ r' s' q', st1.stP r' s' q' = st.stP r' s' q' := by
        intro r' s' q'
        have hpc1 : c1.pc (prod r' s' q') = c.pc (prod r' s' q') := by
          cases stp <;> simp [Function.update_of_ne (prod_ne_ring r' s' r q')]
        exact prodPC_inj ((inv1.pcProd r' s' q').symm.trans (hpc1.trans (inv.pcProd r' s' q')))
      have hpub1 : ∀ r' s', pubDone st1 r' s' := by
        intro r' s'
        obtain ⟨q, j, hj, _⟩ := inv.histPubSet r' s' (hpub r' s')
        obtain ⟨extra, hEq⟩ := step_history_prefix stp
        have hj1 : c1.history[j]? = some (.issued (prod r' s' q) (prodSetEmit r' s' q)) := by
          rw [hEq, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj
        obtain ⟨hw, h4⟩ := inv1.uniqPubSet j r' s' q hj1; exact ⟨q, hw, h4⟩
      have hdelMono : ∀ r' h' sI dI, st.xfer r' h' = .delivered sI dI → st1.xfer r' h' = .delivered sI dI := by
        intro r' h' sI dI hd0
        obtain ⟨hdGet, _, _⟩ := inv.histXferDeliv r' h' sI dI hd0
        obtain ⟨extra, hEq⟩ := step_history_prefix stp
        have hd1 : c1.history[dI]? = some (.delivered (ring r') (ringTransfer r' h') sI) := by
          rw [hEq, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hdGet).1]; exact hdGet
        exact inv1.uniqDeliv dI sI r' h' hd1
      have hotherR : ∀ r', r' ≠ r → st1.stR r' = st.stR r' := by
        intro r' hne
        have hpc1 : c1.pc (ring r') = c.pc (ring r') := by
          cases stp <;> simp [Function.update_of_ne (fun h => hne (ring_inj h))]
        exact ringPC_inj ((inv1.pcRing r').symm.trans (hpc1.trans (inv.pcRing r')))
      have hselfInc : (st1.stR r).val = (st.stR r).val + 1 := by
        have hpc1 := inv1.pcRing r
        cases stp with
        | segment atPC _ _ _ _ =>
          dsimp only at hpc1
          rw [Function.update_self, launch_prog_ring] at hpc1
          rw [atPC] at hpc
          generalize hp0 : st.stR r = p0 at hpc hltTgt
          fin_cases p0 <;> dsimp at hp0 hltTgt <;> simp [ringPC] at hpc
          all_goals
            subst hpc
            have hlt22 : (st.stR r).val + 1 < 22 := by omega
            have hnext : ringPC r (st1.stR r) = ringPC r ⟨(st.stR r).val + 1, hlt22⟩ := by
              rw [← hpc1]; revert hlt22; rw [hp0]; intro _; rfl
            have h1 := ringPC_inj hnext
            rw [h1]; dsimp; rw [hp0]; rfl
        | fire atPC _ _ =>
          dsimp only at hpc1
          rw [Function.update_self] at hpc1
          rw [atPC] at hpc
          generalize hp0 : st.stR r = p0 at hpc hltTgt
          fin_cases p0 <;> dsimp at hp0 hltTgt <;> simp [ringPC] at hpc
          all_goals
            obtain ⟨_, _, rfl⟩ := hpc
            have hlt22 : (st.stR r).val + 1 < 22 := by omega
            have hnext : ringPC r (st1.stR r) = ringPC r ⟨(st.stR r).val + 1, hlt22⟩ := by
              rw [← hpc1]; revert hlt22; rw [hp0]; intro _; rfl
            have h1 := ringPC_inj hnext
            rw [h1]; dsimp; rw [hp0]; rfl
      have hdelNeed1 : ∀ k : Fin 3, waitRedDonePh k ≤ tgt → ∃ sI dI, st1.xfer (fromRank r) k = .delivered sI dI := by
        intro k hk; obtain ⟨sI, dI, hd⟩ := hdelNeed k hk; exact ⟨sI, dI, hdelMono _ _ _ _ hd⟩
      obtain ⟨rest, c', st', hrun, inv', hge, hP', hpub', hR', hdel'⟩ := ih inv1 (by omega) hpub1 hdelNeed1
      refine ⟨.agent (ring r) :: rest, c', st', .cons stp hrun, inv', hge,
        fun r' s' q' => (hP' r' s' q').trans (hstPEq r' s' q'), hpub',
        fun r' => ?_, fun r' h' sI dI hd => hdel' r' h' sI dI (hdelMono r' h' sI dI hd)⟩
      by_cases hr' : r' = r
      · subst hr'; have := hR' r'; omega
      · rw [← hotherR r' hr']; exact hR' r'

/-- Helper: advance all 4 ring consumers to `tgt` and (optionally) deliver all 4 transfers at stage `h`. -/
private theorem advance_all_rings {w vals init st c} (inv : InvAt w vals init st c)
    (tgt : Nat) (htgt : tgt ≤ 21)
    (hpub : ∀ r s, pubDone st r s)
    (hdelNeed : ∀ (r : Fin 4) (k : Fin 3), waitRedDonePh k ≤ tgt → ∃ sI dI, st.xfer r k = .delivered sI dI) :
    ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
      (∀ r, tgt ≤ (st'.stR r).val) ∧
      (∀ r s q, st'.stP r s q = st.stP r s q) ∧
      (∀ r s, pubDone st' r s) ∧
      (∀ r h sI dI, st.xfer r h = .delivered sI dI → st'.xfer r h = .delivered sI dI) := by
  obtain ⟨s0, c0, st0, r0, inv0, hge0, hP0, hpub0, hR0, hd0⟩ :=
    advance_ring inv ⟨0, by decide⟩ tgt htgt hpub (fun k hk => hdelNeed _ k hk)
  obtain ⟨s1, c1, st1, r1, inv1, hge1, hP1, hpub1, hR1, hd1⟩ :=
    advance_ring inv0 ⟨1, by decide⟩ tgt htgt hpub0 (fun k hk => by obtain ⟨sI, dI, h⟩ := hdelNeed _ k hk; exact ⟨sI, dI, hd0 _ _ _ _ h⟩)
  obtain ⟨s2, c2, st2, r2, inv2, hge2, hP2, hpub2, hR2, hd2⟩ :=
    advance_ring inv1 ⟨2, by decide⟩ tgt htgt hpub1 (fun k hk => by obtain ⟨sI, dI, h⟩ := hdelNeed _ k hk; exact ⟨sI, dI, hd1 _ _ _ _ (hd0 _ _ _ _ h)⟩)
  obtain ⟨s3, c3, st3, r3, inv3, hge3, hP3, hpub3, hR3, hd3⟩ :=
    advance_ring inv2 ⟨3, by decide⟩ tgt htgt hpub2 (fun k hk => by obtain ⟨sI, dI, h⟩ := hdelNeed _ k hk; exact ⟨sI, dI, hd2 _ _ _ _ (hd1 _ _ _ _ (hd0 _ _ _ _ h))⟩)
  refine ⟨s0 ++ s1 ++ s2 ++ s3, c3, st3,
    run_append (run_append (run_append r0 r1) r2) r3, inv3, fun r => ?_,
    fun r s q => (hP3 r s q).trans ((hP2 r s q).trans ((hP1 r s q).trans (hP0 r s q))), hpub3,
    fun r h sI dI hd => hd3 _ _ _ _ (hd2 _ _ _ _ (hd1 _ _ _ _ (hd0 _ _ _ _ hd)))⟩
  fin_cases r
  · exact Nat.le_trans hge0 (Nat.le_trans (hR1 _) (Nat.le_trans (hR2 _) (hR3 _)))
  · exact Nat.le_trans hge1 (Nat.le_trans (hR2 _) (hR3 _))
  · exact Nat.le_trans hge2 (hR3 _)
  · exact hge3

private theorem deliver_all_stage {w vals init st c} (inv : InvAt w vals init st c)
    (h : Fin 3) (hstarted : ∀ r, putDonePh h ≤ (st.stR r).val) :
    ∃ rest c' st', Run (launch w vals) c rest c' ∧ InvAt w vals init st' c' ∧
      (∀ r, ∃ sI dI, st'.xfer r h = .delivered sI dI) ∧
      (∀ r s q, st'.stP r s q = st.stP r s q) ∧
      (∀ r s, pubDone st' r s ↔ pubDone st r s) ∧
      (∀ r, st'.stR r = st.stR r) ∧
      (∀ r h' sI dI, st.xfer r h' = .delivered sI dI → st'.xfer r h' = .delivered sI dI) := by
  obtain ⟨s0, c0, st0, r0, inv0, hd0, hP0, hpub0, hR0, hm0⟩ :=
    deliver_if_inFlight inv ⟨0, by decide⟩ h (hstarted _)
  obtain ⟨s1, c1, st1, r1, inv1, hd1, hP1, hpub1, hR1, hm1⟩ :=
    deliver_if_inFlight inv0 ⟨1, by decide⟩ h (by rw [hR0]; exact hstarted _)
  obtain ⟨s2, c2, st2, r2, inv2, hd2, hP2, hpub2, hR2, hm2⟩ :=
    deliver_if_inFlight inv1 ⟨2, by decide⟩ h (by rw [hR1, hR0]; exact hstarted _)
  obtain ⟨s3, c3, st3, r3, inv3, hd3, hP3, hpub3, hR3, hm3⟩ :=
    deliver_if_inFlight inv2 ⟨3, by decide⟩ h (by rw [hR2, hR1, hR0]; exact hstarted _)
  refine ⟨s0 ++ s1 ++ s2 ++ s3, c3, st3,
    run_append (run_append (run_append r0 r1) r2) r3, inv3, fun r => ?_,
    fun r s q => (hP3 r s q).trans ((hP2 r s q).trans ((hP1 r s q).trans (hP0 r s q))),
    fun r s => (hpub3 r s).trans ((hpub2 r s).trans ((hpub1 r s).trans (hpub0 r s))),
    fun r => (hR3 r).trans ((hR2 r).trans ((hR1 r).trans (hR0 r))),
    fun r h' sI dI hd => hm3 _ _ _ _ (hm2 _ _ _ _ (hm1 _ _ _ _ (hm0 _ _ _ _ hd)))⟩
  fin_cases r
  · obtain ⟨sI, dI, h0⟩ := hd0; exact ⟨sI, dI, hm3 _ _ _ _ (hm2 _ _ _ _ (hm1 _ _ _ _ h0))⟩
  · obtain ⟨sI, dI, h1⟩ := hd1; exact ⟨sI, dI, hm3 _ _ _ _ (hm2 _ _ _ _ h1)⟩
  · obtain ⟨sI, dI, h2⟩ := hd2; exact ⟨sI, dI, hm3 _ _ _ _ h2⟩
  · exact hd3

/-- Signed (K-T08.2, #165). Deadlock freedom of the 4-rank cyclic ring: every reachable finite prefix
of `launch w vals` can be extended to a `Complete` configuration. -/
theorem ring_can_complete_from_every_prefix {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    CanCompleteFromEveryPrefix (launch w vals) init := by
  intro sched f run
  obtain ⟨st0, inv0⟩ := run_inv hClr hEnv run
  -- Phase A: retire all 32 producers (so every `inFlagAddr = 1`)
  obtain ⟨sA, cA, stA, rA, invA, hPA5, hpubA⟩ := retire_all_prods inv0
  -- Phase B0: advance all 4 ring consumers to phase 4 (`put 0` issued), then deliver all 4 stage-0 puts
  obtain ⟨sB0, cB0, stB0, rB0, invB0, hR4, hPB0, hpubB0, _⟩ :=
    advance_all_rings invA 4 (by decide) hpubA (fun _ k hk => by fin_cases k <;> simp [waitRedDonePh] at hk)
  obtain ⟨sD0, cD0, stD0, rD0, invD0, hDel0, hPD0, hpubD0, hRD0, _⟩ :=
    deliver_all_stage invB0 ⟨0, by decide⟩ (fun r => by simp [putDonePh]; exact hR4 r)
  -- Phase B1: advance all 4 ring consumers to phase 10 (`put 1` issued), then deliver all 4 stage-1 puts
  obtain ⟨sB1, cB1, stB1, rB1, invB1, hR10, hPB1, hpubB1, hDel0B1⟩ :=
    advance_all_rings invD0 10 (by decide) (fun r s => (hpubD0 r s).mpr (hpubB0 r s))
      (fun r k hk => by
        fin_cases k
        · exact hDel0 r
        · simp [waitRedDonePh] at hk
        · simp [waitRedDonePh] at hk)
  obtain ⟨sD1, cD1, stD1, rD1, invD1, hDel1, hPD1, hpubD1, hRD1, hDel0D1⟩ :=
    deliver_all_stage invB1 ⟨1, by decide⟩ (fun r => by simp [putDonePh]; exact hR10 r)
  -- Phase B2: advance all 4 ring consumers to phase 16 (`put 2` issued), then deliver all 4 stage-2 puts
  obtain ⟨sB2, cB2, stB2, rB2, invB2, hR16, hPB2, hpubB2, hDel01B2⟩ :=
    advance_all_rings invD1 16 (by decide) (fun r s => (hpubD1 r s).mpr (hpubB1 r s))
      (fun r k hk => by
        fin_cases k
        · obtain ⟨sI, dI, h0⟩ := hDel0 r; exact ⟨sI, dI, hDel0D1 _ _ _ _ (hDel0B1 _ _ _ _ h0)⟩
        · exact hDel1 r
        · simp [waitRedDonePh] at hk)
  obtain ⟨sD2, cD2, stD2, rD2, invD2, hDel2, hPD2, hpubD2, hRD2, hDel01D2⟩ :=
    deliver_all_stage invB2 ⟨2, by decide⟩ (fun r => by simp [putDonePh]; exact hR16 r)
  -- Phase B3: advance all 4 ring consumers to phase 21 (`none`)
  obtain ⟨sB3, cB3, stB3, rB3, invB3, hR21, hPB3, _, hDelAll⟩ :=
    advance_all_rings invD2 21 (by decide) (fun r s => (hpubD2 r s).mpr (hpubB2 r s))
      (fun r k _ => by
        fin_cases k
        · obtain ⟨sI, dI, h0⟩ := hDel0 r
          exact ⟨sI, dI, hDel01D2 _ _ _ _ (hDel01B2 _ _ _ _ (hDel0D1 _ _ _ _ (hDel0B1 _ _ _ _ h0)))⟩
        · obtain ⟨sI, dI, h1⟩ := hDel1 r
          exact ⟨sI, dI, hDel01D2 _ _ _ _ (hDel01B2 _ _ _ _ h1)⟩
        · exact hDel2 r)
  refine ⟨sA ++ sB0 ++ sD0 ++ sB1 ++ sD1 ++ sB2 ++ sD2 ++ sB3, cB3,
    run_append (run_append (run_append (run_append (run_append (run_append (run_append rA rB0) rD0) rB1) rD1) rB2) rD2) rB3,
    ?_, ?_⟩
  · intro a
    cases hp : prodLookup a with
    | some u =>
      rcases u with ⟨r, s, q⟩
      have haEq := prodLookup_eq_some hp; subst haEq
      have h5 : (stB3.stP r s q).val = 5 := by
        rw [hPB3, hPD2, hPB2, hPD1, hPB1, hPD0, hPB0]; exact hPA5 r s q
      have hEq5 : stB3.stP r s q = ⟨5, by decide⟩ := Fin.ext h5
      rw [invB3.pcProd r s q, hEq5]; rfl
    | none =>
      cases hr : ringLookup a with
      | some r =>
        have haEq := ringLookup_eq_some hr; subst haEq
        have h21 : stB3.stR r = ⟨21, by decide⟩ := Fin.ext (by have := (stB3.stR r).isLt; have := hR21 r; dsimp; omega)
        rw [invB3.pcRing r, h21]; rfl
      | none =>
        exact invB3.pcOther a (fun r s q h => by subst h; rw [prodLookup_prod] at hp; cases hp)
          (fun r h => by subst h; rw [ringLookup_ring] at hr; cases hr)
  · intro o hoMem
    obtain ⟨r, h, sI, hinf, _⟩ := (invB3.pendingMem o).mp hoMem
    fin_cases h
    · obtain ⟨s0, d0, h0⟩ := hDel0 r
      have := hDelAll _ _ _ _ (hDel01D2 _ _ _ _ (hDel01B2 _ _ _ _ (hDel0D1 _ _ _ _ (hDel0B1 _ _ _ _ h0))))
      rw [this] at hinf; cases hinf
    · obtain ⟨s1, d1, h1⟩ := hDel1 r
      have := hDelAll _ _ _ _ (hDel01D2 _ _ _ _ (hDel01B2 _ _ _ _ h1))
      rw [this] at hinf; cases hinf
    · obtain ⟨s2, d2, h2⟩ := hDel2 r
      have := hDelAll _ _ _ _ h2
      rw [this] at hinf; cases hinf

/-! ## Top-level `ImplementsAll` and `Completes` judgments -/

/-- Signed (K-T08.2, #165); re-sign candidate (#1800, A24). Full `ImplementsAll` judgment for the
36-actor single-node `N = 4` repaired ring, carrying A24 (`t08_ring_wait_acquire`) as an explicit
premise (no proof step uses its content). -/
theorem ring_implements_all {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    ImplementsAll (launch w vals) init
      (fun f =>
        (∀ (r : Fin 4) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => vals p r q)))) ∧
        (∀ p, ¬ WrittenByRing p → f.mem.cell p = init.cell p) ∧
        (∀ (s r' : Fin 4) (q : Bool),
          ∃ (iProd iOut : Nat), iProd < iOut ∧
            f.history[iProd]? = some (.segment (prod r' s q) ∅ {inAddr r' s q}) ∧
            f.history[iOut]? = some (.segment (ring s)
              {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true}
              {outAddr s Bool.false, outAddr s Bool.true}) ∧
            ∀ p : Addr, HB (launch w vals) f.history p iProd iOut)) := by
  refine ⟨⟨sound_launch w vals, ring_drf hClr hEnv, fun _ _ run => ring_no_fault hClr hEnv run⟩,
    fun _ _ run done_ => ?_⟩
  obtain ⟨hOut, hFrame⟩ := ring_post hClr hEnv run done_
  exact ⟨hOut, hFrame, ring_hb hClr hEnv run done_⟩

/-- Signed (K-T08.2, #165); re-sign candidate (#1800, A24). Full `Completes` judgment (race-free
completion exists), carrying A24 (`t08_ring_wait_acquire`) as an explicit premise (no proof step
uses its content). -/
theorem ring_completes {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    Completes (launch w vals) init := by
  obtain ⟨sched, final, run, done_⟩ := ring_can_complete_from_every_prefix hClr hEnv [] _ (.nil _)
  exact ⟨sched, final, run, done_, ring_drf hClr hEnv sched final run⟩

/-! ## Negative stale-flag witness (why owner Q6 (a) cleared flags are necessary) -/

/-- Signed (K-T08.2, #165). Negative witness: if `inFlagAddr 0 (segOf 0 0)` starts stale at `1` instead of `0`,
`ring 0` fires `waitInEmit` and initiates & delivers its stage-0 NBI put BEFORE any
producer CTA steps, copying the stale pre-store sentinel into `redAddr 3 (segOf 0 0)`
(`toRank 0 = 3`, the predecessor rank in the ring). -/
theorem stale_inFlag_allows_early_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (sentinel0 sentinel1 : ℝ)
    (hStaleFlag : init.cell (inFlagAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1)
    (hSent0 : init.cell (inAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.false) = .of .bf16 (some sentinel0))
    (hSent1 : init.cell (inAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.true) = .of .bf16 (some sentinel1)) :
    ∃ sched final,
      Run (launch w vals) ((launch w vals).initial init) sched final ∧
      (∀ r s q, final.pc (prod r s q) = some (.ready .prodStore)) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.false) = .of .bf16 (some sentinel0) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.true) = .of .bf16 (some sentinel1) ∧
      final.mem.cell (redFlagAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1 := by
  let r0 : Fin 4 := ⟨0, by decide⟩
  let s0 : Fin 4 := segOf r0 ⟨0, by decide⟩
  let c0 := (launch w vals).initial init
  have hpc0 : c0.pc (ring r0) = some (.ready (.ringWaitIn ⟨0, by decide⟩)) := by
    simp [c0, Launch.initial, launch_start_ring]
  -- Step 1: idle segment `.ringWaitIn 0`
  let c1 : Config PC := { c0 with
    history := [.segment (ring r0) ∅ ∅]
    pc := Function.update c0.pc (ring r0) (some (.waiting (waitInEmit r0 s0) [] (fun _ => .ringPut0))) }
  have stp1 : step (launch w vals) c0 (.agent (ring r0)) c1 :=
    step.segment (l := launch w vals) hpc0 (by rw [launch_prog_ring]) rfl
      (fun _ hp => by rw [Set.mem_union] at hp; simp [ringProg, idleSeg] at hp) rfl
  -- Step 2: fire `waitInEmit r0 s0` on stale `1`!
  let c2 : Config PC := { c1 with
    history := c1.history ++ [.issued (ring r0) (waitInEmit r0 s0)]
    pc := Function.update c1.pc (ring r0) (some (.ready .ringPut0)) }
  have hnotInF0 : ∀ p, ¬ InFlight c1.trace p := by
    intro p ⟨t, hpos, _⟩; simp [c1, Machine.trace, Transfer.pending, Occurrence.event?] at hpos
  have hpc1 : c1.pc (ring r0) = some (.waiting (waitInEmit r0 s0) [] (fun _ => .ringPut0)) := by
    simp [c1]
  have stp2 : step (launch w vals) c1 (.agent (ring r0)) c2 :=
    step.fire (l := launch w vals) hpc1
      (fun x hx => by simp at hx; subst hx; exact actor_within_self _)
      (.cons (fun _ p _ hm => by simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local _ _ rfl)
        (fun _ p _ _ => hnotInF0 p)
        (by simp [PendingFence, waitInEmit])
        (Fire.wait (ring r0) (.word (inFlagAddr r0 s0)) .eq 1 (.atomic .gpu .acquire) 1
          (by change (init.cell (inFlagAddr r0 s0)).readAs .nat = some 1; rw [hStaleFlag]; rfl) (by simp [Cmp.holds]))
        (.nil _))
  -- Step 3: idle segment `.ringPut0`
  let c3 : Config PC := { c2 with
    history := c2.history ++ [.segment (ring r0) ∅ ∅]
    pc := Function.update c2.pc (ring r0) (some (.waiting (putEmit r0 ⟨0, by decide⟩) [] (fun _ => .ringWaitIn ⟨1, by decide⟩))) }
  have hpc2 : c2.pc (ring r0) = some (.ready .ringPut0) := by simp [c2]
  have stp3 : step (launch w vals) c2 (.agent (ring r0)) c3 :=
    step.segment (l := launch w vals) hpc2 (by rw [launch_prog_ring]) rfl
      (fun _ hp => by rw [Set.mem_union] at hp; simp [ringProg, idleSeg] at hp) rfl
  -- Step 4: fire `putEmit r0 0` (initiates NBI put)
  let o0 : Outstanding := ⟨ring r0, ringTransfer r0 ⟨0, by decide⟩, c3.history.length, none⟩
  let c4 : Config PC := { c3 with
    history := c3.history ++ [.issued (ring r0) (putEmit r0 ⟨0, by decide⟩)]
    pending := [o0]
    pc := Function.update c3.pc (ring r0) (some (.ready (.ringWaitIn ⟨1, by decide⟩))) }
  have hpc3 : c3.pc (ring r0) = some (.waiting (putEmit r0 ⟨0, by decide⟩) [] (fun _ => .ringWaitIn ⟨1, by decide⟩)) := by
    simp [c3]
  have stp4 : step (launch w vals) c3 (.agent (ring r0)) c4 :=
    step.fire (l := launch w vals) hpc3
      (fun x hx => by simp at hx; subst hx; exact actor_within_self _)
      (.cons (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
        (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
        (by simp [PendingFence, putEmit])
        (Fire.initiate (ring r0) (ringTransfer r0 ⟨0, by decide⟩) (ringTransfer_len r0 ⟨0, by decide⟩))
        (.nil _))
  -- Step 5: deliver `o0` (copies stale sentinels into `redAddr 1 s0` and sets `redFlagAddr 1 s0 := 1`)
  let b0 : Bump := ⟨.word (redFlagAddr (toRank r0) s0), .set, 1, .shmem .release⟩
  let m5 : DistState :=
    w.put (w.put (w.put init (redAddr (toRank r0) s0 Bool.false) (init.cell (inAddr r0 s0 Bool.false)))
      (redAddr (toRank r0) s0 Bool.true) (init.cell (inAddr r0 s0 Bool.true)))
      (redFlagAddr (toRank r0) s0) (.of .nat 1)
  let c5 : Config PC := { c4 with
    mem := m5
    history := c4.history ++ [.delivered o0.owner o0.transfer o0.start]
    pending := [] }
  have hstp5 : step (launch w vals) c4 (.delivery o0.start) c5 :=
    step.deliver (pre := []) (post := []) (o := o0) (b := b0) (old := 0) rfl rfl
      (fun h => by cases h) (fun _ hp => by cases hp)
      (fun p hp => by
        simp only [b0, Counter.word.injEq] at hp; subst hp
        simp only [o0, ringTransfer, List.mem_cons, List.not_mem_nil, or_false]
        rintro (h1 | h1) <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm)
      (complete_ringTransfer_accessible r0 ⟨0, by decide⟩)
      (fun _ _ _ _ _ hp => by cases hp)
  have htr : toRank r0 = ⟨3, by decide⟩ := by decide
  refine ⟨[.agent (ring r0), .agent (ring r0), .agent (ring r0), .agent (ring r0), .delivery o0.start],
    c5, .cons stp1 (.cons stp2 (.cons stp3 (.cons stp4 (.cons hstp5 (.nil _))))), ?_, ?_, ?_, ?_⟩
  · intro r s q
    simp [c5, c4, c3, c2, c1, c0, Function.update_of_ne (prod_ne_ring r s r0 q), Launch.initial, launch_start_prod]
  · change m5.cell (redAddr ⟨3, by decide⟩ s0 Bool.false) = _
    rw [← htr]; dsimp only [m5]
    rw [w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _),
        w.read_other _ _ _ _ (fun h => by cases (redAddr_inj h).2.2),
        w.read_same, hSent0]
  · change m5.cell (redAddr ⟨3, by decide⟩ s0 Bool.true) = _
    rw [← htr]; dsimp only [m5]
    rw [w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _),
        w.read_same, hSent1]
  · change m5.cell (redFlagAddr ⟨3, by decide⟩ s0) = _
    rw [← htr]; dsimp only [m5]
    exact w.read_same _ _ _

#axiomsClean no_early_ring_before_counter
#axiomsClean no_early_k21_before_delivery
#axiomsClean ring_hb
#axiomsClean ring_drf
#axiomsClean ring_no_fault
#axiomsClean ring_post
#axiomsClean ring_gemm_reduce_scatter
#axiomsClean ring_can_complete_from_every_prefix
#axiomsClean ring_implements_all
#axiomsClean ring_completes
#axiomsClean stale_inFlag_allows_early_ring

#print_trust_assumptions no_early_ring_before_counter
#print_trust_assumptions no_early_k21_before_delivery
#print_trust_assumptions ring_hb
#print_trust_assumptions ring_drf
#print_trust_assumptions ring_no_fault
#print_trust_assumptions ring_post
#print_trust_assumptions ring_gemm_reduce_scatter
#print_trust_assumptions ring_can_complete_from_every_prefix
#print_trust_assumptions ring_implements_all
#print_trust_assumptions ring_completes
#print_trust_assumptions stale_inFlag_allows_early_ring

end
end VeriTile.Bench.T08.RingHandoff

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoff.ring_gemm_reduce_scatter ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.WrittenByRing,
   VeriTile.Bench.T08.RingHandoff.colFin, VeriTile.Bench.T08.RingHandoff.launch,
   VeriTile.Bench.T08.RingHandoff.outAddr, VeriTile.Bench.T08.RingHandoff.ringOrder,
   VeriTile.Dist.Addr, VeriTile.Dist.CellWrites, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem, VeriTile.Dist.RankTensor,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.gemm, VeriTile.Dist.gemmReduceScatter,
   VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of, VeriTile.Triton.TileDType.bf16,
   VeriTile.Triton.TileIndex]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoff.ring_implements_all ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.WrittenByRing,
   VeriTile.Bench.T08.RingHandoff.inAddr, VeriTile.Bench.T08.RingHandoff.launch,
   VeriTile.Bench.T08.RingHandoff.outAddr, VeriTile.Bench.T08.RingHandoff.prod,
   VeriTile.Bench.T08.RingHandoff.redAddr, VeriTile.Bench.T08.RingHandoff.ring,
   VeriTile.Bench.T08.RingHandoff.ringOrder, VeriTile.Dist.Addr,
   VeriTile.Dist.Assumption.t08_ring_wait_acquire, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.HB, VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.segment, VeriTile.Dist.ReduceOrder.eval, VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.of, VeriTile.Triton.TileDType.bf16]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoff.ring_completes ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.launch,
   VeriTile.Dist.Assumption.t08_ring_wait_acquire, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoff.ring_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.launch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoff.no_early_ring_before_counter ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.PC.ringPut0, VeriTile.Bench.T08.RingHandoff.PC.ringWaitIn,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.cntAddr,
   VeriTile.Bench.T08.RingHandoff.inAddr, VeriTile.Bench.T08.RingHandoff.inFlagAddr,
   VeriTile.Bench.T08.RingHandoff.launch,
   VeriTile.Bench.T08.RingHandoff.no_early_ring_before_counter._proof_1,
   VeriTile.Bench.T08.RingHandoff.no_early_ring_before_counter._proof_2,
   VeriTile.Bench.T08.RingHandoff.outAddr, VeriTile.Bench.T08.RingHandoff.redAddr,
   VeriTile.Bench.T08.RingHandoff.ring, VeriTile.Bench.T08.RingHandoff.ringTransfer,
   VeriTile.Bench.T08.RingHandoff.segOf, VeriTile.Bench.T08.RingHandoff.waitInEmit,
   VeriTile.Dist.Addr, VeriTile.Dist.Agent, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.pc, VeriTile.Dist.Config.toMachine, VeriTile.Dist.Cursor,
   VeriTile.Dist.Cursor.ready, VeriTile.Dist.Cursor.waiting, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.Emission, VeriTile.Dist.Event,
   VeriTile.Dist.Event.initiate, VeriTile.Dist.Fire, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.event?, VeriTile.Dist.Occurrence.segment, VeriTile.Dist.Outstanding,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of,
   VeriTile.Triton.MemCell.readAs, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoff.no_early_k21_before_delivery ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.inAddr,
   VeriTile.Bench.T08.RingHandoff.launch,
   VeriTile.Bench.T08.RingHandoff.no_early_k21_before_delivery._proof_1,
   VeriTile.Bench.T08.RingHandoff.outAddr, VeriTile.Bench.T08.RingHandoff.redAddr,
   VeriTile.Bench.T08.RingHandoff.redFlagAddr, VeriTile.Bench.T08.RingHandoff.ring,
   VeriTile.Bench.T08.RingHandoff.segOf, VeriTile.Bench.T08.RingHandoff.waitRedEmit,
   VeriTile.Dist.Addr, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Fire, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.segment,
   VeriTile.Dist.Outstanding, VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.of, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoff.stale_inFlag_allows_early_ring ⊆
  [VeriTile.Bench.T08.RingHandoff.PC, VeriTile.Bench.T08.RingHandoff.PC.prodStore,
   VeriTile.Bench.T08.RingHandoff.inAddr, VeriTile.Bench.T08.RingHandoff.inFlagAddr,
   VeriTile.Bench.T08.RingHandoff.launch, VeriTile.Bench.T08.RingHandoff.prod,
   VeriTile.Bench.T08.RingHandoff.redAddr, VeriTile.Bench.T08.RingHandoff.redFlagAddr,
   VeriTile.Bench.T08.RingHandoff.segOf, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.pc, VeriTile.Dist.Config.toMachine, VeriTile.Dist.Cursor,
   VeriTile.Dist.Cursor.ready, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of,
   VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.bf16, VeriTile.Triton.TileDType.nat]
