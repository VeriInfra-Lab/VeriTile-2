/-
Copyright (c) 2026 VeriTile. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingHB

/-!
# D3 All-to-All Inter-Node Forwarding Model — Parameterized Safety, Liveness & Postcondition

Shared Sections 9–10 (`¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `Postcondition`,
`ImplementsAll`, and sequential 2-launch physical reuse) parameterized over `wb : Bool`
(`wb = true`: 61 steps/round `fwdLaunch`; `wb = false`: 59 steps/round `fwdNoIntraBarLaunch`).
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel

open VeriTile.Dist VeriTile.Triton
open private deliverMemory bumpMem from VeriTile.Dist.Exec

namespace Core

local macro "womega" x:term : tactic =>
  `(tactic| first | omega | (rcases Bool.eq_false_or_eq_true $x with hwb | hwb <;>
    simp only [hwb, metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at * <;> omega))

/-! ## 9. Fault freedom (`¬ Fault`, `Safe`), drainability, and liveness (`CanCompleteFromEveryPrefix`, `Completes`) -/

private theorem fireGroup_pending_balance {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {xs vs} (fg : FireGroup l a m xs final vs) (t : Transfer) :
    (m.trace.countP (fun x => decide (x.2 = .initiate t)) =
      m.trace.countP (fun x => decide (x.2 = .complete t)) +
      m.pending.countP (fun o => decide (o.transfer = t))) →
    (final.trace.countP (fun x => decide (x.2 = .initiate t)) =
      final.trace.countP (fun x => decide (x.2 = .complete t)) +
      final.pending.countP (fun o => decide (o.transfer = t))) := by
  induction fg with
  | nil => exact id
  | @cons s0 x mem pending v xs final vs _ _ _ fire _ ih =>
    intro hbal
    apply ih
    have htr : ({ mem := mem, history := s0.history ++ [Occurrence.issued a x], pending := pending } : Machine).trace =
        s0.trace ++ [(x.actor, x.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr, List.countP_append, List.countP_append]
    cases fire with
    | initiate act t' _ =>
      simp only [List.countP_cons, List.countP_nil, reduceCtorEq, decide_false, Bool.false_eq_true,
        ↓reduceIte, Nat.add_zero]
      by_cases hEq : t' = t
      · subst hEq; simp only [Event.initiate.injEq, decide_true, ↓reduceIte]; omega
      · simp only [Event.initiate.injEq, hEq, decide_false, Bool.false_eq_true, ↓reduceIte]; omega
    | load | store | update | fence | wait | bump | discardAdd =>
      simp only [List.countP_cons, List.countP_nil, reduceCtorEq, decide_false, Bool.false_eq_true,
        ↓reduceIte, Nat.add_zero]
      exact hbal

theorem trace_pending_balance {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) (t : Transfer) :
    s.trace.countP (fun x => decide (x.2 = .initiate t)) =
      s.trace.countP (fun x => decide (x.2 = .complete t)) +
      s.pending.countP (fun o => decide (o.transfer = t)) := by
  have hgen : ∀ {s0 s1 : Config P} {cs : Schedule}, Run l s0 cs s1 →
      (s0.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s0.trace.countP (fun x => decide (x.2 = .complete t)) +
        s0.pending.countP (fun o => decide (o.transfer = t))) →
      (s1.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s1.trace.countP (fun x => decide (x.2 = .complete t)) +
        s1.pending.countP (fun o => decide (o.transfer = t))) := by
    intro s0 s1 cs r
    induction r with
    | nil => exact id
    | @cons s0 s1 s2 c cs st _ ih =>
      intro hbal
      apply ih
      cases st with
      | @segment a pc seg mem _ _ _ _ _ =>
        have htr : ({ s0 with
            mem := mem
            history := s0.history ++ [Occurrence.segment a (seg.reads s0.mem) (seg.writes s0.mem)]
            pc := Function.update s0.pc a (((l.program a).next pc s0.mem).cursor) } : Config P).trace = s0.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        simpa [htr] using hbal
      | fire _ _ fg =>
        exact fireGroup_pending_balance fg t hbal
      | @deliver pre post o b old hout _ _ _ _ _ _ =>
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil,
          reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hbal ⊢
        rw [hout, List.countP_append, List.countP_cons] at hbal
        by_cases hEq : o.transfer = t
        · subst hEq; simp only [decide_true, ↓reduceIte] at hbal ⊢; omega
        · simp only [Event.complete.injEq, hEq, decide_false, Bool.false_eq_true, ↓reduceIte] at hbal ⊢; omega
  exact hgen run (by simp [Launch.initial, Machine.trace])

theorem inFlight_implies_mem_pending {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) {q : Addr} (hif : InFlight s.trace q) :
    ∃ o ∈ s.pending, q ∈ o.transfer.dst := by
  obtain ⟨t, hpos, hq⟩ := hif
  have hbal := trace_pending_balance run t
  have hcnt : 0 < s.pending.countP (fun o => decide (o.transfer = t)) := by
    unfold Transfer.pending at hpos
    have h1 : s.trace.countP (fun x => x.2 = .initiate t) =
        s.trace.countP (fun x => decide (x.2 = .initiate t)) := rfl
    have h2 : s.trace.countP (fun x => x.2 = .complete t) =
        s.trace.countP (fun x => decide (x.2 = .complete t)) := rfl
    omega
  obtain ⟨o, ho, heq⟩ := List.countP_pos_iff.mp hcnt
  rw [decide_eq_true_eq] at heq
  exact ⟨o, ho, heq ▸ hq⟩

private theorem pending_dst_classify {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {o : Outstanding} (ho : o ∈ s.pending) {q : Addr} (hq : q ∈ o.transfer.dst) :
    (∃ l s0 d, g.deliv (.split l s0 d) = false ∧ q = recvSplitsCell l d s0) ∨
    (∃ l s0 d, g.deliv (.offset l s0 d) = false ∧ q = recvOffsetsCell l d s0) ∨
    (∃ l s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.data l s0 d) = false ∧ q = p.relayDataCell l s0 d kk) ∨
    (∃ l s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.fwd l s0 d) = false ∧ q = p.recvDataCell l s0 d kk) := by
  obtain ⟨tag, _, _, hd, _, htr, _, _⟩ := inv.pendingAll o ho
  rw [htr] at hq
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut] at hq; subst hq; exact Or.inl ⟨l, s0, d, hd, rfl⟩
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut] at hq; subst hq; exact Or.inr (Or.inl ⟨l, s0, d, hd, rfl⟩)
  | data l s0 d =>
    simp [TxTag.transfer, dataPut] at hq; obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inl ⟨l, s0, d, kk, hkk, hd, rfl⟩))
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut] at hq; obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inr ⟨l, s0, d, kk, hkk, hd, rfl⟩))

private theorem tag_complete_accessible (p : Params) (tag : TxTag) :
    (Event.complete (tag.transfer p)).AccessibleBy isSymm tag.owner := by
  intro k q m hacc
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, recvSplitsCell, inSplitsCell, metaSigCell, isSymm]
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, recvOffsetsCell, perNodeOffCell, metaSigCell, isSymm]
  | data l s0 d =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, isSymm]
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.recvDataCell, recvCell, Params.relayDataCell, relayCell, isSymm]

private theorem tag_complete_live {P : Type} (p : Params) (s : Config P) (tag : TxTag) :
    ∀ k q m, (k, q, m) ∈ (Event.complete (tag.transfer p)).accesses → q.space.live s.Running := by
  intro k q m hacc
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, recvSplitsCell, inSplitsCell, metaSigCell]
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, recvOffsetsCell, perNodeOffCell, metaSigCell]
  | data l s0 d =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.recvDataCell, recvCell, Params.relayDataCell, relayCell]

private theorem sigZeroCnt_pos_of_ge12 {wb : Bool} {em : Nat} (h12 : 12 ≤ em) (idx : Fin 12) :
    0 < sigZeroCntAt wb em idx := by
  unfold sigZeroCntAt
  have hlt := idx.isLt
  split_ifs <;> womega wb

private theorem sigCell_count_some {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (r : Fin 4) (idx : Fin 12) (hpos : 0 < sigZeroCntAt wb (g.mEmit r) idx) :
    ∃ old, s.count? L.initialCount (.word (sigCellOf r idx)) = some old := by
  have hne0 : sigZeroCntAt wb (g.mEmit r) idx ≠ 0 := by womega wb
  refine ⟨if sigWriteCntAt wb g r idx = sigZeroCntAt wb (g.mEmit r) idx then 1 else 0, ?_⟩
  simp [Machine.count?, inv.memSig r idx, hne0]

private theorem tag_completion_counter {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (tag : TxTag) (hti : tagInitAt wb g tag = true) :
    ∃ b, (tag.transfer p).completion = some b ∧
      (∃ old, s.count? L.initialCount b.counter = some old) ∧
      (∀ q, b.counter = .word q → q ∉ (tag.transfer p).dst) := by
  cases tag with
  | split l s0 d =>
    simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq] at hti
    have hd12 : l * metaSteps wb + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by womega wb)).1
    let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by have := s0.isLt; womega wb⟩
    obtain ⟨old, hold⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by womega wb) idx12)
    have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
    rw [hsc] at hold
    exact ⟨_, rfl, ⟨old, hold⟩, fun q hq => by cases hq; simp [TxTag.transfer, splitPut, metaSigCell, recvSplitsCell]⟩
  | offset l s0 d =>
    simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq] at hti
    have hd12 : l * metaSteps wb + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by womega wb)).1
    let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by have := s0.isLt; womega wb⟩
    obtain ⟨old, hold⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by womega wb) idx12)
    have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
    rw [hsc] at hold
    exact ⟨_, rfl, ⟨old, hold⟩, fun q hq => by cases hq; simp [TxTag.transfer, offsetPut, metaSigCell, recvOffsetsCell]⟩
  | data l s0 d =>
    exact ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩
  | fwd l s0 d =>
    exact ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩

private theorem metaSeg_at (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (r : Fin 4) (k : Nat) :
    (L.program (metaCta r)).segment k =
      if k < K * metaSteps wb then
        if k % metaSteps wb = 14 then buildMetaSeg r
        else if k % metaSteps wb = 32 then computeOutMetaSeg (k / metaSteps wb) r
        else if k % metaSteps wb = (54 + intraShift wb) then localCopySeg (k / metaSteps wb) p r 0
        else idleSeg (metaCta r)
      else idleSeg (metaCta r) := by
  rw [hL.program_eq]
  change (match (planOfAt wb false K FwdFlags.repaired p (metaCta r))[k]? with | some st => st.seg | none => idleSeg (metaCta r)) = _
  simp only [planOfAt, agentRole_metaCta, ↓reduceIte, metaPlanAt_getElem?]
  by_cases hlt : k < K * metaSteps wb
  · rw [if_pos hlt, if_pos hlt]; dsimp only
    simpa only [Fin.val_mk] using metaRepStepAt_seg_eq wb p r (k / metaSteps wb) ⟨k % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
  · rw [if_neg hlt, if_neg hlt]

private theorem pushSeg_at (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (r : Fin 4) (k : Nat) :
    (L.program (pushCta r)).segment k =
      if k < K * 27 then
        if k % 27 = 2 then readMetaForPushSeg r (rankOf 0 0)
        else if k % 27 = 3 then readMetaForPushSeg r (rankOf 0 1)
        else if k % 27 = 7 then readMetaForPushSeg r (rankOf 1 0)
        else if k % 27 = 8 then readMetaForPushSeg r (rankOf 1 1)
        else if k % 27 = 24 then localCopySeg (k / 27) p r 1
        else idleSeg (pushCta r)
      else idleSeg (pushCta r) := by
  rw [hL.program_eq]
  change (match (planOfAt wb false K FwdFlags.repaired p (pushCta r))[k]? with | some st => st.seg | none => idleSeg (pushCta r)) = _
  simp only [planOfAt, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?]
  by_cases hlt : k < K * 27
  · rw [if_pos hlt, if_pos hlt]; dsimp only
    simpa only [Fin.val_mk] using pushRepStep_seg_eq p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
  · rw [if_neg hlt, if_neg hlt]

private theorem ready_agent_can_step {wb K reach p w L init g s sched}
    (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (hfits : p.FitsRelay)
    (run : Run L (L.initial init) sched s)
    (inv : FwdInvAt wb K reach p w L init g s) {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    ∃ next, step L s (.agent a) next := by
  have hnotIF_reg : ∀ q : Addr,
      q.region ≠ "recv_splits" → q.region ≠ "recv_offsets" →
      q.region ≠ "transfer_buffer" → q.region ≠ "fwd_buffer" → ¬ InFlight s.trace q := by
    intro q h1 h2 h3 h4 hif
    obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
    rcases pending_dst_classify inv ho hq with
      ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩
    · exact h1 (by simp [recvSplitsCell])
    · exact h2 (by simp [recvOffsetsCell])
    · exact h3 (by simp [Params.relayDataCell, relayCell])
    · exact h4 (by simp [Params.recvDataCell, recvCell])
  cases hr : agentRole a with
  | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := pushSeg_at wb K reach p w hL r (g.pEmit r)
        by_cases hlt : g.pEmit r < K * 27
        · rw [if_pos hlt] at hsegEq
          by_cases c2 : g.pEmit r % 27 = 2
          · rw [if_pos c2] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c3 : g.pEmit r % 27 = 3
          · rw [if_neg c2, if_pos c3] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c7 : g.pEmit r % 27 = 7
          · rw [if_neg c2, if_neg c3, if_pos c7] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c8 : g.pEmit r % 27 = 8
          · rw [if_neg c2, if_neg c3, if_neg c7, if_pos c8] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c24 : g.pEmit r % 27 = 24
          · rw [if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_pos c24] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩ | ⟨sn, kk, hkk, rfl⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨l', s', d', kk', hkk', hdF, h⟩
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
              · have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
                obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
                let l := g.pEmit r / 27
                have hfw : l * 27 + 14 + (1 : Fin 2).val < g.pEmit r := by womega wb
                have hsig := (inv.ordPushFwdWait l r 1 hfw).1
                have hqdel : g.deliv (.fwd l (rankOf sn 1) r) = true := by
                  rcases fin2_cases (localRankOf r) with hlr | hlr
                  · have h36 : l * metaSteps wb + 36 < g.mEmit (rankOf (nodeOf r) 1) := by simp [hlr] at hsig; womega wb
                    have h := (inv.ordFwdQuiet0 l (rankOf (nodeOf r) 1) sn h36).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 0 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                  · have h40 : l * metaSteps wb + 40 < g.mEmit (rankOf (nodeOf r) 1) := by simp [hlr] at hsig; womega wb
                    have h := (inv.ordFwdQuiet1 l (rankOf (nodeOf r) 1) sn h40).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 1 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                rw [hqdel] at hdF; cases hdF
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell])⟩
          · rw [if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_neg c24] at hsegEq
            exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        · rw [if_neg hlt] at hsegEq
          exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := metaSeg_at wb K reach p w hL r (g.mEmit r)
        by_cases hlt : g.mEmit r < K * metaSteps wb
        · rw [if_pos hlt] at hsegEq
          by_cases c14 : g.mEmit r % metaSteps wb = 14
          · rw [if_pos c14] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨_, rfl⟩ | ⟨_, rfl | rfl⟩
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell])⟩
          by_cases c32 : g.mEmit r % metaSteps wb = 32
          · rw [if_neg c14, if_pos c32] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨l', s', d', hdF, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
              · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h
                have hdel := (inv.ordMetaWait (g.mEmit r / metaSteps wb) r s0 0 (by have := s0.isLt; womega wb)).1
                simp only [metaTag, ↓reduceIte] at hdel; rw [hdel] at hdF; cases hdF
              · exact addr_region_ne h (by simp [recvSplitsCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [recvSplitsCell, Params.relayDataCell, relayCell])
              · exact addr_region_ne h (by simp [recvSplitsCell, Params.recvDataCell, recvCell])
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨l', s', d', hdF, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
              · exact addr_region_ne h (by simp [recvOffsetsCell, recvSplitsCell])
              · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h
                have hdel := (inv.ordMetaWait (g.mEmit r / metaSteps wb) r s0 1 (by have := s0.isLt; womega wb)).1
                simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hdel; rw [hdel] at hdF; cases hdF
              · exact addr_region_ne h (by simp [recvOffsetsCell, Params.relayDataCell, relayCell])
              · exact addr_region_ne h (by simp [recvOffsetsCell, Params.recvDataCell, recvCell])
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
          by_cases c56 : g.mEmit r % metaSteps wb = (54 + intraShift wb)
          · rw [if_neg c14, if_neg c32, if_pos c56] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩ | ⟨sn, kk, hkk, rfl⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨l', s', d', kk', hkk', hdF, h⟩
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
              · have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
                obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
                set l := g.mEmit r / metaSteps wb with hlEq
                have hfw : l * metaSteps wb + (44 + intraShift wb) + (0 : Fin 2).val < g.mEmit r := by womega wb
                have hsig := (inv.ordFwdWait l r 0 hfw).1
                have hqdel : g.deliv (.fwd l (rankOf sn 0) r) = true := by
                  rcases fin2_cases (localRankOf r) with hlr | hlr
                  · have h36 : l * metaSteps wb + 36 < g.mEmit (rankOf (nodeOf r) 0) := by simp [hlr] at hsig; womega wb
                    have h := (inv.ordFwdQuiet0 l (rankOf (nodeOf r) 0) sn h36).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 0 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                  · have h40 : l * metaSteps wb + 40 < g.mEmit (rankOf (nodeOf r) 0) := by simp [hlr] at hsig; womega wb
                    have h := (inv.ordFwdQuiet1 l (rankOf (nodeOf r) 0) sn h40).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 1 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                rw [hqdel] at hdF; cases hdF
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell])⟩
          · rw [if_neg c14, if_neg c32, if_neg c56] at hsegEq
            exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        · rw [if_neg hlt] at hsegEq
          exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc

private theorem waiting_agent_step_or_blocked {wb K reach p w L init g s sched}
    (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (run : Run L (L.initial init) sched s)
    (inv : FwdInvAt wb K reach p w L init g s) {a : Agent} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : s.pc a = some (.waiting h tl k)) :
    (∃ next, step L s (.agent a) next) ∨
      ((∀ x ∈ h :: tl, x.actor.within a) ∧ BlockedGroup L a s.toMachine (h :: tl)) := by
  have hnotIF_sig : ∀ r idx, ¬ InFlight s.trace (sigCellOf r idx) := fun r idx hif => by
    obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
    rcases pending_dst_classify inv ho hq with
      ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
    · exact addr_ne_sig h.symm (by simp [recvSplitsCell])
    · exact addr_ne_sig h.symm (by simp [recvOffsetsCell])
    · exact addr_ne_sig h.symm (by simp [Params.relayDataCell, relayCell])
    · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
  have hinfo : h.actor = a ∧ tl = [] ∧ h.data = .noValue ∧
      h.event.AccessibleBy L.symm a ∧
      (∀ ak q m, (ak, q, m) ∈ h.event.accesses → ¬ InFlight s.trace q) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ∃ actual, s.count? L.initialCount c = some actual) ∧
      (∀ b, h.event = .bump b → b.op = .add → ∃ old, s.count? L.initialCount b.counter = some old) ∧
      (∀ tr, h.event = .initiate tr → tr.src.length = tr.dst.length) ∧
      (∀ ak q m, h.event ≠ .access ak q m) ∧
      (∀ tr, h.event ≠ .complete tr) := by
    rw [hL.symm_eq]
    cases hr : agentRole a with
    | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hLt, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
          unfold pushRepStep pushFlagStep
          cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
            rw [hk] at hval <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte]
          all_goals
            refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], ?_, ?_, ?_, ?_, ?_, by simp [mkStep], by simp [mkStep]⟩
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he; subst he; simp [dataPut]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · rename_i tn; intro b he _; simp [mkStep] at he; subst he
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by
              simp only [PushStepKind.stepVal] at hval
              rcases fin2_cases tn with rfl | rfl <;> simp at hval <;> womega wb
            have hm14 : l * metaSteps wb + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            have hrl12 : l * metaSteps wb + 12 < g.mEmit (relayOf r tn) := (inv.ordPeOpen l r (relayOf r tn) (by womega wb)).1
            let idx12 : Fin 12 := ⟨8 + (nodeOf r).val, by womega wb⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv (relayOf r tn) idx12 (sigZeroCnt_pos_of_ge12 (by womega wb) idx12)
            have hsc : sigCellOf (relayOf r tn) idx12 = relaySigCell (relayOf r tn) (nodeOf r) := sigCellOf_relay _ _
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · rename_i srcLr; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by simp [PushStepKind.stepVal] at hval; have := srcLr.isLt; womega wb
            have hm14 : l * metaSteps wb + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; womega wb⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 (by womega wb) idx12)
            have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by simp [PushStepKind.stepVal] at hval; have := src.isLt; have := kk.isLt; womega wb
            have hm14 : l * metaSteps wb + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; womega wb⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 (by womega wb) idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
        · rw [atPC] at hpc; cases hpc
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hLt, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          have hval := metaStepKindAt_stepValAt wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
          unfold metaRepStepAt metaStepAt metaFlagStep
          simp only [Bool.false_eq_true, ↓reduceIte]
          unfold metaStepKindAt at hval
          cases hk : metaStepKind (metaEmbed wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) <;>
            rw [hk] at hval <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte]
          case metaPut d kk =>
            split_ifs
            all_goals
              refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], fun _ _ _ hacc => by simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc,
                fun _ _ _ hacc => by simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc,
                by simp [mkStep], by simp [mkStep],
                fun tr he => by simp [mkStep] at he; subst he; simp [splitPut, offsetPut],
                by simp [mkStep], by simp [mkStep]⟩
          all_goals
            refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], ?_, ?_, ?_, ?_, ?_, by simp [mkStep], by simp [mkStep]⟩
          -- c8Zero
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; unfold sigCellOf; split_ifs <;> simp [AccessibleAt, Accessible, metaSigCell, relaySigCell, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he hadd; simp [mkStep] at he; subst he; simp at hadd
          · intro tr he; simp [mkStep] at he
          -- peOpenBump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- peOpenWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- buildMetaGr1Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr1Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- metaWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; womega wb⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValAt] at hval; have := src.isLt; have := kk.isLt; womega wb
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- computeOutRelayWait0
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨8, by decide⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValAt] at hval; womega wb
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- relayWait1
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨9, by decide⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValAt] at hval; womega wb
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdPut
          · intro _ q _ hacc; simp [mkStep, Event.accesses, fwdPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, fwdPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he; subst he; simp [fwdPut]
          -- fwdQuiet
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdSig
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · rename_i dLr; intro b he _; simp [mkStep] at he; subst he
            set l := g.mEmit r / metaSteps wb with hlEq
            have h13 : l * metaSteps wb + 13 < g.mEmit r := by
              simp only [stepValAt] at hval
              rcases fin2_cases dLr with rfl | rfl <;> simp at hval <;> womega wb
            let d := rankOf (nodeOf r) dLr
            have hd12 : l * metaSteps wb + 12 < g.mEmit d := (inv.ordPeOpen l r d h13).1
            let idx12 : Fin 12 := ⟨10 + (localRankOf r).val, by womega wb⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by womega wb) idx12)
            have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r) := sigCellOf_fwd d (localRankOf r)
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro tr he; simp [mkStep] at he
          -- intraBarBump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, intraBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, intraBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- intraBarWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, intraBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, intraBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- gr2Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr2Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · rename_i srcLr; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; womega wb⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValAt] at hval; have := srcLr.isLt; womega wb
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- c14MetaWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; womega wb⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValAt] at hval; have := src.isLt; have := kk.isLt; womega wb
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- localCopy0C7Quiet
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- gr3Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr3Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- peCloseBump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- peCloseWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
        · rw [atPC] at hpc; cases hpc
  obtain ⟨hact, rfl, hdata, hacc, hfree, hwaitCnt, hbumpCnt, hinitLen, hnoAcc, hnoComp⟩ := hinfo
  have hown : ∀ x ∈ [h], x.actor.within a := by
    intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_refl a
  by_cases hpf : PendingFence s.toMachine h
  · right
    exact ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _, ⟨hact ▸ hacc, hfree, Or.inl hpf⟩⟩
  · cases hev : h.event with
    | access ak q m => exact absurd hev (hnoAcc ak q m)
    | complete tr => exact absurd hev (hnoComp tr)
    | fence m =>
      left
      have hfire : Fire L s.toMachine h s.mem s.pending none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .fence act m
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
    | wait c cmp n m =>
      obtain ⟨actual, hread⟩ := hwaitCnt c cmp n m hev
      by_cases hena : cmp.holds actual n
      · left
        obtain ⟨_, hfire⟩ : ∃ v, Fire L s.toMachine h s.mem s.pending v := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact ⟨_, .wait act c cmp n m actual hread hena⟩
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
      · right
        exact ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _,
          ⟨hact ▸ hacc, hfree, Or.inr ⟨c, cmp, n, m, actual, hdata, hev, hread, hena⟩⟩⟩
    | bump b =>
      left
      by_cases hadd : b.op = .add
      · obtain ⟨old, hold⟩ := hbumpCnt b hev hadd
        have hfire : Fire L s.toMachine h
            (bumpMem L.cells s.mem b old) s.pending
            (if b.op = .add then (match b.counter with | .word _ => some (.of .nat old) | _ => none) else none) := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b old (fun _ => hold)
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
      · have hfire : Fire L s.toMachine h
            (bumpMem L.cells s.mem b 0) s.pending
            (if b.op = .add then (match b.counter with | .word _ => some (.of .nat 0) | _ => none) else none) := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b 0 (fun ha => absurd ha hadd)
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
    | initiate tr =>
      left
      have hlen := hinitLen tr hev
      have hfire : Fire L s.toMachine h s.mem
          (⟨a, tr, s.history.length, if tr.nbi then none else some (tr.src.map s.mem.cell)⟩ :: s.pending) none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .initiate act tr hlen
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩

/-- Unconditional fault freedom (`¬ Fault`) on every reachable configuration of
`multiForwardingLaunch K reach`. -/
theorem fwdAt_no_fault (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run L
      (L.initial init) sched final →
      ¬ Fault L final := by
  intro sched final run hfault
  obtain ⟨g, inv⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run
  rcases hfault with ⟨a, cursor, atPC, hnoStep, hnotBlk⟩ | ⟨o, ho, hpf⟩
  · cases cursor with
    | ready pc => exact hnoStep (ready_agent_can_step hL hfits run inv atPC)
    | waiting h t k =>
      rcases waiting_agent_step_or_blocked hL run inv atPC with hstep | hblk
      · exact hnoStep hstep
      · exact hnotBlk hblk
  · obtain ⟨tag, _, hti, _, hown, htr, _, _⟩ := inv.pendingAll o ho
    obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := tag_completion_counter inv tag hti
    rcases hpf with hacc | ⟨k, q, m, hacc, hdead⟩ | ⟨b', hb', _, hnone⟩ | ⟨b', q, hb', hcw, hmem⟩
    · rw [hL.symm_eq] at hacc; exact hacc (hown ▸ htr ▸ tag_complete_accessible p tag)
    · exact hdead (tag_complete_live p final tag k q m (htr ▸ hacc))
    · rw [htr, hcomp] at hb'; cases hb'; rw [hcnt] at hnone; cases hnone
    · rw [htr, hcomp] at hb'; cases hb'; exact hdisj q hcw (htr ▸ hmem)

/-- Full safety (`Safe = SoundLaunch ∧ DRF ∧ ¬ Fault`) for `multiForwardingLaunch K reach`. -/
theorem fwdAt_safe (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe L init :=
  ⟨fwdLaunchAt_sound wb false K .repaired reach p w hL,
   fwdAt_drf wb K reach p w hL hfits hinit,
   fwdAt_no_fault wb K reach p w hL hfits hinit⟩



/-! ### Pending drainability and 16-level DAG liveness (`CanCompleteFromEveryPrefix`, `Completes`) -/

private theorem no_fencedBefore {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {prior o : Outstanding} (hpr : prior ∈ s.pending) :
    ¬ FencedBefore s.toMachine prior o := by
  intro ⟨hnbi, _⟩
  obtain ⟨tag, _, _, _, _, htr, _, _⟩ := inv.pendingAll prior hpr
  rw [htr] at hnbi
  cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut] at hnbi

private theorem pending_complete_free {K reach p w init g s} (hfits : p.FitsRelay)
    (inv : FwdInvAt wb K reach p w L init g s)
    {o other : Outstanding} (ho : o ∈ s.pending) (hoth : other ∈ s.pending) (hne : o.start ≠ other.start) :
    ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → q ∉ other.transfer.dst := by
  intro k q m hacc hq
  obtain ⟨tag, _, hti, hd, _, htr, hst, _⟩ := inv.pendingAll o ho
  obtain ⟨tag', _, hti', hd', _, htr', hst', _⟩ := inv.pendingAll other hoth
  have hneTag : tag ≠ tag' := fun h => hne (by rw [hst, hst', h])
  rw [htr] at hacc; rw [htr'] at hq
  cases tag with
  | split l s0 d0 =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split l1 s1 d1 =>
        simp [TxTag.transfer, splitPut] at hq
        first | (obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj hq; exact hneTag rfl)
              | exact addr_region_ne hq (by simp [inSplitsCell, metaSigCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [recvSplitsCell, inSplitsCell, metaSigCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvSplitsCell, inSplitsCell, metaSigCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell, inSplitsCell, metaSigCell])
  | offset l s0 d0 =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [recvOffsetsCell, perNodeOffCell, metaSigCell, recvSplitsCell])
      | offset l1 s1 d1 =>
        simp [TxTag.transfer, offsetPut] at hq
        first | (obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj hq; exact hneTag rfl)
              | exact addr_region_ne hq (by simp [perNodeOffCell, metaSigCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvOffsetsCell, perNodeOffCell, metaSigCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell, perNodeOffCell, metaSigCell])
  | data l s0 d0 =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvOffsetsCell])
      | data l1 s1 d1 =>
        simp [TxTag.transfer, dataPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
        obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm; exact hneTag rfl
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.sendDataCell, inputCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.sendDataCell, inputCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.sendDataCell, inputCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.sendDataCell, inputCell])
  | fwd l s0 d0 =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
      | fwd l1 s1 d1 =>
        simp [TxTag.transfer, fwdPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
        obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hk1 heq.symm; exact hneTag rfl
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvOffsetsCell])
      | data l1 s1 d1 =>
        simp [TxTag.transfer, dataPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
        obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm
        simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq] at hti
        have hwLt : l * metaSteps wb + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d0)) := by
          have := (nodeOf s0).isLt
          rcases fin2_cases (localRankOf d0) with hld | hld <;> simp [hld] at hti <;> womega wb
        have hsig := (inv.ordRelayWait l (relayOf s0 (nodeOf d0)) (nodeOf s0) hwLt).1
        simp only [relayOf, localRankOf_rankOf, rankOf_node_local, nodeOf_rankOf] at hsig
        have hdel : g.deliv (.data l s0 d0) = true := by
          rcases fin2_cases (nodeOf d0) with hnd | hnd
          · simp only [hnd, ↓reduceIte] at hsig
            exact (inv.ordPushQuiet0 l s0 d0 hnd (by womega wb)).1
          · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsig
            exact (inv.ordPushQuiet1 l s0 d0 hnd (by womega wb)).1
        rw [hdel] at hd'; cases hd'
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])

private def remRank (wb : Bool) (K : Nat) (g : Ghost) (r : Fin 4) : Nat :=
  (K * metaSteps wb + 1 - g.mSeg r) + (K * metaSteps wb - g.mEmit r) + (K * 27 + 1 - g.pSeg r) + (K * 27 - g.pEmit r)

private def remSteps (wb : Bool) (K : Nat) (g : Ghost) : Nat :=
  remRank wb K g 0 + remRank wb K g 1 + remRank wb K g 2 + remRank wb K g 3

private theorem fin4_cases (r : Fin 4) : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by
  match r with
  | ⟨0, _⟩ => exact Or.inl rfl
  | ⟨1, _⟩ => exact Or.inr (Or.inl rfl)
  | ⟨2, _⟩ => exact Or.inr (Or.inr (Or.inl rfl))
  | ⟨3, _⟩ => exact Or.inr (Or.inr (Or.inr rfl))

private theorem remSteps_zero_meta {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (h0 : remSteps wb K g = 0) (r : Fin 4) :
    g.mSeg r = K * metaSteps wb + 1 ∧ g.mEmit r = K * metaSteps wb := by
  have hb := inv.mBounds r
  have hr : remRank wb K g r = 0 := by
    unfold remSteps at h0
    rcases fin4_cases r with rfl | rfl | rfl | rfl <;> womega wb
  unfold remRank at hr; womega wb

private theorem remSteps_zero_push {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (h0 : remSteps wb K g = 0) (r : Fin 4) :
    g.pSeg r = K * 27 + 1 ∧ g.pEmit r = K * 27 := by
  have hb := inv.pBounds r
  have hr : remRank wb K g r = 0 := by
    unfold remSteps at h0
    rcases fin4_cases r with rfl | rfl | rfl | rfl <;> womega wb
  unfold remRank at hr; womega wb

private theorem ghost_meta_eq_of_pc_eq {K reach p w init g1 g2 s1 s2}
    (inv1 : FwdInvAt wb K reach p w L init g1 s1) (inv2 : FwdInvAt wb K reach p w L init g2 s2)
    (r : Fin 4) (hpc : s1.pc (metaCta r) = s2.pc (metaCta r)) :
    g1.mSeg r = g2.mSeg r ∧ g1.mEmit r = g2.mEmit r := by
  rcases inv1.pcMeta r with ⟨hse1, h1⟩ | ⟨_, hse1, h1⟩ | ⟨he1, hs1, h1⟩ <;>
    rcases inv2.pcMeta r with ⟨hse2, h2⟩ | ⟨_, hse2, h2⟩ | ⟨he2, hs2, h2⟩
  all_goals rw [h1, h2] at hpc
  · injection hpc with h1'; injection h1' with h2'; exact ⟨by womega wb, h2'⟩
  · cases hpc
  · cases hpc
  · cases hpc
  · injection hpc with h1'; injection h1' with _ _ hk; have h0 := congrFun hk []; womega wb
  · cases hpc
  · cases hpc
  · cases hpc
  · exact ⟨by womega wb, by womega wb⟩

private theorem ghost_push_eq_of_pc_eq {K reach p w init g1 g2 s1 s2}
    (inv1 : FwdInvAt wb K reach p w L init g1 s1) (inv2 : FwdInvAt wb K reach p w L init g2 s2)
    (r : Fin 4) (hpc : s1.pc (pushCta r) = s2.pc (pushCta r)) :
    g1.pSeg r = g2.pSeg r ∧ g1.pEmit r = g2.pEmit r := by
  rcases inv1.pcPush r with ⟨hse1, h1⟩ | ⟨_, hse1, h1⟩ | ⟨he1, hs1, h1⟩ <;>
    rcases inv2.pcPush r with ⟨hse2, h2⟩ | ⟨_, hse2, h2⟩ | ⟨he2, hs2, h2⟩
  all_goals rw [h1, h2] at hpc
  · injection hpc with h1'; injection h1' with h2'; exact ⟨by womega wb, h2'⟩
  · cases hpc
  · cases hpc
  · cases hpc
  · injection hpc with h1'; injection h1' with _ _ hk; have h0 := congrFun hk []; womega wb
  · cases hpc
  · cases hpc
  · cases hpc
  · exact ⟨by womega wb, by womega wb⟩

private theorem drainPending {wb K reach p w L init} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) :
    ∀ (n : Nat) {g s}, FwdInvAt wb K reach p w L init g s → s.pending.length = n →
      ∃ rest s' g', Run L s rest s' ∧ FwdInvAt wb K reach p w L init g' s' ∧
        s'.pending = [] ∧ remSteps wb K g' = remSteps wb K g := by
  intro n
  induction n with
  | zero =>
    intro g s inv hlen
    exact ⟨[], s, g, .nil _, inv, List.eq_nil_of_length_eq_zero hlen, rfl⟩
  | succ m ih =>
    intro g s inv hlen
    cases hp : s.pending with
    | nil => simp [hp] at hlen
    | cons o rest =>
      have ho : o ∈ s.pending := by rw [hp]; simp
      obtain ⟨tag, _, hti, _, hown, htr, _, _⟩ := inv.pendingAll o ho
      obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := tag_completion_counter inv tag hti
      have hstep : step L s (.delivery o.start) _ :=
        step.deliver (l := L) (pre := []) (post := rest) (o := o) (b := b) (old := old)
          (by rw [List.nil_append]; exact hp) (htr ▸ hcomp) (fun _ => hcnt)
          (fun prior hpr => no_fencedBefore inv (by rw [hp]; exact List.mem_cons_of_mem _ hpr))
          (htr ▸ hdisj) (by rw [hL.symm_eq]; exact hown ▸ htr ▸ tag_complete_accessible p tag)
          (fun k q m hacc other hoth => by
            have hne : o.start ≠ other.start := by
              obtain ⟨pre', post', heq⟩ := List.append_of_mem hoth
              exact inv.pendingNodup [] o pre' other post' (by rw [hp]; simpa using congrArg (o :: ·) heq)
            exact pending_complete_free hfits inv ho (by rw [hp]; exact List.mem_cons_of_mem _ hoth) hne k q m hacc)
      obtain ⟨g1, inv1⟩ := fwdInv_step_deliver hL hfits inv (by rw [List.nil_append]; exact hp) (htr ▸ hcomp) (fun _ => hcnt)
        (u := { s with mem := deliverMemory L.cells s.toMachine o b old, pending := [] ++ rest, history := s.history ++ [.delivered o.owner o.transfer o.start] })
        (by rw [hL.cells_eq])
      have hlen1 : rest.length = m := by simp [hp] at hlen; exact hlen
      have hpcM : ∀ r : Fin 4, g1.mSeg r = g.mSeg r ∧ g1.mEmit r = g.mEmit r :=
        fun r => ghost_meta_eq_of_pc_eq inv1 inv r rfl
      have hpcP : ∀ r : Fin 4, g1.pSeg r = g.pSeg r ∧ g1.pEmit r = g.pEmit r :=
        fun r => ghost_push_eq_of_pc_eq inv1 inv r rfl
      have hrem1 : remSteps wb K g1 = remSteps wb K g := by
        simp only [remSteps, remRank, (hpcM 0).1, (hpcM 0).2, (hpcM 1).1, (hpcM 1).2,
          (hpcM 2).1, (hpcM 2).2, (hpcM 3).1, (hpcM 3).2,
          (hpcP 0).1, (hpcP 0).2, (hpcP 1).1, (hpcP 1).2,
          (hpcP 2).1, (hpcP 2).2, (hpcP 3).1, (hpcP 3).2]
      obtain ⟨tail, s', g', rtail, inv', hnil', hrem'⟩ := ih inv1 (by simpa using hlen1)
      exact ⟨.delivery o.start :: tail, s', g', .cons hstep rtail, inv', hnil', hrem'.trans hrem1⟩

private def metaInLaunchPhase (wb : Bool) (s : Nat) : Nat :=
  if s < 12 then 0
  else if s = 12 then 1
  else if s = 13 then 2
  else if s = 14 then 3
  else if s = 15 then 4
  else if s < 24 then 5
  else if s < 42 then 6
  else if wb ∧ s = 42 then 7
  else if wb ∧ s = 43 then 8
  else if s = 42 + intraShift wb then 9
  else if s = 43 + intraShift wb then 10
  else if s < 55 + intraShift wb then 11
  else if s = 55 + intraShift wb then 12
  else if s = 56 + intraShift wb then 13
  else if s = 57 + intraShift wb then 14
  else 15

private def pushInLaunchPhase (s : Nat) : Nat :=
  if s = 0 then 3
  else if s = 1 then 4
  else if s < 12 then 5
  else if s = 12 then 9
  else if s = 13 then 10
  else if s < 25 then 11
  else if s = 25 then 12
  else 13

private theorem metaInLaunchPhase_lt16 (wb : Bool) (s : Nat) : metaInLaunchPhase wb s < 16 := by
  unfold metaInLaunchPhase
  by_cases h0 : s < 12; · rw [if_pos h0]; omega
  rw [if_neg h0]; by_cases h1 : s = 12; · rw [if_pos h1]; omega
  rw [if_neg h1]; by_cases h2 : s = 13; · rw [if_pos h2]; omega
  rw [if_neg h2]; by_cases h3 : s = 14; · rw [if_pos h3]; omega
  rw [if_neg h3]; by_cases h4 : s = 15; · rw [if_pos h4]; omega
  rw [if_neg h4]; by_cases h5 : s < 24; · rw [if_pos h5]; omega
  rw [if_neg h5]; by_cases h6 : s < 42; · rw [if_pos h6]; omega
  rw [if_neg h6]; by_cases h7 : wb ∧ s = 42; · rw [if_pos h7]; omega
  rw [if_neg h7]; by_cases h8 : wb ∧ s = 43; · rw [if_pos h8]; omega
  rw [if_neg h8]; by_cases h9 : s = 42 + intraShift wb; · rw [if_pos h9]; omega
  rw [if_neg h9]; by_cases h10 : s = 43 + intraShift wb; · rw [if_pos h10]; omega
  rw [if_neg h10]; by_cases h11 : s < 55 + intraShift wb; · rw [if_pos h11]; omega
  rw [if_neg h11]; by_cases h12 : s = 55 + intraShift wb; · rw [if_pos h12]; omega
  rw [if_neg h12]; by_cases h13 : s = 56 + intraShift wb; · rw [if_pos h13]; omega
  rw [if_neg h13]; by_cases h14 : s = 57 + intraShift wb; · rw [if_pos h14]; omega
  rw [if_neg h14]; omega

private theorem pushInLaunchPhase_lt16 (s : Nat) : pushInLaunchPhase s < 16 := by
  unfold pushInLaunchPhase
  by_cases h0 : s = 0; · rw [if_pos h0]; omega
  rw [if_neg h0]; by_cases h1 : s = 1; · rw [if_pos h1]; omega
  rw [if_neg h1]; by_cases h2 : s < 12; · rw [if_pos h2]; omega
  rw [if_neg h2]; by_cases h3 : s = 12; · rw [if_pos h3]; omega
  rw [if_neg h3]; by_cases h4 : s = 13; · rw [if_pos h4]; omega
  rw [if_neg h4]; by_cases h5 : s < 25; · rw [if_pos h5]; omega
  rw [if_neg h5]; by_cases h6 : s = 25; · rw [if_pos h6]; omega
  rw [if_neg h6]; omega

private theorem metaInLaunchPhase_eq6 (wb : Bool) {s : Nat} (h1 : 24 ≤ s) (h2 : s < 42) :
    metaInLaunchPhase wb s = 6 := by
  unfold metaInLaunchPhase
  simp only [show ¬(s < 12) by omega, show s ≠ 12 by omega, show s ≠ 13 by omega,
    show s ≠ 14 by omega, show s ≠ 15 by omega, show ¬(s < 24) by omega, h2, ↓reduceIte]

private theorem metaInLaunchPhase_eq11 (wb : Bool) {s : Nat} (h1 : 44 + intraShift wb ≤ s) (h2 : s < 55 + intraShift wb) :
    metaInLaunchPhase wb s = 11 := by
  unfold metaInLaunchPhase
  simp only [show ¬(s < 12) by womega wb, show s ≠ 12 by womega wb, show s ≠ 13 by womega wb,
    show s ≠ 14 by womega wb, show s ≠ 15 by womega wb, show ¬(s < 24) by womega wb,
    show ¬(s < 42) by womega wb, show ¬(wb ∧ s = 42) by intro ⟨hwt, hs⟩; rw [hwt, intraShift_true] at h1; omega,
    show ¬(wb ∧ s = 43) by intro ⟨hwt, hs⟩; rw [hwt, intraShift_true] at h1; omega,
    show s ≠ 42 + intraShift wb by womega wb, show s ≠ 43 + intraShift wb by womega wb, h2, ↓reduceIte]

private theorem pushInLaunchPhase_eq11 {s : Nat} (h1 : 14 ≤ s) (h2 : s < 25) :
    pushInLaunchPhase s = 11 := by
  unfold pushInLaunchPhase
  simp only [show s ≠ 0 by omega, show s ≠ 1 by omega, show ¬(s < 12) by omega,
    show s ≠ 12 by omega, show s ≠ 13 by omega, h2, ↓reduceIte]

private theorem metaInLaunchPhase_ge_elim {wb : Bool} {s ph th : Nat}
    (hs : ph ≤ metaInLaunchPhase wb s)
    (h : (ph ≤ 0 → th ≤ s) ∧ (s = 12 → ph ≤ 1 → th ≤ 12) ∧ (s = 13 → ph ≤ 2 → th ≤ 13) ∧
      (s = 14 → ph ≤ 3 → th ≤ 14) ∧ (s = 15 → ph ≤ 4 → th ≤ 15) ∧
      (16 ≤ s → s < 24 → ph ≤ 5 → th ≤ s) ∧ (24 ≤ s → s < 42 → ph ≤ 6 → th ≤ s) ∧
      (wb = true → s = 42 → ph ≤ 7 → th ≤ 42) ∧ (wb = true → s = 43 → ph ≤ 8 → th ≤ 43) ∧
      (s = 42 + intraShift wb → ph ≤ 9 → th ≤ 42 + intraShift wb) ∧ (s = 43 + intraShift wb → ph ≤ 10 → th ≤ 43 + intraShift wb) ∧
      (44 + intraShift wb ≤ s → s < 55 + intraShift wb → ph ≤ 11 → th ≤ s) ∧ (s = 55 + intraShift wb → ph ≤ 12 → th ≤ 55 + intraShift wb) ∧
      (s = 56 + intraShift wb → ph ≤ 13 → th ≤ 56 + intraShift wb) ∧ (s = 57 + intraShift wb → ph ≤ 14 → th ≤ 57 + intraShift wb) ∧ (58 + intraShift wb ≤ s → th ≤ s)) :
    th ≤ s := by
  unfold metaInLaunchPhase at hs
  by_cases h0 : s < 12; · rw [if_pos h0] at hs; exact h.1 hs
  rw [if_neg h0] at hs
  by_cases h1 : s = 12; · rw [if_pos h1] at hs; subst h1; exact h.2.1 rfl hs
  rw [if_neg h1] at hs
  by_cases h2 : s = 13; · rw [if_pos h2] at hs; subst h2; exact h.2.2.1 rfl hs
  rw [if_neg h2] at hs
  by_cases h3 : s = 14; · rw [if_pos h3] at hs; subst h3; exact h.2.2.2.1 rfl hs
  rw [if_neg h3] at hs
  by_cases h4 : s = 15; · rw [if_pos h4] at hs; subst h4; exact h.2.2.2.2.1 rfl hs
  rw [if_neg h4] at hs
  by_cases h5 : s < 24; · rw [if_pos h5] at hs; exact h.2.2.2.2.2.1 (by omega) h5 hs
  rw [if_neg h5] at hs
  by_cases h6 : s < 42; · rw [if_pos h6] at hs; exact h.2.2.2.2.2.2.1 (by omega) h6 hs
  rw [if_neg h6] at hs
  by_cases h7 : wb ∧ s = 42; · rw [if_pos h7] at hs; exact h7.2 ▸ h.2.2.2.2.2.2.2.1 h7.1 h7.2 hs
  rw [if_neg h7] at hs
  by_cases h8 : wb ∧ s = 43; · rw [if_pos h8] at hs; exact h8.2 ▸ h.2.2.2.2.2.2.2.2.1 h8.1 h8.2 hs
  rw [if_neg h8] at hs
  by_cases h9 : s = 42 + intraShift wb; · rw [if_pos h9] at hs; exact h9 ▸ h.2.2.2.2.2.2.2.2.2.1 h9 hs
  rw [if_neg h9] at hs
  by_cases h10 : s = 43 + intraShift wb; · rw [if_pos h10] at hs; exact h10 ▸ h.2.2.2.2.2.2.2.2.2.2.1 h10 hs
  rw [if_neg h10] at hs
  by_cases h11 : s < 55 + intraShift wb; · rw [if_pos h11] at hs; exact h.2.2.2.2.2.2.2.2.2.2.2.1 (by cases wb with | false => simp only [intraShift_false] at h9 h10 ⊢; omega | true => have : s ≠ 42 := fun hs => h7 ⟨rfl, hs⟩; have : s ≠ 43 := fun hs => h8 ⟨rfl, hs⟩; simp only [intraShift_true] at h9 h10 ⊢; omega) h11 hs
  rw [if_neg h11] at hs
  by_cases h12 : s = 55 + intraShift wb; · rw [if_pos h12] at hs; exact h12 ▸ h.2.2.2.2.2.2.2.2.2.2.2.2.1 h12 hs
  rw [if_neg h12] at hs
  by_cases h13 : s = 56 + intraShift wb; · rw [if_pos h13] at hs; exact h13 ▸ h.2.2.2.2.2.2.2.2.2.2.2.2.2.1 h13 hs
  rw [if_neg h13] at hs
  by_cases h14 : s = 57 + intraShift wb; · rw [if_pos h14] at hs; exact h14 ▸ h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 h14 hs
  rw [if_neg h14] at hs
  exact h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 (by womega wb)

private theorem pushInLaunchPhase_ge_elim {s ph th : Nat}
    (hs : ph ≤ pushInLaunchPhase s)
    (h : (s = 0 → ph ≤ 3 → th ≤ 0) ∧ (s = 1 → ph ≤ 4 → th ≤ 1) ∧
      (2 ≤ s → s < 12 → ph ≤ 5 → th ≤ s) ∧ (s = 12 → ph ≤ 9 → th ≤ 12) ∧
      (s = 13 → ph ≤ 10 → th ≤ 13) ∧ (14 ≤ s → s < 25 → ph ≤ 11 → th ≤ s) ∧
      (s = 25 → ph ≤ 12 → th ≤ 25) ∧ (26 ≤ s → th ≤ s)) :
    th ≤ s := by
  unfold pushInLaunchPhase at hs
  by_cases h0 : s = 0; · rw [if_pos h0] at hs; subst h0; exact h.1 rfl hs
  rw [if_neg h0] at hs
  by_cases h1 : s = 1; · rw [if_pos h1] at hs; subst h1; exact h.2.1 rfl hs
  rw [if_neg h1] at hs
  by_cases h2 : s < 12; · rw [if_pos h2] at hs; exact h.2.2.1 (by omega) h2 hs
  rw [if_neg h2] at hs
  by_cases h3 : s = 12; · rw [if_pos h3] at hs; subst h3; exact h.2.2.2.1 rfl hs
  rw [if_neg h3] at hs
  by_cases h4 : s = 13; · rw [if_pos h4] at hs; subst h4; exact h.2.2.2.2.1 rfl hs
  rw [if_neg h4] at hs
  by_cases h5 : s < 25; · rw [if_pos h5] at hs; exact h.2.2.2.2.2.1 (by omega) h5 hs
  rw [if_neg h5] at hs
  by_cases h6 : s = 25; · rw [if_pos h6] at hs; subst h6; exact h.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h6] at hs
  exact h.2.2.2.2.2.2.2 (by omega)

private def metaPhaseRank (wb : Bool) (K k : Nat) : Nat :=
  if k ≥ K * metaSteps wb then K * 16 else (k / metaSteps wb) * 16 + metaInLaunchPhase wb (k % metaSteps wb)

private def pushPhaseRank (K k : Nat) : Nat :=
  if k ≥ K * 27 then K * 16 else (k / 27) * 16 + pushInLaunchPhase (k % 27)

private theorem metaPhaseRank_lt (wb : Bool) (K k : Nat) (hk : k < K * metaSteps wb) : metaPhaseRank wb K k < K * 16 := by
  unfold metaPhaseRank; rw [if_neg (by omega)]
  have h1 := metaInLaunchPhase_lt16 wb (k % metaSteps wb); womega wb

private theorem pushPhaseRank_lt (K k : Nat) (hk : k < K * 27) : pushPhaseRank K k < K * 16 := by
  unfold pushPhaseRank; rw [if_neg (by omega)]
  have h1 := pushInLaunchPhase_lt16 (k % 27); omega

private theorem metaPhaseRank_ge_bound {wb : Bool} {K k l ph th : Nat} (hlK : l < K)
    (hle : l * 16 + ph ≤ metaPhaseRank wb K k) (hph : ph < 16) (hth : th < metaSteps wb)
    (hstep : ∀ s < metaSteps wb, ph ≤ metaInLaunchPhase wb s → th ≤ s) :
    l * metaSteps wb + th ≤ k := by
  unfold metaPhaseRank at hle
  by_cases hge : k ≥ K * metaSteps wb
  · womega wb
  · rw [if_neg hge] at hle
    have hlt16 := metaInLaunchPhase_lt16 wb (k % metaSteps wb)
    have hdiv : l ≤ k / metaSteps wb := by omega
    rcases Nat.eq_or_lt_of_le hdiv with hEq | hLt
    · have hphle : ph ≤ metaInLaunchPhase wb (k % metaSteps wb) := by omega
      have hmod := hstep (k % metaSteps wb) (Nat.mod_lt _ (metaSteps_pos wb)) hphle
      womega wb
    · womega wb

private theorem pushPhaseRank_ge_bound {K k l ph th : Nat} (hlK : l < K)
    (hle : l * 16 + ph ≤ pushPhaseRank K k) (hph : ph < 16) (hth : th < 27)
    (hstep : ∀ s < 27, ph ≤ pushInLaunchPhase s → th ≤ s) :
    l * 27 + th ≤ k := by
  unfold pushPhaseRank at hle
  by_cases hge : k ≥ K * 27
  · omega
  · rw [if_neg hge] at hle
    have hlt16 := pushInLaunchPhase_lt16 (k % 27)
    have hdiv : l ≤ k / 27 := by omega
    rcases Nat.eq_or_lt_of_le hdiv with hEq | hLt
    · have hphle : ph ≤ pushInLaunchPhase (k % 27) := by omega
      have hmod := hstep (k % 27) (Nat.mod_lt _ (by decide)) hphle
      omega
    · omega

private theorem remSteps_after_step_lt {wb K reach p w L init g s g' s' a}
    (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s) (inv' : FwdInvAt wb K reach p w L init g' s')
    (hstep : step L s (.agent a) s') :
    remSteps wb K g' < remSteps wb K g := by
  have hpcOther : ∀ a', a' ≠ a → s'.pc a' = s.pc a' := fun a' hne => by
    cases hstep with
    | segment _ _ _ _ _ => simp [Function.update_of_ne hne]
    | fire _ _ _ => simp [Function.update_of_ne hne]
  have hstepAdv : ∀ r : Fin 4,
      (a = metaCta r → remRank wb K g' r < remRank wb K g r) ∧
      (a = pushCta r → remRank wb K g' r < remRank wb K g r) ∧
      (a ≠ metaCta r ∧ a ≠ pushCta r → remRank wb K g' r = remRank wb K g r) := by
    intro r
    refine ⟨fun ha => ?_, fun ha => ?_, fun ⟨h1, h2⟩ => ?_⟩
    · subst ha
      have hpEq := ghost_push_eq_of_pc_eq inv' inv r (hpcOther (pushCta r) (Ne.symm (metaCta_ne_pushCta r r)))
      have hb := inv.mBounds r
      cases hstep with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with hpcEq; subst hpcEq
          have hupd : Function.update s.pc (metaCta r)
              ((L.program (metaCta r)).next (g.mEmit r) s.mem).cursor (metaCta r) =
              ((L.program (metaCta r)).next (g.mEmit r) s.mem).cursor :=
            Function.update_self _ _ _
          by_cases hlt : g.mEmit r < K * metaSteps wb
          · have hnext : ((L.program (metaCta r)).next (g.mEmit r) s.mem).cursor =
                some (.waiting (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit [] (fun _ => g.mEmit r + 1)) := by
              rw [hL.program_eq]
              change (match (planOfAt wb false K FwdFlags.repaired p (metaCta r))[g.mEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.mEmit r + 1) | none => Next.finish).cursor = _
              simp only [planOfAt, agentRole_metaCta, ↓reduceIte, metaPlanAt_getElem?, if_pos hlt]; rfl
            rcases inv'.pcMeta r with ⟨_, hpc'⟩ | ⟨_, hse', hpc'⟩ | ⟨_, _, hpc'⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; injection hpc' with h2'; injection h2' with _ _ hk
              have h0 := congrFun hk []
              unfold remRank; rw [hpEq.1, hpEq.2]; womega wb
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
          · have hnext : ((L.program (metaCta r)).next (g.mEmit r) s.mem).cursor = none := by
              rw [hL.program_eq]
              change (match (planOfAt wb false K FwdFlags.repaired p (metaCta r))[g.mEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.mEmit r + 1) | none => Next.finish).cursor = none
              simp only [planOfAt, agentRole_metaCta, ↓reduceIte, metaPlanAt_getElem?, if_neg hlt]; rfl
            rcases inv'.pcMeta r with ⟨_, hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨he', hs', _⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · unfold remRank; rw [hpEq.1, hpEq.2]; womega wb
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
      | @fire _ _ _ _ _ _ atPC _ _ =>
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with _ _ hk; subst hk
          have hupd : Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) (metaCta r) =
              some (.ready (g.mEmit r + 1)) := Function.update_self _ _ _
          rcases inv'.pcMeta r with ⟨hse', hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨_, _, hpc'⟩
          · dsimp only at hpc'; rw [hupd] at hpc'; injection hpc' with h2'; injection h2' with h3'
            unfold remRank; rw [hpEq.1, hpEq.2]; womega wb
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
        · rw [atPC] at hpc; cases hpc
    · subst ha
      have hmEq := ghost_meta_eq_of_pc_eq inv' inv r (hpcOther (metaCta r) (metaCta_ne_pushCta r r))
      have hb := inv.pBounds r
      cases hstep with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with hpcEq; subst hpcEq
          have hupd : Function.update s.pc (pushCta r)
              ((L.program (pushCta r)).next (g.pEmit r) s.mem).cursor (pushCta r) =
              ((L.program (pushCta r)).next (g.pEmit r) s.mem).cursor :=
            Function.update_self _ _ _
          by_cases hlt : g.pEmit r < K * 27
          · have hnext : ((L.program (pushCta r)).next (g.pEmit r) s.mem).cursor =
                some (.waiting (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.pEmit r + 1)) := by
              rw [hL.program_eq]
              change (match (planOfAt wb false K FwdFlags.repaired p (pushCta r))[g.pEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.pEmit r + 1) | none => Next.finish).cursor = _
              simp only [planOfAt, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?, if_pos hlt]; rfl
            rcases inv'.pcPush r with ⟨_, hpc'⟩ | ⟨_, hse', hpc'⟩ | ⟨_, _, hpc'⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; injection hpc' with h2'; injection h2' with _ _ hk
              have h0 := congrFun hk []
              unfold remRank; rw [hmEq.1, hmEq.2]; womega wb
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
          · have hnext : ((L.program (pushCta r)).next (g.pEmit r) s.mem).cursor = none := by
              rw [hL.program_eq]
              change (match (planOfAt wb false K FwdFlags.repaired p (pushCta r))[g.pEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.pEmit r + 1) | none => Next.finish).cursor = none
              simp only [planOfAt, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?, if_neg hlt]; rfl
            rcases inv'.pcPush r with ⟨_, hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨he', hs', _⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · unfold remRank; rw [hmEq.1, hmEq.2]; womega wb
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
      | @fire _ _ _ _ _ _ atPC _ _ =>
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with _ _ hk; subst hk
          have hupd : Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) (pushCta r) =
              some (.ready (g.pEmit r + 1)) := Function.update_self _ _ _
          rcases inv'.pcPush r with ⟨hse', hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨_, _, hpc'⟩
          · dsimp only at hpc'; rw [hupd] at hpc'; injection hpc' with h2'; injection h2' with h3'
            unfold remRank; rw [hmEq.1, hmEq.2]; womega wb
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
        · rw [atPC] at hpc; cases hpc
    · have hmEq := ghost_meta_eq_of_pc_eq inv' inv r (hpcOther (metaCta r) (Ne.symm h1))
      have hpEq := ghost_push_eq_of_pc_eq inv' inv r (hpcOther (pushCta r) (Ne.symm h2))
      unfold remRank; rw [hmEq.1, hmEq.2, hpEq.1, hpEq.2]
  cases hr : agentRole a with
  | none =>
    have hnone := inv.pcNone a hr
    cases hstep with
    | segment atPC _ _ _ _ => rw [hnone] at atPC; cases atPC
    | fire atPC _ _ => rw [hnone] at atPC; cases atPC
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      have hlt := (hstepAdv r).2.1 rfl
      have hne : ∀ r', r' ≠ r → remRank wb K g' r' = remRank wb K g r' := fun r' hne =>
        (hstepAdv r').2.2 ⟨Ne.symm (metaCta_ne_pushCta r' r), fun h => hne (pushCta_inj h).symm⟩
      rcases fin4_cases r with rfl | rfl | rfl | rfl <;> unfold remSteps <;>
        (try rw [hne 0 (by decide)]) <;> (try rw [hne 1 (by decide)]) <;>
        (try rw [hne 2 (by decide)]) <;> (try rw [hne 3 (by decide)]) <;> womega wb
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      have hlt := (hstepAdv r).1 rfl
      have hne : ∀ r', r' ≠ r → remRank wb K g' r' = remRank wb K g r' := fun r' hne =>
        (hstepAdv r').2.2 ⟨fun h => hne (metaCta_inj h).symm, metaCta_ne_pushCta r r'⟩
      rcases fin4_cases r with rfl | rfl | rfl | rfl <;> unfold remSteps <;>
        (try rw [hne 0 (by decide)]) <;> (try rw [hne 1 (by decide)]) <;>
        (try rw [hne 2 (by decide)]) <;> (try rw [hne 3 (by decide)]) <;> womega wb

private theorem pushDelivSum_ge {K : Nat} {g : Ghost} (r : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' < l, ∀ d : Fin 4, g.deliv (.data l' r d) = true)
    (hcur0 : ∀ d : Fin 4, nodeOf d = 0 → g.deliv (.data l r d) = true) :
    4 * l + 2 ≤ pushDelivSum K g r := by
  have hprev_sum : ∀ k ≤ l,
      ((List.range k).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [hprev j (by omega) 0, hprev j (by omega) 1, hprev j (by omega) 2, hprev j (by omega) 3, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * l + 2 ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      by_cases heq : m = l
      · subst heq
        rw [hprev_sum m (Nat.le_refl _)]
        simp only [hcur0 0 (by decide), hcur0 1 (by decide), b2n, ↓reduceIte]; omega
      · have := ih (by omega); omega
  exact hmono K (by omega)

private theorem pushDelivSum_ge4 {K : Nat} {g : Ghost} (r : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' ≤ l, ∀ d : Fin 4, g.deliv (.data l' r d) = true) :
    4 * l + 4 ≤ pushDelivSum K g r := by
  have hprev_sum : ∀ k ≤ l + 1,
      ((List.range k).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [hprev j (by omega) 0, hprev j (by omega) 1, hprev j (by omega) 2, hprev j (by omega) 3, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * (l + 1) ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases heq : m = l
      · subst heq; rw [hprev_sum (m + 1) (Nat.le_refl _)]
      · rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
        have := ih (by omega); omega
  unfold pushDelivSum
  have := hmono K (by omega); omega

private theorem fwdDelivSum_ge2 {K : Nat} {g : Ghost} (rl : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' < l, ∀ sn dLr : Fin 2, g.deliv (.fwd l' (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = true)
    (hcur0 : ∀ sn : Fin 2, g.deliv (.fwd l (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) 0)) = true) :
    4 * l + 2 ≤ fwdDelivSum K g rl := by
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  have hprev_sum : ∀ k ≤ l,
      ((List.range k).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [s0, s1, d0, d1, hprev j (by omega) 0 0, hprev j (by omega) 1 0,
            hprev j (by omega) 0 1, hprev j (by omega) 1 1, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * l + 2 ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      by_cases heq : m = l
      · subst heq
        rw [hprev_sum m (Nat.le_refl _)]
        simp only [s0, s1, d0, hcur0 0, hcur0 1, b2n, ↓reduceIte]; omega
      · have := ih (by omega); omega
  exact hmono K (by omega)

private theorem fwdDelivSum_ge4 {K : Nat} {g : Ghost} (rl : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' ≤ l, ∀ sn dLr : Fin 2, g.deliv (.fwd l' (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = true) :
    4 * l + 4 ≤ fwdDelivSum K g rl := by
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  have hprev_sum : ∀ k ≤ l + 1,
      ((List.range k).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [s0, s1, d0, d1, hprev j (by omega) 0 0, hprev j (by omega) 1 0,
            hprev j (by omega) 0 1, hprev j (by omega) 1 1, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * (l + 1) ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases heq : m = l
      · subst heq; rw [hprev_sum (m + 1) (Nat.le_refl _)]
      · rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
        have := ih (by omega); omega
  unfold fwdDelivSum; dsimp only
  have := hmono K (by omega); omega

private theorem meta_wait_enabled_at_min {K reach p w init g s}
    (inv : FwdInvAt wb K reach p w L init g s) (hnil : s.pending = [])
    (M : Nat) (r : Fin 4) (hMr : M = metaPhaseRank wb K (g.mEmit r)) (hMlt : M < K * 16)
    (hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank wb K (g.mEmit r'))
    (hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r'))
    {c cmp n m actual}
    (hev : (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit.event = .wait c cmp n m)
    (hread : s.count? L.initialCount c = some actual) :
    cmp.holds actual n := by
  have hAllDelivOfInit : ∀ tag : TxTag, tag.launch < K → tagInitAt wb g tag = true → g.deliv tag = true := by
    intro tag hlK hti
    cases hd : g.deliv tag with
    | true => rfl
    | false => obtain ⟨o, ho, _, _, _⟩ := inv.pendingOfTag tag hlK hti hd; rw [hnil] at ho; cases ho
  have hltK : g.mEmit r < K * metaSteps wb := by
    by_contra hge; unfold metaPhaseRank at hMr; rw [if_pos (by womega wb)] at hMr; womega wb
  set l := g.mEmit r / metaSteps wb with hlEq
  have hlK : l < K := by womega wb
  have hMr' : M = l * 16 + metaInLaunchPhase wb (g.mEmit r % metaSteps wb) := by
    unfold metaPhaseRank at hMr; rw [if_neg (by womega wb)] at hMr; exact hMr
  have hval := metaStepKindAt_stepValAt wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
  unfold metaRepStepAt metaStepAt metaFlagStep at hev
  simp only [Bool.false_eq_true, ↓reduceIte] at hev
  unfold metaStepKindAt at hval
  cases hk : metaStepKind (metaEmbed wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) <;>
    rw [hk] at hval hev <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hev
  case metaPut => split_ifs at hev <;> simp [mkStep] at hev
  all_goals simp [mkStep] at hev
  case peOpenWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = peBarCountAt wb g := by rw [← inv.cntPeBar]; simpa [Machine.count?, peBar] using hread.symm
    subst hact
    have hph : g.mEmit r % metaSteps wb = 13 := by simpa [stepValAt] using hval.symm
    have hM2 : M = l * 16 + 2 := by rw [hMr', hph]; rfl
    have hge : ∀ r' : Fin 4, 2 * l + 1 ≤ metaPeArrAt wb true (g.mEmit r') := fun r' => by
      have h13 : l * metaSteps wb + 13 ≤ g.mEmit r' := metaPhaseRank_ge_bound hlK (hM2 ▸ hMetaGe r') (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
      unfold metaPeArrAt; simp only [↓reduceIte]; have := Nat.div_add_mod (g.mEmit r') (metaSteps wb); split_ifs <;> womega wb
    have h0 := hge 0; have h1 := hge 1; have h2 := hge 2; have h3 := hge 3
    simp only [Cmp.holds, peBarCountAt]; womega wb
  case gr1Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = gridBarCountAt wb g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % metaSteps wb = 15 := by simpa [stepValAt] using hval.symm
    have hM4 : M = l * 16 + 4 := by rw [hMr', hph]; rfl
    have hm15 : l * metaSteps wb + 15 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM4 ▸ hMetaGe r) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hp1 : l * 27 + 1 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM4 ▸ hPushGe r) (by womega wb) (by womega wb) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    simp only [Cmp.holds, gridBarCountAt, metaGridArrAt, pushGridArrCore]; split_ifs <;> womega wb
  case metaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % metaSteps wb = 24 + 2 * src.val + kk.val := by simpa [stepValAt] using hval.symm
    have hM6 : M = l * 16 + 6 := by
      rw [hMr', hph, metaInLaunchPhase_eq6 wb (by womega wb) (by have := src.isLt; have := kk.isLt; womega wb)]
    have hsrc24 : l * metaSteps wb + 24 ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM6 ▸ hMetaGe src) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hti : tagInitAt wb g (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; womega wb)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; womega wb⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCntAt wb (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCntAt; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> womega wb
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; womega wb
    have hw : sigWriteCntAt wb g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCntAt wb g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; womega wb
        unfold sigWriteCntAt; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by womega wb⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; womega wb)
        have hk' : (⟨idx12.val % 2, by womega wb⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; womega wb)
        rw [hs, hk']; exact hmdc
      womega wb
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case computeOutRelayWait0 =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % metaSteps wb = 32 := by simpa [stepValAt] using hval.symm
    have hM6 : M = l * 16 + 6 := by rw [hMr', hph]; rfl
    have hp12 : l * 27 + 12 ≤ g.pEmit (rankOf 0 (localRankOf r)) := pushPhaseRank_ge_bound hlK (hM6 ▸ hPushGe (rankOf 0 (localRankOf r))) (by womega wb) (by womega wb) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    let idx12 : Fin 12 := ⟨8, by decide⟩
    have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
    have hz : sigZeroCntAt wb (g.mEmit r) idx12 = l + 1 := by unfold sigZeroCntAt; dsimp only [idx12]; split_ifs <;> womega wb
    have hw : sigWriteCntAt wb g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCntAt wb g r idx12 := by
        unfold sigWriteCntAt; rw [dif_neg (by decide), dif_pos (by decide)]
        dsimp only [idx12]; change l + 1 ≤ relayBumpCnt (g.pEmit (rankOf 0 (localRankOf r))) (nodeOf r); unfold relayBumpCnt; have := Nat.div_add_mod (g.pEmit (rankOf 0 (localRankOf r))) 27; split_ifs <;> womega wb
      womega wb
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case relayWait1 =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % metaSteps wb = 33 := by simpa [stepValAt] using hval.symm
    have hM6 : M = l * 16 + 6 := by rw [hMr', hph]; rfl
    have hp12 : l * 27 + 12 ≤ g.pEmit (rankOf 1 (localRankOf r)) := pushPhaseRank_ge_bound hlK (hM6 ▸ hPushGe (rankOf 1 (localRankOf r))) (by womega wb) (by womega wb) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    let idx12 : Fin 12 := ⟨9, by decide⟩
    have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
    have hz : sigZeroCntAt wb (g.mEmit r) idx12 = l + 1 := by unfold sigZeroCntAt; dsimp only [idx12]; split_ifs <;> womega wb
    have hw : sigWriteCntAt wb g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCntAt wb g r idx12 := by
        unfold sigWriteCntAt; rw [dif_neg (by decide), dif_pos (by decide)]
        dsimp only [idx12]; change l + 1 ≤ relayBumpCnt (g.pEmit (rankOf 1 (localRankOf r))) (nodeOf r); unfold relayBumpCnt; have := Nat.div_add_mod (g.pEmit (rankOf 1 (localRankOf r))) 27; split_ifs <;> womega wb
      womega wb
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case fwdQuiet dLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.fwdDelivEq r]
    rcases fin2_cases dLr with rfl | rfl
    · have hph : g.mEmit r % metaSteps wb = 36 := by simpa [stepValAt] using hval.symm
      have hge := fwdDelivSum_ge2 r l hlK
        (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; womega wb) (by
          simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> womega wb))
        (fun sn => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; womega wb) (by
          simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          have := sn.isLt; womega wb))
      simp only [Cmp.holds, ↓reduceIte]; womega wb
    · have hph : g.mEmit r % metaSteps wb = 40 := by simpa [stepValAt] using hval.symm
      have hge := fwdDelivSum_ge4 r l hlK
        (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; womega wb) (by
          simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> womega wb))
      simp only [Cmp.holds, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]; womega wb
  case intraBarWait =>
    have hwt : wb = true := metaStepKindAt_eq_intraBarWait_imp hk
    subst hwt
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = intraBarCountAt true g (nodeOf r) := by rw [← inv.cntIntraBar (nodeOf r)]; simpa [Machine.count?, intraBar] using hread.symm
    subst hact
    have hph : g.mEmit r % metaSteps true = 43 := by simpa [stepValAt] using hval.symm
    have hM8 : M = l * 16 + 8 := by rw [hMr', hph]; rfl
    have h0 : l * metaSteps true + 43 ≤ g.mEmit (rankOf (nodeOf r) 0) := metaPhaseRank_ge_bound hlK (hM8 ▸ hMetaGe (rankOf (nodeOf r) 0)) (by omega) (by simp [metaSteps_true]) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega⟩))
    have h1 : l * metaSteps true + 43 ≤ g.mEmit (rankOf (nodeOf r) 1) := metaPhaseRank_ge_bound hlK (hM8 ▸ hMetaGe (rankOf (nodeOf r) 1)) (by omega) (by simp [metaSteps_true]) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega, by simp [intraShift_true]; try omega⟩))
    simp only [Cmp.holds, intraBarCountAt, metaIntraArrAt, ↓reduceIte, metaSteps_true] at h0 h1 ⊢; split_ifs <;> omega
  case gr2Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = gridBarCountAt wb g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % metaSteps wb = (43 + intraShift wb) := by simpa [stepValAt] using hval.symm
    have hM10 : M = l * 16 + 10 := by rw [hMr', hph]; rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> rfl
    have hm45 : l * metaSteps wb + (43 + intraShift wb) ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM10 ▸ hMetaGe r) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hp13 : l * 27 + 13 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM10 ▸ hPushGe r) (by womega wb) (by womega wb) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    simp only [Cmp.holds, gridBarCountAt, metaGridArrAt, pushGridArrCore]; split_ifs <;> womega wb
  case fwdWait srcLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % metaSteps wb = (44 + intraShift wb) + srcLr.val := by simpa [stepValAt] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, metaInLaunchPhase_eq11 wb (by womega wb) (by have := srcLr.isLt; womega wb)]
    let rl := rankOf (nodeOf r) srcLr
    have hrl46 : l * metaSteps wb + (44 + intraShift wb) ≤ g.mEmit rl := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe rl) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; womega wb⟩
    have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
    have hz : sigZeroCntAt wb (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCntAt; dsimp only [idx12]; have := srcLr.isLt; split_ifs <;> womega wb
    have hw : sigWriteCntAt wb g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCntAt wb g r idx12 := by
        unfold sigWriteCntAt; rw [dif_neg (by dsimp only [idx12]; womega wb), dif_neg (by dsimp only [idx12]; womega wb)]
        have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; womega wb⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only [idx12]; womega wb)
        rw [hlr]; unfold fwdBumpCntAt; dsimp only [rl] at hrl46; split_ifs <;> womega wb
      womega wb
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case c14MetaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % metaSteps wb = (46 + intraShift wb) + 2 * src.val + kk.val := by simpa [stepValAt] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, metaInLaunchPhase_eq11 wb (by womega wb) (by have := src.isLt; have := kk.isLt; womega wb)]
    have hsrc46 : l * metaSteps wb + (44 + intraShift wb) ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe src) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hti : tagInitAt wb g (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; womega wb)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; womega wb⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCntAt wb (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCntAt; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> womega wb
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; womega wb
    have hw : sigWriteCntAt wb g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCntAt wb g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; womega wb
        unfold sigWriteCntAt; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by womega wb⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; womega wb)
        have hk' : (⟨idx12.val % 2, by womega wb⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; womega wb)
        rw [hs, hk']; exact hmdc
      womega wb
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case localCopy0C7Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.fwdDelivEq r]
    have hph : g.mEmit r % metaSteps wb = (54 + intraShift wb) := by simpa [stepValAt] using hval.symm
    have hge := fwdDelivSum_ge4 r l hlK
      (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; womega wb) (by
        simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq,
          relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
        rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> womega wb))
    simp only [Cmp.holds]; womega wb
  case gr3Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = gridBarCountAt wb g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % metaSteps wb = (56 + intraShift wb) := by simpa [stepValAt] using hval.symm
    have hM13 : M = l * 16 + 13 := by rw [hMr', hph]; rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> rfl
    have hm58 : l * metaSteps wb + (56 + intraShift wb) ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM13 ▸ hMetaGe r) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hp26 : l * 27 + 26 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM13 ▸ hPushGe r) (by womega wb) (by womega wb) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    simp only [Cmp.holds, gridBarCountAt, metaGridArrAt, pushGridArrCore]; split_ifs <;> womega wb
  case peCloseWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = peBarCountAt wb g := by rw [← inv.cntPeBar]; simpa [Machine.count?, peBar] using hread.symm
    subst hact
    have hph : g.mEmit r % metaSteps wb = (58 + intraShift wb) := by simpa [stepValAt] using hval.symm
    have hM15 : M = l * 16 + 15 := by rw [hMr', hph]; rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> rfl
    have hge : ∀ r' : Fin 4, 2 * l + 2 ≤ metaPeArrAt wb true (g.mEmit r') := fun r' => by
      have h60 : l * metaSteps wb + (58 + intraShift wb) ≤ g.mEmit r' := metaPhaseRank_ge_bound hlK (hM15 ▸ hMetaGe r') (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
      unfold metaPeArrAt; simp only [↓reduceIte]; have := Nat.div_add_mod (g.mEmit r') (metaSteps wb); split_ifs <;> womega wb
    have h0 := hge 0; have h1 := hge 1; have h2 := hge 2; have h3 := hge 3
    simp only [Cmp.holds, peBarCountAt, peCloseThresh, ↓reduceIte]; womega wb

private theorem push_wait_enabled_at_min {K reach p w init g s}
    (inv : FwdInvAt wb K reach p w L init g s) (hnil : s.pending = [])
    (M : Nat) (r : Fin 4) (hMr : M = pushPhaseRank K (g.pEmit r)) (hMlt : M < K * 16)
    (hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank wb K (g.mEmit r'))
    (hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r'))
    {c cmp n m actual}
    (hev : (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.event = .wait c cmp n m)
    (hread : s.count? L.initialCount c = some actual) :
    cmp.holds actual n := by
  have hAllDelivOfInit : ∀ tag : TxTag, tag.launch < K → tagInitAt wb g tag = true → g.deliv tag = true := by
    intro tag hlK hti
    cases hd : g.deliv tag with
    | true => rfl
    | false => obtain ⟨o, ho, _, _, _⟩ := inv.pendingOfTag tag hlK hti hd; rw [hnil] at ho; cases ho
  have hltK : g.pEmit r < K * 27 := by
    by_contra hge; unfold pushPhaseRank at hMr; rw [if_pos (by womega wb)] at hMr; womega wb
  let l := g.pEmit r / 27
  have hlK : l < K := by womega wb
  have hMr' : M = l * 16 + pushInLaunchPhase (g.pEmit r % 27) := by
    unfold pushPhaseRank at hMr; rw [if_neg (by womega wb)] at hMr; exact hMr
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  unfold pushRepStep pushFlagStep at hev
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hev <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hev <;>
    simp [mkStep] at hev
  case gr1Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = gridBarCountAt wb g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 1 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM4 : M = l * 16 + 4 := by rw [hMr', hph]; rfl
    have hm15 : l * metaSteps wb + 15 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM4 ▸ hMetaGe r) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hp1 : l * 27 + 1 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM4 ▸ hPushGe r) (by womega wb) (by womega wb) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    simp only [Cmp.holds, gridBarCountAt, metaGridArrAt, pushGridArrCore]; split_ifs <;> womega wb
  case hop1Quiet tn =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.pushDelivEq r]
    rcases fin2_cases tn with rfl | rfl
    · have hph : g.pEmit r % 27 = 5 := by simpa [PushStepKind.stepVal] using hval.symm
      have hge := pushDelivSum_ge r l hlK
        (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; womega wb) (by
          simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
          rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> womega wb))
        (fun d hnd => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; womega wb) (by
          simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq, hnd, ↓reduceIte]
          have := (localRankOf d).isLt; womega wb))
      simp only [Cmp.holds, ↓reduceIte]; womega wb
    · have hph : g.pEmit r % 27 = 10 := by simpa [PushStepKind.stepVal] using hval.symm
      have hge := pushDelivSum_ge4 r l hlK
        (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; womega wb) (by
          simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
          rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> womega wb))
      simp only [Cmp.holds, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]; womega wb
  case gr2Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = gridBarCountAt wb g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 13 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM10 : M = l * 16 + 10 := by rw [hMr', hph]; rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> rfl
    have hm45 : l * metaSteps wb + (43 + intraShift wb) ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM10 ▸ hMetaGe r) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hp13 : l * 27 + 13 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM10 ▸ hPushGe r) (by womega wb) (by womega wb) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    simp only [Cmp.holds, gridBarCountAt, metaGridArrAt, pushGridArrCore]; split_ifs <;> womega wb
  case fwdWait srcLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.pEmit r % 27 = 14 + srcLr.val := by simpa [PushStepKind.stepVal] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, pushInLaunchPhase_eq11 (by womega wb) (by have := srcLr.isLt; womega wb)]
    let rl := rankOf (nodeOf r) srcLr
    have hrl46 : l * metaSteps wb + (44 + intraShift wb) ≤ g.mEmit rl := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe rl) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hm44 : l * metaSteps wb + (42 + intraShift wb) < g.mEmit r := (inv.ordGr2P l r (by have := srcLr.isLt; womega wb)).1
    have hm58 : g.mEmit r ≤ l * metaSteps wb + (56 + intraShift wb) := by
      by_contra hgt
      have hp25 := (inv.ordGr3M l r (by womega wb)).1
      have := srcLr.isLt; womega wb
    let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; womega wb⟩
    have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
    have hz : sigZeroCntAt wb (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCntAt; dsimp only [idx12]; have := srcLr.isLt; split_ifs <;> womega wb
    have hw : sigWriteCntAt wb g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCntAt wb g r idx12 := by
        unfold sigWriteCntAt; rw [dif_neg (by dsimp only [idx12]; womega wb), dif_neg (by dsimp only [idx12]; womega wb)]
        have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; womega wb⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only [idx12]; womega wb)
        rw [hlr]; unfold fwdBumpCntAt; dsimp only [rl] at hrl46; split_ifs <;> womega wb
      womega wb
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case c14MetaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.pEmit r % 27 = 16 + 2 * src.val + kk.val := by simpa [PushStepKind.stepVal] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, pushInLaunchPhase_eq11 (by womega wb) (by have := src.isLt; have := kk.isLt; womega wb)]
    have hsrc46 : l * metaSteps wb + (44 + intraShift wb) ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe src) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hti : tagInitAt wb g (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; womega wb)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    have hm44 : l * metaSteps wb + (42 + intraShift wb) < g.mEmit r := (inv.ordGr2P l r (by have := src.isLt; have := kk.isLt; womega wb)).1
    have hm58 : g.mEmit r ≤ l * metaSteps wb + (56 + intraShift wb) := by
      by_contra hgt
      have hp25 := (inv.ordGr3M l r (by womega wb)).1
      have := src.isLt; have := kk.isLt; womega wb
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; womega wb⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCntAt wb (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCntAt; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> womega wb
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; womega wb
    have hw : sigWriteCntAt wb g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCntAt wb g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; womega wb
        unfold sigWriteCntAt; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by womega wb⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; womega wb)
        have hk' : (⟨idx12.val % 2, by womega wb⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; womega wb)
        rw [hs, hk']; exact hmdc
      womega wb
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case localCopy1C7Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.pushDelivEq r]
    have hph : g.pEmit r % 27 = 24 := by simpa [PushStepKind.stepVal] using hval.symm
    have hge := pushDelivSum_ge4 r l hlK
      (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; womega wb) (by
        simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq]
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> womega wb))
    simp only [Cmp.holds]; womega wb
  case gr3Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = gridBarCountAt wb g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 26 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM13 : M = l * 16 + 13 := by rw [hMr', hph]; rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> rfl
    have hm58 : l * metaSteps wb + (56 + intraShift wb) ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM13 ▸ hMetaGe r) (by womega wb) (by womega wb) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    have hp26 : l * 27 + 26 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM13 ▸ hPushGe r) (by womega wb) (by womega wb) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb, by womega wb⟩))
    simp only [Cmp.holds, gridBarCountAt, metaGridArrAt, pushGridArrCore]; split_ifs <;> womega wb

private theorem step_when_no_pending {wb K reach p w L init g s sched} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay)
    (run : Run L (L.initial init) sched s)
    (inv : FwdInvAt wb K reach p w L init g s) (hnil : s.pending = []) (hrem : 0 < remSteps wb K g) :
    ∃ a next, step L s (.agent a) next := by
  have hreadyOr : (∃ a pc, s.pc a = some (.ready pc)) ∨
      (∀ r : Fin 4, s.pc (metaCta r) ≠ none → g.mEmit r < K * metaSteps wb ∧ g.mSeg r = g.mEmit r + 1 ∧
        s.pc (metaCta r) = some (.waiting (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit [] (fun _ => g.mEmit r + 1))) ∧
      (∀ r : Fin 4, s.pc (pushCta r) ≠ none → g.pEmit r < K * 27 ∧ g.pSeg r = g.pEmit r + 1 ∧
        s.pc (pushCta r) = some (.waiting (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.pEmit r + 1))) := by
    by_cases hex : ∃ a pc, s.pc a = some (.ready pc)
    · exact Or.inl hex
    · right
      refine ⟨fun r hne => ?_, fun r hne => ?_⟩
      · rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · exact absurd ⟨metaCta r, g.mEmit r, hpc⟩ hex
        · exact ⟨hlt, hse, hpc⟩
        · exact absurd hpc hne
      · rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · exact absurd ⟨pushCta r, g.pEmit r, hpc⟩ hex
        · exact ⟨hlt, hse, hpc⟩
        · exact absurd hpc hne
  rcases hreadyOr with ⟨a, pc, atPC⟩ | ⟨hMwait, hPwait⟩
  · obtain ⟨next, hst⟩ := ready_agent_can_step hL hfits run inv atPC
    exact ⟨a, next, hst⟩
  have hNotAllDone : (∃ r : Fin 4, g.mEmit r < K * metaSteps wb) ∨ (∃ r : Fin 4, g.pEmit r < K * 27) := by
    by_contra hall
    have hallM : ∀ r : Fin 4, K * metaSteps wb ≤ g.mEmit r := fun r => by by_contra h; exact hall (Or.inl ⟨r, by womega wb⟩)
    have hallP : ∀ r : Fin 4, K * 27 ≤ g.pEmit r := fun r => by by_contra h; exact hall (Or.inr ⟨r, by womega wb⟩)
    have hr0 : ∀ r : Fin 4, remRank wb K g r = 0 := fun r => by
      have hm := hallM r; have hp := hallP r
      have hmb := inv.mBounds r; have hpb := inv.pBounds r
      have hms : g.mSeg r = K * metaSteps wb + 1 := by
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, _, _⟩ | ⟨_, hse, _⟩
        · exfalso; have hne : s.pc (metaCta r) ≠ none := by rw [hpc]; simp
          have := (hMwait r hne).1; womega wb
        · womega wb
        · exact hse
      have hps : g.pSeg r = K * 27 + 1 := by
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, _, _⟩ | ⟨_, hse, _⟩
        · exfalso; have hne : s.pc (pushCta r) ≠ none := by rw [hpc]; simp
          have := (hPwait r hne).1; womega wb
        · womega wb
        · exact hse
      unfold remRank; womega wb
    have hrem0 : remSteps wb K g = 0 := by unfold remSteps; rw [hr0 0, hr0 1, hr0 2, hr0 3]
    womega wb
  let ranks : List Nat :=
    [metaPhaseRank wb K (g.mEmit 0), metaPhaseRank wb K (g.mEmit 1), metaPhaseRank wb K (g.mEmit 2), metaPhaseRank wb K (g.mEmit 3),
     pushPhaseRank K (g.pEmit 0), pushPhaseRank K (g.pEmit 1), pushPhaseRank K (g.pEmit 2), pushPhaseRank K (g.pEmit 3)]
  let M : Nat := ranks.foldl Nat.min (K * 16)
  have hMle : ∀ x ∈ ranks, M ≤ x := by
    have hfold : ∀ (l : List Nat) (acc : Nat), (l.foldl Nat.min acc ≤ acc) ∧ ∀ x ∈ l, l.foldl Nat.min acc ≤ x := by
      intro l
      induction l with
      | nil => intro acc; exact ⟨Nat.le_refl _, fun _ hx => by cases hx⟩
      | cons a as ih =>
        intro acc
        obtain ⟨h1, h2⟩ := ih (Nat.min acc a)
        refine ⟨Nat.le_trans h1 (Nat.min_le_left _ _), fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hx'
        · exact Nat.le_trans h1 (Nat.min_le_right _ _)
        · exact h2 x hx'
    exact (hfold ranks (K * 16)).2
  have hMlt : M < K * 16 := by
    rcases hNotAllDone with ⟨r, hr⟩ | ⟨r, hr⟩
    · have hmem : metaPhaseRank wb K (g.mEmit r) ∈ ranks := by fin_cases r <;> simp [ranks]
      exact Nat.lt_of_le_of_lt (hMle _ hmem) (metaPhaseRank_lt wb K _ hr)
    · have hmem : pushPhaseRank K (g.pEmit r) ∈ ranks := by fin_cases r <;> simp [ranks]
      exact Nat.lt_of_le_of_lt (hMle _ hmem) (pushPhaseRank_lt K _ hr)
  have hMmem : M ∈ ranks := by
    have hfold : ∀ (l : List Nat) (acc : Nat), l.foldl Nat.min acc = acc ∨ l.foldl Nat.min acc ∈ l := by
      intro l
      induction l with
      | nil => intro acc; exact Or.inl rfl
      | cons a as ih =>
        intro acc
        simp only [List.foldl_cons]
        rcases ih (Nat.min acc a) with h | h
        · rw [h]
          rcases Nat.le_total acc a with hle | hle
          · left; exact Nat.min_eq_left hle
          · right; have hm : acc.min a = a := Nat.min_eq_right hle; rw [hm]; simp
        · exact Or.inr (List.mem_cons_of_mem _ h)
    rcases hfold ranks (K * 16) with h | h
    · womega wb
    · exact h
  have hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank wb K (g.mEmit r') := fun r' =>
    hMle _ (by fin_cases r' <;> simp [ranks])
  have hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r') := fun r' =>
    hMle _ (by fin_cases r' <;> simp [ranks])
  have hStepIfEnabled : ∀ (a : Agent) (ev : Emission) (kfn : List (Option MemCell) → Nat),
      s.pc a = some (.waiting ev [] kfn) →
      (∀ c cmp n m actual, ev.event = .wait c cmp n m →
        s.count? L.initialCount c = some actual → cmp.holds actual n) →
      ∃ next, step L s (.agent a) next := by
    intro a ev kfn atPC hena
    rcases waiting_agent_step_or_blocked hL run inv atPC with hst | hblk
    · exact hst
    · exfalso
      obtain ⟨_, pre, head, post, m', vs, hcons, fg, _, _, hreason⟩ := hblk
      have hpre : pre = [] := by cases pre with | nil => rfl | cons _ _ => simp at hcons
      subst hpre; simp at hcons; rcases hcons with ⟨rfl, rfl⟩
      cases fg
      rcases hreason with hpf | ⟨c, cmp, n, m, actual, _, hev, hread, hnot⟩
      · rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hnil] at ho; cases ho)
      · exact hnot (hena c cmp n m actual hev hread)
  have hAttain : (∃ r : Fin 4, M = metaPhaseRank wb K (g.mEmit r)) ∨ (∃ r : Fin 4, M = pushPhaseRank K (g.pEmit r)) := by
    simp only [ranks, List.mem_cons, List.not_mem_nil, or_false] at hMmem
    rcases hMmem with h | h | h | h | h | h | h | h
    · exact Or.inl ⟨0, h⟩
    · exact Or.inl ⟨1, h⟩
    · exact Or.inl ⟨2, h⟩
    · exact Or.inl ⟨3, h⟩
    · exact Or.inr ⟨0, h⟩
    · exact Or.inr ⟨1, h⟩
    · exact Or.inr ⟨2, h⟩
    · exact Or.inr ⟨3, h⟩
  rcases hAttain with ⟨r, hMr⟩ | ⟨r, hMr⟩
  · have hltK : g.mEmit r < K * metaSteps wb := by
      by_contra hge; unfold metaPhaseRank at hMr; rw [if_pos (by womega wb)] at hMr; womega wb
    have hneNone : s.pc (metaCta r) ≠ none := by
      rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, _, _⟩
      · rw [hpc]; simp
      · rw [hpc]; simp
      · womega wb
    obtain ⟨_, _, atPC⟩ := hMwait r hneNone
    exact ⟨metaCta r, hStepIfEnabled (metaCta r) _ _ atPC
      (fun _ _ _ _ _ hev hread => meta_wait_enabled_at_min inv hnil M r hMr hMlt hMetaGe hPushGe hev hread)⟩
  · have hltK : g.pEmit r < K * 27 := by
      by_contra hge; unfold pushPhaseRank at hMr; rw [if_pos (by womega wb)] at hMr; womega wb
    have hneNone : s.pc (pushCta r) ≠ none := by
      rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, _, _⟩
      · rw [hpc]; simp
      · rw [hpc]; simp
      · womega wb
    obtain ⟨_, _, atPC⟩ := hPwait r hneNone
    exact ⟨pushCta r, hStepIfEnabled (pushCta r) _ _ atPC
      (fun _ _ _ _ _ hev hread => push_wait_enabled_at_min inv hnil M r hMr hMlt hMetaGe hPushGe hev hread)⟩

theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Every reachable prefix of `multiForwardingLaunch K reach` can be extended to a complete run
(`CanCompleteFromEveryPrefix`, proving deadlock freedom from EVERY interleaving!). -/
theorem fwdAt_can_complete_from_every_prefix (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix L init := by
  have hstrong : ∀ (n : Nat) {sched : Schedule} {s : Config Nat} {g : Ghost},
      Run L (L.initial init) sched s →
      FwdInvAt wb K reach p w L init g s → remSteps wb K g ≤ n →
      ∃ rest final, Run L s rest final ∧ Complete final := by
    intro n
    induction n with
    | zero =>
      intro sched s g _ inv hle
      have h0 : remSteps wb K g = 0 := by womega wb
      obtain ⟨rest, s', g', rdrain, inv', hnil', hrem'⟩ := drainPending hL hfits s.pending.length inv rfl
      have h0' : remSteps wb K g' = 0 := by womega wb
      refine ⟨rest, s', rdrain, fun a => ?_, fun o ho => by rw [hnil'] at ho; cases ho⟩
      cases hr : agentRole a with
      | none => exact inv'.pcNone a hr
      | some pair =>
        rcases pair with ⟨isMeta, r⟩
        have ha := agentRole_eq_some_iff.mp hr
        cases isMeta with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
          have hdone := remSteps_zero_push inv' h0' r
          rcases inv'.pcPush r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
          · womega wb
          · womega wb
          · exact hpc
        | true =>
          simp only [↓reduceIte] at ha; subst ha
          have hdone := remSteps_zero_meta inv' h0' r
          rcases inv'.pcMeta r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
          · womega wb
          · womega wb
          · exact hpc
    | succ m ih =>
      intro sched s g run inv hle
      obtain ⟨rest1, s1, g1, rdrain, inv1, hnil1, hrem1⟩ := drainPending hL hfits s.pending.length inv rfl
      have run1 : Run L
          (L.initial init) (sched ++ rest1) s1 := run_append run rdrain
      by_cases h0 : remSteps wb K g1 = 0
      · refine ⟨rest1, s1, rdrain, fun a => ?_, fun o ho => by rw [hnil1] at ho; cases ho⟩
        cases hr : agentRole a with
        | none => exact inv1.pcNone a hr
        | some pair =>
          rcases pair with ⟨isMeta, r⟩
          have ha := agentRole_eq_some_iff.mp hr
          cases isMeta with
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
            have hdone := remSteps_zero_push inv1 h0 r
            rcases inv1.pcPush r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
            · womega wb
            · womega wb
            · exact hpc
          | true =>
            simp only [↓reduceIte] at ha; subst ha
            have hdone := remSteps_zero_meta inv1 h0 r
            rcases inv1.pcMeta r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
            · womega wb
            · womega wb
            · exact hpc
      · obtain ⟨a, s2, hstep⟩ := step_when_no_pending hL hfits run1 inv1 hnil1 (by womega wb)
        have run2 : Run L
            (L.initial init) ((sched ++ rest1) ++ [.agent a]) s2 :=
          run_append run1 (.cons hstep (.nil _))
        obtain ⟨g2, inv2⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run2
        have hlt := remSteps_after_step_lt hL inv1 inv2 hstep
        obtain ⟨rest2, final, rtail, hfinal⟩ := ih run2 inv2 (by womega wb)
        exact ⟨rest1 ++ .agent a :: rest2, final, run_append rdrain (.cons hstep rtail), hfinal⟩
  intro sched f run
  obtain ⟨g, inv⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run
  exact hstrong (remSteps wb K g) run inv (Nat.le_refl _)

/-- Existential completion (`Completes`) for `multiForwardingLaunch K reach`. -/
theorem fwdAt_completes (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes L init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    fwdAt_can_complete_from_every_prefix wb K reach p w hL hfits hinit [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, fwdAt_drf wb K reach p w hL hfits hinit sched final run⟩



/-! ## 10. Full postcondition (`Postcondition`, signed S7 `AllToAllV`), `ImplementsAll`, and sequential 2-launch physical reuse -/

/-- Every completed run of `multiForwardingLaunch K reach` (`0 < K`) satisfies
`Postcondition K p init final`:
- P8 `CountsAgree l` and `OffsetsAgree l` for every launch `l < K`,
- Exact physical cell delivery in Hop-1 `transfer_buffer` and Hop-2 `fwd_buffer` for every `l < K`,
- Exact physical cell delivery in `output` (`final.mem.cell (outputDataCell s d k) = init.cell (sendDataCell s d k)`),
- Signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)`,
- Every signal word finishes at `1` (dirty post-launch state ready for the next launch's C8 zeroing!),
- Exterior memory framing (`¬ WrittenCell K p q → final.mem.cell q = init.cell q`). -/
theorem fwdAt_post (wb : Bool) (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run L
      (L.initial init) sched final)
    (hcomp : Complete final) :
    Postcondition K p init final := by
  obtain ⟨g, inv⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run
  have hMDone : ∀ r : Fin 4, g.mSeg r = K * metaSteps wb + 1 ∧ g.mEmit r = K * metaSteps wb := fun r => by
    rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hs, _⟩
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · exact ⟨hs, he⟩
  have hPDone : ∀ r : Fin 4, g.pSeg r = K * 27 + 1 ∧ g.pEmit r = K * 27 := fun r => by
    rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hs, _⟩
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · exact ⟨hs, he⟩
  have hAllDeliv : ∀ tag : TxTag, tag.launch < K → g.deliv tag = true := fun tag hlK => by
    have hti : tagInitAt wb g tag = true := by
      cases tag with
      | split l s d =>
        simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq, (hMDone s).2]
        dsimp only [TxTag.launch] at hlK; have := d.isLt; womega wb
      | offset l s d =>
        simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq, (hMDone s).2]
        dsimp only [TxTag.launch] at hlK; have := d.isLt; womega wb
      | data l s d =>
        simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq, (hPDone s).2]
        dsimp only [TxTag.launch] at hlK
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> womega wb
      | fwd l s d =>
        simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq, (hMDone _).2]
        dsimp only [TxTag.launch] at hlK
        rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] <;> have := (nodeOf s).isLt <;> womega wb
    have hne : g.deliv tag ≠ false := fun hd => by
      obtain ⟨o, ho, _, htr, _⟩ := inv.pendingOfTag tag hlK hti hd
      have hnone := hcomp.2 o ho
      obtain ⟨b, hb, _, _⟩ := tag_completion_counter inv tag hti
      rw [htr, hb] at hnone; simp at hnone
    exact Bool.eq_true_of_not_eq_false hne
  have hp8 : ∀ l < K, CountsAgree l p final.mem ∧ OffsetsAgree l p final.mem := fun l hl =>
    ⟨fun d s0 => ⟨inv.memRecvSplits l d s0 (hAllDeliv (.split l s0 d) hl),
                  inv.memOutSplits d s0 (by have := (hMDone d).1; womega wb)⟩,
     fun d s0 => ⟨inv.memRecvOffsets l d s0 (hAllDeliv (.offset l s0 d) hl),
                  inv.memOutOff d s0 (by have := (hMDone d).1; womega wb)⟩⟩
  have hstage : ∀ l < K, ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
      final.mem.cell (p.relayDataCell l s d k) = init.cell (p.sendDataCell s d k) ∧
      final.mem.cell (p.recvDataCell l s d k) = init.cell (p.sendDataCell s d k) :=
    fun l hl s d k hk =>
      ⟨inv.memRelayData l s d k hk (hAllDeliv (.data l s d) hl),
       inv.memRecvData l s d k hk (hAllDeliv (.fwd l s d) hl)⟩
  have hphys : ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
      final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k) := by
    intro s d k hk
    apply inv.memOutputData s d k hk
    rcases fin2_cases (localRankOf s) with hlr | hlr
    · exact Or.inl ⟨hlr, by have := (hMDone d).1; womega wb⟩
    · exact Or.inr ⟨hlr, by have := (hPDone d).1; womega wb⟩
  have ha2a : AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) := by
    intro s d i hi j
    unfold outputTensor inputTensor Params.compactLayout
    dsimp only
    have hk : i * p.H + j.val < p.count s d * p.H := by
      have h1 : (i + 1) * p.H ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H (Nat.succ_le_of_lt hi)
      have hj := j.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1
      womega wb
    have hcell := hphys s d (i * p.H + j.val) hk
    have h1 : outputCell d ((p.recvOffset d s + i) * p.H + j.val) = p.outputDataCell s d (i * p.H + j.val) := by
      simp only [Params.outputDataCell, Nat.add_mul, Nat.add_assoc]
    have h2 : inputCell s ((p.sendOffset s d + i) * p.H + j.val) = p.sendDataCell s d (i * p.H + j.val) := by
      simp only [Params.sendDataCell, Nat.add_mul, Nat.add_assoc]
    rw [h1, h2, hcell]
  have hsigEnd : ∀ r : Fin 4, ∀ idx : Fin 12, final.mem.cell (sigCellOf r idx) = .of .nat 1 := by
    intro r idx
    have hz : sigZeroCntAt wb (g.mEmit r) idx = K := by
      unfold sigZeroCntAt; rw [(hMDone r).2]; simp [Nat.mul_div_cancel _ (metaSteps_pos wb)]
    have hw : sigWriteCntAt wb g r idx = K := by
      have hlock := inv.sigLockstep r idx
      have hge : K ≤ sigWriteCntAt wb g r idx := by
        unfold sigWriteCntAt
        split_ifs with h8 h10
        · have hdel := hAllDeliv (metaTag (K - 1) ⟨idx.val / 2, by womega wb⟩ r ⟨idx.val % 2, by womega wb⟩)
            (by unfold metaTag; split_ifs <;> dsimp only [TxTag.launch] <;> womega wb)
          have hmdc := ((inv.metaDelivEq r ⟨idx.val / 2, by womega wb⟩ ⟨idx.val % 2, by womega wb⟩).2 (K - 1) (by womega wb)).mp hdel
          womega wb
        · unfold relayBumpCnt; rw [(hPDone _).2]; simp [Nat.mul_div_cancel _ (by decide : 0 < 27)]
        · unfold fwdBumpCntAt; rw [(hMDone _).2]; simp [Nat.mul_div_cancel _ (metaSteps_pos wb)]
      womega wb
    have hne0 : K ≠ 0 := by womega wb
    simp [inv.memSig r idx, hz, hw, hne0]
  exact ⟨hp8, hstage, hphys, ha2a, hsigEnd, inv.memFrame⟩

/-- Signed `ImplementsAll` against `Postcondition K p init` (`0 < K`), at EVERY `reach : ShmemReach`
(including headline `reach = .ownRank`), even from arbitrary dirty initial signal values! -/
theorem fwdAt_implements_all (wb : Bool) (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll L init (Postcondition K p init) :=
  ⟨fwdAt_safe wb K reach p w hL hfits hinit,
   fun _ _ run hcomp => fwdAt_post wb K hK reach p w hL hfits hinit run hcomp⟩



/-- **Sequential Two-Launch Physical In-Place Reuse (at `reach = .ownRank` and arbitrary `reach`):**
Starting from ANY `init₀` with `ValidInit p init₀` (even arbitrary dirty initial signal words!) and
completing launch 0 (`L` → `f₀`, where ALL 48 signal words are dirty `= 1`
and ALL physical `stage = 0` buffers `recv_splits`, `recv_offsets`, `transfer_buffer`, `fwd_buffer`,
`output` hold launch-0 data), a SECOND launch of the EXACT SAME `L` starting
from `f₀.mem` (reusing the EXACT SAME physical `stage = 0` buffers AND dirty signals in-place!):
1. satisfies `ValidInit p f₀.mem`,
2. has all 48 signal words dirty (`= 1`) entering launch 1,
3. satisfies `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against
   `Postcondition 1 p init₀` (same `inputTensor p init₀`, P8 `CountsAgree`/`OffsetsAgree`, signed S7
   `AllToAllV`, and exterior framing against `init₀`)! -/
theorem fwdAt_sequential_two_launch_reuse (wb : Bool) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {L : Launch Nat} (hL : IsFwdLaunch wb false 1 .repaired reach p w L) (hfits : p.FitsRelay) {init₀ : DistState} (hinit₀ : ValidInit p init₀)
    {sched₀ : Schedule} {f₀ : Config Nat}
    (run₀ : Run L (L.initial init₀) sched₀ f₀)
    (hcomp₀ : Complete f₀) :
    ValidInit p f₀.mem ∧
    (∀ r : Fin 4, ∀ idx : Fin 12, f₀.mem.cell (sigCellOf r idx) = .of .nat 1) ∧
    Safe L f₀.mem ∧
    CanCompleteFromEveryPrefix L f₀.mem ∧
    Completes L f₀.mem ∧
    ImplementsAll L f₀.mem (Postcondition 1 p init₀) := by
  obtain ⟨g₀, inv₀⟩ := fwdInvAt_run wb 1 reach p w hL hfits hinit₀ run₀
  have hpost₀ := fwdAt_post wb 1 Nat.zero_lt_one reach p w hL hfits hinit₀ run₀ hcomp₀
  have hvalid₁ : ValidInit p f₀.mem := fun s d => inv₀.memInSplits s d
  have hsafe₁ := fwdAt_safe wb 1 reach p w hL hfits hvalid₁
  have hlive₁ := fwdAt_can_complete_from_every_prefix wb 1 reach p w hL hfits hvalid₁
  have hcomp₁ := fwdAt_completes wb 1 reach p w hL hfits hvalid₁
  refine ⟨hvalid₁, hpost₀.2.2.2.2.1, hsafe₁, hlive₁, hcomp₁, hsafe₁, ?_⟩
  intro sched₁ f₁ run₁ hc₁
  have hpost₁ := fwdAt_post wb 1 Nat.zero_lt_one reach p w hL hfits hvalid₁ run₁ hc₁
  have hinEq : inputTensor p f₀.mem = inputTensor p init₀ := by
    funext s ij; unfold inputTensor; rw [inv₀.memInput s _]
  refine ⟨hpost₁.1, fun l hl s d k hk => ?_, fun s d k hk => ?_, ?_, hpost₁.2.2.2.2.1, fun q hnw => ?_⟩
  · have h := hpost₁.2.1 l hl s d k hk
    simp only [Params.sendDataCell, inv₀.memInput] at h; exact h
  · have h := hpost₁.2.2.1 s d k hk
    simp only [Params.sendDataCell, inv₀.memInput] at h; exact h
  · rw [← hinEq]; exact hpost₁.2.2.2.1
  · rw [hpost₁.2.2.2.2.2 q hnw, hpost₀.2.2.2.2.2 q hnw]


end Core

end VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
