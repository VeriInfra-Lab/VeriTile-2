-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: Fault freedom (¬ Fault, Safe), liveness (CanCompleteFromEveryPrefix, Completes), ExactPostcondition + ImplementsAll (signed S7 AllToAllV + exact signal_pad = 8/1/1 + framing), and sequential two-launch reuse for sourceExactRepLaunch (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactHB
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Source-Exact D3 Safety, Liveness, Postcondition, and Sequential Reuse (`#1534`)

Proves the full judgment bundle on `sourceExactRepLaunch K reach p w` (arbitrary `K`, arbitrary
`reach : ShmemReach` including `.ownRank` and `.global`, unified `"signal_pad"` &
`"recv_splits_offsets"`, `SET 1` / `EQ 1` forward signal, single `exchange_meta_signal` counter
`ADD 1 × 8` / `EQ 8`, zero `intraBar`):
- `sourceExact_no_fault`, `sourceExact_safe`
- `sourceExact_can_complete`, `sourceExact_completes`
- `sourceExact_post`, `sourceExact_implements_all` (against `ExactPostcondition K p init`,
  including signed S7 `AllToAllV p.compactLayout`, exact final `"signal_pad"` `metaSigPad = 8`,
  `relaySigPad = 1`, `fwdSigPad = 1`, and exterior framing including untouched `signal_pad[3..4]`)
- `sourceExact_sequential_two_launch_reuse` (composing two `K = 1` launches in place from dirty
  post-launch-1 `"signal_pad"` values `8 / 1 / 1`). -/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactInv
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactHB
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

private theorem exact_addr_region_ne {a b : Addr} (h : a = b) (hne : a.region ≠ b.region) : False :=
  hne (congrArg Addr.region h)

private theorem fin4_cases (x : Fin 4) : x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 := by
  fin_cases x <;> simp

private theorem exactPushStepKind_val (s : Fin 26) :
    (∀ tn, exactPushStepKind s = .relaySig tn → s.val = if tn = 0 then 9 else 15) ∧
    (∀ srcLr, exactPushStepKind s = .c12FwdWait srcLr → s.val = 20 + srcLr.val) ∧
    (exactPushStepKind s = .c14MetaWait → s.val = 22) := by
  fin_cases s <;>
    refine ⟨fun _ h => ?_, fun _ h => ?_, fun h => ?_⟩ <;>
    simp [exactPushStepKind] at h <;> (try subst h) <;> rfl

/-! ## 1. Pending Classification, Step Availability, and `¬ Fault` / `Safe` -/

private theorem exact_pending_dst_classify {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {o : Outstanding} (ho : o ∈ s.pending) {q : Addr} (hq : q ∈ o.transfer.dst) :
    (∃ l s0 d, g.deliv (.split l s0 d) = false ∧ q = exactRecvSplitsCell l d s0) ∨
    (∃ l s0 d, g.deliv (.offset l s0 d) = false ∧ q = exactRecvOffsetsCell l d s0) ∨
    (∃ l s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.data l s0 d) = false ∧ q = p.relayDataCell l s0 d kk) ∨
    (∃ l s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.fwd l s0 d) = false ∧ q = p.recvDataCell l s0 d kk) := by
  obtain ⟨tag, _, _, hd, _, htr, _, _⟩ := inv.pendingAll o ho
  rw [htr] at hq
  cases tag with
  | split l s0 d =>
    simp [exactTxTransfer, exactSplitPut] at hq; subst hq; exact Or.inl ⟨l, s0, d, hd, rfl⟩
  | offset l s0 d =>
    simp [exactTxTransfer, exactOffsetPut] at hq; subst hq; exact Or.inr (Or.inl ⟨l, s0, d, hd, rfl⟩)
  | data l s0 d =>
    simp [exactTxTransfer, dataPut] at hq; obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inl ⟨l, s0, d, kk, hkk, hd, rfl⟩))
  | fwd l s0 d =>
    simp [exactTxTransfer, fwdPut] at hq; obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inr ⟨l, s0, d, kk, hkk, hd, rfl⟩))

private theorem exact_tag_complete_accessible (p : Params) (tag : TxTag) :
    (Event.complete (exactTxTransfer p tag)).AccessibleBy isExactSymm tag.owner := by
  intro k q m hacc
  cases tag with
  | split l s0 d =>
    simp [exactTxTransfer, exactSplitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, exactRecvSplitsCell, inSplitsCell, metaSigPad, isExactSymm]
  | offset l s0 d =>
    simp [exactTxTransfer, exactOffsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, exactRecvOffsetsCell, perNodeOffCell, metaSigPad, isExactSymm]
  | data l s0 d =>
    simp [exactTxTransfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, isExactSymm]
  | fwd l s0 d =>
    simp [exactTxTransfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.recvDataCell, recvCell, Params.relayDataCell, relayCell, isExactSymm]

private theorem exact_tag_complete_live (p : Params) (s : Config Nat) (tag : TxTag) :
    ∀ k q m, (k, q, m) ∈ (Event.complete (exactTxTransfer p tag)).accesses → q.space.live s.Running := by
  intro k q m hacc
  cases tag with
  | split l s0 d =>
    simp [exactTxTransfer, exactSplitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, exactRecvSplitsCell, inSplitsCell, metaSigPad]
  | offset l s0 d =>
    simp [exactTxTransfer, exactOffsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, exactRecvOffsetsCell, perNodeOffCell, metaSigPad]
  | data l s0 d =>
    simp [exactTxTransfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]
  | fwd l s0 d =>
    simp [exactTxTransfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.recvDataCell, recvCell, Params.relayDataCell, relayCell]

private theorem metaSigPad_count_some {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (r : Fin 4) (hpos : 0 < metaZeroCnt (g.mEmit r)) :
    ∃ old, s.count? (sourceExactRepLaunch K reach p w).initialCount (.word (metaSigPad r)) = some old := by
  have hne : metaZeroCnt (g.mEmit r) ≠ 0 := by omega
  refine ⟨metaDelivInLaunch g r (metaZeroCnt (g.mEmit r) - 1), ?_⟩
  simp [Machine.count?, inv.memMetaSig r, hne]

private theorem relaySigPad_count_some {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (r : Fin 4) (sn : Fin 2) (hpos : 0 < relayZeroCnt (g.mEmit r) sn) :
    ∃ old, s.count? (sourceExactRepLaunch K reach p w).initialCount (.word (relaySigPad r sn)) = some old := by
  have hne : relayZeroCnt (g.mEmit r) sn ≠ 0 := by omega
  refine ⟨if exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) = relayZeroCnt (g.mEmit r) sn then 1 else 0, ?_⟩
  simp [Machine.count?, inv.memRelaySig r sn, hne]

private theorem fwdSigPad_count_some {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (d : Fin 4) (lr : Fin 2) (hpos : 0 < fwdZeroCnt (g.mEmit d) lr) :
    ∃ old, s.count? (sourceExactRepLaunch K reach p w).initialCount (.word (fwdSigPad d lr)) = some old := by
  have hne : fwdZeroCnt (g.mEmit d) lr ≠ 0 := by omega
  refine ⟨if exactFwdBumpCnt (g.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) = fwdZeroCnt (g.mEmit d) lr then 1 else 0, ?_⟩
  simp [Machine.count?, inv.memFwdSig d lr, hne]

private theorem exact_tag_completion_counter {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (tag : TxTag) (hti : exactTagInit g tag = true) :
    ∃ b, (exactTxTransfer p tag).completion = some b ∧
      (∃ old, s.count? (sourceExactRepLaunch K reach p w).initialCount b.counter = some old) ∧
      (∀ q, b.counter = .word q → q ∉ (exactTxTransfer p tag).dst) := by
  cases tag with
  | split l s0 d =>
    simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq] at hti
    have hd6 : l * 42 + 6 < g.mEmit d := (inv.ordPeOpen l s0 d (by omega)).1
    obtain ⟨old, hold⟩ := metaSigPad_count_some inv d (by unfold metaZeroCnt; split_ifs <;> omega)
    exact ⟨_, rfl, ⟨old, hold⟩, fun q hq => by cases hq; simp [exactTxTransfer, exactSplitPut, metaSigPad, exactRecvSplitsCell]⟩
  | offset l s0 d =>
    simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq] at hti
    have hd6 : l * 42 + 6 < g.mEmit d := (inv.ordPeOpen l s0 d (by omega)).1
    obtain ⟨old, hold⟩ := metaSigPad_count_some inv d (by unfold metaZeroCnt; split_ifs <;> omega)
    exact ⟨_, rfl, ⟨old, hold⟩, fun q hq => by cases hq; simp [exactTxTransfer, exactOffsetPut, metaSigPad, exactRecvOffsetsCell]⟩
  | data l s0 d =>
    exact ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩
  | fwd l s0 d =>
    exact ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩

private theorem exact_metaSeg_at (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) (k : Nat) :
    ((sourceExactRepLaunch K reach p w).program (metaCta r)).segment k =
      if k < K * 42 then
        if k % 42 = 8 then buildMetaSeg r
        else if k % 42 = 21 then exactComputeOutMetaSeg (k / 42) r
        else if k % 42 = 37 then localCopySeg (k / 42) p r 0
        else idleSeg (metaCta r)
      else idleSeg (metaCta r) := by
  change (match (exactPlanOf K .repaired p (metaCta r))[k]? with | some st => st.seg | none => idleSeg (metaCta r)) = _
  simp only [exactPlanOf, agentRole_metaCta, exactMetaPlan_getElem?]
  by_cases hlt : k < K * 42
  · rw [if_pos hlt, if_pos hlt]; dsimp only
    simpa only [Fin.val_mk] using exactMetaStep_seg_eq .repaired p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩
  · rw [if_neg hlt, if_neg hlt]

private theorem exact_pushSeg_at (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) (k : Nat) :
    ((sourceExactRepLaunch K reach p w).program (pushCta r)).segment k =
      if k < K * 26 then
        if k % 26 = 4 then readMetaForPushSeg r (rankOf 0 0)
        else if k % 26 = 5 then readMetaForPushSeg r (rankOf 0 1)
        else if k % 26 = 10 then readMetaForPushSeg r (rankOf 1 0)
        else if k % 26 = 11 then readMetaForPushSeg r (rankOf 1 1)
        else if k % 26 = 23 then localCopySeg (k / 26) p r 1
        else idleSeg (pushCta r)
      else idleSeg (pushCta r) := by
  change (match (exactPlanOf K .repaired p (pushCta r))[k]? with | some st => st.seg | none => idleSeg (pushCta r)) = _
  simp only [exactPlanOf, agentRole_pushCta, exactPushPlan_getElem?]
  by_cases hlt : k < K * 26
  · rw [if_pos hlt, if_pos hlt]; dsimp only
    simpa only [Fin.val_mk] using exactPushStep_seg_eq .repaired p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩
  · rw [if_neg hlt, if_neg hlt]

private theorem exact_ready_agent_can_step {K reach p w init g s sched}
    (hfits : p.FitsRelay) (hH : 0 < p.H)
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched s)
    (inv : ExactInv K reach p w init g s) {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    ∃ next, step (sourceExactRepLaunch K reach p w) s (.agent a) next := by
  have hnotIF_reg : ∀ q : Addr,
      q.region ≠ "recv_splits_offsets" → q.region ≠ "transfer_buffer" → q.region ≠ "fwd_buffer" →
      ¬ InFlight s.trace q := by
    intro q h1 h2 h3 hif
    obtain ⟨o, ho, hq⟩ := Core.inFlight_implies_mem_pending run hif
    rcases exact_pending_dst_classify inv ho hq with
      ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩
    · exact h1 (by simp [exactRecvSplitsCell])
    · exact h1 (by simp [exactRecvOffsetsCell])
    · exact h2 (by simp [Params.relayDataCell, relayCell])
    · exact h3 (by simp [Params.recvDataCell, recvCell])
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
        have hsegEq := exact_pushSeg_at K reach p w r (g.pEmit r)
        by_cases hlt : g.pEmit r < K * 26
        · rw [if_pos hlt] at hsegEq
          by_cases c4 : g.pEmit r % 26 = 4
          · rw [if_pos c4] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl <;>
              exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c5 : g.pEmit r % 26 = 5
          · rw [if_neg c4, if_pos c5] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl <;>
              exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c10 : g.pEmit r % 26 = 10
          · rw [if_neg c4, if_neg c5, if_pos c10] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl <;>
              exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c11 : g.pEmit r % 26 = 11
          · rw [if_neg c4, if_neg c5, if_neg c10, if_pos c11] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl <;>
              exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c23 : g.pEmit r % 26 = 23
          · rw [if_neg c4, if_neg c5, if_neg c10, if_neg c11, if_pos c23] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩ | ⟨sn, kk, hkk, rfl⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := Core.inFlight_implies_mem_pending run hif
              rcases exact_pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨l', s', d', kk', hkk', hdF, h⟩
              · exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, exactRecvSplitsCell])
              · exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, exactRecvOffsetsCell])
              · exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
              · obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
                let l := g.pEmit r / 26
                have hfw : l * 26 + 20 + (1 : Fin 2).val < g.pEmit r := by omega
                have hsig := (inv.ordFwdWaitP l r 1 hfw).1
                have h27 : l * 42 + 27 < g.mEmit (rankOf (nodeOf r) 1) := by omega
                have hqdel := (inv.ordFwdQuiet l (rankOf (nodeOf r) 1) sn (localRankOf r) h27).1
                simp only [localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local] at hqdel
                rw [hqdel] at hdF; cases hdF
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell])⟩
          · rw [if_neg c4, if_neg c5, if_neg c10, if_neg c11, if_neg c23] at hsegEq
            exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        · rw [if_neg hlt] at hsegEq
          exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := exact_metaSeg_at K reach p w r (g.mEmit r)
        by_cases hlt : g.mEmit r < K * 42
        · rw [if_pos hlt] at hsegEq
          by_cases c8 : g.mEmit r % 42 = 8
          · rw [if_pos c8] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨_, rfl⟩ | ⟨_, rfl | rfl⟩ <;>
              exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell])⟩
          by_cases c21 : g.mEmit r % 42 = 21
          · rw [if_neg c8, if_pos c21] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [exactComputeOutMetaSeg, exactComputeOutMetaReads, computeOutMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := Core.inFlight_implies_mem_pending run hif
              rcases exact_pending_dst_classify inv ho hqo with
                ⟨l', s', d', hdF, h⟩ | ⟨l', s', d', _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
              · obtain ⟨rfl, rfl, rfl⟩ := exactRecvSplitsCell_inj h
                have hdel := (inv.ordC3MetaWait (g.mEmit r / 42) r s0 0 (by omega)).1
                simp only [metaTag, ↓reduceIte] at hdel; rw [hdel] at hdF; cases hdF
              · exact exactRecvSplitsCell_ne_exactRecvOffsetsCell _ _ _ _ _ _ h
              · exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, Params.relayDataCell, relayCell])
              · exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, Params.recvDataCell, recvCell])
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := Core.inFlight_implies_mem_pending run hif
              rcases exact_pending_dst_classify inv ho hqo with
                ⟨l', s', d', _, h⟩ | ⟨l', s', d', hdF, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
              · exact exactRecvSplitsCell_ne_exactRecvOffsetsCell _ _ _ _ _ _ h.symm
              · obtain ⟨rfl, rfl, rfl⟩ := exactRecvOffsetsCell_inj h
                have hdel := (inv.ordC3MetaWait (g.mEmit r / 42) r s0 1 (by omega)).1
                simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hdel; rw [hdel] at hdF; cases hdF
              · exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, Params.relayDataCell, relayCell])
              · exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, Params.recvDataCell, recvCell])
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
          by_cases c37 : g.mEmit r % 42 = 37
          · rw [if_neg c8, if_neg c21, if_pos c37] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩ | ⟨sn, kk, hkk, rfl⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := Core.inFlight_implies_mem_pending run hif
              rcases exact_pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨l', s', d', kk', hkk', hdF, h⟩
              · exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, exactRecvSplitsCell])
              · exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, exactRecvOffsetsCell])
              · exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
              · obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
                let l := g.mEmit r / 42
                have hfw : l * 42 + 34 + (0 : Fin 2).val < g.mEmit r := by omega
                have hsig := (inv.ordFwdWaitM l r 0 hfw).1
                have h27 : l * 42 + 27 < g.mEmit (rankOf (nodeOf r) 0) := by omega
                have hqdel := (inv.ordFwdQuiet l (rankOf (nodeOf r) 0) sn (localRankOf r) h27).1
                simp only [localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local] at hqdel
                rw [hqdel] at hdF; cases hdF
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell])⟩
          · rw [if_neg c8, if_neg c21, if_neg c37] at hsegEq
            exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        · rw [if_neg hlt] at hsegEq
          exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc

private theorem exact_waiting_agent_step_or_blocked {K reach p w init g s sched}
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched s)
    (inv : ExactInv K reach p w init g s) {a : Agent} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : s.pc a = some (.waiting h tl k)) :
    (∃ next, step (sourceExactRepLaunch K reach p w) s (.agent a) next) ∨
      ((∀ x ∈ h :: tl, x.actor.within a) ∧ BlockedGroup (sourceExactRepLaunch K reach p w) a s.toMachine (h :: tl)) := by
  have hnotIF_sig : ∀ r idx, ¬ InFlight s.trace (exactSigCellOf r idx) := fun r idx hif => by
    obtain ⟨o, ho, hq⟩ := Core.inFlight_implies_mem_pending run hif
    rcases exact_pending_dst_classify inv ho hq with
      ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
    · exact addr_ne_exactSig h.symm (by simp [exactRecvSplitsCell])
    · exact addr_ne_exactSig h.symm (by simp [exactRecvOffsetsCell])
    · exact addr_ne_exactSig h.symm (by simp [Params.relayDataCell, relayCell])
    · exact addr_ne_exactSig h.symm (by simp [Params.recvDataCell, recvCell])
  have hinfo : h.actor = a ∧ tl = [] ∧ h.data = .noValue ∧
      h.event.AccessibleBy isExactSymm a ∧
      (∀ ak q m, (ak, q, m) ∈ h.event.accesses → ¬ InFlight s.trace q) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ∃ actual, s.count? (sourceExactRepLaunch K reach p w).initialCount c = some actual) ∧
      (∀ b, h.event = .bump b → b.op = .add → ∃ old, s.count? (sourceExactRepLaunch K reach p w).initialCount b.counter = some old) ∧
      (∀ tr, h.event = .initiate tr → tr.src.length = tr.dst.length) ∧
      (∀ ak q m, h.event ≠ .access ak q m) ∧
      (∀ tr, h.event ≠ .complete tr) := by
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
          unfold exactPushRepStep exactPushStep
          have hval := exactPushStepKind_val ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩
          cases hk : exactPushStepKind ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩ <;>
            simp only [SourceExactFlags.repaired, ↓reduceIte]
          all_goals
            refine ⟨by simp [mkStep], by simp, by simp [mkStep],
              by
                intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc <;> (
                  rcases hacc with ⟨_, rfl, _⟩
                  simp [AccessibleAt, Accessible, metaSigPad, relaySigPad, fwdSigPad, isExactSymm]),
              by
                intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc <;> (
                  rcases hacc with ⟨_, rfl, _⟩
                  first
                  | (change ¬ InFlight s.trace (exactSigCellOf _ 0); exact hnotIF_sig _ 0)
                  | (rw [← exactSigCellOf_relay]; exact hnotIF_sig _ _)
                  | (rw [← exactSigCellOf_fwd]; exact hnotIF_sig _ _)),
              by
                intro c cmp n m he; simp [mkStep] at he <;> (
                  rcases he with ⟨rfl, _, _, _⟩
                  first
                  | exact ⟨_, rfl⟩
                  | (let l := g.pEmit r / 26
                     have h2 : l * 26 + 2 < g.pEmit r := by
                       first
                       | (have hm := hval.2.1 _ hk; dsimp only at hm; omega)
                       | (have hm := hval.2.2 hk; dsimp only at hm; omega)
                     have hm9 : l * 42 + 9 < g.mEmit r := (inv.ordGr1P l r h2).1
                     first
                     | exact metaSigPad_count_some inv r (by unfold metaZeroCnt; split_ifs <;> omega)
                     | (have h : ∀ srcLr : Fin 2, 0 < fwdZeroCnt (g.mEmit r) srcLr := fun srcLr => by
                          unfold fwdZeroCnt; have := srcLr.isLt; split_ifs <;> omega
                        exact fwdSigPad_count_some inv r _ (h _)))),
              by
                intro b he _; simp [mkStep] at he <;> (
                  subst he
                  first
                  | exact ⟨_, rfl⟩
                  | (let l := g.pEmit r / 26
                     have hm := hval.1 _ hk; dsimp only at hm
                     have h2 : l * 26 + 2 < g.pEmit r := by split_ifs at hm <;> omega
                     have hm9 : l * 42 + 9 < g.mEmit r := (inv.ordGr1P l r h2).1
                     have h : ∀ r₂ : Fin 4, 0 < relayZeroCnt (g.mEmit r₂) (nodeOf r) := fun r₂ => by
                       have hrl6 := (inv.ordPeOpen l r r₂ (by omega)).1
                       unfold relayZeroCnt; have := (nodeOf r).isLt; split_ifs <;> omega
                     exact relaySigPad_count_some inv _ _ (h _))),
              by intro tr he; simp [mkStep] at he <;> (subst he; simp [dataPut]),
              by simp [mkStep], by simp [mkStep]⟩
        · rw [atPC] at hpc; cases hpc
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hLt, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          unfold exactMetaRepStep exactMetaStep
          have hStepVal : (exactMetaStepKind ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ = .c3MetaWait → g.mEmit r % 42 = 20) ∧
              (exactMetaStepKind ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ = .computeOutRelayWait0 → g.mEmit r % 42 = 21) ∧
              (exactMetaStepKind ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ = .relayWait1 → g.mEmit r % 42 = 22) ∧
              (∀ srcLr, exactMetaStepKind ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ = .c12FwdWait srcLr → g.mEmit r % 42 = 34 + srcLr.val) ∧
              (exactMetaStepKind ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ = .c14MetaWait → g.mEmit r % 42 = 36) := by
            generalize hs : (⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ : Fin 42) = s
            have hval : s.val = g.mEmit r % 42 := by rw [← hs]
            rw [← hval]; clear hs hval
            fin_cases s <;> refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun _ h => ?_, fun h => ?_⟩ <;>
              simp [exactMetaStepKind] at h <;> (try subst h) <;> rfl
          cases hk : exactMetaStepKind ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ <;>
            simp only [SourceExactFlags.repaired, ↓reduceIte]
          all_goals
            refine ⟨by (try split_ifs) <;> simp [mkStep],
              by simp,
              by (try split_ifs) <;> simp [mkStep],
              by
                intro _ q _ hacc; (try split_ifs at hacc) <;>
                  simp [mkStep, Event.accesses, Bump.accesses, peBar, gridBar, exactSplitPut, exactOffsetPut, fwdPut] at hacc <;> (
                  rcases hacc with ⟨_, rfl, _⟩
                  simp [AccessibleAt, Accessible, exactSigCellOf_space, exactSigCellOf_region, metaSigPad, relaySigPad, fwdSigPad, isExactSymm]),
              by
                intro _ q _ hacc; (try split_ifs at hacc) <;>
                  simp [mkStep, Event.accesses, Bump.accesses, peBar, gridBar, exactSplitPut, exactOffsetPut, fwdPut] at hacc <;> (
                  rcases hacc with ⟨_, rfl, _⟩
                  first
                  | exact hnotIF_sig _ _
                  | (change ¬ InFlight s.trace (exactSigCellOf _ 0); exact hnotIF_sig _ 0)
                  | (rw [← exactSigCellOf_relay]; exact hnotIF_sig _ _)
                  | (rw [← exactSigCellOf_fwd]; exact hnotIF_sig _ _)),
              by
                intro c cmp n m he; (try split_ifs at he) <;> simp [mkStep] at he <;> (
                  rcases he with ⟨rfl, _, _, _⟩
                  first
                  | exact ⟨_, rfl⟩
                  | (have hm := hStepVal.1 hk; exact metaSigPad_count_some inv r (by unfold metaZeroCnt; split_ifs <;> omega))
                  | (have hm := hStepVal.2.1 hk; exact relaySigPad_count_some inv r 0 (by unfold relayZeroCnt; split_ifs <;> omega))
                  | (have hm := hStepVal.2.2.1 hk; exact relaySigPad_count_some inv r 1 (by unfold relayZeroCnt; split_ifs <;> omega))
                  | (have hm := hStepVal.2.2.2.1 _ hk; exact fwdSigPad_count_some inv r _ (by unfold fwdZeroCnt; split_ifs <;> omega))
                  | (have hm := hStepVal.2.2.2.2 hk; exact metaSigPad_count_some inv r (by unfold metaZeroCnt; split_ifs <;> omega))),
              by
                intro b he hop; (try split_ifs at he) <;> simp [mkStep] at he <;> (
                  subst he
                  first | exact ⟨_, rfl⟩ | cases hop),
              by
                intro tr he; (try split_ifs at he) <;> simp [mkStep] at he <;> (
                  subst he
                  simp [exactSplitPut, exactOffsetPut, fwdPut]),
              by (try split_ifs) <;> simp [mkStep],
              by (try split_ifs) <;> simp [mkStep]⟩
        · rw [atPC] at hpc; cases hpc
  obtain ⟨hact, rfl, hdata, hacc, hnotIF, hwaitSome, haddSome, htrLen, hnoAcc, hnoComp⟩ := hinfo
  have hown : ∀ x ∈ ([h] : List Emission), x.actor.within a := fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx; rw [hact]; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]
  by_cases hpf : PendingFence s.toMachine h
  · exact Or.inr ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _, ⟨hact ▸ hacc, hnotIF, Or.inl hpf⟩⟩
  · cases hev : h.event with
    | access ak q m => exact absurd hev (hnoAcc ak q m)
    | complete tr => exact absurd hev (hnoComp tr)
    | fence m =>
      have hfire : Fire (sourceExactRepLaunch K reach p w) s.toMachine h s.mem s.pending none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .fence act m
      exact Or.inl ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hnotIF hpf hfire (.nil _))⟩
    | initiate tr =>
      have hlen : tr.src.length = tr.dst.length := htrLen tr hev
      have hfire : Fire (sourceExactRepLaunch K reach p w) s.toMachine h s.mem
          (⟨a, tr, s.history.length, if tr.nbi then none else some (tr.src.map s.mem.cell)⟩ :: s.pending) none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .initiate act tr hlen
      exact Or.inl ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hnotIF hpf hfire (.nil _))⟩
    | wait c cmp n m =>
      obtain ⟨actual, hread⟩ := hwaitSome c cmp n m hev
      by_cases hholds : cmp.holds actual n
      · obtain ⟨_, hfire⟩ : ∃ v, Fire (sourceExactRepLaunch K reach p w) s.toMachine h s.mem s.pending v := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact ⟨_, .wait act c cmp n m actual hread hholds⟩
        exact Or.inl ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hnotIF hpf hfire (.nil _))⟩
      · exact Or.inr ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _,
          ⟨hact ▸ hacc, hnotIF, Or.inr ⟨c, cmp, n, m, actual, hdata, hev, hread, hholds⟩⟩⟩
    | bump b =>
      by_cases hadd : b.op = .add
      · obtain ⟨old, hold⟩ := haddSome b hev hadd
        have hfire : Fire (sourceExactRepLaunch K reach p w) s.toMachine h
            (bumpMem (sourceExactRepLaunch K reach p w).cells s.mem b old) s.pending
            (if b.op = .add then (match b.counter with | .word _ => some (.of .nat old) | _ => none) else none) := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b old (fun _ => hold)
        exact Or.inl ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hnotIF hpf hfire (.nil _))⟩
      · have hfire : Fire (sourceExactRepLaunch K reach p w) s.toMachine h
            (bumpMem (sourceExactRepLaunch K reach p w).cells s.mem b 0) s.pending
            (if b.op = .add then (match b.counter with | .word _ => some (.of .nat 0) | _ => none) else none) := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b 0 (fun ha => absurd ha hadd)
        exact Or.inl ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hnotIF hpf hfire (.nil _))⟩

private theorem exact_no_fencedBefore {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {prior o : Outstanding} (hpr : prior ∈ s.pending) :
    ¬ FencedBefore s.toMachine prior o := by
  intro ⟨hnbi, _⟩
  obtain ⟨tag, _, _, _, _, htr, _, _⟩ := inv.pendingAll prior hpr
  rw [htr] at hnbi
  cases tag <;> simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut] at hnbi

private theorem exact_pending_complete_free {K reach p w init g s} (hfits : p.FitsRelay) (hH : 0 < p.H)
    (inv : ExactInv K reach p w init g s)
    {o other : Outstanding} (ho : o ∈ s.pending) (hoth : other ∈ s.pending) (hne : o.start ≠ other.start) :
    ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → q ∉ other.transfer.dst := by
  intro k q m hacc hq
  obtain ⟨tag, _, hti, _, _, htr, hst, _⟩ := inv.pendingAll o ho
  obtain ⟨tag', _, _, hd', _, htr', hst', _⟩ := inv.pendingAll other hoth
  have hneTag : tag ≠ tag' := fun h => hne (by rw [hst, hst', h])
  rw [htr] at hacc; rw [htr'] at hq
  cases tag with
  | split l s0 d0 =>
    simp [exactTxTransfer, exactSplitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split l1 s1 d1 =>
        simp [exactTxTransfer, exactSplitPut] at hq
        first | (obtain ⟨rfl, rfl, rfl⟩ := exactRecvSplitsCell_inj hq; exact hneTag rfl)
              | exact exact_addr_region_ne hq (by simp [inSplitsCell, metaSigPad, exactRecvSplitsCell])
      | offset l1 s1 d1 =>
        simp [exactTxTransfer, exactOffsetPut] at hq
        first | exact exactRecvSplitsCell_ne_exactRecvOffsetsCell _ _ _ _ _ _ hq
              | exact exact_addr_region_ne hq (by simp [inSplitsCell, metaSigPad, exactRecvOffsetsCell])
      | data l1 s1 d1 => simp [exactTxTransfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, exactRecvSplitsCell, inSplitsCell, metaSigPad])
      | fwd l1 s1 d1 => simp [exactTxTransfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, exactRecvSplitsCell, inSplitsCell, metaSigPad])
  | offset l s0 d0 =>
    simp [exactTxTransfer, exactOffsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split l1 s1 d1 =>
        simp [exactTxTransfer, exactSplitPut] at hq
        first | exact exactRecvSplitsCell_ne_exactRecvOffsetsCell _ _ _ _ _ _ hq.symm
              | exact exact_addr_region_ne hq (by simp [perNodeOffCell, metaSigPad, exactRecvSplitsCell])
      | offset l1 s1 d1 =>
        simp [exactTxTransfer, exactOffsetPut] at hq
        first | (obtain ⟨rfl, rfl, rfl⟩ := exactRecvOffsetsCell_inj hq; exact hneTag rfl)
              | exact exact_addr_region_ne hq (by simp [perNodeOffCell, metaSigPad, exactRecvOffsetsCell])
      | data l1 s1 d1 => simp [exactTxTransfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, exactRecvOffsetsCell, perNodeOffCell, metaSigPad])
      | fwd l1 s1 d1 => simp [exactTxTransfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, exactRecvOffsetsCell, perNodeOffCell, metaSigPad])
  | data l s0 d0 =>
    simp [exactTxTransfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split l1 s1 d1 => simp [exactTxTransfer, exactSplitPut] at hq; exact exact_addr_region_ne hq (by simp [Params.relayDataCell, relayCell, exactRecvSplitsCell])
      | offset l1 s1 d1 => simp [exactTxTransfer, exactOffsetPut] at hq; exact exact_addr_region_ne hq (by simp [Params.relayDataCell, relayCell, exactRecvOffsetsCell])
      | data l1 s1 d1 =>
        simp [exactTxTransfer, dataPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm; exact hneTag rfl
      | fwd l1 s1 d1 => simp [exactTxTransfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
    · cases tag' with
      | split l1 s1 d1 => simp [exactTxTransfer, exactSplitPut] at hq; exact exact_addr_region_ne hq (by simp [Params.sendDataCell, inputCell, exactRecvSplitsCell])
      | offset l1 s1 d1 => simp [exactTxTransfer, exactOffsetPut] at hq; exact exact_addr_region_ne hq (by simp [Params.sendDataCell, inputCell, exactRecvOffsetsCell])
      | data l1 s1 d1 => simp [exactTxTransfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.sendDataCell, inputCell])
      | fwd l1 s1 d1 => simp [exactTxTransfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.sendDataCell, inputCell])
  | fwd l s0 d0 =>
    simp [exactTxTransfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split l1 s1 d1 => simp [exactTxTransfer, exactSplitPut] at hq; exact exact_addr_region_ne hq (by simp [Params.recvDataCell, recvCell, exactRecvSplitsCell])
      | offset l1 s1 d1 => simp [exactTxTransfer, exactOffsetPut] at hq; exact exact_addr_region_ne hq (by simp [Params.recvDataCell, recvCell, exactRecvOffsetsCell])
      | data l1 s1 d1 => simp [exactTxTransfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
      | fwd l1 s1 d1 =>
        simp [exactTxTransfer, fwdPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hk1 heq.symm; exact hneTag rfl
    · cases tag' with
      | split l1 s1 d1 => simp [exactTxTransfer, exactSplitPut] at hq; exact exact_addr_region_ne hq (by simp [Params.relayDataCell, relayCell, exactRecvSplitsCell])
      | offset l1 s1 d1 => simp [exactTxTransfer, exactOffsetPut] at hq; exact exact_addr_region_ne hq (by simp [Params.relayDataCell, relayCell, exactRecvOffsetsCell])
      | data l1 s1 d1 =>
        simp [exactTxTransfer, dataPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq] at hti
        have hrw : l * 42 + 21 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d0)) := by
          have := (nodeOf s0).isLt; rcases fin2_cases (localRankOf d0) with hld | hld <;> simp [hld] at hti <;> omega
        have hpSig := (inv.ordRelayWait l (relayOf s0 (nodeOf d0)) (nodeOf s0) hrw).1
        simp only [relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local] at hpSig
        have hdl : g.deliv (.data l s0 d0) = true := by
          rcases fin2_cases (nodeOf d0) with hnd | hnd
          · simp only [hnd, ↓reduceIte] at hpSig
            exact (inv.ordPushQuiet0 l s0 d0 hnd (by omega)).1
          · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hpSig
            exact (inv.ordPushQuiet1 l s0 d0 hnd (by omega)).1
        rw [hdl] at hd'; cases hd'
      | fwd l1 s1 d1 => simp [exactTxTransfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])

/-- **Fault freedom (`¬ Fault`)** for every reachable configuration of `sourceExactRepLaunch`. -/
theorem sourceExact_no_fault (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {s : Config Nat}
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched s) :
    ¬ Fault (sourceExactRepLaunch K reach p w) s := by
  obtain ⟨g, inv⟩ := exactInv_run K reach p w hfits hH hinit run
  intro hfault
  rcases hfault with ⟨a, cursor, atPC, hnoStep, hnotBlk⟩ | ⟨o, ho, hpf⟩
  · cases cursor with
    | ready pc => exact hnoStep (exact_ready_agent_can_step hfits hH run inv atPC)
    | waiting h t k =>
      rcases exact_waiting_agent_step_or_blocked run inv atPC with hstep | hblk
      · exact hnoStep hstep
      · exact hnotBlk hblk
  · obtain ⟨tag, _, hti, _, hown, htr, _, _⟩ := inv.pendingAll o ho
    obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := exact_tag_completion_counter inv tag hti
    rcases hpf with hacc | ⟨k, q, m, hacc, hdead⟩ | ⟨b', hb', _, hnone⟩ | ⟨b', q, hb', hcw, hmem⟩
    · exact hacc (hown ▸ htr ▸ exact_tag_complete_accessible p tag)
    · exact hdead (exact_tag_complete_live p s tag k q m (htr ▸ hacc))
    · rw [htr, hcomp] at hb'; cases hb'; rw [hcnt] at hnone; cases hnone
    · rw [htr, hcomp] at hb'; cases hb'; exact hdisj q hcw (htr ▸ hmem)

/-- **`Safe` = `SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`** for `sourceExactRepLaunch`. -/
theorem sourceExact_safe (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init) :
    Safe (sourceExactRepLaunch K reach p w) init :=
  ⟨sourceExactLaunch_sound K .repaired reach p w,
   sourceExact_drf K reach p w hfits hH hinit,
   fun _ _ run => sourceExact_no_fault K reach p w hfits hH hinit run⟩

/-! ## 2. Drainability and Liveness (`CanCompleteFromEveryPrefix`, `Completes`) -/

private def exactRemRank (K : Nat) (g : ExactGhost) (r : Fin 4) : Nat :=
  (K * 42 + 1 - g.mSeg r) + (K * 42 - g.mEmit r) +
  (K * 26 + 1 - g.pSeg r) + (K * 26 - g.pEmit r)

private def exactRemSteps (K : Nat) (g : ExactGhost) : Nat :=
  exactRemRank K g 0 + exactRemRank K g 1 + exactRemRank K g 2 + exactRemRank K g 3

private theorem exact_ghost_meta_eq_of_pc_eq {K reach p w init g₁ s₁ g₂ s₂}
    (inv₁ : ExactInv K reach p w init g₁ s₁) (inv₂ : ExactInv K reach p w init g₂ s₂)
    (r : Fin 4) (hpc : s₁.pc (metaCta r) = s₂.pc (metaCta r)) :
    g₁.mSeg r = g₂.mSeg r ∧ g₁.mEmit r = g₂.mEmit r := by
  rcases inv₁.pcMeta r with ⟨hs1, hp1⟩ | ⟨_, hs1, hp1⟩ | ⟨he1, hs1, hp1⟩ <;>
    rcases inv₂.pcMeta r with ⟨hs2, hp2⟩ | ⟨_, hs2, hp2⟩ | ⟨he2, hs2, hp2⟩
  · rw [hp1, hp2] at hpc; injection hpc with h1; injection h1 with h2; exact ⟨by omega, h2⟩
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; injection hpc with h1; injection h1 with _ _ hk
    have h0 := congrFun hk []; exact ⟨by omega, by omega⟩
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; cases hpc
  · exact ⟨by omega, by omega⟩

private theorem exact_ghost_push_eq_of_pc_eq {K reach p w init g₁ s₁ g₂ s₂}
    (inv₁ : ExactInv K reach p w init g₁ s₁) (inv₂ : ExactInv K reach p w init g₂ s₂)
    (r : Fin 4) (hpc : s₁.pc (pushCta r) = s₂.pc (pushCta r)) :
    g₁.pSeg r = g₂.pSeg r ∧ g₁.pEmit r = g₂.pEmit r := by
  rcases inv₁.pcPush r with ⟨hs1, hp1⟩ | ⟨_, hs1, hp1⟩ | ⟨he1, hs1, hp1⟩ <;>
    rcases inv₂.pcPush r with ⟨hs2, hp2⟩ | ⟨_, hs2, hp2⟩ | ⟨he2, hs2, hp2⟩
  · rw [hp1, hp2] at hpc; injection hpc with h1; injection h1 with h2; exact ⟨by omega, h2⟩
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; injection hpc with h1; injection h1 with _ _ hk
    have h0 := congrFun hk []; exact ⟨by omega, by omega⟩
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; cases hpc
  · rw [hp1, hp2] at hpc; cases hpc
  · exact ⟨by omega, by omega⟩

private def exactMetaPhase (s : Nat) : Nat :=
  if s < 6 then 0
  else if s = 6 then 1
  else if s = 7 then 2
  else if s < 10 then 3
  else if s = 10 then 4
  else if s < 20 then 5
  else if s < 30 then 6
  else if s < 32 then 7
  else if s = 32 then 8
  else if s < 38 then 9
  else if s = 38 then 10
  else if s = 39 then 11
  else if s = 40 then 12
  else 13

private def exactPushPhase (s : Nat) : Nat :=
  if s < 2 then 3
  else if s = 2 then 4
  else if s < 16 then 5
  else if s < 18 then 7
  else if s = 18 then 8
  else if s < 24 then 9
  else if s = 24 then 10
  else 11

private theorem exactMetaPhase_lt14 (s : Nat) : exactMetaPhase s < 14 := by
  by_cases h42 : s < 42
  · have hdec : (List.range 42).all (fun k => exactMetaPhase k < 14) = true := by decide
    have h1 := List.all_eq_true.mp hdec s (List.mem_range.mpr h42)
    simpa using h1
  · unfold exactMetaPhase
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
        if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
        if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
    omega

private theorem exactPushPhase_lt14 (s : Nat) : exactPushPhase s < 14 := by
  by_cases h26 : s < 26
  · have hdec : (List.range 26).all (fun k => exactPushPhase k < 14) = true := by decide
    have h1 := List.all_eq_true.mp hdec s (List.mem_range.mpr h26)
    simpa using h1
  · unfold exactPushPhase
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
        if_neg (by omega), if_neg (by omega), if_neg (by omega)]
    omega

private def exactMetaPhaseRank (K k : Nat) : Nat :=
  if k ≥ K * 42 then K * 14 else (k / 42) * 14 + exactMetaPhase (k % 42)

private def exactPushPhaseRank (K k : Nat) : Nat :=
  if k ≥ K * 26 then K * 14 else (k / 26) * 14 + exactPushPhase (k % 26)

private theorem exactMetaPhaseRank_lt (K k : Nat) (hk : k < K * 42) : exactMetaPhaseRank K k < K * 14 := by
  unfold exactMetaPhaseRank; rw [if_neg (by omega)]
  have := exactMetaPhase_lt14 (k % 42); omega

private theorem exactPushPhaseRank_lt (K k : Nat) (hk : k < K * 26) : exactPushPhaseRank K k < K * 14 := by
  unfold exactPushPhaseRank; rw [if_neg (by omega)]
  have := exactPushPhase_lt14 (k % 26); omega

private theorem exactMetaPhaseRank_ge_bound {K k l ph th : Nat} (hlK : l < K)
    (hle : l * 14 + ph ≤ exactMetaPhaseRank K k) (hph : ph < 14) (hth : th < 42)
    (hstep : ∀ s < 42, ph ≤ exactMetaPhase s → th ≤ s) :
    l * 42 + th ≤ k := by
  unfold exactMetaPhaseRank at hle
  by_cases hge : k ≥ K * 42
  · omega
  · rw [if_neg hge] at hle
    have hlt14 := exactMetaPhase_lt14 (k % 42)
    have hdiv : l ≤ k / 42 := by omega
    rcases Nat.eq_or_lt_of_le hdiv with hEq | hLt
    · have hphle : ph ≤ exactMetaPhase (k % 42) := by omega
      have hmod := hstep (k % 42) (Nat.mod_lt _ (by decide)) hphle
      omega
    · omega

private theorem exactPushPhaseRank_ge_bound {K k l ph th : Nat} (hlK : l < K)
    (hle : l * 14 + ph ≤ exactPushPhaseRank K k) (hph : ph < 14) (hth : th < 26)
    (hstep : ∀ s < 26, ph ≤ exactPushPhase s → th ≤ s) :
    l * 26 + th ≤ k := by
  unfold exactPushPhaseRank at hle
  by_cases hge : k ≥ K * 26
  · omega
  · rw [if_neg hge] at hle
    have hlt14 := exactPushPhase_lt14 (k % 26)
    have hdiv : l ≤ k / 26 := by omega
    rcases Nat.eq_or_lt_of_le hdiv with hEq | hLt
    · have hphle : ph ≤ exactPushPhase (k % 26) := by omega
      have hmod := hstep (k % 26) (Nat.mod_lt _ (by decide)) hphle
      omega
    · omega

private theorem exact_remSteps_after_step_lt {K reach p w init g s g' s' a}
    (inv : ExactInv K reach p w init g s) (inv' : ExactInv K reach p w init g' s')
    (hstep : step (sourceExactRepLaunch K reach p w) s (.agent a) s') :
    exactRemSteps K g' < exactRemSteps K g := by
  have hpcOther : ∀ a', a' ≠ a → s'.pc a' = s.pc a' := fun a' hne => by
    cases hstep with
    | segment _ _ _ _ _ => simp [Function.update_of_ne hne]
    | fire _ _ _ => simp [Function.update_of_ne hne]
  have hstepAdv : ∀ r : Fin 4,
      (a = metaCta r → exactRemRank K g' r < exactRemRank K g r) ∧
      (a = pushCta r → exactRemRank K g' r < exactRemRank K g r) ∧
      (a ≠ metaCta r ∧ a ≠ pushCta r → exactRemRank K g' r = exactRemRank K g r) := by
    intro r
    refine ⟨fun ha => ?_, fun ha => ?_, fun ⟨h1, h2⟩ => ?_⟩
    · subst ha
      have hpEq := exact_ghost_push_eq_of_pc_eq inv' inv r (hpcOther (pushCta r) (Ne.symm (metaCta_ne_pushCta r r)))
      have hb := inv.mBounds r
      cases hstep with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with hpcEq; subst hpcEq
          by_cases hlt : g.mEmit r < K * 42
          · have hnext : (((sourceExactRepLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor =
                some (.waiting (exactMetaRepStep p r (g.mEmit r / 42) ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.mEmit r + 1)) := by
              change (match (exactPlanOf K .repaired p (metaCta r))[g.mEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.mEmit r + 1) | none => Next.finish).cursor = _
              simp only [exactPlanOf, agentRole_metaCta, exactMetaPlan_getElem?, if_pos hlt]; rfl
            rcases inv'.pcMeta r with ⟨_, hpc'⟩ | ⟨_, hse', hpc'⟩ | ⟨_, _, hpc'⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; injection hpc' with h2'; injection h2' with _ _ hk
              have h0 := congrFun hk []; unfold exactRemRank; rw [hpEq.1, hpEq.2]; omega
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
          · have hnext : (((sourceExactRepLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor = none := by
              change (match (exactPlanOf K .repaired p (metaCta r))[g.mEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.mEmit r + 1) | none => Next.finish).cursor = none
              simp only [exactPlanOf, agentRole_metaCta, exactMetaPlan_getElem?, if_neg hlt]; rfl
            rcases inv'.pcMeta r with ⟨_, hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨he', hs', _⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · unfold exactRemRank; rw [hpEq.1, hpEq.2]; omega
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
            unfold exactRemRank; rw [hpEq.1, hpEq.2]; omega
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
        · rw [atPC] at hpc; cases hpc
    · subst ha
      have hmEq := exact_ghost_meta_eq_of_pc_eq inv' inv r (hpcOther (metaCta r) (metaCta_ne_pushCta r r))
      have hb := inv.pBounds r
      cases hstep with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with hpcEq; subst hpcEq
          by_cases hlt : g.pEmit r < K * 26
          · have hnext : (((sourceExactRepLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor =
                some (.waiting (exactPushRepStep p r (g.pEmit r / 26) ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.pEmit r + 1)) := by
              change (match (exactPlanOf K .repaired p (pushCta r))[g.pEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.pEmit r + 1) | none => Next.finish).cursor = _
              simp only [exactPlanOf, agentRole_pushCta, exactPushPlan_getElem?, if_pos hlt]; rfl
            rcases inv'.pcPush r with ⟨_, hpc'⟩ | ⟨_, hse', hpc'⟩ | ⟨_, _, hpc'⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; injection hpc' with h2'; injection h2' with _ _ hk
              have h0 := congrFun hk []; unfold exactRemRank; rw [hmEq.1, hmEq.2]; omega
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
          · have hnext : (((sourceExactRepLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor = none := by
              change (match (exactPlanOf K .repaired p (pushCta r))[g.pEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.pEmit r + 1) | none => Next.finish).cursor = none
              simp only [exactPlanOf, agentRole_pushCta, exactPushPlan_getElem?, if_neg hlt]; rfl
            rcases inv'.pcPush r with ⟨_, hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨he', hs', _⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · unfold exactRemRank; rw [hmEq.1, hmEq.2]; omega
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
            unfold exactRemRank; rw [hmEq.1, hmEq.2]; omega
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
        · rw [atPC] at hpc; cases hpc
    · have hmEq := exact_ghost_meta_eq_of_pc_eq inv' inv r (hpcOther (metaCta r) (Ne.symm h1))
      have hpEq := exact_ghost_push_eq_of_pc_eq inv' inv r (hpcOther (pushCta r) (Ne.symm h2))
      unfold exactRemRank; rw [hmEq.1, hmEq.2, hpEq.1, hpEq.2]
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
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      have hlt := (hstepAdv r).1 rfl
      have hne : ∀ r' : Fin 4, r' ≠ r → exactRemRank K g' r' = exactRemRank K g r' := fun r' hne =>
        (hstepAdv r').2.2 ⟨fun heq => hne (metaCta_inj heq).symm, metaCta_ne_pushCta r r'⟩
      unfold exactRemSteps
      rcases fin4_cases r with rfl | rfl | rfl | rfl
      · rw [hne 1 (by decide), hne 2 (by decide), hne 3 (by decide)]; omega
      · rw [hne 0 (by decide), hne 2 (by decide), hne 3 (by decide)]; omega
      · rw [hne 0 (by decide), hne 1 (by decide), hne 3 (by decide)]; omega
      · rw [hne 0 (by decide), hne 1 (by decide), hne 2 (by decide)]; omega
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      have hlt := (hstepAdv r).2.1 rfl
      have hne : ∀ r' : Fin 4, r' ≠ r → exactRemRank K g' r' = exactRemRank K g r' := fun r' hne =>
        (hstepAdv r').2.2 ⟨(metaCta_ne_pushCta r' r).symm, fun heq => hne (pushCta_inj heq).symm⟩
      unfold exactRemSteps
      rcases fin4_cases r with rfl | rfl | rfl | rfl
      · rw [hne 1 (by decide), hne 2 (by decide), hne 3 (by decide)]; omega
      · rw [hne 0 (by decide), hne 2 (by decide), hne 3 (by decide)]; omega
      · rw [hne 0 (by decide), hne 1 (by decide), hne 3 (by decide)]; omega
      · rw [hne 0 (by decide), hne 1 (by decide), hne 2 (by decide)]; omega

private theorem exact_pushDelivSum_ge {K : Nat} {g : ExactGhost} (r : Fin 4) (l : Nat) (hlK : l < K)
    (hprev : ∀ l' < l, ∀ d : Fin 4, g.deliv (.data l' r d) = true)
    (hcur : ∀ d : Fin 4, nodeOf d = 0 → g.deliv (.data l r d) = true) :
    4 * l + 2 ≤ exactPushDelivSum K g r := by
  have hpart : ∀ n ≤ K,
      ((List.range n).map fun l' =>
        eb2n (g.deliv (.data l' r 0)) + eb2n (g.deliv (.data l' r 1)) +
        eb2n (g.deliv (.data l' r 2)) + eb2n (g.deliv (.data l' r 3))).sum ≥
      (if l < n then 4 * l + 2 else if n ≤ l then 4 * n else 0) := by
    intro n hn
    induction n with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      have ihm := ih (by omega)
      by_cases hml : m < l
      · have h0 : eb2n (g.deliv (.data m r 0)) = 1 := by simp [eb2n, hprev m hml 0]
        have h1 : eb2n (g.deliv (.data m r 1)) = 1 := by simp [eb2n, hprev m hml 1]
        have h2 : eb2n (g.deliv (.data m r 2)) = 1 := by simp [eb2n, hprev m hml 2]
        have h3 : eb2n (g.deliv (.data m r 3)) = 1 := by simp [eb2n, hprev m hml 3]
        rw [h0, h1, h2, h3]
        split_ifs at ihm ⊢ <;> omega
      · by_cases hmeq : m = l
        · subst hmeq
          have h0 : eb2n (g.deliv (.data m r 0)) = 1 := by simp [eb2n, hcur 0 rfl]
          have h1 : eb2n (g.deliv (.data m r 1)) = 1 := by simp [eb2n, hcur 1 rfl]
          rw [h0, h1]
          split_ifs at ihm ⊢ <;> omega
        · split_ifs at ihm ⊢ <;> omega
  have h := hpart K (Nat.le_refl K)
  simp only [hlK, ↓reduceIte] at h
  exact h

private theorem exact_pushDelivSum_ge4 {K : Nat} {g : ExactGhost} (r : Fin 4) (l : Nat) (hlK : l ≤ K)
    (hall : ∀ l' < l, ∀ d : Fin 4, g.deliv (.data l' r d) = true) :
    4 * l ≤ exactPushDelivSum K g r := by
  have hpart : ∀ n ≤ K,
      ((List.range n).map fun l' =>
        eb2n (g.deliv (.data l' r 0)) + eb2n (g.deliv (.data l' r 1)) +
        eb2n (g.deliv (.data l' r 2)) + eb2n (g.deliv (.data l' r 3))).sum ≥
      4 * Nat.min n l := by
    intro n hn
    induction n with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      have ihm := ih (by omega)
      simp only [Nat.min_def] at ihm ⊢
      by_cases hml : m < l
      · have h0 : eb2n (g.deliv (.data m r 0)) = 1 := by simp [eb2n, hall m hml 0]
        have h1 : eb2n (g.deliv (.data m r 1)) = 1 := by simp [eb2n, hall m hml 1]
        have h2 : eb2n (g.deliv (.data m r 2)) = 1 := by simp [eb2n, hall m hml 2]
        have h3 : eb2n (g.deliv (.data m r 3)) = 1 := by simp [eb2n, hall m hml 3]
        rw [h0, h1, h2, h3]; split_ifs at ihm ⊢ <;> omega
      · split_ifs at ihm ⊢ <;> omega
  have h := hpart K (Nat.le_refl K)
  have hmin : Nat.min K l = l := Nat.min_eq_right hlK
  rw [hmin] at h; exact h

private theorem exact_fwdDelivSum_ge4 {K : Nat} {g : ExactGhost} (rl : Fin 4) (l : Nat) (hlK : l ≤ K)
    (hall : ∀ l' < l, ∀ (sn dLr : Fin 2),
      g.deliv (.fwd l' (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = true) :
    4 * l ≤ exactFwdDelivSum K g rl := by
  have hpart : ∀ n ≤ K,
      ((List.range n).map fun l' =>
        eb2n (g.deliv (.fwd l' (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0))) +
        eb2n (g.deliv (.fwd l' (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0))) +
        eb2n (g.deliv (.fwd l' (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1))) +
        eb2n (g.deliv (.fwd l' (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1)))).sum ≥
      4 * Nat.min n l := by
    intro n hn
    induction n with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      have ihm := ih (by omega)
      simp only [Nat.min_def] at ihm ⊢
      by_cases hml : m < l
      · have h00 : eb2n (g.deliv (.fwd m (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0))) = 1 := by simp [eb2n, hall m hml 0 0]
        have h10 : eb2n (g.deliv (.fwd m (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0))) = 1 := by simp [eb2n, hall m hml 1 0]
        have h01 : eb2n (g.deliv (.fwd m (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1))) = 1 := by simp [eb2n, hall m hml 0 1]
        have h11 : eb2n (g.deliv (.fwd m (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1))) = 1 := by simp [eb2n, hall m hml 1 1]
        rw [h00, h10, h01, h11]; split_ifs at ihm ⊢ <;> omega
      · split_ifs at ihm ⊢ <;> omega
  have h := hpart K (Nat.le_refl K)
  have hmin : Nat.min K l = l := Nat.min_eq_right hlK
  rw [hmin] at h; exact h

private theorem exactMetaPhase_ge_of_decide (p₀ s₀ : Nat)
    (hdec : (List.range 42).all (fun s => !(p₀ ≤ exactMetaPhase s) || (s₀ ≤ s)) = true)
    (s : Nat) (hs42 : s < 42) (hp : p₀ ≤ exactMetaPhase s) : s₀ ≤ s := by
  have h1 := List.all_eq_true.mp hdec s (List.mem_range.mpr hs42)
  simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not, decide_eq_true_eq] at h1
  rcases h1 with hnot | hle
  · exact absurd hp hnot
  · exact hle

private theorem exactPushPhase_ge_of_decide (p₀ s₀ : Nat)
    (hdec : (List.range 26).all (fun s => !(p₀ ≤ exactPushPhase s) || (s₀ ≤ s)) = true)
    (s : Nat) (hs26 : s < 26) (hp : p₀ ≤ exactPushPhase s) : s₀ ≤ s := by
  have h1 := List.all_eq_true.mp hdec s (List.mem_range.mpr hs26)
  simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not, decide_eq_true_eq] at h1
  rcases h1 with hnot | hle
  · exact absurd hp hnot
  · exact hle

private theorem exact_meta_wait_enabled_at_min {K reach p w init g s}
    (inv : ExactInv K reach p w init g s) (hnil : s.pending = [])
    (M : Nat) (r : Fin 4) (hMr : M = exactMetaPhaseRank K (g.mEmit r)) (hMlt : M < K * 14)
    (hMetaGe : ∀ r' : Fin 4, M ≤ exactMetaPhaseRank K (g.mEmit r'))
    (hPushGe : ∀ r' : Fin 4, M ≤ exactPushPhaseRank K (g.pEmit r'))
    {c cmp n m actual}
    (hev : (exactMetaRepStep p r (g.mEmit r / 42) ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩).emit.event = .wait c cmp n m)
    (hread : s.count? (sourceExactRepLaunch K reach p w).initialCount c = some actual) :
    cmp.holds actual n := by
  have hAllDeliv : ∀ tag : TxTag, tag.launch < K → exactTagInit g tag = true → g.deliv tag = true := by
    intro tag hlK hti
    cases hd : g.deliv tag with
    | true => rfl
    | false => obtain ⟨o, ho, _, _, _⟩ := inv.pendingOfTag tag hlK hti hd; rw [hnil] at ho; cases ho
  have hltK : g.mEmit r < K * 42 := by
    by_contra hge; unfold exactMetaPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
  let l := g.mEmit r / 42
  have hlK : l < K := by omega
  have hMr' : M = l * 14 + exactMetaPhase (g.mEmit r % 42) := by
    unfold exactMetaPhaseRank at hMr; rw [if_neg (by omega)] at hMr; exact hMr
  have hMod : ∀ st : Fin 42, exactMetaStepKind st = exactMetaStepKind ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ →
      (exactMetaStepKind st = .c8Quiet → st.val = 5) ∧
      (exactMetaStepKind st = .peOpenWait → st.val = 7) ∧
      (exactMetaStepKind st = .buildMetaC1Quiet → st.val = 8) ∧
      (exactMetaStepKind st = .gr1Wait → st.val = 10) ∧
      (exactMetaStepKind st = .c3MetaWait → st.val = 20) ∧
      (exactMetaStepKind st = .computeOutRelayWait0 → st.val = 21) ∧
      (exactMetaStepKind st = .relayWait1 → st.val = 22) ∧
      (exactMetaStepKind st = .c11Hop2Quiet → st.val = 27) ∧
      (exactMetaStepKind st = .c5Quiet → st.val = 30) ∧
      (exactMetaStepKind st = .gr2Wait → st.val = 32) ∧
      (∀ srcLr, exactMetaStepKind st = .c12FwdWait srcLr → st.val = 34 + srcLr.val) ∧
      (exactMetaStepKind st = .c14MetaWait → st.val = 36) ∧
      (exactMetaStepKind st = .localCopy0C7Quiet → st.val = 37) ∧
      (exactMetaStepKind st = .gr3Wait → st.val = 39) ∧
      (exactMetaStepKind st = .peCloseWait → st.val = 41) := by
    intro st _; fin_cases st <;>
      refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_,
        fun h => ?_, fun h => ?_, fun h => ?_, fun _ h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;>
      simp [exactMetaStepKind] at h <;> (try subst h) <;> rfl
  have hm := hMod ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ rfl
  unfold exactMetaRepStep exactMetaStep at hev
  cases hk : exactMetaStepKind ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hev <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hev <;>
    (try split_ifs at hev) <;> simp [mkStep] at hev
  case c8Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.fwdDelivEq r]
    have hge := exact_fwdDelivSum_ge4 r l (Nat.le_of_lt hlK) fun l' hl' sn dLr =>
      hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq,
          relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
        have := sn.isLt; have := dLr.isLt; omega)
    exact hge
  case peOpenWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = exactPeBarCount g := by rw [← inv.cntPeBar]; simpa [Machine.count?, peBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 42 = 7 := hm.2.1 hk
    have hM2 : M = l * 14 + 2 := by rw [hMr', hph]; rfl
    have hge : ∀ r' : Fin 4, 2 * l + 1 ≤ exactMetaPeArr (g.mEmit r') := fun r' => by
      have h7 : l * 42 + 7 ≤ g.mEmit r' := exactMetaPhaseRank_ge_bound hlK (hM2 ▸ hMetaGe r') (by omega) (by omega)
        (exactMetaPhase_ge_of_decide _ _ (by decide))
      unfold exactMetaPeArr; have := Nat.div_add_mod (g.mEmit r') 42; split_ifs <;> omega
    have h0 := hge 0; have h1 := hge 1; have h2 := hge 2; have h3 := hge 3
    simp only [Cmp.holds, exactPeBarCount]; omega
  case buildMetaC1Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.fwdDelivEq r]
    exact exact_fwdDelivSum_ge4 r l (Nat.le_of_lt hlK) fun l' hl' sn dLr =>
      hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq,
          relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
        have := sn.isLt; have := dLr.isLt; omega)
  case gr1Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = exactGridBarCount g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 42 = 10 := hm.2.2.2.1 hk
    have hM4 : M = l * 14 + 4 := by rw [hMr', hph]; rfl
    have hm10 : l * 42 + 10 ≤ g.mEmit r := by omega
    have hp2 : l * 26 + 2 ≤ g.pEmit r := exactPushPhaseRank_ge_bound hlK (hM4 ▸ hPushGe r) (by omega) (by omega)
      (exactPushPhase_ge_of_decide _ _ (by decide))
    simp only [Cmp.holds, exactGridBarCount, exactMetaGridArr, exactPushGridArr]; split_ifs <;> omega
  case c3MetaWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 42 = 20 := hm.2.2.2.2.1 hk
    have hM6 : M = l * 14 + 6 := by rw [hMr', hph]; rfl
    have hall8 : ∀ (src : Fin 4) (kk : Fin 2), g.deliv (metaTag l src r kk) = true := fun src kk => by
      have hsrc20 : l * 42 + 20 ≤ g.mEmit src := exactMetaPhaseRank_ge_bound hlK (hM6 ▸ hMetaGe src) (by omega) (by omega)
        (exactMetaPhase_ge_of_decide _ _ (by decide))
      exact hAllDeliv _ (by unfold metaTag; split_ifs <;> exact hlK) (by
        unfold metaTag; split_ifs <;>
          (simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega))
    have hm8 : metaDelivInLaunch g r l = 8 := (metaDelivInLaunch_eq_eight_iff g r l).mpr hall8
    have hz : metaZeroCnt (g.mEmit r) = l + 1 := by unfold metaZeroCnt; split_ifs <;> omega
    have hcell : s.mem.cell (metaSigPad r) = .of .nat 8 := by
      rw [inv.memMetaSig r, hz]; simp [hm8]
    change (s.mem.cell (metaSigPad r)).readAs .nat = some actual at hread
    rw [hcell] at hread; have hact : actual = 8 := Option.some.inj hread.symm; rw [hact]; rfl
  case computeOutRelayWait0 =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 42 = 21 := hm.2.2.2.2.2.1 hk
    have hM6 : M = l * 14 + 6 := by rw [hMr', hph]; rfl
    have hp16 : l * 26 + 16 ≤ g.pEmit (rankOf 0 (localRankOf r)) :=
      exactPushPhaseRank_ge_bound hlK (hM6 ▸ hPushGe _) (by omega) (by omega)
        (exactPushPhase_ge_of_decide _ _ (by decide))
    have hz : relayZeroCnt (g.mEmit r) 0 = l + 1 := by unfold relayZeroCnt; split_ifs <;> omega
    have hw : exactRelayBumpCnt (g.pEmit (rankOf 0 (localRankOf r))) (nodeOf r) = l + 1 := by
      have hlock := inv.relayLockstep r 0
      have hge : l + 1 ≤ exactRelayBumpCnt (g.pEmit (rankOf 0 (localRankOf r))) (nodeOf r) := by
        unfold exactRelayBumpCnt; have := Nat.div_add_mod (g.pEmit (rankOf 0 (localRankOf r))) 26; split_ifs <;> omega
      omega
    have hcell : s.mem.cell (relaySigPad r 0) = .of .nat 1 := by rw [inv.memRelaySig r 0, hz, hw]; simp
    change (s.mem.cell (relaySigPad r 0)).readAs .nat = some actual at hread
    rw [hcell] at hread; have hact : actual = 1 := Option.some.inj hread.symm; rw [hact]; exact Nat.le_refl 1
  case relayWait1 =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 42 = 22 := hm.2.2.2.2.2.2.1 hk
    have hM6 : M = l * 14 + 6 := by rw [hMr', hph]; rfl
    have hp16 : l * 26 + 16 ≤ g.pEmit (rankOf 1 (localRankOf r)) :=
      exactPushPhaseRank_ge_bound hlK (hM6 ▸ hPushGe _) (by omega) (by omega)
        (exactPushPhase_ge_of_decide _ _ (by decide))
    have hz : relayZeroCnt (g.mEmit r) 1 = l + 1 := by unfold relayZeroCnt; split_ifs <;> omega
    have hw : exactRelayBumpCnt (g.pEmit (rankOf 1 (localRankOf r))) (nodeOf r) = l + 1 := by
      have hlock := inv.relayLockstep r 1
      have hge : l + 1 ≤ exactRelayBumpCnt (g.pEmit (rankOf 1 (localRankOf r))) (nodeOf r) := by
        unfold exactRelayBumpCnt; have := Nat.div_add_mod (g.pEmit (rankOf 1 (localRankOf r))) 26; split_ifs <;> omega
      omega
    have hcell : s.mem.cell (relaySigPad r 1) = .of .nat 1 := by rw [inv.memRelaySig r 1, hz, hw]; simp
    change (s.mem.cell (relaySigPad r 1)).readAs .nat = some actual at hread
    rw [hcell] at hread; have hact : actual = 1 := Option.some.inj hread.symm; rw [hact]; exact Nat.le_refl 1
  case c11Hop2Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.fwdDelivEq r]
    have hph : g.mEmit r % 42 = 27 := hm.2.2.2.2.2.2.2.1 hk
    exact exact_fwdDelivSum_ge4 r (l + 1) hlK fun l' hl' sn dLr =>
      hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq,
          relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
        have := sn.isLt; have := dLr.isLt; omega)
  case c5Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.fwdDelivEq r]
    have hph : g.mEmit r % 42 = 30 := hm.2.2.2.2.2.2.2.2.1 hk
    exact exact_fwdDelivSum_ge4 r (l + 1) hlK fun l' hl' sn dLr =>
      hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq,
          relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
        have := sn.isLt; have := dLr.isLt; omega)
  case gr2Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = exactGridBarCount g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 42 = 32 := hm.2.2.2.2.2.2.2.2.2.1 hk
    have hM8 : M = l * 14 + 8 := by rw [hMr', hph]; rfl
    have hm32 : l * 42 + 32 ≤ g.mEmit r := by omega
    have hp18 : l * 26 + 18 ≤ g.pEmit r := exactPushPhaseRank_ge_bound hlK (hM8 ▸ hPushGe r) (by omega) (by omega)
      (exactPushPhase_ge_of_decide _ _ (by decide))
    simp only [Cmp.holds, exactGridBarCount, exactMetaGridArr, exactPushGridArr]; split_ifs <;> omega
  case c12FwdWait srcLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 42 = 34 + srcLr.val := hm.2.2.2.2.2.2.2.2.2.2.1 srcLr hk
    have hM9 : M = l * 14 + 9 := by
      rw [hMr', hph]; rcases fin2_cases srcLr with rfl | rfl <;> rfl
    let rl := rankOf (nodeOf r) srcLr
    have hrl33 : l * 42 + 33 ≤ g.mEmit rl := exactMetaPhaseRank_ge_bound hlK (hM9 ▸ hMetaGe rl) (by omega) (by omega)
      (exactMetaPhase_ge_of_decide _ _ (by decide))
    have hz : fwdZeroCnt (g.mEmit r) srcLr = l + 1 := by unfold fwdZeroCnt; have := srcLr.isLt; split_ifs <;> omega
    have hw : exactFwdBumpCnt (g.mEmit rl) (localRankOf r) = l + 1 := by
      have hlock := inv.fwdLockstep r srcLr
      have hge : l + 1 ≤ exactFwdBumpCnt (g.mEmit rl) (localRankOf r) := by
        unfold exactFwdBumpCnt; have := Nat.div_add_mod (g.mEmit rl) 42; have := (localRankOf r).isLt; split_ifs <;> omega
      dsimp only [rl] at hge ⊢; omega
    have hcell : s.mem.cell (fwdSigPad r srcLr) = .of .nat 1 := by rw [inv.memFwdSig r srcLr, hz, hw]; simp
    change (s.mem.cell (fwdSigPad r srcLr)).readAs .nat = some actual at hread
    rw [hcell] at hread; have hact : actual = 1 := Option.some.inj hread.symm; rw [hact]; rfl
  case c14MetaWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 42 = 36 := hm.2.2.2.2.2.2.2.2.2.2.2.1 hk
    have hM9 : M = l * 14 + 9 := by rw [hMr', hph]; rfl
    have hall8 : ∀ (src : Fin 4) (kk : Fin 2), g.deliv (metaTag l src r kk) = true := fun src kk => by
      have hsrc33 : l * 42 + 33 ≤ g.mEmit src := exactMetaPhaseRank_ge_bound hlK (hM9 ▸ hMetaGe src) (by omega) (by omega)
        (exactMetaPhase_ge_of_decide _ _ (by decide))
      exact hAllDeliv _ (by unfold metaTag; split_ifs <;> exact hlK) (by
        unfold metaTag; split_ifs <;>
          (simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega))
    have hm8 : metaDelivInLaunch g r l = 8 := (metaDelivInLaunch_eq_eight_iff g r l).mpr hall8
    have hz : metaZeroCnt (g.mEmit r) = l + 1 := by unfold metaZeroCnt; split_ifs <;> omega
    have hcell : s.mem.cell (metaSigPad r) = .of .nat 8 := by rw [inv.memMetaSig r, hz]; simp [hm8]
    change (s.mem.cell (metaSigPad r)).readAs .nat = some actual at hread
    rw [hcell] at hread; have hact : actual = 8 := Option.some.inj hread.symm; rw [hact]; rfl
  case localCopy0C7Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.fwdDelivEq r]
    have hph : g.mEmit r % 42 = 37 := hm.2.2.2.2.2.2.2.2.2.2.2.2.1 hk
    exact exact_fwdDelivSum_ge4 r (l + 1) hlK fun l' hl' sn dLr =>
      hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq,
          relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
        have := sn.isLt; have := dLr.isLt; omega)
  case gr3Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = exactGridBarCount g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 42 = 39 := hm.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hk
    have hM11 : M = l * 14 + 11 := by rw [hMr', hph]; rfl
    have hm39 : l * 42 + 39 ≤ g.mEmit r := by omega
    have hp25 : l * 26 + 25 ≤ g.pEmit r := exactPushPhaseRank_ge_bound hlK (hM11 ▸ hPushGe r) (by omega) (by omega)
      (exactPushPhase_ge_of_decide _ _ (by decide))
    simp only [Cmp.holds, exactGridBarCount, exactMetaGridArr, exactPushGridArr]; split_ifs <;> omega
  case peCloseWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = exactPeBarCount g := by rw [← inv.cntPeBar]; simpa [Machine.count?, peBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 42 = 41 := hm.2.2.2.2.2.2.2.2.2.2.2.2.2.2 hk
    have hM13 : M = l * 14 + 13 := by rw [hMr', hph]; rfl
    have hge : ∀ r' : Fin 4, 2 * l + 2 ≤ exactMetaPeArr (g.mEmit r') := fun r' => by
      have h41 : l * 42 + 41 ≤ g.mEmit r' := exactMetaPhaseRank_ge_bound hlK (hM13 ▸ hMetaGe r') (by omega) (by omega)
        (exactMetaPhase_ge_of_decide _ _ (by decide))
      unfold exactMetaPeArr; have := Nat.div_add_mod (g.mEmit r') 42; split_ifs <;> omega
    have h0 := hge 0; have h1 := hge 1; have h2 := hge 2; have h3 := hge 3
    simp only [Cmp.holds, exactPeBarCount]; omega

private theorem exact_push_wait_enabled_at_min {K reach p w init g s}
    (inv : ExactInv K reach p w init g s) (hnil : s.pending = [])
    (M : Nat) (r : Fin 4) (hMr : M = exactPushPhaseRank K (g.pEmit r)) (hMlt : M < K * 14)
    (hMetaGe : ∀ r' : Fin 4, M ≤ exactMetaPhaseRank K (g.mEmit r'))
    (_hPushGe : ∀ r' : Fin 4, M ≤ exactPushPhaseRank K (g.pEmit r'))
    {c cmp n m actual}
    (hev : (exactPushRepStep p r (g.pEmit r / 26) ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩).emit.event = .wait c cmp n m)
    (hread : s.count? (sourceExactRepLaunch K reach p w).initialCount c = some actual) :
    cmp.holds actual n := by
  have hAllDeliv : ∀ tag : TxTag, tag.launch < K → exactTagInit g tag = true → g.deliv tag = true := by
    intro tag hlK hti
    cases hd : g.deliv tag with
    | true => rfl
    | false => obtain ⟨o, ho, _, _, _⟩ := inv.pendingOfTag tag hlK hti hd; rw [hnil] at ho; cases ho
  have hltK : g.pEmit r < K * 26 := by
    by_contra hge; unfold exactPushPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
  let l := g.pEmit r / 26
  have hlK : l < K := by omega
  have hMr' : M = l * 14 + exactPushPhase (g.pEmit r % 26) := by
    unfold exactPushPhaseRank at hMr; rw [if_neg (by omega)] at hMr; exact hMr
  have hMod : ∀ st : Fin 26, exactPushStepKind st = exactPushStepKind ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩ →
      (exactPushStepKind st = .c1Quiet → st.val = 0) ∧
      (exactPushStepKind st = .gr1Wait → st.val = 2) ∧
      (∀ tn, exactPushStepKind st = .hop1Quiet tn → st.val = if tn = 0 then 7 else 13) ∧
      (exactPushStepKind st = .c5Quiet → st.val = 16) ∧
      (exactPushStepKind st = .gr2Wait → st.val = 18) ∧
      (∀ srcLr, exactPushStepKind st = .c12FwdWait srcLr → st.val = 20 + srcLr.val) ∧
      (exactPushStepKind st = .c14MetaWait → st.val = 22) ∧
      (exactPushStepKind st = .localCopy1C7Quiet → st.val = 23) ∧
      (exactPushStepKind st = .gr3Wait → st.val = 25) := by
    intro st _; fin_cases st <;>
      refine ⟨fun h => ?_, fun h => ?_, fun _ h => ?_, fun h => ?_, fun h => ?_, fun _ h => ?_,
        fun h => ?_, fun h => ?_, fun h => ?_⟩ <;>
      simp [exactPushStepKind] at h <;> (try subst h) <;> rfl
  have hp := hMod ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩ rfl
  unfold exactPushRepStep exactPushStep at hev
  cases hk : exactPushStepKind ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hev <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hev <;>
    simp [mkStep] at hev
  case c1Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.pushDelivEq r]
    exact exact_pushDelivSum_ge4 r l (Nat.le_of_lt hlK) fun l' hl' d =>
      hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega)
  case gr1Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = exactGridBarCount g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 26 = 2 := hp.2.1 hk
    have hM4 : M = l * 14 + 4 := by rw [hMr', hph]; rfl
    have hm10 : l * 42 + 10 ≤ g.mEmit r := exactMetaPhaseRank_ge_bound hlK (hM4 ▸ hMetaGe r) (by omega) (by omega)
      (exactMetaPhase_ge_of_decide _ _ (by decide))
    simp only [Cmp.holds, exactGridBarCount, exactMetaGridArr, exactPushGridArr]; split_ifs <;> omega
  case hop1Quiet tn =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.pushDelivEq r]
    rcases fin2_cases tn with rfl | rfl
    · have hph : g.pEmit r % 26 = 7 := by simpa using hp.2.2.1 0 hk
      exact exact_pushDelivSum_ge r l hlK
        (fun l' hl' d => hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
          simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
          rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega))
        (fun d hnd => hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
          simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq, hnd]
          have := (localRankOf d).isLt; omega))
    · have hph : g.pEmit r % 26 = 13 := by simpa using hp.2.2.1 1 hk
      have hge := exact_pushDelivSum_ge4 r (l + 1) hlK fun l' hl' d =>
        hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
          simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
          rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega)
      simp only [Cmp.holds, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]; omega
  case c5Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.pushDelivEq r]
    have hph : g.pEmit r % 26 = 16 := hp.2.2.2.1 hk
    exact exact_pushDelivSum_ge4 r (l + 1) hlK fun l' hl' d =>
      hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega)
  case gr2Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = exactGridBarCount g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 26 = 18 := hp.2.2.2.2.1 hk
    have hM8 : M = l * 14 + 8 := by rw [hMr', hph]; rfl
    have hm32 : l * 42 + 32 ≤ g.mEmit r := exactMetaPhaseRank_ge_bound hlK (hM8 ▸ hMetaGe r) (by omega) (by omega)
      (exactMetaPhase_ge_of_decide _ _ (by decide))
    simp only [Cmp.holds, exactGridBarCount, exactMetaGridArr, exactPushGridArr]; split_ifs <;> omega
  case c12FwdWait srcLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.pEmit r % 26 = 20 + srcLr.val := hp.2.2.2.2.2.1 srcLr hk
    have hM9 : M = l * 14 + 9 := by rw [hMr', hph]; rcases fin2_cases srcLr with rfl | rfl <;> rfl
    let rl := rankOf (nodeOf r) srcLr
    have hrl33 : l * 42 + 33 ≤ g.mEmit rl := exactMetaPhaseRank_ge_bound hlK (hM9 ▸ hMetaGe rl) (by omega) (by omega)
      (exactMetaPhase_ge_of_decide _ _ (by decide))
    have hm31 : l * 42 + 31 < g.mEmit r := (inv.ordGr2P l r (by have := srcLr.isLt; omega)).1
    have hm39 : g.mEmit r ≤ l * 42 + 39 := by
      by_contra hgt; have hp24 := (inv.ordGr3M l r (by omega)).1; have := srcLr.isLt; omega
    have hz : fwdZeroCnt (g.mEmit r) srcLr = l + 1 := by unfold fwdZeroCnt; have := srcLr.isLt; split_ifs <;> omega
    have hw : exactFwdBumpCnt (g.mEmit rl) (localRankOf r) = l + 1 := by
      have hlock := inv.fwdLockstep r srcLr
      have hge : l + 1 ≤ exactFwdBumpCnt (g.mEmit rl) (localRankOf r) := by
        unfold exactFwdBumpCnt; have := Nat.div_add_mod (g.mEmit rl) 42; have := (localRankOf r).isLt; split_ifs <;> omega
      dsimp only [rl] at hge ⊢; omega
    have hcell : s.mem.cell (fwdSigPad r srcLr) = .of .nat 1 := by rw [inv.memFwdSig r srcLr, hz, hw]; simp
    change (s.mem.cell (fwdSigPad r srcLr)).readAs .nat = some actual at hread
    rw [hcell] at hread; have hact : actual = 1 := Option.some.inj hread.symm; rw [hact]; rfl
  case c14MetaWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.pEmit r % 26 = 22 := hp.2.2.2.2.2.2.1 hk
    have hM9 : M = l * 14 + 9 := by rw [hMr', hph]; rfl
    have hall8 : ∀ (src : Fin 4) (kk : Fin 2), g.deliv (metaTag l src r kk) = true := fun src kk => by
      have hsrc33 : l * 42 + 33 ≤ g.mEmit src := exactMetaPhaseRank_ge_bound hlK (hM9 ▸ hMetaGe src) (by omega) (by omega)
        (exactMetaPhase_ge_of_decide _ _ (by decide))
      exact hAllDeliv _ (by unfold metaTag; split_ifs <;> exact hlK) (by
        unfold metaTag; split_ifs <;>
          (simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega))
    have hm31 : l * 42 + 31 < g.mEmit r := (inv.ordGr2P l r (by omega)).1
    have hm39 : g.mEmit r ≤ l * 42 + 39 := by
      by_contra hgt; have hp24 := (inv.ordGr3M l r (by omega)).1; omega
    have hm8 : metaDelivInLaunch g r l = 8 := (metaDelivInLaunch_eq_eight_iff g r l).mpr hall8
    have hz : metaZeroCnt (g.mEmit r) = l + 1 := by unfold metaZeroCnt; split_ifs <;> omega
    have hcell : s.mem.cell (metaSigPad r) = .of .nat 8 := by rw [inv.memMetaSig r, hz]; simp [hm8]
    change (s.mem.cell (metaSigPad r)).readAs .nat = some actual at hread
    rw [hcell] at hread; have hact : actual = 8 := Option.some.inj hread.symm; rw [hact]; rfl
  case localCopy1C7Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact; rw [inv.pushDelivEq r]
    have hph : g.pEmit r % 26 = 23 := hp.2.2.2.2.2.2.2.1 hk
    exact exact_pushDelivSum_ge4 r (l + 1) hlK fun l' hl' d =>
      hAllDeliv _ (by dsimp [TxTag.launch]; omega) (by
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega)
  case gr3Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = exactGridBarCount g r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 26 = 25 := hp.2.2.2.2.2.2.2.2 hk
    have hM11 : M = l * 14 + 11 := by rw [hMr', hph]; rfl
    have hm39 : l * 42 + 39 ≤ g.mEmit r := exactMetaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe r) (by omega) (by omega)
      (exactMetaPhase_ge_of_decide _ _ (by decide))
    simp only [Cmp.holds, exactGridBarCount, exactMetaGridArr, exactPushGridArr]; split_ifs <;> omega

private theorem exact_step_when_no_pending {K reach p w init g s sched}
    (hfits : p.FitsRelay) (hH : 0 < p.H)
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched s)
    (inv : ExactInv K reach p w init g s) (hnil : s.pending = []) (hrem : 0 < exactRemSteps K g) :
    ∃ a next, step (sourceExactRepLaunch K reach p w) s (.agent a) next := by
  have hreadyOr : (∃ a pc, s.pc a = some (.ready pc)) ∨
      (∀ r : Fin 4, s.pc (metaCta r) ≠ none → g.mEmit r < K * 42 ∧ g.mSeg r = g.mEmit r + 1 ∧
        s.pc (metaCta r) = some (.waiting (exactMetaRepStep p r (g.mEmit r / 42) ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.mEmit r + 1))) ∧
      (∀ r : Fin 4, s.pc (pushCta r) ≠ none → g.pEmit r < K * 26 ∧ g.pSeg r = g.pEmit r + 1 ∧
        s.pc (pushCta r) = some (.waiting (exactPushRepStep p r (g.pEmit r / 26) ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.pEmit r + 1))) := by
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
  · obtain ⟨next, hst⟩ := exact_ready_agent_can_step hfits hH run inv atPC
    exact ⟨a, next, hst⟩
  have hNotAllDone : (∃ r : Fin 4, g.mEmit r < K * 42) ∨ (∃ r : Fin 4, g.pEmit r < K * 26) := by
    by_contra hall
    have hallM : ∀ r : Fin 4, K * 42 ≤ g.mEmit r := fun r => by by_contra h; exact hall (Or.inl ⟨r, by omega⟩)
    have hallP : ∀ r : Fin 4, K * 26 ≤ g.pEmit r := fun r => by by_contra h; exact hall (Or.inr ⟨r, by omega⟩)
    have hr0 : ∀ r : Fin 4, exactRemRank K g r = 0 := fun r => by
      have hm := hallM r; have hp := hallP r
      have hmb := inv.mBounds r; have hpb := inv.pBounds r
      have hms : g.mSeg r = K * 42 + 1 := by
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, _, _⟩ | ⟨_, hse, _⟩
        · exfalso; have hne : s.pc (metaCta r) ≠ none := by rw [hpc]; simp
          have := (hMwait r hne).1; omega
        · omega
        · exact hse
      have hps : g.pSeg r = K * 26 + 1 := by
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, _, _⟩ | ⟨_, hse, _⟩
        · exfalso; have hne : s.pc (pushCta r) ≠ none := by rw [hpc]; simp
          have := (hPwait r hne).1; omega
        · omega
        · exact hse
      unfold exactRemRank; omega
    have hrem0 : exactRemSteps K g = 0 := by unfold exactRemSteps; rw [hr0 0, hr0 1, hr0 2, hr0 3]
    omega
  let ranks : List Nat :=
    [exactMetaPhaseRank K (g.mEmit 0), exactMetaPhaseRank K (g.mEmit 1), exactMetaPhaseRank K (g.mEmit 2), exactMetaPhaseRank K (g.mEmit 3),
     exactPushPhaseRank K (g.pEmit 0), exactPushPhaseRank K (g.pEmit 1), exactPushPhaseRank K (g.pEmit 2), exactPushPhaseRank K (g.pEmit 3)]
  let M : Nat := ranks.foldl Nat.min (K * 14)
  have hMle : ∀ x ∈ ranks, M ≤ x := by
    have hfold : ∀ (l : List Nat) (acc : Nat), (l.foldl Nat.min acc ≤ acc) ∧ ∀ x ∈ l, l.foldl Nat.min acc ≤ x := by
      intro l; induction l with
      | nil => intro acc; exact ⟨Nat.le_refl _, fun _ hx => by cases hx⟩
      | cons a as ih =>
        intro acc; obtain ⟨h1, h2⟩ := ih (Nat.min acc a)
        refine ⟨Nat.le_trans h1 (Nat.min_le_left _ _), fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hx'
        · exact Nat.le_trans h1 (Nat.min_le_right _ _)
        · exact h2 x hx'
    exact (hfold ranks (K * 14)).2
  have hMlt : M < K * 14 := by
    rcases hNotAllDone with ⟨r, hr⟩ | ⟨r, hr⟩
    · exact Nat.lt_of_le_of_lt (hMle _ (by fin_cases r <;> simp [ranks])) (exactMetaPhaseRank_lt K _ hr)
    · exact Nat.lt_of_le_of_lt (hMle _ (by fin_cases r <;> simp [ranks])) (exactPushPhaseRank_lt K _ hr)
  have hMmem : M ∈ ranks := by
    have hfold : ∀ (l : List Nat) (acc : Nat), l.foldl Nat.min acc = acc ∨ l.foldl Nat.min acc ∈ l := by
      intro l; induction l with
      | nil => intro acc; exact Or.inl rfl
      | cons a as ih =>
        intro acc; simp only [List.foldl_cons]
        rcases ih (Nat.min acc a) with h | h
        · rw [h]; rcases Nat.le_total acc a with hle | hle
          · left; exact Nat.min_eq_left hle
          · right; have hm : acc.min a = a := Nat.min_eq_right hle; rw [hm]; simp
        · exact Or.inr (List.mem_cons_of_mem _ h)
    rcases hfold ranks (K * 14) with h | h
    · omega
    · exact h
  have hMetaGe : ∀ r' : Fin 4, M ≤ exactMetaPhaseRank K (g.mEmit r') := fun r' => hMle _ (by fin_cases r' <;> simp [ranks])
  have hPushGe : ∀ r' : Fin 4, M ≤ exactPushPhaseRank K (g.pEmit r') := fun r' => hMle _ (by fin_cases r' <;> simp [ranks])
  have hStepIfEnabled : ∀ (a : Agent) (ev : Emission) (kfn : List (Option MemCell) → Nat),
      s.pc a = some (.waiting ev [] kfn) →
      (∀ c cmp n m actual, ev.event = .wait c cmp n m →
        s.count? (sourceExactRepLaunch K reach p w).initialCount c = some actual → cmp.holds actual n) →
      ∃ next, step (sourceExactRepLaunch K reach p w) s (.agent a) next := by
    intro a ev kfn atPC hena
    rcases exact_waiting_agent_step_or_blocked run inv atPC with hst | hblk
    · exact hst
    · exfalso
      obtain ⟨_, pre, head, post, m', vs, hcons, fg, _, _, hreason⟩ := hblk
      have hpre : pre = [] := by cases pre with | nil => rfl | cons _ _ => simp at hcons
      subst hpre; simp at hcons; rcases hcons with ⟨rfl, rfl⟩
      cases fg
      rcases hreason with hpf | ⟨c, cmp, n, m, actual, _, hev, hread, hnot⟩
      · rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hnil] at ho; cases ho)
      · exact hnot (hena c cmp n m actual hev hread)
  have hAttain : (∃ r : Fin 4, M = exactMetaPhaseRank K (g.mEmit r)) ∨ (∃ r : Fin 4, M = exactPushPhaseRank K (g.pEmit r)) := by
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
  · have hltK : g.mEmit r < K * 42 := by
      by_contra hge; unfold exactMetaPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
    have hneNone : s.pc (metaCta r) ≠ none := by
      rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, _, _⟩
      · rw [hpc]; simp
      · rw [hpc]; simp
      · omega
    obtain ⟨_, _, atPC⟩ := hMwait r hneNone
    exact ⟨metaCta r, hStepIfEnabled (metaCta r) _ _ atPC
      (fun _ _ _ _ _ hev hread => exact_meta_wait_enabled_at_min inv hnil M r hMr hMlt hMetaGe hPushGe hev hread)⟩
  · have hltK : g.pEmit r < K * 26 := by
      by_contra hge; unfold exactPushPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
    have hneNone : s.pc (pushCta r) ≠ none := by
      rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, _, _⟩
      · rw [hpc]; simp
      · rw [hpc]; simp
      · omega
    obtain ⟨_, _, atPC⟩ := hPwait r hneNone
    exact ⟨pushCta r, hStepIfEnabled (pushCta r) _ _ atPC
      (fun _ _ _ _ _ hev hread => exact_push_wait_enabled_at_min inv hnil M r hMr hMlt hMetaGe hPushGe hev hread)⟩

private theorem exact_drain_pending {K reach p w init} (hfits : p.FitsRelay) (hH : 0 < p.H) :
    ∀ n (g : ExactGhost) (s : Config Nat),
      ExactInv K reach p w init g s → s.pending.length = n →
      ∃ cs g' s', Run (sourceExactRepLaunch K reach p w) s cs s' ∧
        ExactInv K reach p w init g' s' ∧ s'.pending = [] ∧ exactRemSteps K g' = exactRemSteps K g := by
  intro n; induction n with
  | zero =>
    intro g s inv hlen
    exact ⟨[], g, s, .nil _, inv, List.eq_nil_of_length_eq_zero hlen, rfl⟩
  | succ m ih =>
    intro g s inv hlen
    cases hpend : s.pending with
    | nil => rw [hpend] at hlen; simp at hlen
    | cons o rest =>
      have ho : o ∈ s.pending := by rw [hpend]; simp
      obtain ⟨tag, _, hti, _, hown, htr, _, _⟩ := inv.pendingAll o ho
      obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := exact_tag_completion_counter inv tag hti
      let s1 : Config Nat :=
        { s with
          mem := deliverMemory (sourceExactRepLaunch K reach p w).cells s.toMachine o b old
          pending := [] ++ rest
          history := s.history ++ [.delivered o.owner o.transfer o.start] }
      have hstep : step (sourceExactRepLaunch K reach p w) s (.delivery o.start) s1 :=
        step.deliver (l := sourceExactRepLaunch K reach p w) (pre := []) (post := rest) (o := o) (b := b) (old := old)
          (by rw [List.nil_append]; exact hpend) (htr ▸ hcomp) (fun _ => hcnt)
          (fun prior hpr => exact_no_fencedBefore inv (by rw [hpend]; exact List.mem_cons_of_mem _ hpr))
          (htr ▸ hdisj) (hown ▸ htr ▸ exact_tag_complete_accessible p tag)
          (fun k q m hacc other hoth => by
            have hne : o.start ≠ other.start := by
              obtain ⟨pre', post', heq⟩ := List.append_of_mem hoth
              exact inv.pendingNodup [] o pre' other post' (by rw [hpend]; simpa using congrArg (o :: ·) heq)
            exact exact_pending_complete_free hfits hH inv ho (by rw [hpend]; exact List.mem_cons_of_mem _ hoth) hne k q m hacc)
      obtain ⟨g1, inv1⟩ := exactInv_step hfits hH inv hstep
      have hlen1 : s1.pending.length = m := by simp [s1] at *; rw [hpend] at hlen; simp at hlen; exact hlen
      have hremEq : exactRemSteps K g1 = exactRemSteps K g := by
        have hrr : ∀ r : Fin 4, exactRemRank K g1 r = exactRemRank K g r := fun r => by
          have hm := exact_ghost_meta_eq_of_pc_eq inv1 inv r rfl
          have hp := exact_ghost_push_eq_of_pc_eq inv1 inv r rfl
          unfold exactRemRank; rw [hm.1, hm.2, hp.1, hp.2]
        unfold exactRemSteps; rw [hrr 0, hrr 1, hrr 2, hrr 3]
      obtain ⟨cs, g', s', hrun, inv', hnil', hrem'⟩ := ih g1 s1 inv1 hlen1
      exact ⟨.delivery o.start :: cs, g', s', .cons hstep hrun, inv', hnil', hrem'.trans hremEq⟩

private theorem exact_complete_from_inv {K reach p w init} (hfits : p.FitsRelay) (hH : 0 < p.H) :
    ∀ n (sched : Schedule) (g : ExactGhost) (s : Config Nat),
      Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched s →
      ExactInv K reach p w init g s → exactRemSteps K g ≤ n →
      ∃ rest final, Run (sourceExactRepLaunch K reach p w) s rest final ∧ Complete final := by
  intro n; induction n with
  | zero =>
    intro sched g s run inv hle
    obtain ⟨cs, g', s', hdrain, inv', hnil', hrem'⟩ := exact_drain_pending hfits hH s.pending.length g s inv rfl
    have hrem0 : exactRemSteps K g' = 0 := by omega
    refine ⟨cs, s', hdrain, ?_, fun o ho => by rw [hnil'] at ho; cases ho⟩
    intro a
    cases hr : agentRole a with
    | none => exact inv'.pcNone a hr
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      have hrr0 : exactRemRank K g' r = 0 := by unfold exactRemSteps at hrem0; rcases fin4_cases r with rfl | rfl | rfl | rfl <;> omega
      unfold exactRemRank at hrr0
      cases isMeta with
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv'.pcMeta r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
        · have := (inv'.mBounds r).2.2; omega
        · omega
        · exact hpc
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv'.pcPush r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
        · have := (inv'.pBounds r).2.2; omega
        · omega
        · exact hpc
  | succ m ih =>
    intro sched g s run inv hle
    obtain ⟨cs, g1, s1, hdrain, inv1, hnil1, hrem1⟩ := exact_drain_pending hfits hH s.pending.length g s inv rfl
    have run1 := Core.run_append run hdrain
    by_cases hrem0 : exactRemSteps K g1 = 0
    · refine ⟨cs, s1, hdrain, ?_, fun o ho => by rw [hnil1] at ho; cases ho⟩
      intro a
      cases hr : agentRole a with
      | none => exact inv1.pcNone a hr
      | some pair =>
        rcases pair with ⟨isMeta, r⟩
        have ha := agentRole_eq_some_iff.mp hr
        have hrr0 : exactRemRank K g1 r = 0 := by unfold exactRemSteps at hrem0; rcases fin4_cases r with rfl | rfl | rfl | rfl <;> omega
        unfold exactRemRank at hrr0
        cases isMeta with
        | true =>
          simp only [↓reduceIte] at ha; subst ha
          rcases inv1.pcMeta r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
          · have := (inv1.mBounds r).2.2; omega
          · omega
          · exact hpc
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
          rcases inv1.pcPush r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
          · have := (inv1.pBounds r).2.2; omega
          · omega
          · exact hpc
    · obtain ⟨a, s2, hstep⟩ := exact_step_when_no_pending hfits hH run1 inv1 hnil1 (by omega)
      obtain ⟨g2, inv2⟩ := exactInv_step hfits hH inv1 hstep
      have hlt2 : exactRemSteps K g2 < exactRemSteps K g1 := exact_remSteps_after_step_lt inv1 inv2 hstep
      have run2 := Core.run_append run1 (.cons hstep (.nil _))
      obtain ⟨rest, final, hrest, hcomp⟩ := ih (sched ++ cs ++ [.agent a]) g2 s2 run2 inv2 (by omega)
      exact ⟨cs ++ .agent a :: rest, final, Core.run_append hdrain (.cons hstep hrest), hcomp⟩

/-- **Liveness from every reachable prefix (`CanCompleteFromEveryPrefix`)** for `sourceExactRepLaunch`. -/
theorem sourceExact_can_complete (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (sourceExactRepLaunch K reach p w) init := by
  intro sched mid run
  obtain ⟨g, inv⟩ := exactInv_run K reach p w hfits hH hinit run
  exact exact_complete_from_inv hfits hH (exactRemSteps K g) sched g mid run inv (Nat.le_refl _)

/-- **Existence of a completed execution (`Completes`)** for `sourceExactRepLaunch`. -/
theorem sourceExact_completes (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init) :
    Completes (sourceExactRepLaunch K reach p w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    sourceExact_can_complete K reach p w hfits hH hinit [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, sourceExact_drf K reach p w hfits hH hinit sched final run⟩

/-! ## 3. Full `ExactPostcondition`, `ImplementsAll`, and Sequential Two-Launch Reuse -/

/-- **Full functional postcondition (`ExactPostcondition K p init final`)** for every completed
execution of `sourceExactRepLaunch K reach p w` (`0 < K`):
P8 over unified `"recv_splits_offsets"`, Hop-1/Hop-2 staging, physical `output`, signed S7
`AllToAllV p.compactLayout`, exact final `"signal_pad"` (`metaSigPad = 8`, `relaySigPad = 1`,
`fwdSigPad = 1`), and exterior framing (including untouched `signal_pad[3..4]`). -/
theorem sourceExact_post (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    ExactPostcondition K p init final := by
  obtain ⟨g, inv⟩ := exactInv_run K reach p w hfits hH hinit run
  have hmDone : ∀ r : Fin 4, g.mEmit r = K * 42 ∧ g.mSeg r = K * 42 + 1 := fun r => by
    rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hs, _⟩
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · exact ⟨he, hs⟩
  have hpDone : ∀ r : Fin 4, g.pEmit r = K * 26 ∧ g.pSeg r = K * 26 + 1 := fun r => by
    rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hs, _⟩
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · exact ⟨he, hs⟩
  have hAllDeliv : ∀ tag : TxTag, tag.launch < K → g.deliv tag = true := fun tag hlK => by
    have hti : exactTagInit g tag = true := by
      unfold exactTagInit; split_ifs with hm
      · simp only [decide_eq_true_eq]; rw [(hmDone tag.rank).1]; exact (exactTxInitStep_lt tag hlK).1 hm
      · simp only [decide_eq_true_eq]; rw [(hpDone tag.rank).1]
        exact (exactTxInitStep_lt tag hlK).2 (Bool.eq_false_iff.mpr hm)
    cases hd : g.deliv tag with
    | true => rfl
    | false =>
      obtain ⟨o, ho, _, htr, _⟩ := inv.pendingOfTag tag hlK hti hd
      have hnone := hcomp.2 o ho
      cases tag with
      | split _ _ _ | offset _ _ _ | data _ _ _ | fwd _ _ _ =>
        rw [htr] at hnone; simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut] at hnone
  have hOut : ∀ (s0 d : Fin 4) (k : Nat), k < p.count s0 d * p.H →
      final.mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k) := fun s0 d k hk => by
    apply inv.memOutputData s0 d k hk
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · left; exact ⟨hlr, by have := (hmDone d).2; omega⟩
    · right; exact ⟨hlr, by have := (hpDone d).2; omega⟩
  have hAllToAll : AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) := by
    intro s d i hi j
    unfold outputTensor inputTensor Params.compactLayout
    dsimp only
    have hk : i * p.H + j.val < p.count s d * p.H := by
      have h1 : (i + 1) * p.H ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H (Nat.succ_le_of_lt hi)
      have hj := j.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    have hcell := hOut s d (i * p.H + j.val) hk
    have h1 : outputCell d ((p.recvOffset d s + i) * p.H + j.val) = p.outputDataCell s d (i * p.H + j.val) := by
      simp only [Params.outputDataCell, Nat.add_mul, Nat.add_assoc]
    have h2 : inputCell s ((p.sendOffset s d + i) * p.H + j.val) = p.sendDataCell s d (i * p.H + j.val) := by
      simp only [Params.sendDataCell, Nat.add_mul, Nat.add_assoc]
    rw [h1, h2, hcell]
  refine ⟨?_, ?_, hOut, hAllToAll, ?_, inv.memFrame⟩
  · intro l hl
    refine ⟨fun d s0 => ?_, fun d s0 => ?_⟩
    · exact ⟨inv.memRecvSplits l d s0 (hAllDeliv (.split l s0 d) hl),
        inv.memOutSplits d s0 (by have := (hmDone d).2; omega)⟩
    · exact ⟨inv.memRecvOffsets l d s0 (hAllDeliv (.offset l s0 d) hl),
        inv.memOutOff d s0 (by have := (hmDone d).2; omega)⟩
  · intro l hl s0 d k hk
    exact ⟨inv.memRelayData l s0 d k hk (hAllDeliv (.data l s0 d) hl),
      inv.memRecvData l s0 d k hk (hAllDeliv (.fwd l s0 d) hl)⟩
  · intro r
    have hmz : metaZeroCnt (g.mEmit r) = K := by
      rw [(hmDone r).1]; unfold metaZeroCnt; simp
    have hmd8 : metaDelivInLaunch g r (K - 1) = 8 :=
      (metaDelivInLaunch_eq_eight_iff g r (K - 1)).mpr fun s0 kk =>
        hAllDeliv (metaTag (K - 1) s0 r kk) (by rcases fin2_cases kk with rfl | rfl <;> (simp [metaTag, TxTag.launch]; omega))
    refine ⟨?_, fun sn => ?_, fun lr => ?_⟩
    · rw [inv.memMetaSig r, hmz, if_neg (by omega), hmd8]
    · have hrz : relayZeroCnt (g.mEmit r) sn = K := by
        rw [(hmDone r).1]; unfold relayZeroCnt; simp
      have hrb : exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) = K := by
        rw [(hpDone _).1]; unfold exactRelayBumpCnt; simp
      rw [inv.memRelaySig r sn, hrz, hrb, if_neg (by omega), if_pos rfl]
    · have hfz : fwdZeroCnt (g.mEmit r) lr = K := by
        rw [(hmDone r).1]; unfold fwdZeroCnt; simp
      have hfb : exactFwdBumpCnt (g.mEmit (rankOf (nodeOf r) lr)) (localRankOf r) = K := by
        rw [(hmDone _).1]; unfold exactFwdBumpCnt; simp
      rw [inv.memFwdSig r lr, hfz, hfb, if_neg (by omega), if_pos rfl]

/-- **Whole-launch `ImplementsAll`** for `sourceExactRepLaunch K reach p w` (`0 < K`, arbitrary
`reach : ShmemReach` including `.ownRank` and `.global`). -/
theorem sourceExact_implements_all (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (sourceExactRepLaunch K reach p w) init (ExactPostcondition K p init) :=
  ⟨sourceExact_safe K reach p w hfits hH hinit,
   fun _ _ run hcomp => sourceExact_post K hK reach p w hfits hH hinit run hcomp⟩

theorem sourceExact_single_implements_all (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (sourceExactSingleLaunch reach p w) init (ExactPostcondition 1 p init) :=
  sourceExact_implements_all 1 (by decide) reach p w hfits hH hinit

/-- **Sequential two-launch in-place reuse (`K = 1` followed by `K = 1`):**
after ANY completed execution of launch 1 from `init₁` (leaving `"signal_pad"` dirty with
`metaSigPad = 8`, `relaySigPad = 1`, `fwdSigPad = 1` and `"recv_splits_offsets"` /
`"transfer_buffer"` / `"fwd_buffer"` populated), running launch 2 directly from `final₁.mem`
satisfies the full `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll`
bundle against `ExactPostcondition 1 p final₁.mem` (and produces the exact same S7 `AllToAllV`
from `inputTensor p init₁`!). -/
theorem sourceExact_sequential_two_launch_reuse (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init₁ : DistState} (hinit₁ : ValidInit p init₁)
    {sched₁ : Schedule} {final₁ : Config Nat}
    (run₁ : Run (sourceExactSingleLaunch reach p w) ((sourceExactSingleLaunch reach p w).initial init₁) sched₁ final₁)
    (hcomp₁ : Complete final₁) :
    (∀ r : Fin 4,
      final₁.mem.cell (metaSigPad r) = .of .nat 8 ∧
      (∀ sn : Fin 2, final₁.mem.cell (relaySigPad r sn) = .of .nat 1) ∧
      (∀ lr : Fin 2, final₁.mem.cell (fwdSigPad r lr) = .of .nat 1)) ∧
    Safe (sourceExactSingleLaunch reach p w) final₁.mem ∧
    CanCompleteFromEveryPrefix (sourceExactSingleLaunch reach p w) final₁.mem ∧
    Completes (sourceExactSingleLaunch reach p w) final₁.mem ∧
    ImplementsAll (sourceExactSingleLaunch reach p w) final₁.mem (ExactPostcondition 1 p final₁.mem) ∧
    (∀ sched₂ final₂,
      Run (sourceExactSingleLaunch reach p w) ((sourceExactSingleLaunch reach p w).initial final₁.mem) sched₂ final₂ →
      Complete final₂ →
      AllToAllV p.compactLayout (inputTensor p init₁) (outputTensor p final₂.mem)) := by
  obtain ⟨g₁, inv₁⟩ := exactInv_run 1 reach p w hfits hH hinit₁ run₁
  have hpost₁ := sourceExact_post 1 (by decide) reach p w hfits hH hinit₁ run₁ hcomp₁
  have hvalid₂ : ValidInit p final₁.mem := fun s0 d => inv₁.memInSplits s0 d
  have hinEq : inputTensor p final₁.mem = inputTensor p init₁ := by
    funext s ij; unfold inputTensor; rw [inv₁.memInput s _]
  refine ⟨hpost₁.2.2.2.2.1,
    sourceExact_safe 1 reach p w hfits hH hvalid₂,
    sourceExact_can_complete 1 reach p w hfits hH hvalid₂,
    sourceExact_completes 1 reach p w hfits hH hvalid₂,
    sourceExact_single_implements_all reach p w hfits hH hvalid₂,
    fun sched₂ final₂ run₂ hcomp₂ => ?_⟩
  have hpost₂ := sourceExact_post 1 (by decide) reach p w hfits hH hvalid₂ run₂ hcomp₂
  rw [← hinEq]; exact hpost₂.2.2.2.1

#axiomsClean sourceExact_c8_zeroing_shmem_only
#axiomsClean sourceExact_c8_prior_access_hb_next_zero
#axiomsClean sourceExact_p8_complete
#axiomsClean sourceExact_drf
#axiomsClean sourceExact_no_fault
#axiomsClean sourceExact_safe
#axiomsClean sourceExact_can_complete
#axiomsClean sourceExact_completes
#axiomsClean sourceExact_post
#axiomsClean sourceExact_implements_all
#axiomsClean sourceExact_sequential_two_launch_reuse

#print_trust_assumptions sourceExact_c8_prior_access_hb_next_zero
#print_trust_assumptions sourceExact_p8_complete
#print_trust_assumptions sourceExact_drf
#print_trust_assumptions sourceExact_safe
#print_trust_assumptions sourceExact_completes
#print_trust_assumptions sourceExact_implements_all
#print_trust_assumptions sourceExact_sequential_two_launch_reuse

end VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs
