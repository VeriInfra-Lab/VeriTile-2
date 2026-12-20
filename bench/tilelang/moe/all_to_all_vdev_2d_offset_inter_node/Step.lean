import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Invariant

/-!
# K-M.21 (#286): TileScale `all_to_all_vdev_2d_offset_inter_node` — Step Preservation & Step Bound

Proves:
- `InvAt.step`: every S4 `step` of `tsLaunch hasInputOff p w` preserves `InvAt` and strictly
  decreases `totalBudget hasInputOff p g` by `1`.
- `InvAt.of_run`, `RunInv.of_run`: every reachable configuration satisfies `RunInv`.
- `ts_step_bound`: every reachable schedule satisfies `sched.length ≤ tsStepBound hasInputOff p`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch

attribute [local instance] Classical.propDecidable

local macro "reg_ne" : tactic =>
  `(tactic| (
    simp only [inSplitsCell, inOffCell, perNodeOffCell, outSplitsCell, outOffCell,
      exactRecvSplitsCell, exactRecvOffsetsCell, tsRelaySplitsCell, tsRelayOffsetsCell,
      Params.relayDataCell, relayCell, Params.recvDataCell, recvCell,
      Params.outputDataCell, outputCell, inputCell,
      tsMetaFlagCell, tsRelayFlagCell, tsFwdFlagCell, tsGridFlagCell, tsCompFlagCell]
    decide))

set_option maxHeartbeats 1600000

/-! ## 1. Ghost-map updates, list helpers, and arithmetic lemmas -/

def ghostUpdate (g : GhostMap) (r : Fin 4) (pid : Fin 2) (v : Option (TSPC × Bool)) : GhostMap :=
  fun r' pid' => if r' = r ∧ pid' = pid then v else g r' pid'

@[simp] theorem ghostUpdate_self (g : GhostMap) (r : Fin 4) (pid : Fin 2) (v : Option (TSPC × Bool)) :
    ghostUpdate g r pid v r pid = v := by
  simp [ghostUpdate]

@[simp] theorem ghostUpdate_ne (g : GhostMap) {r r' : Fin 4} {pid pid' : Fin 2}
    (v : Option (TSPC × Bool)) (h : r' ≠ r ∨ pid' ≠ pid) :
    ghostUpdate g r pid v r' pid' = g r' pid' := by
  unfold ghostUpdate
  split_ifs with heq
  · rcases h with h | h
    · exact (h heq.1).elim
    · exact (h heq.2).elim
  · rfl

theorem totalBudget_ghostUpdate (hasInputOff : Bool) (p : Params) (g : GhostMap)
    (r : Fin 4) (pid : Fin 2) (v : Option (TSPC × Bool))
    (hdec : ghostBudget hasInputOff p r pid (g r pid) = ghostBudget hasInputOff p r pid v + 1) :
    totalBudget hasInputOff p g = totalBudget hasInputOff p (ghostUpdate g r pid v) + 1 := by
  unfold totalBudget
  rw [Fin.sum_univ_four, Fin.sum_univ_four]
  fin_cases r <;> fin_cases pid <;> simp [ghostUpdate] at hdec ⊢ <;> omega

theorem getElem?_append_cases {α : Type _} {xs : List α} {x y : α} {i : Nat}
    (h : (xs ++ [x])[i]? = some y) :
    (i < xs.length ∧ xs[i]? = some y) ∨ (i = xs.length ∧ y = x) := by
  by_cases hlt : i < xs.length
  · left; rw [List.getElem?_append_left hlt] at h; exact ⟨hlt, h⟩
  · by_cases heq : i = xs.length
    · right; subst heq; simp at h; exact ⟨rfl, h.symm⟩
    · have hge : (xs ++ [x]).length ≤ i := by simp; omega
      rw [List.getElem?_eq_none hge] at h; cases h

private theorem fireGroup_singleton {P : Type} {l : Launch P} {a : Agent} {m : Machine}
    {e : Emission} {final : Machine} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e] final vs) :
    ∃ mem' pend' v,
      Fire l m e mem' pend' v ∧
      final = ⟨mem', m.history ++ [.issued a e], pend'⟩ ∧
      vs = [v] := by
  cases fg with
  | cons _ _ _ hfire rest =>
    cases rest with
    | nil => exact ⟨_, _, _, hfire, rfl, rfl⟩

private theorem fin2Of_val_lt {n : Nat} (h : n < 2) : (fin2Of n).val = n :=
  Nat.mod_eq_of_lt h

private theorem fin4Of_val_lt {n : Nat} (h : n < 4) : (fin4Of n).val = n :=
  Nat.mod_eq_of_lt h

private theorem sendOffset_succ (p : Params) (r : Fin 4) {k : Nat} (hk : k < 3) :
    p.sendOffset r (fin4Of (k + 1)) = p.sendOffset r (fin4Of k) + p.count r (fin4Of k) := by
  simp only [Params.sendOffset, fin4Of, Nat.mod_eq_of_lt (show k + 1 < 4 by omega),
    Nat.mod_eq_of_lt (show k < 4 by omega), prefixSum, dif_pos (show k < 4 by omega)]

private theorem recvOffset_succ (p : Params) (r : Fin 4) {s : Nat} (hs : s < 3) :
    p.recvOffset r (fin4Of (s + 1)) = p.recvOffset r (fin4Of s) + p.count (fin4Of s) r := by
  simp only [Params.recvOffset, fin4Of, Nat.mod_eq_of_lt (show s + 1 < 4 by omega),
    Nat.mod_eq_of_lt (show s < 4 by omega), prefixSum, dif_pos (show s < 4 by omega)]

private theorem perNodeOffset_zero (p : Params) (r : Fin 4) (tn : Fin 2) :
    p.perNodeOffset r (rankOf tn 0) = 0 := by
  simp [Params.perNodeOffset]

private theorem perNodeOffset_one (p : Params) (r : Fin 4) (tn : Fin 2) :
    p.perNodeOffset r (rankOf tn 1) = p.count r (rankOf tn 0) := by
  simp [Params.perNodeOffset]

private theorem relayDataCell_hop1_eq (p : Params) (s : Fin 4) (tn lr : Fin 2) (i : Nat) :
    relayCell (relayOf s tn) (((nodeOf s).val * p.maxNumToken + p.perNodeOffset s (rankOf tn lr)) * p.H + i) =
      p.relayDataCell 0 s (rankOf tn lr) i := by
  simp [Params.relayDataCell]

private theorem relayDataCell_hop2_eq (p : Params) (rl : Fin 4) (sn lr : Fin 2) (i : Nat) :
    relayCell rl ((sn.val * p.maxNumToken + p.perNodeOffset (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) lr)) * p.H + i) =
      p.relayDataCell 0 (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) lr) i := by
  simp [Params.relayDataCell, relayOf]

private theorem recvDataCell_eq (p : Params) (src dst : Fin 4) (i : Nat) :
    recvCell dst ((src.val * p.maxNumToken) * p.H + i) = p.recvDataCell 0 src dst i := by
  simp [Params.recvDataCell]

private theorem peerPid_self_ne (pid : Fin 2) : peerPid pid ≠ pid := by
  fin_cases pid <;> decide

private theorem peerPid_involutive (pid : Fin 2) : peerPid (peerPid pid) = pid := by
  fin_cases pid <;> rfl

private theorem fin2_eq_zero_or_one (x : Fin 2) : x = 0 ∨ x = 1 := by
  fin_cases x <;> simp

private theorem fin2_val_eq_zero {x : Fin 2} (h : x.val = 0) : x = 0 := Fin.ext h
private theorem fin2_val_eq_one {x : Fin 2} (h : x.val = 1) : x = 1 := Fin.ext h

/-! ## 2. Unified `step.segment` preservation -/

private theorem InvAt.step_segment {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c c' : Config TSPC} {a : Agent}
    (inv : InvAt hasInputOff p w init g c)
    {pc : TSPC} {seg : Segment} {mem' : DistState}
    (atPC : c.pc a = some (.ready pc))
    (hseg : ((tsLaunch hasInputOff p w).program a).segment pc = seg)
    (hrun : seg.run c.mem = some mem')
    (hc' : c' = { c with
      mem := mem'
      history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)]
      pc := Function.update c.pc a (((tsLaunch hasInputOff p w).program a).next pc c.mem).cursor }) :
    ∃ g', InvAt hasInputOff p w init g' c' ∧
      totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  subst hc'
  have hpcA := inv.pcs a
  rw [atPC] at hpcA
  cases hc : tsCtaOf a with
  | none => rw [hc] at hpcA; cases hpcA
  | some rp =>
    rcases rp with ⟨r, pid⟩
    rw [hc] at hpcA; dsimp only at hpcA
    have haEq := tsCtaOf_eq_some hc
    have hsegEq : seg = idleSegment a := by rw [← hseg]; simp [tsLaunchCfg, hc]
    subst hsegEq
    simp only [idleSegment, Option.some.injEq] at hrun
    subst hrun
    have hgr : g r pid = some (pc, Bool.false) := by
      cases hg : g r pid with
      | none => rw [hg] at hpcA; simp [ghostCursor] at hpcA
      | some pb =>
        rcases pb with ⟨pc0, b⟩
        cases b
        · rw [hg] at hpcA; simp only [ghostCursor, Option.some.injEq, Cursor.ready.injEq] at hpcA
          subst hpcA; rfl
        ·
          rw [hg] at hpcA
          have hval := inv.valid r pid; rw [hg] at hval
          simp only [ghostCursor] at hpcA
          cases hne : tsStepNext hasInputOff normalCfg p r pid pc0 with
          | finish =>
            cases pc0 <;> simp [tsStepNext] at hne
            exact (hval.2 rfl).elim
          | emitGroup _ _ _ => rw [hne] at hpcA; simp [Next.cursor] at hpcA
    have hvalPc : ValidPC hasInputOff p init r pid pc := by
      have hv := inv.valid r pid; rw [hgr] at hv; exact hv
    let v' : Option (TSPC × Bool) := if pc = .done then none else some (pc, Bool.true)
    let g' := ghostUpdate g r pid v'
    have hsameEntry : ∀ {α : Type _} (f : Option (TSPC × Bool) → α),
        (∀ x, f (some (x, Bool.true)) = f (some (x, Bool.false))) →
        f none = f (some (.done, Bool.false)) →
        ∀ r' pid', f (g' r' pid') = f (g r' pid') := by
      intro α f htf hdn r' pid'
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩
        simp only [g', ghostUpdate_self, v', hgr]
        by_cases hd : pc = .done
        · subst hd; simp [hdn]
        · simp [hd, htf]
      · simp only [g', ghostUpdate, if_neg h]
    have hbud : totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
      apply totalBudget_ghostUpdate
      rw [hgr]
      by_cases hd : pc = .done
      · subst hd; simp [v', ghostBudget, pcRem]
      · have hge := pcRem_ge_two hasInputOff p r pid hvalPc hd
        simp only [v', if_neg hd, ghostBudget]; omega
    have hsegOcc : ∀ (addr : Addr) (ak : AccessKind) (m : Mode),
        ¬ (Occurrence.segment a ∅ ∅).access addr ak m := by
      intro addr ak m hacc
      cases ak <;> cases m <;> simp [Occurrence.access] at hacc
    have hliftIss : ∀ {a0 : Agent} {e0 : Emission},
        (∃ i < c.history.length, c.history[i]? = some (.issued a0 e0)) ↔
        (∃ i < (c.history ++ [Occurrence.segment a ∅ ∅]).length,
          (c.history ++ [Occurrence.segment a ∅ ∅])[i]? = some (.issued a0 e0)) := by
      intro a0 e0
      constructor
      · rintro ⟨i, hi, hget⟩
        exact ⟨i, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
      · rintro ⟨i, _, hget⟩
        rcases getElem?_append_cases hget with ⟨hlt, hg⟩ | ⟨_, hEq⟩
        · exact ⟨i, hlt, hg⟩
        · cases hEq
    refine ⟨g', ?_, hbud⟩
    refine
      { noPending := inv.noPending
        pcs := fun a' => by
          by_cases ha' : a' = a
          · subst ha'
            simp only [Function.update_self, hc, tsLaunchCfg, g', ghostUpdate_self, v']
            by_cases hd : pc = .done
            · subst hd; simp [tsStepNext, Next.cursor, ghostCursor]
            · simp [hd, ghostCursor]
          · simp only [Function.update_of_ne ha']
            rw [inv.pcs a']
            cases hc' : tsCtaOf a' with
            | none => rfl
            | some rp' =>
              have hne : rp'.1 ≠ r ∨ rp'.2 ≠ pid := by
                by_contra hall; push Not at hall
                have h1 := tsCtaOf_eq_some hc'
                rw [hall.1, hall.2, ← haEq] at h1; exact ha' h1
              simp [g', ghostUpdate_ne g _ hne]
        valid := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩
            simp only [g', ghostUpdate_self, v']
            by_cases hd : pc = .done
            · simp [hd, ValidGhost]
            · simp only [if_neg hd, ValidGhost]; exact ⟨hvalPc, hd⟩
          · simp only [g', ghostUpdate, if_neg h]; exact inv.valid r' pid'
        memInSplits := inv.memInSplits
        memInput := inv.memInput
        memPerNode := fun r' d h => by
          rw [hsameEntry (perNodeDone d) (fun x => by cases x <;> rfl) rfl] at h; exact inv.memPerNode r' d h
        memInOff := fun r' d h => by
          rw [hsameEntry (inOffDone d) (fun x => by cases x <;> rfl) rfl] at h; exact inv.memInOff r' d h
        memRecvSplits := fun d s h => by
          rw [hsameEntry (exSplitDone d) (fun x => by cases x <;> rfl) rfl] at h; exact inv.memRecvSplits d s h
        memRecvOff := fun d s h => by
          rw [hsameEntry (exOffDone d) (fun x => by cases x <;> rfl) rfl] at h; exact inv.memRecvOff d s h
        memOutSplits := fun d s h => by
          rw [hsameEntry (outSplitDone s) (fun x => by cases x <;> rfl) rfl] at h; exact inv.memOutSplits d s h
        memOutOff := fun d s h => by
          rw [hsameEntry (outOffDone s) (fun x => by cases x <;> rfl) rfl] at h; exact inv.memOutOff d s h
        memRelaySplits := fun rl sn lr h => by
          rw [hsameEntry (hop1DescSplitDone (nodeOf rl) lr) (fun x => by cases x <;> rfl) rfl] at h
          exact inv.memRelaySplits rl sn lr h
        memRelayOff := fun rl sn lr h => by
          rw [hsameEntry (hop1DescOffDone (nodeOf rl) lr) (fun x => by cases x <;> rfl) rfl] at h
          exact inv.memRelayOff rl sn lr h
        memRelayData := fun s d k hk h => by
          rw [hsameEntry (hop1ElemDone (nodeOf d) (localRankOf d) k) (fun x => by cases x <;> rfl) rfl] at h
          exact inv.memRelayData s d k hk h
        memFwdData := fun s d k hk h => by
          rw [hsameEntry (hop2ElemDone (localRankOf d) (nodeOf s) k) (fun x => by cases x <;> rfl) rfl] at h
          exact inv.memFwdData s d k hk h
        memOutData := fun s d k hk h => by
          rw [hsameEntry (pullElemDone (nodeOf s) k) (fun x => by cases x <;> rfl) rfl] at h
          exact inv.memOutData s d k hk h
        memMetaFlag := fun d s => by
          rw [hsameEntry (metaRelDone d) (fun x => by cases x <;> rfl) rfl]; exact inv.memMetaFlag d s
        memRelayFlag := fun rl sn => by
          rw [hsameEntry (relayRelDone (nodeOf rl)) (fun x => by cases x <;> rfl) rfl]
          exact inv.memRelayFlag rl sn
        memFwdFlag := fun d lr => by
          rw [hsameEntry (fwdRelDone (localRankOf d)) (fun x => by cases x <;> rfl) rfl]
          exact inv.memFwdFlag d lr
        memGridFlag := fun r' ph hph pid' => by
          rw [hsameEntry (gridRelDone ph) (fun x => by cases ph <;> rfl) (by cases ph <;> rfl)]
          exact inv.memGridFlag r' ph hph pid'
        memCompFlag := fun d s => by
          rw [hsameEntry (compRelDone d) (fun x => by cases x <;> rfl) rfl]; exact inv.memCompFlag d s
        memFrame := inv.memFrame
        gridRelHist := fun r' ph pid' hph => by
          rw [hsameEntry (gridRelDone ph) (fun x => by cases ph <;> rfl) (by cases ph <;> rfl)]
          exact (inv.gridRelHist r' ph pid' hph).trans hliftIss
        gridWaitHist := fun r' ph pid' hph h => by
          rw [hsameEntry (gridWaitDone ph) (fun x => by cases ph <;> rfl) (by cases ph <;> rfl)] at h
          obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.gridWaitHist r' ph pid' hph h
          exact ⟨iR, iW, h1, by simp; omega,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left h2]; exact hW⟩
        metaRelHist := fun s d => by
          rw [hsameEntry (metaRelDone d) (fun x => by cases x <;> rfl) rfl]
          exact (inv.metaRelHist s d).trans hliftIss
        metaWaitHist := fun d s h => by
          rw [hsameEntry (metaWaitDone s) (fun x => by cases x <;> rfl) rfl] at h
          obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.metaWaitHist d s h
          exact ⟨iR, iW, h1, by simp; omega,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left h2]; exact hW⟩
        relayRelHist := fun s tn => by
          rw [hsameEntry (relayRelDone tn) (fun x => by cases x <;> rfl) rfl]
          exact (inv.relayRelHist s tn).trans hliftIss
        relayWaitHist := fun rl sn h => by
          rw [hsameEntry (relayWaitDone sn) (fun x => by cases x <;> rfl) rfl] at h
          obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.relayWaitHist rl sn h
          exact ⟨iR, iW, h1, by simp; omega,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left h2]; exact hW⟩
        fwdRelHist := fun rl lr => by
          rw [hsameEntry (fwdRelDone lr) (fun x => by cases x <;> rfl) rfl]
          exact (inv.fwdRelHist rl lr).trans hliftIss
        fwdWaitHist := fun d pid' h => by
          rw [hsameEntry fwdWaitDone (fun x => rfl) rfl] at h
          obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.fwdWaitHist d pid' h
          exact ⟨iR, iW, h1, by simp; omega,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left h2]; exact hW⟩
        flagWriteUnique := fun i j occ₁ occ₂ addr ak₁ m₁ ak₂ m₂ hi hj ha₁ ha₂ hw₁ hw₂ hfr => by
          rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
          · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, rfl⟩
            · exact inv.flagWriteUnique i j occ₁ occ₂ addr ak₁ m₁ ak₂ m₂ hi' hj' ha₁ ha₂ hw₁ hw₂ hfr
            · exact (hsegOcc _ _ _ ha₂).elim
          · exact (hsegOcc _ _ _ ha₁).elim
        flagWriteImpliesRel := fun i occ addr ak m hi hacc hw => by
          rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
          · obtain ⟨h1, h2, h3, h4, h5⟩ := inv.flagWriteImpliesRel i occ addr ak m hi' hacc hw
            refine ⟨fun d s h => ?_, fun rl sn h => ?_, fun d lr h => ?_,
                    fun r' ph pid' hph h => ?_, fun d s h => ?_⟩
            · rw [hsameEntry (metaRelDone d) (fun x => by cases x <;> rfl) rfl]; exact h1 d s h
            · rw [hsameEntry (relayRelDone (nodeOf rl)) (fun x => by cases x <;> rfl) rfl]; exact h2 rl sn h
            · rw [hsameEntry (fwdRelDone (localRankOf d)) (fun x => by cases x <;> rfl) rfl]; exact h3 d lr h
            · rw [hsameEntry (gridRelDone ph) (fun x => by cases ph <;> rfl) (by cases ph <;> rfl)]
              exact h4 r' ph pid' hph h
            · rw [hsameEntry (compRelDone d) (fun x => by cases x <;> rfl) rfl]; exact h5 d s h
          · exact (hsegOcc _ _ _ hacc).elim
        tags := fun i occ addr ak m hi hacc => by
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, rfl⟩
          · exact (inv.tags i occ addr ak m hi' hacc).extend hlt
          · exact (hsegOcc _ _ _ hacc).elim
        budgetEq := by simp only [List.length_append, List.length_singleton]; have := inv.budgetEq; omega }

/-! ## 3. Shared milestone-preservation bundles and 3 fire-step builders -/

private structure SameRel (g g' : GhostMap) : Prop where
  metaRel : ∀ d s, metaRelDone d (g' s 0) = metaRelDone d (g s 0)
  relayRel : ∀ tn s, relayRelDone tn (g' s 1) = relayRelDone tn (g s 1)
  fwdRel : ∀ lr rl, fwdRelDone lr (g' rl 0) = fwdRelDone lr (g rl 0)
  gridRel : ∀ ph r pid, ph < 3 → gridRelDone ph (g' r pid) = gridRelDone ph (g r pid)
  compRel : ∀ d s, compRelDone d (g' s 0) = compRelDone d (g s 0)

private structure SameWait (g g' : GhostMap) : Prop where
  gridWait : ∀ ph r pid, ph < 3 → gridWaitDone ph (g' r pid) = gridWaitDone ph (g r pid)
  metaWait : ∀ s d, metaWaitDone s (g' d 0) = metaWaitDone s (g d 0)
  relayWait : ∀ sn rl, relayWaitDone sn (g' rl 0) = relayWaitDone sn (g rl 0)
  fwdWait : ∀ d pid, fwdWaitDone (g' d pid) = fwdWaitDone (g d pid)

private structure SameData (p : Params) (g g' : GhostMap) : Prop where
  perNode : ∀ r d, perNodeDone d (g' r 0) = Bool.true → perNodeDone d (g r 0) = Bool.true
  inOff : ∀ r d, inOffDone d (g' r 0) = Bool.true → inOffDone d (g r 0) = Bool.true
  exSplit : ∀ d s, exSplitDone d (g' s 0) = Bool.true → exSplitDone d (g s 0) = Bool.true
  exOff : ∀ d s, exOffDone d (g' s 0) = Bool.true → exOffDone d (g s 0) = Bool.true
  outSplit : ∀ d s, outSplitDone s (g' d 0) = Bool.true → outSplitDone s (g d 0) = Bool.true
  outOff : ∀ d s, outOffDone s (g' d 0) = Bool.true → outOffDone s (g d 0) = Bool.true
  hop1Split : ∀ rl sn lr,
      hop1DescSplitDone (nodeOf rl) lr (g' (rankOf sn (localRankOf rl)) 1) = Bool.true →
      hop1DescSplitDone (nodeOf rl) lr (g (rankOf sn (localRankOf rl)) 1) = Bool.true
  hop1Off : ∀ rl sn lr,
      hop1DescOffDone (nodeOf rl) lr (g' (rankOf sn (localRankOf rl)) 1) = Bool.true →
      hop1DescOffDone (nodeOf rl) lr (g (rankOf sn (localRankOf rl)) 1) = Bool.true
  hop1Elem : ∀ s d k, k < p.count s d * p.H →
      hop1ElemDone (nodeOf d) (localRankOf d) k (g' s 1) = Bool.true →
      hop1ElemDone (nodeOf d) (localRankOf d) k (g s 1) = Bool.true
  hop2Elem : ∀ s d k, k < p.count s d * p.H →
      hop2ElemDone (localRankOf d) (nodeOf s) k (g' (relayOf s (nodeOf d)) 0) = Bool.true →
      hop2ElemDone (localRankOf d) (nodeOf s) k (g (relayOf s (nodeOf d)) 0) = Bool.true
  pullElem : ∀ s d k, k < p.count s d * p.H →
      pullElemDone (nodeOf s) k (g' d (localRankOf s)) = Bool.true →
      pullElemDone (nodeOf s) k (g d (localRankOf s)) = Bool.true

private theorem sameEntry_of_update {α : Type _} (g : GhostMap) {r : Fin 4} {pid : Fin 2}
    {pc nextPC : TSPC} (hgr : g r pid = some (pc, Bool.true))
    (f : Option (TSPC × Bool) → α)
    (heq : f (some (nextPC, Bool.false)) = f (some (pc, Bool.true))) :
    ∀ r' pid', f (ghostUpdate g r pid (some (nextPC, Bool.false)) r' pid') = f (g r' pid') := by
  intro r' pid'
  by_cases h : r' = r ∧ pid' = pid
  · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr, heq]
  · simp [ghostUpdate, if_neg h]

private theorem sameRel_of_entry (g : GhostMap) {r : Fin 4} {pid : Fin 2}
    {pc nextPC : TSPC} (hgr : g r pid = some (pc, Bool.true))
    (hm : pid = 0 → ∀ d, metaRelDone d (some (nextPC, Bool.false)) = metaRelDone d (some (pc, Bool.true)))
    (hr : pid = 1 → ∀ tn, relayRelDone tn (some (nextPC, Bool.false)) = relayRelDone tn (some (pc, Bool.true)))
    (hf : pid = 0 → ∀ lr, fwdRelDone lr (some (nextPC, Bool.false)) = fwdRelDone lr (some (pc, Bool.true)))
    (hg : ∀ ph < 3, gridRelDone ph (some (nextPC, Bool.false)) = gridRelDone ph (some (pc, Bool.true)))
    (hc : pid = 0 → ∀ d, compRelDone d (some (nextPC, Bool.false)) = compRelDone d (some (pc, Bool.true))) :
    SameRel g (ghostUpdate g r pid (some (nextPC, Bool.false))) where
  metaRel d s := by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; exact hm rfl d
    · simp [ghostUpdate, if_neg h]
  relayRel tn s := by
    by_cases h : s = r ∧ (1 : Fin 2) = pid
    · rcases h with ⟨rfl, h1⟩; subst h1; rw [ghostUpdate_self, hgr]; exact hr rfl tn
    · simp [ghostUpdate, if_neg h]
  fwdRel lr rl := by
    by_cases h : rl = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; exact hf rfl lr
    · simp [ghostUpdate, if_neg h]
  gridRel ph r' pid' hph := sameEntry_of_update g hgr (gridRelDone ph) (hg ph hph) r' pid'
  compRel d s := by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; exact hc rfl d
    · simp [ghostUpdate, if_neg h]

private theorem sameWait_of_entry (g : GhostMap) {r : Fin 4} {pid : Fin 2}
    {pc nextPC : TSPC} (hgr : g r pid = some (pc, Bool.true))
    (hg : ∀ ph < 3, gridWaitDone ph (some (nextPC, Bool.false)) = gridWaitDone ph (some (pc, Bool.true)))
    (hm : pid = 0 → ∀ s, metaWaitDone s (some (nextPC, Bool.false)) = metaWaitDone s (some (pc, Bool.true)))
    (hr : pid = 0 → ∀ sn, relayWaitDone sn (some (nextPC, Bool.false)) = relayWaitDone sn (some (pc, Bool.true)))
    (hf : fwdWaitDone (some (nextPC, Bool.false)) = fwdWaitDone (some (pc, Bool.true))) :
    SameWait g (ghostUpdate g r pid (some (nextPC, Bool.false))) where
  gridWait ph r' pid' hph := sameEntry_of_update g hgr (gridWaitDone ph) (hg ph hph) r' pid'
  metaWait s d := by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; exact hm rfl s
    · simp [ghostUpdate, if_neg h]
  relayWait sn rl := by
    by_cases h : rl = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; exact hr rfl sn
    · simp [ghostUpdate, if_neg h]
  fwdWait d pid' := sameEntry_of_update g hgr fwdWaitDone hf d pid'

private theorem sameData_of_entry (p : Params) (g : GhostMap) {r : Fin 4} {pid : Fin 2}
    {pc nextPC : TSPC} (hgr : g r pid = some (pc, Bool.true))
    (h1 : pid = 0 → ∀ d, perNodeDone d (some (nextPC, Bool.false)) = Bool.true → perNodeDone d (some (pc, Bool.true)) = Bool.true)
    (h2 : pid = 0 → ∀ d, inOffDone d (some (nextPC, Bool.false)) = Bool.true → inOffDone d (some (pc, Bool.true)) = Bool.true)
    (h3 : pid = 0 → ∀ d, exSplitDone d (some (nextPC, Bool.false)) = Bool.true → exSplitDone d (some (pc, Bool.true)) = Bool.true)
    (h4 : pid = 0 → ∀ d, exOffDone d (some (nextPC, Bool.false)) = Bool.true → exOffDone d (some (pc, Bool.true)) = Bool.true)
    (h5 : pid = 0 → ∀ s, outSplitDone s (some (nextPC, Bool.false)) = Bool.true → outSplitDone s (some (pc, Bool.true)) = Bool.true)
    (h6 : pid = 0 → ∀ s, outOffDone s (some (nextPC, Bool.false)) = Bool.true → outOffDone s (some (pc, Bool.true)) = Bool.true)
    (h7 : pid = 1 → ∀ tn lr, hop1DescSplitDone tn lr (some (nextPC, Bool.false)) = Bool.true → hop1DescSplitDone tn lr (some (pc, Bool.true)) = Bool.true)
    (h8 : pid = 1 → ∀ tn lr, hop1DescOffDone tn lr (some (nextPC, Bool.false)) = Bool.true → hop1DescOffDone tn lr (some (pc, Bool.true)) = Bool.true)
    (h9 : pid = 1 → ∀ d k, k < p.count r d * p.H → hop1ElemDone (nodeOf d) (localRankOf d) k (some (nextPC, Bool.false)) = Bool.true → hop1ElemDone (nodeOf d) (localRankOf d) k (some (pc, Bool.true)) = Bool.true)
    (h10 : pid = 0 → ∀ s d k, relayOf s (nodeOf d) = r → k < p.count s d * p.H → hop2ElemDone (localRankOf d) (nodeOf s) k (some (nextPC, Bool.false)) = Bool.true → hop2ElemDone (localRankOf d) (nodeOf s) k (some (pc, Bool.true)) = Bool.true)
    (h11 : ∀ s k, localRankOf s = pid → k < p.count s r * p.H → pullElemDone (nodeOf s) k (some (nextPC, Bool.false)) = Bool.true → pullElemDone (nodeOf s) k (some (pc, Bool.true)) = Bool.true) :
    SameData p g (ghostUpdate g r pid (some (nextPC, Bool.false))) where
  perNode r' d h := by
    by_cases he : r' = r ∧ (0 : Fin 2) = pid
    · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self] at h; rw [hgr]; exact h1 rfl d h
    · simpa [ghostUpdate, if_neg he] using h
  inOff r' d h := by
    by_cases he : r' = r ∧ (0 : Fin 2) = pid
    · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self] at h; rw [hgr]; exact h2 rfl d h
    · simpa [ghostUpdate, if_neg he] using h
  exSplit d s h := by
    by_cases he : s = r ∧ (0 : Fin 2) = pid
    · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self] at h; rw [hgr]; exact h3 rfl d h
    · simpa [ghostUpdate, if_neg he] using h
  exOff d s h := by
    by_cases he : s = r ∧ (0 : Fin 2) = pid
    · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self] at h; rw [hgr]; exact h4 rfl d h
    · simpa [ghostUpdate, if_neg he] using h
  outSplit d s h := by
    by_cases he : d = r ∧ (0 : Fin 2) = pid
    · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self] at h; rw [hgr]; exact h5 rfl s h
    · simpa [ghostUpdate, if_neg he] using h
  outOff d s h := by
    by_cases he : d = r ∧ (0 : Fin 2) = pid
    · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self] at h; rw [hgr]; exact h6 rfl s h
    · simpa [ghostUpdate, if_neg he] using h
  hop1Split rl sn lr h := by
    by_cases he : rankOf sn (localRankOf rl) = r ∧ (1 : Fin 2) = pid
    · rcases he with ⟨hreq, h1p⟩; subst h1p; rw [hreq, ghostUpdate_self] at h; rw [hreq, hgr]; exact h7 rfl (nodeOf rl) lr h
    · simpa [ghostUpdate, if_neg he] using h
  hop1Off rl sn lr h := by
    by_cases he : rankOf sn (localRankOf rl) = r ∧ (1 : Fin 2) = pid
    · rcases he with ⟨hreq, h1p⟩; subst h1p; rw [hreq, ghostUpdate_self] at h; rw [hreq, hgr]; exact h8 rfl (nodeOf rl) lr h
    · simpa [ghostUpdate, if_neg he] using h
  hop1Elem s d k hk h := by
    by_cases he : s = r ∧ (1 : Fin 2) = pid
    · rcases he with ⟨rfl, h1p⟩; subst h1p; rw [ghostUpdate_self] at h; rw [hgr]; exact h9 rfl d k hk h
    · simpa [ghostUpdate, if_neg he] using h
  hop2Elem s d k hk h := by
    by_cases he : relayOf s (nodeOf d) = r ∧ (0 : Fin 2) = pid
    · rcases he with ⟨hreq, h0⟩; subst h0; rw [hreq, ghostUpdate_self] at h; rw [hreq, hgr]; exact h10 rfl s d k hreq hk h
    · simpa [ghostUpdate, if_neg he] using h
  pullElem s d k hk h := by
    by_cases he : d = r ∧ localRankOf s = pid
    · rcases he with ⟨rfl, hp⟩; rw [hp, ghostUpdate_self] at h; rw [hp, hgr]; exact h11 s k hp hk h
    · simpa [ghostUpdate, if_neg he] using h

private theorem lift_exists_append {h : History} {extra occ : Occurrence}
    (hex : ∃ i < h.length, h[i]? = some occ) :
    ∃ i < (h ++ [extra]).length, (h ++ [extra])[i]? = some occ := by
  obtain ⟨i, hi, hget⟩ := hex
  exact ⟨i, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩

private theorem lift_pair_append {h : History} {extra occ₁ occ₂ : Occurrence}
    (hex : ∃ iR iW, iR < iW ∧ iW < h.length ∧ h[iR]? = some occ₁ ∧ h[iW]? = some occ₂) :
    ∃ iR iW, iR < iW ∧ iW < (h ++ [extra]).length ∧
      (h ++ [extra])[iR]? = some occ₁ ∧ (h ++ [extra])[iW]? = some occ₂ := by
  obtain ⟨iR, iW, h1, h2, hR, hW⟩ := hex
  exact ⟨iR, iW, h1, by simp; omega,
    by rw [List.getElem?_append_left (by omega)]; exact hR,
    by rw [List.getElem?_append_left h2]; exact hW⟩

private theorem pcs_after_fire {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {nextPC : TSPC} :
    ∀ a', Function.update c.pc (tsCta r pid) (some (.ready nextPC)) a' =
      match tsCtaOf a' with
      | some (r', pid') => ghostCursor hasInputOff p r' pid'
          (ghostUpdate g r pid (some (nextPC, Bool.false)) r' pid')
      | none => none := by
  intro a'
  by_cases ha' : a' = tsCta r pid
  · subst ha'; simp [tsCtaOf_tsCta, ghostCursor]
  · simp only [Function.update_of_ne ha']
    rw [inv.pcs a']
    cases hc' : tsCtaOf a' with
    | none => rfl
    | some rp' =>
      have hne : rp'.1 ≠ r ∨ rp'.2 ≠ pid := by
        by_contra hall; push Not at hall
        have h1 := tsCtaOf_eq_some hc'
        rw [hall.1, hall.2] at h1; exact ha' h1
      simp [ghostUpdate_ne g _ hne]

private theorem budgetEq_after_fire {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc nextPC : TSPC} {extra : Occurrence}
    (hgr : g r pid = some (pc, Bool.true))
    (hrem : pcRem hasInputOff p r pid pc = pcRem hasInputOff p r pid nextPC + 2) :
    (c.history ++ [extra]).length +
      totalBudget hasInputOff p (ghostUpdate g r pid (some (nextPC, Bool.false))) =
      tsStepBound hasInputOff p ∧
    totalBudget hasInputOff p g =
      totalBudget hasInputOff p (ghostUpdate g r pid (some (nextPC, Bool.false))) + 1 := by
  have hdec : ghostBudget hasInputOff p r pid (g r pid) =
      ghostBudget hasInputOff p r pid (some (nextPC, Bool.false)) + 1 := by
    rw [hgr]; simp only [ghostBudget]; omega
  have htb := totalBudget_ghostUpdate hasInputOff p g r pid (some (nextPC, Bool.false)) hdec
  exact ⟨by simp only [List.length_append, List.length_singleton]; have := inv.budgetEq; omega, htb⟩

private theorem tags_after_fire {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {a : Agent} {e : Emission}
    (hnew : ∀ addr ak m, (ak, addr, m) ∈ e.event.accesses →
      AccessTag hasInputOff p (c.history ++ [Occurrence.issued a e]) c.history.length (.issued a e) addr ak m) :
    ∀ i occ addr ak m, (c.history ++ [Occurrence.issued a e])[i]? = some occ → occ.access addr ak m →
      AccessTag hasInputOff p (c.history ++ [Occurrence.issued a e]) i occ addr ak m := by
  intro i occ addr ak m hi hacc
  rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨rfl, rfl⟩
  · exact (inv.tags i occ addr ak m hi' hacc).extend hlt
  · exact hnew addr ak m hacc

private theorem not_rel_in_hist {h : History} {occ : Occurrence}
    (hno : ¬ (∃ i < h.length, h[i]? = some occ)) :
    ∀ j < h.length, h[j]? ≠ some occ :=
  fun j hj heq => hno ⟨j, hj, heq⟩

/-- Builder 1: fire step that does NOT modify memory (loads and waits). -/
private theorem mkFireNoMem {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc nextPC : TSPC} {e : Emission}
    (hgr : g r pid = some (pc, Bool.true))
    (hval' : ValidPC hasInputOff p init r pid nextPC)
    (hrem : pcRem hasInputOff p r pid pc = pcRem hasInputOff p r pid nextPC + 2)
    (hnoW : ∀ addr ak m, (ak, addr, m) ∈ e.event.accesses → ak.writes = Bool.false)
    (hnoRelEv :
      (∀ r' ph pid', e ≠ gridRelEmit r' ph pid') ∧
      (∀ s d, e ≠ metaRelEmit s d) ∧
      (∀ s tn, e ≠ relayRelEmit s tn) ∧
      (∀ rl lr, e ≠ fwdRelEmit rl lr))
    (hsr : SameRel g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hsd : SameData p g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hgw : ∀ r' ph pid', ph < 3 →
      gridWaitDone ph (ghostUpdate g r pid (some (nextPC, Bool.false)) r' pid') = Bool.true →
      ∃ iR iW, iR < iW ∧ iW < (c.history ++ [Occurrence.issued (tsCta r pid) e]).length ∧
        (c.history ++ [Occurrence.issued (tsCta r pid) e])[iR]? = some (.issued (tsCta r' (peerPid pid')) (gridRelEmit r' ph (peerPid pid'))) ∧
        (c.history ++ [Occurrence.issued (tsCta r pid) e])[iW]? = some (.issued (tsCta r' pid') (gridWaitEmit r' ph pid')))
    (hmw : ∀ d s,
      metaWaitDone s (ghostUpdate g r pid (some (nextPC, Bool.false)) d 0) = Bool.true →
      ∃ iR iW, iR < iW ∧ iW < (c.history ++ [Occurrence.issued (tsCta r pid) e]).length ∧
        (c.history ++ [Occurrence.issued (tsCta r pid) e])[iR]? = some (.issued (tsCta s 0) (metaRelEmit s d)) ∧
        (c.history ++ [Occurrence.issued (tsCta r pid) e])[iW]? = some (.issued (tsCta d 0) (metaWaitEmit d s)))
    (hrw : ∀ rl sn,
      relayWaitDone sn (ghostUpdate g r pid (some (nextPC, Bool.false)) rl 0) = Bool.true →
      ∃ iR iW, iR < iW ∧ iW < (c.history ++ [Occurrence.issued (tsCta r pid) e]).length ∧
        (c.history ++ [Occurrence.issued (tsCta r pid) e])[iR]? = some (.issued (tsCta (rankOf sn (localRankOf rl)) 1) (relayRelEmit (rankOf sn (localRankOf rl)) (nodeOf rl))) ∧
        (c.history ++ [Occurrence.issued (tsCta r pid) e])[iW]? = some (.issued (tsCta rl 0) (relayWaitEmit rl sn)))
    (hfw : ∀ d pid',
      fwdWaitDone (ghostUpdate g r pid (some (nextPC, Bool.false)) d pid') = Bool.true →
      ∃ iR iW, iR < iW ∧ iW < (c.history ++ [Occurrence.issued (tsCta r pid) e]).length ∧
        (c.history ++ [Occurrence.issued (tsCta r pid) e])[iR]? = some (.issued (tsCta (rankOf (nodeOf d) pid') 0) (fwdRelEmit (rankOf (nodeOf d) pid') (localRankOf d))) ∧
        (c.history ++ [Occurrence.issued (tsCta r pid) e])[iW]? = some (.issued (tsCta d pid') (fwdWaitEmit d pid')))
    (hnewTag : ∀ addr ak m, (ak, addr, m) ∈ e.event.accesses →
      AccessTag hasInputOff p (c.history ++ [Occurrence.issued (tsCta r pid) e]) c.history.length
        (.issued (tsCta r pid) e) addr ak m) :
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := c.mem
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := c.pending
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  have ⟨hbEq, htb⟩ := budgetEq_after_fire inv hgr hrem (extra := .issued (tsCta r pid) e)
  refine ⟨{
    noPending := inv.noPending
    pcs := pcs_after_fire inv
    valid := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩; simpa [ValidGhost] using hval'
      · simp [ghostUpdate, if_neg h]; exact inv.valid r' pid'
    memInSplits := inv.memInSplits
    memInput := inv.memInput
    memPerNode := fun r' d h => inv.memPerNode r' d (hsd.perNode r' d h)
    memInOff := fun r' d h => inv.memInOff r' d (h.imp id (hsd.inOff r' d))
    memRecvSplits := fun d s h => inv.memRecvSplits d s (hsd.exSplit d s h)
    memRecvOff := fun d s h => inv.memRecvOff d s (hsd.exOff d s h)
    memOutSplits := fun d s h => inv.memOutSplits d s (hsd.outSplit d s h)
    memOutOff := fun d s h => inv.memOutOff d s (hsd.outOff d s h)
    memRelaySplits := fun rl sn lr h => inv.memRelaySplits rl sn lr (hsd.hop1Split rl sn lr h)
    memRelayOff := fun rl sn lr h => inv.memRelayOff rl sn lr (hsd.hop1Off rl sn lr h)
    memRelayData := fun s d k hk h => inv.memRelayData s d k hk (hsd.hop1Elem s d k hk h)
    memFwdData := fun s d k hk h => inv.memFwdData s d k hk (hsd.hop2Elem s d k hk h)
    memOutData := fun s d k hk h => inv.memOutData s d k hk (hsd.pullElem s d k hk h)
    memMetaFlag := fun d s => by rw [hsr.metaRel d s]; exact inv.memMetaFlag d s
    memRelayFlag := fun rl sn => by rw [hsr.relayRel (nodeOf rl)]; exact inv.memRelayFlag rl sn
    memFwdFlag := fun d lr => by rw [hsr.fwdRel (localRankOf d)]; exact inv.memFwdFlag d lr
    memGridFlag := fun r' ph hph pid' => by rw [hsr.gridRel ph r' pid' hph]; exact inv.memGridFlag r' ph hph pid'
    memCompFlag := fun d s => by rw [hsr.compRel d s]; exact inv.memCompFlag d s
    memFrame := inv.memFrame
    gridRelHist := fun r' ph pid' hph => by
      rw [hsr.gridRel ph r' pid' hph]; constructor
      · intro h; exact lift_exists_append ((inv.gridRelHist r' ph pid' hph).mp h)
      · rintro ⟨i, _, hi⟩
        rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
        · exact (inv.gridRelHist r' ph pid' hph).mpr ⟨i, hlt, hi'⟩
        · simp only [Occurrence.issued.injEq] at hEq; exact (hnoRelEv.1 r' ph pid' hEq.2.symm).elim
    gridWaitHist := hgw
    metaRelHist := fun s d => by
      rw [hsr.metaRel d s]; constructor
      · intro h; exact lift_exists_append ((inv.metaRelHist s d).mp h)
      · rintro ⟨i, _, hi⟩
        rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
        · exact (inv.metaRelHist s d).mpr ⟨i, hlt, hi'⟩
        · simp only [Occurrence.issued.injEq] at hEq; exact (hnoRelEv.2.1 s d hEq.2.symm).elim
    metaWaitHist := hmw
    relayRelHist := fun s tn => by
      rw [hsr.relayRel tn s]; constructor
      · intro h; exact lift_exists_append ((inv.relayRelHist s tn).mp h)
      · rintro ⟨i, _, hi⟩
        rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
        · exact (inv.relayRelHist s tn).mpr ⟨i, hlt, hi'⟩
        · simp only [Occurrence.issued.injEq] at hEq; exact (hnoRelEv.2.2.1 s tn hEq.2.symm).elim
    relayWaitHist := hrw
    fwdRelHist := fun rl lr => by
      rw [hsr.fwdRel lr rl]; constructor
      · intro h; exact lift_exists_append ((inv.fwdRelHist rl lr).mp h)
      · rintro ⟨i, _, hi⟩
        rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
        · exact (inv.fwdRelHist rl lr).mpr ⟨i, hlt, hi'⟩
        · simp only [Occurrence.issued.injEq] at hEq; exact (hnoRelEv.2.2.2 rl lr hEq.2.symm).elim
    fwdWaitHist := hfw
    flagWriteUnique := fun i j occ₁ occ₂ addr ak₁ m₁ ak₂ m₂ hi hj ha₁ ha₂ hw₁ hw₂ hfr => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, rfl⟩
        · exact inv.flagWriteUnique i j occ₁ occ₂ addr ak₁ m₁ ak₂ m₂ hi' hj' ha₁ ha₂ hw₁ hw₂ hfr
        · rw [hnoW _ _ _ ha₂] at hw₂; cases hw₂
      · rw [hnoW _ _ _ ha₁] at hw₁; cases hw₁
    flagWriteImpliesRel := fun i occ addr ak m hi hacc hw => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
      · obtain ⟨h1, h2, h3, h4, h5⟩ := inv.flagWriteImpliesRel i occ addr ak m hi' hacc hw
        refine ⟨fun d s h => ?_, fun rl sn h => ?_, fun d lr h => ?_,
                fun r' ph pid' hph h => ?_, fun d s h => ?_⟩
        · rw [hsr.metaRel d s]; exact h1 d s h
        · rw [hsr.relayRel (nodeOf rl)]; exact h2 rl sn h
        · rw [hsr.fwdRel (localRankOf d)]; exact h3 d lr h
        · rw [hsr.gridRel ph r' pid' hph]; exact h4 r' ph pid' hph h
        · rw [hsr.compRel d s]; exact h5 d s h
      · rw [hnoW _ _ _ hacc] at hw; cases hw
    tags := tags_after_fire inv hnewTag
    budgetEq := hbEq }, htb⟩

/-- Specialised Builder 1a: pure plain-load fire step (all 14 load PCs). -/
private theorem mkFireLoad {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc nextPC : TSPC} {addr : Addr}
    (hgr : g r pid = some (pc, Bool.true))
    (hval' : ValidPC hasInputOff p init r pid nextPC)
    (hrem : pcRem hasInputOff p r pid pc = pcRem hasInputOff p r pid nextPC + 2)
    (hsr : SameRel g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hsw : SameWait g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hsd : SameData p g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hnewTag :
      AccessTag hasInputOff p
        (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .load addr .plain, .noValue⟩])
        c.history.length
        (.issued (tsCta r pid) ⟨tsCta r pid, .access .load addr .plain, .noValue⟩)
        addr .load .plain) :
    let e : Emission := ⟨tsCta r pid, .access .load addr .plain, .noValue⟩
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := c.mem
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := c.pending
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 :=
  mkFireNoMem inv hgr hval' hrem
    (fun _ _ _ ha => by simp [Event.accesses] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl)
    ⟨fun _ _ _ h => by simp [gridRelEmit] at h, fun _ _ h => by simp [metaRelEmit] at h,
     fun _ _ h => by simp [relayRelEmit] at h, fun _ _ h => by simp [fwdRelEmit] at h⟩
    hsr hsd
    (fun r' ph pid' hph h => by rw [hsw.gridWait ph r' pid' hph] at h; exact lift_pair_append (inv.gridWaitHist r' ph pid' hph h))
    (fun d s h => by rw [hsw.metaWait s d] at h; exact lift_pair_append (inv.metaWaitHist d s h))
    (fun rl sn h => by rw [hsw.relayWait sn rl] at h; exact lift_pair_append (inv.relayWaitHist rl sn h))
    (fun d pid' h => by rw [hsw.fwdWait d pid'] at h; exact lift_pair_append (inv.fwdWaitHist d pid' h))
    (fun _ _ _ ha => by simp [Event.accesses] at ha; obtain ⟨rfl, rfl, rfl⟩ := ha; exact hnewTag)

/-- Builder 2: fire step that writes ONE non-flag plain cell `q` (all 12 plain-store PCs). -/
private theorem mkFirePlainStore {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc nextPC : TSPC} {q : Addr} {val : MemCell}
    (hgr : g r pid = some (pc, Bool.true))
    (hval' : ValidPC hasInputOff p init r pid nextPC)
    (hrem : pcRem hasInputOff p r pid pc = pcRem hasInputOff p r pid nextPC + 2)
    (hnotFlag : isFlagRegion q.region = Bool.false)
    (htouch : TSTouched hasInputOff p q)
    (hnotIn : q.region ≠ "in_splits" ∧ q.region ≠ "input")
    (hsr : SameRel g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hsw : SameWait g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hmemPerNode : ∀ r' d, perNodeDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) r' 0) = Bool.true →
      (w.put c.mem q val).cell (perNodeOffCell r' d) = .of .nat (p.perNodeOffset r' d))
    (hmemInOff : ∀ r' d, (hasInputOff = Bool.true ∨ inOffDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) r' 0) = Bool.true) →
      (w.put c.mem q val).cell (inOffCell r' d) = .of .nat (p.sendOffset r' d))
    (hmemRecvSplits : ∀ d s, exSplitDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) = Bool.true →
      (w.put c.mem q val).cell (exactRecvSplitsCell 0 d s) = .of .nat (p.count s d))
    (hmemRecvOff : ∀ d s, exOffDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) = Bool.true →
      (w.put c.mem q val).cell (exactRecvOffsetsCell 0 d s) = .of .nat (p.perNodeOffset s d))
    (hmemOutSplits : ∀ d s, outSplitDone s (ghostUpdate g r pid (some (nextPC, Bool.false)) d 0) = Bool.true →
      (w.put c.mem q val).cell (outSplitsCell d s) = .of .nat (p.count s d))
    (hmemOutOff : ∀ d s, outOffDone s (ghostUpdate g r pid (some (nextPC, Bool.false)) d 0) = Bool.true →
      (w.put c.mem q val).cell (outOffCell d s) = .of .nat (p.recvOffset d s))
    (hmemRelaySplits : ∀ rl sn lr,
      hop1DescSplitDone (nodeOf rl) lr (ghostUpdate g r pid (some (nextPC, Bool.false)) (rankOf sn (localRankOf rl)) 1) = Bool.true →
      (w.put c.mem q val).cell (tsRelaySplitsCell rl sn lr) =
        .of .nat (p.count (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) lr)))
    (hmemRelayOff : ∀ rl sn lr,
      hop1DescOffDone (nodeOf rl) lr (ghostUpdate g r pid (some (nextPC, Bool.false)) (rankOf sn (localRankOf rl)) 1) = Bool.true →
      (w.put c.mem q val).cell (tsRelayOffsetsCell rl sn lr) =
        .of .nat (p.perNodeOffset (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) lr)))
    (hmemRelayData : ∀ s d k, k < p.count s d * p.H →
      hop1ElemDone (nodeOf d) (localRankOf d) k (ghostUpdate g r pid (some (nextPC, Bool.false)) s 1) = Bool.true →
      (w.put c.mem q val).cell (p.relayDataCell 0 s d k) = init.cell (p.sendDataCell s d k))
    (hmemFwdData : ∀ s d k, k < p.count s d * p.H →
      hop2ElemDone (localRankOf d) (nodeOf s) k (ghostUpdate g r pid (some (nextPC, Bool.false)) (relayOf s (nodeOf d)) 0) = Bool.true →
      (w.put c.mem q val).cell (p.recvDataCell 0 s d k) = init.cell (p.sendDataCell s d k))
    (hmemOutData : ∀ s d k, k < p.count s d * p.H →
      pullElemDone (nodeOf s) k (ghostUpdate g r pid (some (nextPC, Bool.false)) d (localRankOf s)) = Bool.true →
      (w.put c.mem q val).cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k))
    (hnewTag :
      AccessTag hasInputOff p
        (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store q .plain, .store val⟩])
        c.history.length
        (.issued (tsCta r pid) ⟨tsCta r pid, .access .store q .plain, .store val⟩)
        q .store .plain) :
    let e : Emission := ⟨tsCta r pid, .access .store q .plain, .store val⟩
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := w.put c.mem q val
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := c.pending
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  let e : Emission := ⟨tsCta r pid, .access .store q .plain, .store val⟩
  have ⟨hbEq, htb⟩ := budgetEq_after_fire inv hgr hrem (extra := .issued (tsCta r pid) e)
  have hneFlag : ∀ f : Addr, isFlagRegion f.region = Bool.true → f ≠ q := by
    intro f hf heq; subst heq; rw [hnotFlag] at hf; cases hf
  refine ⟨{
    noPending := inv.noPending
    pcs := pcs_after_fire inv
    valid := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩; simpa [ValidGhost] using hval'
      · simp [ghostUpdate, if_neg h]; exact inv.valid r' pid'
    memInSplits := fun r' d => by
      rw [w.read_other _ _ _ _ (addr_ne_of_region fun h => hnotIn.1 h.symm)]; exact inv.memInSplits r' d
    memInput := fun s idx => by
      rw [w.read_other _ _ _ _ (addr_ne_of_region fun h => hnotIn.2 h.symm)]; exact inv.memInput s idx
    memPerNode := hmemPerNode
    memInOff := hmemInOff
    memRecvSplits := hmemRecvSplits
    memRecvOff := hmemRecvOff
    memOutSplits := hmemOutSplits
    memOutOff := hmemOutOff
    memRelaySplits := hmemRelaySplits
    memRelayOff := hmemRelayOff
    memRelayData := hmemRelayData
    memFwdData := hmemFwdData
    memOutData := hmemOutData
    memMetaFlag := fun d s => by
      rw [w.read_other _ _ _ _ (hneFlag _ rfl), hsr.metaRel d s]; exact inv.memMetaFlag d s
    memRelayFlag := fun rl sn => by
      rw [w.read_other _ _ _ _ (hneFlag _ rfl), hsr.relayRel (nodeOf rl)]; exact inv.memRelayFlag rl sn
    memFwdFlag := fun d lr => by
      rw [w.read_other _ _ _ _ (hneFlag _ rfl), hsr.fwdRel (localRankOf d)]; exact inv.memFwdFlag d lr
    memGridFlag := fun r' ph hph pid' => by
      rw [w.read_other _ _ _ _ (hneFlag _ rfl), hsr.gridRel ph r' pid' hph]; exact inv.memGridFlag r' ph hph pid'
    memCompFlag := fun d s => by
      rw [w.read_other _ _ _ _ (hneFlag _ rfl), hsr.compRel d s]; exact inv.memCompFlag d s
    memFrame := fun q' hnt => by
      have hne : q' ≠ q := fun heq => hnt (heq ▸ htouch)
      rw [w.read_other _ _ _ _ hne]; exact inv.memFrame q' hnt
    gridRelHist := fun r' ph pid' hph => by
      rw [hsr.gridRel ph r' pid' hph]; constructor
      · intro h; exact lift_exists_append ((inv.gridRelHist r' ph pid' hph).mp h)
      · rintro ⟨i, _, hi⟩
        rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
        · exact (inv.gridRelHist r' ph pid' hph).mpr ⟨i, hlt, hi'⟩
        · simp [gridRelEmit] at hEq
    gridWaitHist := fun r' ph pid' hph h => by
      rw [hsw.gridWait ph r' pid' hph] at h; exact lift_pair_append (inv.gridWaitHist r' ph pid' hph h)
    metaRelHist := fun s d => by
      rw [hsr.metaRel d s]; constructor
      · intro h; exact lift_exists_append ((inv.metaRelHist s d).mp h)
      · rintro ⟨i, _, hi⟩
        rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
        · exact (inv.metaRelHist s d).mpr ⟨i, hlt, hi'⟩
        · simp [metaRelEmit] at hEq
    metaWaitHist := fun d s h => by
      rw [hsw.metaWait s d] at h; exact lift_pair_append (inv.metaWaitHist d s h)
    relayRelHist := fun s tn => by
      rw [hsr.relayRel tn s]; constructor
      · intro h; exact lift_exists_append ((inv.relayRelHist s tn).mp h)
      · rintro ⟨i, _, hi⟩
        rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
        · exact (inv.relayRelHist s tn).mpr ⟨i, hlt, hi'⟩
        · simp [relayRelEmit] at hEq
    relayWaitHist := fun rl sn h => by
      rw [hsw.relayWait sn rl] at h; exact lift_pair_append (inv.relayWaitHist rl sn h)
    fwdRelHist := fun rl lr => by
      rw [hsr.fwdRel lr rl]; constructor
      · intro h; exact lift_exists_append ((inv.fwdRelHist rl lr).mp h)
      · rintro ⟨i, _, hi⟩
        rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
        · exact (inv.fwdRelHist rl lr).mpr ⟨i, hlt, hi'⟩
        · simp [fwdRelEmit] at hEq
    fwdWaitHist := fun d pid' h => by
      rw [hsw.fwdWait d pid'] at h; exact lift_pair_append (inv.fwdWaitHist d pid' h)
    flagWriteUnique := fun i j occ₁ occ₂ addr ak₁ m₁ ak₂ m₂ hi hj ha₁ ha₂ hw₁ hw₂ hfr => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, rfl⟩
        · exact inv.flagWriteUnique i j occ₁ occ₂ addr ak₁ m₁ ak₂ m₂ hi' hj' ha₁ ha₂ hw₁ hw₂ hfr
        · simp [Occurrence.access, Event.accesses] at ha₂; obtain ⟨_, rfl, _⟩ := ha₂
          rw [hnotFlag] at hfr; cases hfr
      · simp [Occurrence.access, Event.accesses] at ha₁; obtain ⟨_, rfl, _⟩ := ha₁
        rw [hnotFlag] at hfr; cases hfr
    flagWriteImpliesRel := fun i occ addr ak m hi hacc hw => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
      · obtain ⟨h1, h2, h3, h4, h5⟩ := inv.flagWriteImpliesRel i occ addr ak m hi' hacc hw
        refine ⟨fun d s h => ?_, fun rl sn h => ?_, fun d lr h => ?_,
                fun r' ph pid' hph h => ?_, fun d s h => ?_⟩
        · rw [hsr.metaRel d s]; exact h1 d s h
        · rw [hsr.relayRel (nodeOf rl)]; exact h2 rl sn h
        · rw [hsr.fwdRel (localRankOf d)]; exact h3 d lr h
        · rw [hsr.gridRel ph r' pid' hph]; exact h4 r' ph pid' hph h
        · rw [hsr.compRel d s]; exact h5 d s h
      · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨_, rfl, _⟩ := hacc
        refine ⟨fun d s h => (hneFlag (tsMetaFlagCell d s) rfl h.symm).elim,
                fun rl sn h => (hneFlag (tsRelayFlagCell rl sn) rfl h.symm).elim,
                fun d lr h => (hneFlag (tsFwdFlagCell d lr) rfl h.symm).elim,
                fun r' ph pid' _ h => (hneFlag (tsGridFlagCell r' ph pid') rfl h.symm).elim,
                fun d s h => (hneFlag (tsCompFlagCell d s) rfl h.symm).elim⟩
    tags := tags_after_fire inv fun addr ak m hacc => by
      simp [Event.accesses] at hacc; obtain ⟨rfl, rfl, rfl⟩ := hacc; exact hnewTag
    budgetEq := hbEq }, htb⟩

/-- Builder 3: fire step that writes ONE atomic release flag cell `flag` (`0 → 1`, all 5 flag-release PCs). -/
private theorem mkFireFlagRel {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc nextPC : TSPC} {flag : Addr} {sc : Scope}
    (hgr : g r pid = some (pc, Bool.true))
    (hval' : ValidPC hasInputOff p init r pid nextPC)
    (hrem : pcRem hasInputOff p r pid pc = pcRem hasInputOff p r pid nextPC + 2)
    (hIsFlag : isFlagRegion flag.region = Bool.true)
    (htouch : TSTouched hasInputOff p flag)
    (hnoPriorWrite : ∀ (i : Nat) (occ : Occurrence) (ak : AccessKind) (m : Mode), c.history[i]? = some occ → occ.access flag ak m → ak.writes = Bool.true → False)
    (hsd : SameData p g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hsw : SameWait g (ghostUpdate g r pid (some (nextPC, Bool.false))))
    (hmemMeta : ∀ d s, (w.put c.mem flag (.of .nat 1)).cell (tsMetaFlagCell d s) =
      .of .nat (if metaRelDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) then 1 else 0))
    (hmemRelay : ∀ rl sn, (w.put c.mem flag (.of .nat 1)).cell (tsRelayFlagCell rl sn) =
      .of .nat (if relayRelDone (nodeOf rl) (ghostUpdate g r pid (some (nextPC, Bool.false)) (rankOf sn (localRankOf rl)) 1) then 1 else 0))
    (hmemFwd : ∀ d lr, (w.put c.mem flag (.of .nat 1)).cell (tsFwdFlagCell d lr) =
      .of .nat (if fwdRelDone (localRankOf d) (ghostUpdate g r pid (some (nextPC, Bool.false)) (rankOf (nodeOf d) lr) 0) then 1 else 0))
    (hmemGrid : ∀ r' ph, ph < 3 → ∀ pid', (w.put c.mem flag (.of .nat 1)).cell (tsGridFlagCell r' ph pid') =
      .of .nat (if gridRelDone ph (ghostUpdate g r pid (some (nextPC, Bool.false)) r' pid') then 1 else 0))
    (hmemComp : ∀ d s, (w.put c.mem flag (.of .nat 1)).cell (tsCompFlagCell d s) =
      .of .nat (if compRelDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) then 1 else 0))
    (hgh : ∀ r' ph pid', ph < 3 →
      (gridRelDone ph (ghostUpdate g r pid (some (nextPC, Bool.false)) r' pid') = Bool.true ↔
        ∃ i < (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩]).length,
          (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩])[i]? =
            some (.issued (tsCta r' pid') (gridRelEmit r' ph pid'))))
    (hmh : ∀ s d,
      (metaRelDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) = Bool.true ↔
        ∃ i < (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩]).length,
          (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩])[i]? =
            some (.issued (tsCta s 0) (metaRelEmit s d))))
    (hrh : ∀ s tn,
      (relayRelDone tn (ghostUpdate g r pid (some (nextPC, Bool.false)) s 1) = Bool.true ↔
        ∃ i < (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩]).length,
          (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩])[i]? =
            some (.issued (tsCta s 1) (relayRelEmit s tn))))
    (hfh : ∀ rl lr,
      (fwdRelDone lr (ghostUpdate g r pid (some (nextPC, Bool.false)) rl 0) = Bool.true ↔
        ∃ i < (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩]).length,
          (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩])[i]? =
            some (.issued (tsCta rl 0) (fwdRelEmit rl lr))))
    (hmonoRel :
      (∀ d s, metaRelDone d (g s 0) = Bool.true → metaRelDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) = Bool.true) ∧
      (∀ tn s, relayRelDone tn (g s 1) = Bool.true → relayRelDone tn (ghostUpdate g r pid (some (nextPC, Bool.false)) s 1) = Bool.true) ∧
      (∀ lr rl, fwdRelDone lr (g rl 0) = Bool.true → fwdRelDone lr (ghostUpdate g r pid (some (nextPC, Bool.false)) rl 0) = Bool.true) ∧
      (∀ ph r' pid', ph < 3 → gridRelDone ph (g r' pid') = Bool.true → gridRelDone ph (ghostUpdate g r pid (some (nextPC, Bool.false)) r' pid') = Bool.true) ∧
      (∀ d s, compRelDone d (g s 0) = Bool.true → compRelDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) = Bool.true))
    (hnewImplies :
      (∀ d s, flag = tsMetaFlagCell d s → metaRelDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) = Bool.true) ∧
      (∀ rl sn, flag = tsRelayFlagCell rl sn → relayRelDone (nodeOf rl) (ghostUpdate g r pid (some (nextPC, Bool.false)) (rankOf sn (localRankOf rl)) 1) = Bool.true) ∧
      (∀ d lr, flag = tsFwdFlagCell d lr → fwdRelDone (localRankOf d) (ghostUpdate g r pid (some (nextPC, Bool.false)) (rankOf (nodeOf d) lr) 0) = Bool.true) ∧
      (∀ r' ph pid', ph < 3 → flag = tsGridFlagCell r' ph pid' → gridRelDone ph (ghostUpdate g r pid (some (nextPC, Bool.false)) r' pid') = Bool.true) ∧
      (∀ d s, flag = tsCompFlagCell d s → compRelDone d (ghostUpdate g r pid (some (nextPC, Bool.false)) s 0) = Bool.true))
    (hnewTag :
      AccessTag hasInputOff p
        (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩])
        c.history.length
        (.issued (tsCta r pid) ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩)
        flag .store (.atomic sc .release)) :
    let e : Emission := ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := w.put c.mem flag (.of .nat 1)
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := c.pending
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  let e : Emission := ⟨tsCta r pid, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩
  have ⟨hbEq, htb⟩ := budgetEq_after_fire inv hgr hrem (extra := .issued (tsCta r pid) e)
  have hneNonFlag : ∀ q : Addr, isFlagRegion q.region = Bool.false → q ≠ flag := by
    intro q hq heq; subst heq; rw [hIsFlag] at hq; cases hq
  refine ⟨{
    noPending := inv.noPending
    pcs := pcs_after_fire inv
    valid := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩; simpa [ValidGhost] using hval'
      · simp [ghostUpdate, if_neg h]; exact inv.valid r' pid'
    memInSplits := fun r' d => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memInSplits r' d
    memInput := fun s idx => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memInput s idx
    memPerNode := fun r' d h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memPerNode r' d (hsd.perNode r' d h)
    memInOff := fun r' d h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memInOff r' d (h.imp id (hsd.inOff r' d))
    memRecvSplits := fun d s h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memRecvSplits d s (hsd.exSplit d s h)
    memRecvOff := fun d s h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memRecvOff d s (hsd.exOff d s h)
    memOutSplits := fun d s h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memOutSplits d s (hsd.outSplit d s h)
    memOutOff := fun d s h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memOutOff d s (hsd.outOff d s h)
    memRelaySplits := fun rl sn lr h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memRelaySplits rl sn lr (hsd.hop1Split rl sn lr h)
    memRelayOff := fun rl sn lr h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memRelayOff rl sn lr (hsd.hop1Off rl sn lr h)
    memRelayData := fun s d k hk h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memRelayData s d k hk (hsd.hop1Elem s d k hk h)
    memFwdData := fun s d k hk h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memFwdData s d k hk (hsd.hop2Elem s d k hk h)
    memOutData := fun s d k hk h => by rw [w.read_other _ _ _ _ (hneNonFlag _ rfl)]; exact inv.memOutData s d k hk (hsd.pullElem s d k hk h)
    memMetaFlag := hmemMeta
    memRelayFlag := hmemRelay
    memFwdFlag := hmemFwd
    memGridFlag := hmemGrid
    memCompFlag := hmemComp
    memFrame := fun q' hnt => by
      have hne : q' ≠ flag := fun heq => hnt (heq ▸ htouch)
      rw [w.read_other _ _ _ _ hne]; exact inv.memFrame q' hnt
    gridRelHist := hgh
    gridWaitHist := fun r' ph pid' hph h => by
      rw [hsw.gridWait ph r' pid' hph] at h; exact lift_pair_append (inv.gridWaitHist r' ph pid' hph h)
    metaRelHist := hmh
    metaWaitHist := fun d s h => by
      rw [hsw.metaWait s d] at h; exact lift_pair_append (inv.metaWaitHist d s h)
    relayRelHist := hrh
    relayWaitHist := fun rl sn h => by
      rw [hsw.relayWait sn rl] at h; exact lift_pair_append (inv.relayWaitHist rl sn h)
    fwdRelHist := hfh
    fwdWaitHist := fun d pid' h => by
      rw [hsw.fwdWait d pid'] at h; exact lift_pair_append (inv.fwdWaitHist d pid' h)
    flagWriteUnique := fun i j occ₁ occ₂ addr ak₁ m₁ ak₂ m₂ hi hj ha₁ ha₂ hw₁ hw₂ hfr => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, rfl⟩
        · exact inv.flagWriteUnique i j occ₁ occ₂ addr ak₁ m₁ ak₂ m₂ hi' hj' ha₁ ha₂ hw₁ hw₂ hfr
        · simp [Occurrence.access, Event.accesses] at ha₂; obtain ⟨_, rfl, _⟩ := ha₂
          exact (hnoPriorWrite i occ₁ ak₁ m₁ hi' ha₁ hw₁).elim
      · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
        · simp [Occurrence.access, Event.accesses] at ha₁; obtain ⟨_, rfl, _⟩ := ha₁
          exact (hnoPriorWrite j occ₂ ak₂ m₂ hj' ha₂ hw₂).elim
        · rfl
    flagWriteImpliesRel := fun i occ addr ak m hi hacc hw => by
      rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
      · obtain ⟨h1, h2, h3, h4, h5⟩ := inv.flagWriteImpliesRel i occ addr ak m hi' hacc hw
        exact ⟨fun d s h => hmonoRel.1 d s (h1 d s h),
               fun rl sn h => hmonoRel.2.1 (nodeOf rl) _ (h2 rl sn h),
               fun d lr h => hmonoRel.2.2.1 (localRankOf d) _ (h3 d lr h),
               fun r' ph pid' hph h => hmonoRel.2.2.2.1 ph r' pid' hph (h4 r' ph pid' hph h),
               fun d s h => hmonoRel.2.2.2.2 d s (h5 d s h)⟩
      · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨_, rfl, _⟩ := hacc
        exact hnewImplies
    tags := tags_after_fire inv fun addr ak m hacc => by
      simp [Event.accesses] at hacc; obtain ⟨rfl, rfl, rfl⟩ := hacc; exact hnewTag
    budgetEq := hbEq }, htb⟩

/-! ## 4. Exhaustive `inv_step_fire` across all 37 non-`done` PCs -/

private theorem inv_step_fire_p1 {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc : TSPC}
    (hgr : g r pid = some (pc, Bool.true))
    (hpc : (∃ tn, pc = .p1StorePerNode0 tn) ∨ (∃ tn, pc = .p1LoadPerNode tn) ∨
           (∃ tn v, pc = .p1StorePerNode1 tn v) ∨ (∃ k acc, pc = .p1ScanInLoad k acc) ∨
           (∃ k acc nextAcc, pc = .p1ScanInStore k acc nextAcc))
    {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff normalCfg p r pid pc = .emitGroup e [] k)
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hfire : Fire (tsLaunch hasInputOff p w) c.toMachine e mem' pend' v) :
    let nextPC := k [v]
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := mem'
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := pend'
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  have hvG := inv.valid r pid; rw [hgr] at hvG
  obtain ⟨hval, _⟩ := hvG
  rcases hpc with ⟨tn, rfl⟩ | ⟨tn, rfl⟩ | ⟨tn, pv, rfl⟩ | ⟨ki, acc, rfl⟩ | ⟨ki, acc, nacc, rfl⟩
  · -- p1StorePerNode0
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn⟩; cases hfire with | store _ _ _ _ =>
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.gridRelHist r 0 0 (by decide)).mpr h; rw [hgr] at this; simp [gridRelDone, ghostRank, pcRank] at this
    refine mkFirePlainStore inv hgr ⟨rfl, htn⟩ (by simp [pcRem]; omega) rfl
      (Or.inl ⟨r, rankOf (fin2Of tn) 0, Or.inl rfl⟩) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (fun r' d h => by
        by_cases hq : perNodeOffCell r' d = perNodeOffCell r (rankOf (fin2Of tn) 0)
        · obtain ⟨rfl, rfl⟩ := perNodeOffCell_inj' hq; rw [w.read_same]; simp [perNodeOffset_zero]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memPerNode r' d
          by_cases hr : r' = r
          · subst hr; simp only [ghostUpdate_self, perNodeDone, decide_eq_true_eq] at h
            rw [hgr]; simp only [perNodeDone, decide_eq_true_eq]
            rcases h with hlt | ⟨heq, hlr⟩
            · exact hlt
            · exfalso; apply hq; congr 1; rw [← rankOf_node_local d, hlr]
              congr 1; exact Fin.ext (by rw [heq, fin2Of_val_lt htn])
          · simpa [ghostUpdate, hr] using h)
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d; refine h.imp id fun h2 => ?_; by_cases hr : r' = r
        · subst hr; simp [inOffDone, ghostRank, pcRank] at h2
        · simpa [ghostUpdate, hr] using h2)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvSplits d s; by_cases hs : s = r
        · subst hs; simp [exSplitDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hs] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvOff d s; by_cases hs : s = r
        · subst hs; simp [exOffDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hs] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutSplits d s; by_cases hd : d = r
        · subst hd; simp [outSplitDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hd] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutOff d s; by_cases hd : d = r
        · subst hd; simp [outOffDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hd] using h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelaySplits rl sn lr h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayOff rl sn lr h)
      (fun s d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayData s d k hk h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memFwdData s d k hk; by_cases hr : relayOf s (nodeOf d) = r
        · rw [hr] at h; simp [hop2ElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d k hk; by_cases hp : d = r ∧ localRankOf s = 0
        · rw [hp.1, hp.2] at h; simp [pullElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hp] using h)
      (.perNodeW r (rankOf (fin2Of tn) 0) rfl rfl rfl rfl fun j hj => by rw [List.getElem?_append_left hj]; exact hnoRel j hj)
  · -- p1LoadPerNode
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn⟩; cases hfire with | load _ _ _ =>
    have hvalEq : decodeNatRes [some (c.mem.cell (inSplitsCell r (rankOf (fin2Of tn) 0)))] =
        p.count r (rankOf (fin2Of tn) 0) := by rw [inv.memInSplits]; rfl
    exact mkFireLoad inv hgr ⟨rfl, htn, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.readOnly (Or.inl ⟨r, _, rfl⟩) rfl rfl)
  · -- p1StorePerNode1
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn, rfl⟩; cases hfire with | store _ _ _ _ =>
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.gridRelHist r 0 0 (by decide)).mpr h; rw [hgr] at this; simp [gridRelDone, ghostRank, pcRank] at this
    let nextPC : TSPC := if tn + 1 < 2 then .p1StorePerNode0 (tn + 1) else if hasInputOff then .gridRel 0 else .p1ScanInLoad 0 0
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; by_cases h1 : tn + 1 < 2
      · simp [h1, ValidPC]
      · cases hasInputOff <;> simp [h1, ValidPC, Params.sendOffset, fin4Of, prefixSum]
    have hrem : pcRem hasInputOff p r 0 (.p1StorePerNode1 tn (p.count r (rankOf (fin2Of tn) 0))) =
        pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : tn + 1 < 2
      · have : tn = 0 := by omega
        subst this; simp [pcRem]; omega
      · have : tn = 1 := by omega
        subst this; cases hasInputOff <;> simp [pcRem] <;> omega
    refine mkFirePlainStore inv hgr hval' hrem rfl
      (Or.inl ⟨r, rankOf (fin2Of tn) 1, Or.inl rfl⟩) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl) (fun h => by cases h)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> rfl))
      (fun r' d h => by
        by_cases hq : perNodeOffCell r' d = perNodeOffCell r (rankOf (fin2Of tn) 1)
        · obtain ⟨rfl, rfl⟩ := perNodeOffCell_inj' hq; rw [w.read_same]; simp [perNodeOffset_one]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memPerNode r' d
          by_cases hr : r' = r
          · subst hr; rw [hgr]; simp only [perNodeDone, decide_eq_true_eq]
            simp only [ghostUpdate_self] at h
            by_cases h1 : tn + 1 < 2
            · have : tn = 0 := by omega
              subst this; simp only [perNodeDone] at h
              fin_cases d <;> simp [nodeOf, localRankOf, rankOf, fin2Of] at h hq ⊢
            · have : tn = 1 := by omega
              subst this; fin_cases d <;> simp [nodeOf, localRankOf, rankOf, fin2Of] at hq ⊢
          · simpa [ghostUpdate, hr] using h)
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d
        by_cases hio : hasInputOff = Bool.true
        · exact Or.inl hio
        · rcases h with hT | h2
          · exact Or.inl hT
          · right; by_cases hr : r' = r
            · subst hr; simp only [ghostUpdate_self] at h2
              by_cases h1 : tn + 1 < 2
              · simp [h1, inOffDone, ghostRank, pcRank] at h2
              · simp [h1, hio, inOffDone] at h2
            · simpa [ghostUpdate, hr] using h2)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvSplits d s; by_cases hs : s = r
        · subst hs; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [exSplitDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hs] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvOff d s; by_cases hs : s = r
        · subst hs; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [exOffDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hs] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutSplits d s; by_cases hd : d = r
        · subst hd; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [outSplitDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hd] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutOff d s; by_cases hd : d = r
        · subst hd; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [outOffDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hd] using h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelaySplits rl sn lr h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayOff rl sn lr h)
      (fun s d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayData s d k hk h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memFwdData s d k hk; by_cases hr : relayOf s (nodeOf d) = r
        · rw [hr] at h; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [hop2ElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d k hk; by_cases hp : d = r ∧ localRankOf s = 0
        · rw [hp.1, hp.2] at h; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hp] using h)
      (.perNodeW r (rankOf (fin2Of tn) 1) rfl rfl rfl rfl fun j hj => by rw [List.getElem?_append_left hj]; exact hnoRel j hj)
  · -- p1ScanInLoad
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hio, hki, rfl⟩; cases hfire with | load _ _ _ =>
    have hvalEq : decodeNatRes [some (c.mem.cell (inSplitsCell r (fin4Of ki)))] = p.count r (fin4Of ki) := by
      rw [inv.memInSplits]; rfl
    exact mkFireLoad inv hgr ⟨rfl, hio, hki, rfl, by rw [hvalEq]⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.readOnly (Or.inl ⟨r, _, rfl⟩) rfl rfl)
  · -- p1ScanInStore
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hio, hki, rfl, rfl⟩; cases hfire with | store _ _ _ _ =>
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.gridRelHist r 0 0 (by decide)).mpr h; rw [hgr] at this; simp [gridRelDone, ghostRank, pcRank] at this
    let nextPC : TSPC := if ki + 1 < 4 then .p1ScanInLoad (ki + 1) (p.sendOffset r (fin4Of ki) + p.count r (fin4Of ki)) else .gridRel 0
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; by_cases h1 : ki + 1 < 4
      · rw [if_pos h1]; exact ⟨rfl, hio, h1, (sendOffset_succ p r (by omega)).symm⟩
      · simp [h1, ValidPC]
    have hrem : pcRem hasInputOff p r 0 (.p1ScanInStore ki (p.sendOffset r (fin4Of ki)) (p.sendOffset r (fin4Of ki) + p.count r (fin4Of ki))) =
        pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : ki + 1 < 4
      · simp [h1, pcRem]; omega
      · have : ki = 3 := by omega
        subst this; simp [pcRem]; omega
    refine mkFirePlainStore inv hgr hval' hrem rfl
      (Or.inl ⟨r, fin4Of ki, Or.inr (Or.inl ⟨hio, rfl⟩)⟩) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl) (fun h => by cases h)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> rfl))
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memPerNode r' d; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun r' d h => by
        by_cases hq : inOffCell r' d = inOffCell r (fin4Of ki)
        · obtain ⟨rfl, rfl⟩ := inOffCell_inj' hq; rw [w.read_same]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memInOff r' d
          rcases h with hT | h2
          · exact Or.inl hT
          · right; by_cases hr : r' = r
            · subst hr; rw [hgr]; simp only [inOffDone, decide_eq_true_eq]
              simp only [ghostUpdate_self] at h2
              have hne : d.val ≠ ki := fun heq => hq (by congr 1; exact Fin.ext (by rw [heq, fin4Of_val_lt hki]))
              split_ifs at h2 with h1
              · simp only [inOffDone, decide_eq_true_eq] at h2; omega
              · have := d.isLt; omega
            · simpa [ghostUpdate, hr] using h2)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvSplits d s; by_cases hs : s = r
        · subst hs; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [exSplitDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hs] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvOff d s; by_cases hs : s = r
        · subst hs; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [exOffDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hs] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutSplits d s; by_cases hd : d = r
        · subst hd; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [outSplitDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hd] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutOff d s; by_cases hd : d = r
        · subst hd; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [outOffDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hd] using h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelaySplits rl sn lr h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayOff rl sn lr h)
      (fun s d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayData s d k hk h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memFwdData s d k hk; by_cases hr : relayOf s (nodeOf d) = r
        · rw [hr] at h; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [hop2ElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d k hk; by_cases hp : d = r ∧ localRankOf s = 0
        · rw [hp.1, hp.2] at h; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hp] using h)
      (.inOffW r (fin4Of ki) hio rfl rfl rfl rfl fun j hj => by rw [List.getElem?_append_left hj]; exact hnoRel j hj)

private theorem inv_step_fire_grid {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc : TSPC}
    (hgr : g r pid = some (pc, Bool.true))
    (hpc : (∃ ph, pc = .gridRel ph) ∨ (∃ ph, pc = .gridWait ph))
    {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff normalCfg p r pid pc = .emitGroup e [] k)
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hfire : Fire (tsLaunch hasInputOff p w) c.toMachine e mem' pend' v) :
    let nextPC := k [v]
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := mem'
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := pend'
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  have hvG := inv.valid r pid; rw [hgr] at hvG
  obtain ⟨hval, _⟩ := hvG
  rcases hpc with ⟨ph, rfl⟩ | ⟨ph, rfl⟩
  · -- gridRel ph
    simp only [tsStepNext, normalCfg, Bool.not_true, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext
    have hph : ph < 3 := hval
    cases hfire with | store _ _ _ _ =>
    have hnotRel0 : gridRelDone ph (g r pid) = Bool.false := by
      rw [hgr]; rcases ph with _ | _ | _ | ph <;> try omega
      all_goals rfl
    have hnoPrior : ∀ (i : Nat) (occ : Occurrence) (ak : AccessKind) (m : Mode), c.history[i]? = some occ → occ.access (tsGridFlagCell r ph pid) ak m → ak.writes = Bool.true → False := by
      intro i occ ak m hi hacc hw
      have hrel := (inv.flagWriteImpliesRel i occ _ ak m hi hacc hw).2.2.2.1 r ph pid hph rfl
      rw [hnotRel0] at hrel; cases hrel
    have hrem : pcRem hasInputOff p r pid (.gridRel ph) = pcRem hasInputOff p r pid (.gridWait ph) + 2 := by
      rcases ph with _ | _ | _ | ph <;> try omega
      · simp [pcRem]; omega
      · simp [pcRem, tailFromGR2]; omega
      · simp [pcRem, tailFromGR3]; omega
    have hsd : SameData p g (ghostUpdate g r pid (some (.gridWait ph, Bool.false))) :=
      sameData_of_entry p g hgr
        (fun _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ _ _ _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
        (fun _ _ _ _ h => by rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
    have hsw : SameWait g (ghostUpdate g r pid (some (.gridWait ph, Bool.false))) :=
      sameWait_of_entry g hgr
        (fun ph' hph' => by rcases ph with _ | _ | _ | ph <;> rcases ph' with _ | _ | _ | ph' <;> first | omega | rfl)
        (fun _ _ => by rcases ph with _ | _ | _ | ph <;> first | omega | rfl)
        (fun _ _ => by rcases ph with _ | _ | _ | ph <;> first | omega | rfl)
        (by rcases ph with _ | _ | _ | ph <;> first | omega | rfl)
    dsimp only; simp only [Bool.false_eq_true, and_false, ↓reduceIte]
    refine mkFireFlagRel inv hgr hph hrem rfl
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r, ph, hph, pid, rfl⟩)))))))
      hnoPrior hsd hsw
      (fun d s => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : metaRelDone d (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) s 0) = metaRelDone d (g s 0) := by
          by_cases h : s = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; exact inv.memMetaFlag d s)
      (fun rl sn => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : relayRelDone (nodeOf rl) (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) (rankOf sn (localRankOf rl)) 1) =
                   relayRelDone (nodeOf rl) (g (rankOf sn (localRankOf rl)) 1) := by
          by_cases h : rankOf sn (localRankOf rl) = r ∧ (1 : Fin 2) = pid
          · rcases h with ⟨hr, h1⟩; subst h1; rw [hr, ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; exact inv.memRelayFlag rl sn)
      (fun d lr => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : fwdRelDone (localRankOf d) (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) (rankOf (nodeOf d) lr) 0) =
                   fwdRelDone (localRankOf d) (g (rankOf (nodeOf d) lr) 0) := by
          by_cases h : rankOf (nodeOf d) lr = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨hr, h0⟩; subst h0; rw [hr, ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; exact inv.memFwdFlag d lr)
      (fun r' ph' hph' pid' => by
        by_cases hq : tsGridFlagCell r' ph' pid' = tsGridFlagCell r ph pid
        · obtain ⟨rfl, rfl, rfl⟩ := tsGridFlagCell_inj hq
          rw [w.read_same, ghostUpdate_self]
          rcases ph' with _ | _ | _ | ph' <;> first | omega | rfl
        · rw [w.read_other _ _ _ _ hq]
          have heq : gridRelDone ph' (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) r' pid') = gridRelDone ph' (g r' pid') := by
            by_cases h : r' = r ∧ pid' = pid
            · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]
              have hne : ph' ≠ ph := fun heq => hq (by rw [heq])
              rcases ph with _ | _ | _ | ph <;> rcases ph' with _ | _ | _ | ph' <;> first | omega | rfl
            · simp [ghostUpdate, if_neg h]
          rw [heq]; exact inv.memGridFlag r' ph' hph' pid')
      (fun d s => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : compRelDone d (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) s 0) = compRelDone d (g s 0) := by
          by_cases h : s = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; exact inv.memCompFlag d s)
      (fun r' ph' pid' hph' => by
        by_cases hq : r' = r ∧ ph' = ph ∧ pid' = pid
        · rcases hq with ⟨rfl, rfl, rfl⟩
          rw [ghostUpdate_self]
          have hT : gridRelDone ph' (some (.gridWait ph', Bool.false)) = Bool.true := by
            rcases ph' with _ | _ | _ | ph' <;> first | omega | rfl
          rw [hT]; simp only [true_iff]
          exact ⟨c.history.length, by simp, by simp [gridRelEmit]⟩
        · have heq : gridRelDone ph' (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) r' pid') = gridRelDone ph' (g r' pid') := by
            by_cases h : r' = r ∧ pid' = pid
            · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]
              have hne : ph' ≠ ph := fun heq => hq ⟨rfl, heq, rfl⟩
              rcases ph with _ | _ | _ | ph <;> rcases ph' with _ | _ | _ | ph' <;> first | omega | rfl
            · simp [ghostUpdate, if_neg h]
          rw [heq]; constructor
          · intro h; exact lift_exists_append ((inv.gridRelHist r' ph' pid' hph').mp h)
          · rintro ⟨i, _, hi⟩
            rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
            · exact (inv.gridRelHist r' ph' pid' hph').mpr ⟨i, hlt, hi'⟩
            · simp only [Occurrence.issued.injEq, gridRelEmit, Emission.mk.injEq, Event.access.injEq] at hEq
              obtain ⟨rfl, rfl, rfl⟩ := tsGridFlagCell_inj hEq.2.2.1.2.1.symm
              exact (hq ⟨rfl, rfl, rfl⟩).elim)
      (fun s d => by
        have heq : metaRelDone d (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) s 0) = metaRelDone d (g s 0) := by
          by_cases h : s = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.metaRelHist s d).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.metaRelHist s d).mpr ⟨i, hlt, hi'⟩
          · simp [metaRelEmit, tsGridFlagCell, tsMetaFlagCell] at hEq)
      (fun s tn => by
        have heq : relayRelDone tn (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) s 1) = relayRelDone tn (g s 1) := by
          by_cases h : s = r ∧ (1 : Fin 2) = pid
          · rcases h with ⟨rfl, h1⟩; subst h1; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.relayRelHist s tn).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.relayRelHist s tn).mpr ⟨i, hlt, hi'⟩
          · simp [relayRelEmit, tsGridFlagCell, tsRelayFlagCell] at hEq)
      (fun rl lr => by
        have heq : fwdRelDone lr (ghostUpdate g r pid (some (.gridWait ph, Bool.false)) rl 0) = fwdRelDone lr (g rl 0) := by
          by_cases h : rl = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.fwdRelHist rl lr).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.fwdRelHist rl lr).mpr ⟨i, hlt, hi'⟩
          · simp [fwdRelEmit, tsGridFlagCell, tsFwdFlagCell] at hEq)
      ⟨fun d s h => by
        by_cases he : s = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self]; rw [hgr] at h; rcases ph with _ | _ | _ | ph <;> first | omega | exact h
        · simpa [ghostUpdate, if_neg he] using h,
       fun tn s h => by
        by_cases he : s = r ∧ (1 : Fin 2) = pid
        · rcases he with ⟨rfl, h1⟩; subst h1; rw [ghostUpdate_self]; rw [hgr] at h; rcases ph with _ | _ | _ | ph <;> first | omega | exact h
        · simpa [ghostUpdate, if_neg he] using h,
       fun lr rl h => by
        by_cases he : rl = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self]; rw [hgr] at h; rcases ph with _ | _ | _ | ph <;> first | omega | exact h
        · simpa [ghostUpdate, if_neg he] using h,
       fun ph' r' pid' hph' h => by
        by_cases he : r' = r ∧ pid' = pid
        · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self]; rw [hgr] at h
          rcases ph with _ | _ | _ | ph <;> rcases ph' with _ | _ | _ | ph' <;> first | omega | exact h | rfl
        · simpa [ghostUpdate, if_neg he] using h,
       fun d s h => by
        by_cases he : s = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self]; rw [hgr] at h; rcases ph with _ | _ | _ | ph <;> first | omega | exact h
        · simpa [ghostUpdate, if_neg he] using h⟩
      ⟨fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun r' ph' pid' _ h => by
         obtain ⟨rfl, rfl, rfl⟩ := tsGridFlagCell_inj h.symm
         rw [ghostUpdate_self]; rcases ph' with _ | _ | _ | ph' <;> first | omega | rfl,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim⟩
      (.syncGrid r ph pid rfl (tsCta_rankOf r pid) rfl)
  · -- gridWait ph
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    have hph : ph < 3 := hval
    cases hfire with
    | wait _ _ _ _ _ _ hcnt hcmp =>
      have hflag := inv.memGridFlag r ph hph (peerPid pid)
      have hpeerRel : gridRelDone ph (g r (peerPid pid)) = Bool.true := by
        cases hgd : gridRelDone ph (g r (peerPid pid))
        · rw [hgd] at hflag; simp only [Bool.false_eq_true, ↓reduceIte] at hflag
          simp [Machine.count?, hflag] at hcnt
          subst hcnt; simp [Cmp.holds] at hcmp
        · rfl
      obtain ⟨iR, hiR, hR⟩ := (inv.gridRelHist r ph (peerPid pid) hph).mp hpeerRel
      let nextPC := afterGridWait normalCfg pid ph
      have hval' : ValidPC hasInputOff p init r pid nextPC := by
        rcases ph with _ | _ | _ | ph <;> try omega
        · fin_cases pid <;> simp [nextPC, afterGridWait, ValidPC]
        · simp [nextPC, afterGridWait, normalCfg, ValidPC]
        · fin_cases pid <;> simp [nextPC, afterGridWait, ValidPC]
      have hrem : pcRem hasInputOff p r pid (.gridWait ph) = pcRem hasInputOff p r pid nextPC + 2 := by
        rcases ph with _ | _ | _ | ph <;> try omega
        · fin_cases pid <;> simp [nextPC, afterGridWait, pcRem, tailFromGR1End, tailFromHop1] <;> omega
        · simp [nextPC, afterGridWait, normalCfg, pcRem]; omega
        · fin_cases pid <;> simp [nextPC, afterGridWait, pcRem]
      dsimp only; change InvAt hasInputOff p w init (ghostUpdate g r pid (some (nextPC, Bool.false))) { mem := c.mem, history := _, pending := c.pending, pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) } ∧ _
      refine mkFireNoMem inv hgr hval' hrem
        (fun _ _ _ ha => by simp [Event.accesses] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl)
        ⟨fun _ _ _ h => by simp [gridRelEmit] at h, fun _ _ h => by simp [metaRelEmit] at h,
         fun _ _ h => by simp [relayRelEmit] at h, fun _ _ h => by simp [fwdRelEmit] at h⟩
        (sameRel_of_entry g hgr
          (fun h0 _ => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | rfl)
          (fun h1 _ => by subst h1; rcases ph with _ | _ | _ | ph <;> first | omega | rfl)
          (fun h0 _ => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | rfl)
          (fun ph' hph' => by rcases ph with _ | _ | _ | ph <;> rcases ph' with _ | _ | _ | ph' <;> fin_cases pid <;> first | omega | rfl)
          (fun h0 _ => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | rfl))
        (sameData_of_entry p g hgr
          (fun h0 _ h => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
          (fun h0 _ h => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
          (fun h0 _ h => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
          (fun h0 _ h => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
          (fun h0 _ h => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
          (fun h0 _ h => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
          (fun h1 _ _ h => by subst h1; rcases ph with _ | _ | _ | ph <;> first | omega | exact h | simp [nextPC, afterGridWait, hop1DescSplitDone] at h)
          (fun h1 _ _ h => by subst h1; rcases ph with _ | _ | _ | ph <;> first | omega | exact h | simp [nextPC, afterGridWait, hop1DescOffDone] at h)
          (fun h1 _ _ _ h => by subst h1; rcases ph with _ | _ | _ | ph <;> first | omega | exact h | simp [nextPC, afterGridWait, hop1ElemDone] at h)
          (fun h0 _ _ _ _ _ h => by subst h0; rcases ph with _ | _ | _ | ph <;> first | omega | exact h)
          (fun _ _ _ _ h => by rcases ph with _ | _ | _ | ph <;> fin_cases pid <;> first | omega | exact h))
        (fun r' ph' pid' hph' h => by
          by_cases hq : r' = r ∧ ph' = ph ∧ pid' = pid
          · rcases hq with ⟨rfl, rfl, rfl⟩
            exact ⟨iR, c.history.length, hiR, by simp,
              by rw [List.getElem?_append_left hiR]; exact hR, by simp [gridWaitEmit]⟩
          · have heq : gridWaitDone ph' (ghostUpdate g r pid (some (nextPC, Bool.false)) r' pid') = gridWaitDone ph' (g r' pid') := by
              by_cases he : r' = r ∧ pid' = pid
              · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]
                have hne : ph' ≠ ph := fun heq => hq ⟨rfl, heq, rfl⟩
                rcases ph with _ | _ | _ | ph <;> rcases ph' with _ | _ | _ | ph' <;> fin_cases pid' <;> first | omega | rfl
              · simp [ghostUpdate, if_neg he]
            rw [heq] at h; exact lift_pair_append (inv.gridWaitHist r' ph' pid' hph' h))
        (fun d s h => by
          have heq : metaWaitDone s (ghostUpdate g r pid (some (nextPC, Bool.false)) d 0) = metaWaitDone s (g d 0) := by
            by_cases he : d = r ∧ (0 : Fin 2) = pid
            · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.metaWaitHist d s h))
        (fun rl sn h => by
          have heq : relayWaitDone sn (ghostUpdate g r pid (some (nextPC, Bool.false)) rl 0) = relayWaitDone sn (g rl 0) := by
            by_cases he : rl = r ∧ (0 : Fin 2) = pid
            · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> first | omega | rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.relayWaitHist rl sn h))
        (fun d pid' h => by
          have heq : fwdWaitDone (ghostUpdate g r pid (some (nextPC, Bool.false)) d pid') = fwdWaitDone (g d pid') := by
            by_cases he : d = r ∧ pid' = pid
            · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> fin_cases pid' <;> first | omega | rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.fwdWaitHist d pid' h))
        (fun _ _ _ ha => by
          simp [Event.accesses] at ha; obtain ⟨rfl, rfl, rfl⟩ := ha
          exact .syncGrid r ph (peerPid pid) rfl (tsCta_rankOf r pid) rfl)

private theorem tsTouched_meta_comp {hasInputOff : Bool} {p : Params} {q : Addr}
    (h : ∃ d s, q = tsMetaFlagCell d s ∨ q = tsCompFlagCell d s) :
    TSTouched hasInputOff p q := by
  simp [TSTouched, h]

private theorem inv_step_fire_meta {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc : TSPC}
    (hgr : g r pid = some (pc, Bool.true))
    (hpc : (∃ d, pc = .exLoadSplit d) ∨ (∃ d sv, pc = .exLoadPerNodeOff d sv) ∨
           (∃ d sv pv, pc = .exStoreSplit d sv pv) ∨ (∃ d pv, pc = .exStoreOff d pv) ∨
           (∃ d, pc = .metaRel d) ∨ (∃ s, pc = .metaWait s) ∨
           (∃ s acc, pc = .outScanLoad s acc) ∨ (∃ s acc cnt, pc = .outScanStoreSplit s acc cnt) ∨
           (∃ s acc cnt, pc = .outScanStoreOff s acc cnt))
    {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff normalCfg p r pid pc = .emitGroup e [] k)
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hfire : Fire (tsLaunch hasInputOff p w) c.toMachine e mem' pend' v) :
    let nextPC := k [v]
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := mem'
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := pend'
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  have hvG := inv.valid r pid; rw [hgr] at hvG
  obtain ⟨hval, _⟩ := hvG
  rcases hpc with ⟨d, rfl⟩ | ⟨d, sv, rfl⟩ | ⟨d, sv, pv, rfl⟩ | ⟨d, pv, rfl⟩ |
                  ⟨d, rfl⟩ | ⟨s, rfl⟩ | ⟨s, acc, rfl⟩ | ⟨s, acc, cnt, rfl⟩ | ⟨s, acc, cnt, rfl⟩
  · -- exLoadSplit d
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hd⟩; cases hfire with | load _ _ _ =>
    have hvalEq : decodeNatRes [some (c.mem.cell (inSplitsCell r (fin4Of d)))] = p.count r (fin4Of d) := by
      rw [inv.memInSplits]; rfl
    exact mkFireLoad inv hgr ⟨rfl, hd, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.readOnly (Or.inl ⟨r, _, rfl⟩) rfl rfl)
  · -- exLoadPerNodeOff d sv
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hd, rfl⟩; cases hfire with | load _ _ _ =>
    have hpn : c.mem.cell (perNodeOffCell r (fin4Of d)) = .of .nat (p.perNodeOffset r (fin4Of d)) :=
      inv.memPerNode r (fin4Of d) (by rw [hgr]; rfl)
    have hvalEq : decodeNatRes [some (c.mem.cell (perNodeOffCell r (fin4Of d)))] = p.perNodeOffset r (fin4Of d) := by
      rw [hpn]; rfl
    obtain ⟨iR, hiR, hR⟩ := (inv.gridRelHist r 0 0 (by decide)).mp (by rw [hgr]; rfl)
    exact mkFireLoad inv hgr ⟨rfl, hd, rfl, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.perNodeR r (fin4Of d) 0 rfl rfl rfl rfl (Or.inl ⟨rfl, iR, hiR, by rw [List.getElem?_append_left hiR]; exact hR⟩))
  · -- exStoreSplit d sv pv
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hd, rfl, rfl⟩; cases hfire with | store _ _ _ _ =>
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.metaRelHist r (fin4Of d)).mpr h; rw [hgr] at this; simp [metaRelDone, ghostRank, pcRank] at this
    refine mkFirePlainStore inv hgr ⟨rfl, hd, rfl⟩ (by simp [pcRem]; omega) rfl
      (Or.inr (Or.inl ⟨fin4Of d, r, Or.inl rfl⟩)) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (fun r' d' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memPerNode r' d'; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun r' d' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d'; refine h.imp id fun h2 => ?_; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h2)
      (fun d' s h => by
        by_cases hq : exactRecvSplitsCell 0 d' s = exactRecvSplitsCell 0 (fin4Of d) r
        · obtain ⟨_, rfl, rfl⟩ := exactRecvSplitsCell_inj hq; rw [w.read_same]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memRecvSplits d' s
          by_cases hs : s = r
          · subst hs; rw [hgr]; simp only [exSplitDone, decide_eq_true_eq]
            simp only [ghostUpdate_self, exSplitDone, decide_eq_true_eq] at h
            have hne : d'.val ≠ d := fun heq => hq (by congr 1; exact Fin.ext (by rw [heq, fin4Of_val_lt hd]))
            omega
          · simpa [ghostUpdate, hs] using h)
      (fun d' s h => by
        rw [w.read_other _ _ _ _ (exactRecvSplitsCell_ne_exactRecvOffsetsCell 0 0 (fin4Of d) r d' s).symm]
        apply inv.memRecvOff d' s
        by_cases hs : s = r
        · subst hs; rw [hgr]; simpa [ghostUpdate_self, exOffDone] using h
        · simpa [ghostUpdate, hs] using h)
      (fun d' s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutSplits d' s; by_cases hr : d' = r
        · subst hr; simp [outSplitDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun d' s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutOff d' s; by_cases hr : d' = r
        · subst hr; simp [outOffDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelaySplits rl sn lr h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayOff rl sn lr h)
      (fun s d' k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayData s d' k hk h)
      (fun s d' k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memFwdData s d' k hk; by_cases hr : relayOf s (nodeOf d') = r
        · rw [hr] at h; simp [hop2ElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun s d' k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d' k hk; by_cases hp : d' = r ∧ localRankOf s = 0
        · rw [hp.1, hp.2] at h; simp [pullElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hp] using h)
      (.recvSplitW (fin4Of d) r rfl rfl rfl rfl fun j hj => by rw [List.getElem?_append_left hj]; exact hnoRel j hj)
  · -- exStoreOff d pv
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hd, rfl⟩; cases hfire with | store _ _ _ _ =>
    let nextPC : TSPC := if d + 1 < 4 then .exLoadSplit (d + 1) else .metaRel 0
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; split_ifs with h1 <;> exact ⟨rfl, by omega⟩
    have hrem : pcRem hasInputOff p r 0 (.exStoreOff d (p.perNodeOffset r (fin4Of d))) =
        pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : d + 1 < 4
      · simp [h1, pcRem]; omega
      · have : d = 3 := by omega
        subst this; simp [pcRem]; omega
    refine mkFirePlainStore inv hgr hval' hrem rfl
      (Or.inr (Or.inl ⟨fin4Of d, r, Or.inr rfl⟩)) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> simp [metaRelDone, ghostRank, pcRank])
        (fun h => by cases h)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> rfl))
      (fun r' d' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memPerNode r' d'; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun r' d' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d'; refine h.imp id fun h2 => ?_; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h2)
      (fun d' s h => by
        rw [w.read_other _ _ _ _ (exactRecvSplitsCell_ne_exactRecvOffsetsCell 0 0 d' s (fin4Of d) r)]
        apply inv.memRecvSplits d' s
        by_cases hs : s = r
        · subst hs; rw [hgr]; simp only [exSplitDone, decide_eq_true_eq]
          simp only [ghostUpdate_self] at h
          split_ifs at h with h1
          · simp only [exSplitDone, decide_eq_true_eq] at h; omega
          · have := d'.isLt; omega
        · simpa [ghostUpdate, hs] using h)
      (fun d' s h => by
        by_cases hq : exactRecvOffsetsCell 0 d' s = exactRecvOffsetsCell 0 (fin4Of d) r
        · obtain ⟨_, rfl, rfl⟩ := exactRecvOffsetsCell_inj hq; rw [w.read_same]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memRecvOff d' s
          by_cases hs : s = r
          · subst hs; rw [hgr]; simp only [exOffDone, decide_eq_true_eq]
            simp only [ghostUpdate_self] at h
            have hne : d'.val ≠ d := fun heq => hq (by congr 1; exact Fin.ext (by rw [heq, fin4Of_val_lt hd]))
            split_ifs at h with h1
            · simp only [exOffDone, decide_eq_true_eq] at h; omega
            · have := d'.isLt; omega
          · simpa [ghostUpdate, hs] using h)
      (fun d' s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutSplits d' s; by_cases hr : d' = r
        · subst hr; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [outSplitDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun d' s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutOff d' s; by_cases hr : d' = r
        · subst hr; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [outOffDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelaySplits rl sn lr h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayOff rl sn lr h)
      (fun s d' k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayData s d' k hk h)
      (fun s d' k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memFwdData s d' k hk; by_cases hr : relayOf s (nodeOf d') = r
        · rw [hr] at h; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [hop2ElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun s d' k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d' k hk; by_cases hp : d' = r ∧ localRankOf s = 0
        · rw [hp.1, hp.2] at h; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hp] using h)
      (.recvOffW (fin4Of d) r rfl rfl rfl rfl)
  · -- metaRel d
    simp only [tsStepNext, normalCfg, ↓reduceIte, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hd⟩; cases hfire with | store _ _ _ _ =>
    let nextPC : TSPC := if d + 1 < 4 then .metaRel (d + 1) else .metaWait 0
    have hnotRel0 : metaRelDone (fin4Of d) (g r 0) = Bool.false := by
      rw [hgr]; simp [metaRelDone, fin4Of_val_lt hd]
    have hnoPrior : ∀ (i : Nat) (occ : Occurrence) (ak : AccessKind) (m : Mode), c.history[i]? = some occ → occ.access (tsMetaFlagCell (fin4Of d) r) ak m → ak.writes = Bool.true → False := by
      intro i occ ak m hi hacc hw
      have hrel := (inv.flagWriteImpliesRel i occ _ ak m hi hacc hw).1 (fin4Of d) r rfl
      rw [hnotRel0] at hrel; cases hrel
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; split_ifs with h1 <;> exact ⟨rfl, by omega⟩
    have hrem : pcRem hasInputOff p r 0 (.metaRel d) = pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : d + 1 < 4
      · simp [h1, pcRem]; omega
      · have : d = 3 := by omega
        subst this; simp [pcRem]; omega
    refine mkFireFlagRel inv hgr hval' hrem rfl
      (tsTouched_meta_comp ⟨fin4Of d, r, Or.inl rfl⟩) hnoPrior
      (sameData_of_entry p g hgr
        (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
        (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
        (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
        (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
        (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [outSplitDone, ghostRank, pcRank] at h)
        (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [outOffDone, ghostRank, pcRank] at h)
        (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun _ _ _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [hop2ElemDone, ghostRank, pcRank] at h)
        (fun _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> simp [metaWaitDone, ghostRank, pcRank])
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> rfl))
      (fun d' s => by
        by_cases hq : tsMetaFlagCell d' s = tsMetaFlagCell (fin4Of d) r
        · obtain ⟨rfl, rfl⟩ := tsMetaFlagCell_inj hq
          rw [w.read_same, ghostUpdate_self]
          have hT : metaRelDone (fin4Of d) (some (nextPC, Bool.false)) = Bool.true := by
            dsimp only [nextPC]; split_ifs <;> simp [metaRelDone, ghostRank, pcRank, fin4Of_val_lt hd]
          rw [hT]; rfl
        · rw [w.read_other _ _ _ _ hq]
          have heq : metaRelDone d' (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = metaRelDone d' (g s 0) := by
            by_cases hs : s = r
            · subst hs; rw [ghostUpdate_self, hgr]
              have hne : d'.val ≠ d := fun heq => hq (by congr 1; exact Fin.ext (by rw [heq, fin4Of_val_lt hd]))
              dsimp only [nextPC]; split_ifs with h1
              · simp only [metaRelDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp only [metaRelDone, ghostRank, pcRank]; have := d'.isLt
                exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
            · simp [ghostUpdate, hs]
          rw [heq]; exact inv.memMetaFlag d' s)
      (fun rl sn => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate]; exact inv.memRelayFlag rl sn)
      (fun d' lr => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : fwdRelDone (localRankOf d') (ghostUpdate g r 0 (some (nextPC, Bool.false)) (rankOf (nodeOf d') lr) 0) =
                   fwdRelDone (localRankOf d') (g (rankOf (nodeOf d') lr) 0) := by
          by_cases hr : rankOf (nodeOf d') lr = r
          · rw [hr, ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hr]
        rw [heq]; exact inv.memFwdFlag d' lr)
      (fun r' ph hph pid' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : gridRelDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridRelDone ph (g r' pid') := by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; exact inv.memGridFlag r' ph hph pid')
      (fun d' s => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : compRelDone d' (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = compRelDone d' (g s 0) := by
          by_cases hs : s = r
          · subst hs; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hs]
        rw [heq]; exact inv.memCompFlag d' s)
      (fun r' ph pid' hph => by
        have heq : gridRelDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridRelDone ph (g r' pid') := by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.gridRelHist r' ph pid' hph).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.gridRelHist r' ph pid' hph).mpr ⟨i, hlt, hi'⟩
          · simp [gridRelEmit, tsMetaFlagCell, tsGridFlagCell] at hEq)
      (fun s d' => by
        by_cases hq : s = r ∧ d' = fin4Of d
        · rcases hq with ⟨rfl, rfl⟩
          rw [ghostUpdate_self]
          have hT : metaRelDone (fin4Of d) (some (nextPC, Bool.false)) = Bool.true := by
            dsimp only [nextPC]; split_ifs <;> simp [metaRelDone, ghostRank, pcRank, fin4Of_val_lt hd]
          rw [hT]; simp only [true_iff]
          exact ⟨c.history.length, by simp, by simp [metaRelEmit]⟩
        · have heq : metaRelDone d' (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = metaRelDone d' (g s 0) := by
            by_cases hs : s = r
            · subst hs; rw [ghostUpdate_self, hgr]
              have hne : d'.val ≠ d := fun heq => hq ⟨rfl, Fin.ext (by rw [heq, fin4Of_val_lt hd])⟩
              dsimp only [nextPC]; split_ifs with h1
              · simp only [metaRelDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp only [metaRelDone, ghostRank, pcRank]; have := d'.isLt
                exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
            · simp [ghostUpdate, hs]
          rw [heq]; constructor
          · intro h; exact lift_exists_append ((inv.metaRelHist s d').mp h)
          · rintro ⟨i, _, hi⟩
            rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
            · exact (inv.metaRelHist s d').mpr ⟨i, hlt, hi'⟩
            · simp only [Occurrence.issued.injEq, metaRelEmit, Emission.mk.injEq, Event.access.injEq] at hEq
              obtain ⟨rfl, rfl⟩ := tsMetaFlagCell_inj hEq.2.2.1.2.1.symm
              exact (hq ⟨rfl, rfl⟩).elim)
      (fun s tn => by
        simp only [ghostUpdate_ne g _ (Or.inr (show (1 : Fin 2) ≠ 0 by decide))]
        constructor
        · intro h; exact lift_exists_append ((inv.relayRelHist s tn).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.relayRelHist s tn).mpr ⟨i, hlt, hi'⟩
          · simp [relayRelEmit, tsMetaFlagCell, tsRelayFlagCell] at hEq)
      (fun rl lr => by
        have heq : fwdRelDone lr (ghostUpdate g r 0 (some (nextPC, Bool.false)) rl 0) = fwdRelDone lr (g rl 0) := by
          by_cases hr : rl = r
          · subst hr; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hr]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.fwdRelHist rl lr).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.fwdRelHist rl lr).mpr ⟨i, hlt, hi'⟩
          · simp [fwdRelEmit, tsMetaFlagCell, tsFwdFlagCell] at hEq)
      ⟨fun d' s h => by
        by_cases hs : s = r
        · subst hs; rw [ghostUpdate_self]; rw [hgr] at h; simp only [metaRelDone, decide_eq_true_eq] at h
          dsimp only [nextPC]; split_ifs <;> simp only [metaRelDone, ghostRank, pcRank, decide_eq_true_eq] <;> omega
        · simpa [ghostUpdate, hs] using h,
       fun tn s h => by simpa [ghostUpdate] using h,
       fun lr rl h => by
        by_cases hr : rl = r
        · subst hr; rw [ghostUpdate_self]; rw [hgr] at h; simp [fwdRelDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h,
       fun ph r' pid' hph h => by
        by_cases he : r' = r ∧ pid' = 0
        · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self]; rw [hgr] at h
          dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> exact h
        · simpa [ghostUpdate, if_neg he] using h,
       fun d' s h => by
        by_cases hs : s = r
        · subst hs; rw [ghostUpdate_self]; rw [hgr] at h; simp [compRelDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hs] using h⟩
      ⟨fun d' s h => by
        obtain ⟨rfl, rfl⟩ := tsMetaFlagCell_inj h.symm
        rw [ghostUpdate_self]; dsimp only [nextPC]; split_ifs <;> simp [metaRelDone, ghostRank, pcRank, fin4Of_val_lt hd],
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim⟩
      (.syncSys (Or.inl ⟨fin4Of d, r, Or.inl rfl⟩) rfl)
  · -- metaWait s
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hs⟩
    cases hfire with
    | wait _ _ _ _ _ _ hcnt hcmp =>
      have hflag := inv.memMetaFlag r (fin4Of s)
      have hrel : metaRelDone r (g (fin4Of s) 0) = Bool.true := by
        cases hm : metaRelDone r (g (fin4Of s) 0)
        · rw [hm] at hflag; simp only [Bool.false_eq_true, ↓reduceIte] at hflag
          simp [Machine.count?, hflag] at hcnt
          subst hcnt; simp [Cmp.holds] at hcmp
        · rfl
      obtain ⟨iR, hiR, hR⟩ := (inv.metaRelHist (fin4Of s) r).mp hrel
      let nextPC : TSPC := if s + 1 < 4 then .metaWait (s + 1) else .outScanLoad 0 0
      have hval' : ValidPC hasInputOff p init r 0 nextPC := by
        dsimp only [nextPC]; split_ifs with h1
        · exact ⟨rfl, h1⟩
        · exact ⟨rfl, by decide, by simp [Params.recvOffset, fin4Of, prefixSum]⟩
      have hrem : pcRem hasInputOff p r 0 (.metaWait s) = pcRem hasInputOff p r 0 nextPC + 2 := by
        dsimp only [nextPC]; by_cases h1 : s + 1 < 4
        · simp [h1, pcRem]; omega
        · have : s = 3 := by omega
          subst this; simp [pcRem]; omega
      refine mkFireNoMem inv hgr hval' hrem
        (fun _ _ _ ha => by simp [Event.accesses] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl)
        ⟨fun _ _ _ h => by simp [gridRelEmit] at h, fun _ _ h => by simp [metaRelEmit] at h,
         fun _ _ h => by simp [relayRelEmit] at h, fun _ _ h => by simp [fwdRelEmit] at h⟩
        (sameRel_of_entry g hgr
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl) (fun h => by cases h)
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
          (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl))
        (sameData_of_entry p g hgr
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [outSplitDone, ghostRank, pcRank] at h)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [outOffDone, ghostRank, pcRank] at h)
          (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
          (fun _ _ _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [hop2ElemDone, ghostRank, pcRank] at h)
          (fun _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h))
        (fun r' ph pid' hph h => by
          have heq : gridWaitDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridWaitDone ph (g r' pid') := by
            by_cases he : r' = r ∧ pid' = 0
            · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.gridWaitHist r' ph pid' hph h))
        (fun d s' h => by
          by_cases hq : d = r ∧ s' = fin4Of s
          · rcases hq with ⟨rfl, rfl⟩
            exact ⟨iR, c.history.length, hiR, by simp,
              by rw [List.getElem?_append_left hiR]; exact hR, by simp [metaWaitEmit]⟩
          · have heq : metaWaitDone s' (ghostUpdate g r 0 (some (nextPC, Bool.false)) d 0) = metaWaitDone s' (g d 0) := by
              by_cases hd : d = r
              · subst hd; rw [ghostUpdate_self, hgr]
                have hne : s'.val ≠ s := fun heq => hq ⟨rfl, Fin.ext (by rw [heq, fin4Of_val_lt hs])⟩
                dsimp only [nextPC]; split_ifs with h1
                · simp only [metaWaitDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
                · simp only [metaWaitDone, ghostRank, pcRank]; have := s'.isLt
                  exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp [ghostUpdate, hd]
            rw [heq] at h; exact lift_pair_append (inv.metaWaitHist d s' h))
        (fun rl sn h => by
          have heq : relayWaitDone sn (ghostUpdate g r 0 (some (nextPC, Bool.false)) rl 0) = relayWaitDone sn (g rl 0) := by
            by_cases hr : rl = r
            · subst hr; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
            · simp [ghostUpdate, hr]
          rw [heq] at h; exact lift_pair_append (inv.relayWaitHist rl sn h))
        (fun d pid' h => by
          have heq : fwdWaitDone (ghostUpdate g r 0 (some (nextPC, Bool.false)) d pid') = fwdWaitDone (g d pid') := by
            by_cases he : d = r ∧ pid' = 0
            · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.fwdWaitHist d pid' h))
        (fun _ _ _ ha => by
          simp [Event.accesses] at ha; obtain ⟨rfl, rfl, rfl⟩ := ha
          exact .syncSys (Or.inl ⟨r, fin4Of s, Or.inl rfl⟩) rfl)
  · -- outScanLoad s acc
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hs, rfl⟩; cases hfire with | load _ _ _ =>
    obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.metaWaitHist r (fin4Of s) (by rw [hgr]; rfl)
    have hmetaRel : metaRelDone r (g (fin4Of s) 0) = Bool.true :=
      (inv.metaRelHist (fin4Of s) r).mpr ⟨iR, by omega, hR⟩
    have hexS : exSplitDone r (g (fin4Of s) 0) = Bool.true := by
      cases hg' : g (fin4Of s) 0 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩
        rw [hg'] at hmetaRel
        cases pc' <;> simp [metaRelDone, ghostRank, pcRank] at hmetaRel <;>
          simp [exSplitDone, ghostRank, pcRank] <;> omega
    have hvalEq : decodeNatRes [some (c.mem.cell (exactRecvSplitsCell 0 r (fin4Of s)))] = p.count (fin4Of s) r := by
      rw [inv.memRecvSplits r (fin4Of s) hexS]; rfl
    exact mkFireLoad inv hgr ⟨rfl, hs, rfl, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.recvSplitR r (fin4Of s) rfl rfl rfl rfl iR iW hRW hWlen
        (by rw [List.getElem?_append_left (by omega)]; exact hR)
        (by rw [List.getElem?_append_left hWlen]; exact hW))
  · -- outScanStoreSplit s acc cnt
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hs, rfl, rfl⟩; cases hfire with | store _ _ _ _ =>
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.gridRelHist r 1 0 (by decide)).mpr h; rw [hgr] at this; simp [gridRelDone, ghostRank, pcRank] at this
    refine mkFirePlainStore inv hgr ⟨rfl, hs, rfl, rfl⟩ (by simp [pcRem]; omega) rfl
      (Or.inl ⟨r, fin4Of s, Or.inr (Or.inr (Or.inl rfl))⟩) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memPerNode r' d; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d; refine h.imp id fun h2 => ?_; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h2)
      (fun d s' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvSplits d s'; by_cases hr : s' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun d s' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvOff d s'; by_cases hr : s' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun d s' h => by
        by_cases hq : outSplitsCell d s' = outSplitsCell r (fin4Of s)
        · obtain ⟨rfl, rfl⟩ := outSplitsCell_inj' hq; rw [w.read_same]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memOutSplits d s'
          by_cases hd : d = r
          · subst hd; rw [hgr]; simp only [outSplitDone, decide_eq_true_eq]
            simp only [ghostUpdate_self, outSplitDone, decide_eq_true_eq] at h
            have hne : s'.val ≠ s := fun heq => hq (by congr 1; exact Fin.ext (by rw [heq, fin4Of_val_lt hs]))
            omega
          · simpa [ghostUpdate, hd] using h)
      (fun d s' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutOff d s'
        by_cases hd : d = r
        · subst hd; rw [hgr]; simpa [ghostUpdate_self, outOffDone] using h
        · simpa [ghostUpdate, hd] using h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelaySplits rl sn lr h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayOff rl sn lr h)
      (fun s' d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayData s' d k hk h)
      (fun s' d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memFwdData s' d k hk; by_cases hr : relayOf s' (nodeOf d) = r
        · rw [hr] at h; simp [hop2ElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun s' d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s' d k hk; by_cases hp : d = r ∧ localRankOf s' = 0
        · rw [hp.1, hp.2] at h; simp [pullElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hp] using h)
      (.outMetaW r (fin4Of s) (Or.inl rfl) rfl rfl rfl fun j hj => by rw [List.getElem?_append_left hj]; exact hnoRel j hj)
  · -- outScanStoreOff s acc cnt
    simp only [tsStepNext, normalCfg, ↓reduceIte, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hs, rfl, rfl⟩; cases hfire with | store _ _ _ _ =>
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.gridRelHist r 1 0 (by decide)).mpr h; rw [hgr] at this; simp [gridRelDone, ghostRank, pcRank] at this
    let nextPC : TSPC := if s + 1 < 4 then .outScanLoad (s + 1) (p.recvOffset r (fin4Of s) + p.count (fin4Of s) r) else .relayWait 0
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; by_cases h1 : s + 1 < 4
      · rw [if_pos h1]; exact ⟨rfl, h1, (recvOffset_succ p r (by omega)).symm⟩
      · simp [h1, ValidPC]
    have hrem : pcRem hasInputOff p r 0 (.outScanStoreOff s (p.recvOffset r (fin4Of s)) (p.count (fin4Of s) r)) =
        pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : s + 1 < 4
      · simp [h1, pcRem]; omega
      · have : s = 3 := by omega
        subst this; simp [pcRem]; omega
    refine mkFirePlainStore inv hgr hval' hrem rfl
      (Or.inl ⟨r, fin4Of s, Or.inr (Or.inr (Or.inr rfl))⟩) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl) (fun h => by cases h)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> simp [relayWaitDone, ghostRank, pcRank])
        (by dsimp only [nextPC]; split_ifs <;> rfl))
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memPerNode r' d; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d; refine h.imp id fun h2 => ?_; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h2)
      (fun d s' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvSplits d s'; by_cases hr : s' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun d s' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvOff d s'; by_cases hr : s' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun d s' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutSplits d s'
        by_cases hd : d = r
        · subst hd; rw [hgr]; simp only [outSplitDone, decide_eq_true_eq]
          simp only [ghostUpdate_self] at h
          split_ifs at h with h1
          · simp only [outSplitDone, decide_eq_true_eq] at h; omega
          · have := s'.isLt; omega
        · simpa [ghostUpdate, hd] using h)
      (fun d s' h => by
        by_cases hq : outOffCell d s' = outOffCell r (fin4Of s)
        · obtain ⟨rfl, rfl⟩ := outOffCell_inj' hq; rw [w.read_same]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memOutOff d s'
          by_cases hd : d = r
          · subst hd; rw [hgr]; simp only [outOffDone, decide_eq_true_eq]
            simp only [ghostUpdate_self] at h
            have hne : s'.val ≠ s := fun heq => hq (by congr 1; exact Fin.ext (by rw [heq, fin4Of_val_lt hs]))
            split_ifs at h with h1
            · simp only [outOffDone, decide_eq_true_eq] at h; omega
            · have := s'.isLt; omega
          · simpa [ghostUpdate, hd] using h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelaySplits rl sn lr h)
      (fun rl sn lr h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayOff rl sn lr h)
      (fun s' d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayData s' d k hk h)
      (fun s' d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memFwdData s' d k hk; by_cases hr : relayOf s' (nodeOf d) = r
        · rw [hr] at h; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [hop2ElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hr] using h)
      (fun s' d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s' d k hk; by_cases hp : d = r ∧ localRankOf s' = 0
        · rw [hp.1, hp.2] at h; simp only [ghostUpdate_self] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hp] using h)
      (.outMetaW r (fin4Of s) (Or.inr rfl) rfl rfl rfl fun j hj => by rw [List.getElem?_append_left hj]; exact hnoRel j hj)

private theorem inv_step_fire_hop1 {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (hfits : p.FitsRelay) (hH : 0 < p.H)
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc : TSPC}
    (hgr : g r pid = some (pc, Bool.true))
    (hpc : (∃ tn lr, pc = .hop1LoadSplit tn lr) ∨ (∃ tn lr cnt, pc = .hop1LoadInOff tn lr cnt) ∨
           (∃ tn lr cnt inOff, pc = .hop1LoadPerNodeOff tn lr cnt inOff) ∨
           (∃ tn lr cnt inOff pnOff, pc = .hop1StoreRelaySplit tn lr cnt inOff pnOff) ∨
           (∃ tn lr cnt inOff pnOff, pc = .hop1StoreRelayOff tn lr cnt inOff pnOff) ∨
           (∃ tn lr cnt inOff pnOff i, pc = .hop1ElemLoad tn lr cnt inOff pnOff i) ∨
           (∃ tn lr cnt inOff pnOff i val, pc = .hop1ElemStore tn lr cnt inOff pnOff i val) ∨
           (∃ tn, pc = .relayRel tn))
    {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff normalCfg p r pid pc = .emitGroup e [] k)
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hfire : Fire (tsLaunch hasInputOff p w) c.toMachine e mem' pend' v) :
    let nextPC := k [v]
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := mem'
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := pend'
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  have hvG := inv.valid r pid; rw [hgr] at hvG
  obtain ⟨hval, _⟩ := hvG
  rcases hpc with ⟨tn, lr, rfl⟩ | ⟨tn, lr, cnt, rfl⟩ | ⟨tn, lr, cnt, inOff, rfl⟩ |
                  ⟨tn, lr, cnt, inOff, pnOff, rfl⟩ | ⟨tn, lr, cnt, inOff, pnOff, rfl⟩ |
                  ⟨tn, lr, cnt, inOff, pnOff, i, rfl⟩ | ⟨tn, lr, cnt, inOff, pnOff, i, val, rfl⟩ | ⟨tn, rfl⟩
  · -- hop1LoadSplit tn lr
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn, hlr⟩; cases hfire with | load _ _ _ =>
    have hvalEq : decodeNatRes [some (c.mem.cell (inSplitsCell r (rankOf (fin2Of tn) (fin2Of lr))))] =
        p.count r (rankOf (fin2Of tn) (fin2Of lr)) := by rw [inv.memInSplits]; rfl
    have hrem : pcRem hasInputOff p r 1 (.hop1LoadSplit tn lr) =
        pcRem hasInputOff p r 1 (.hop1LoadInOff tn lr (p.count r (rankOf (fin2Of tn) (fin2Of lr)))) + 2 := by
      have : lr = 0 ∨ lr = 1 := by omega
      rcases this with rfl | rfl <;> simp [pcRem, hop1NodeCost, hop1SplitCost] <;> omega
    exact mkFireLoad inv hgr ⟨rfl, htn, hlr, hvalEq⟩ (by dsimp only; rw [hvalEq]; exact hrem)
      (sameRel_of_entry g hgr (fun h => by cases h) (fun _ _ => rfl) (fun h => by cases h) (fun ph _ => by cases ph <;> rfl) (fun h => by cases h))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun h => by cases h) (fun h => by cases h) rfl)
      (sameData_of_entry p g hgr (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun _ _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ _ h => h) (fun h => by cases h) (fun _ _ _ _ h => h))
      (.readOnly (Or.inl ⟨r, _, rfl⟩) rfl rfl)
  · -- hop1LoadInOff tn lr cnt
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn, hlr, rfl⟩; cases hfire with | load _ _ _ =>
    obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.gridWaitHist r 0 1 (by decide) (by rw [hgr]; rfl)
    have hmetaGR1 : gridRelDone 0 (g r 0) = Bool.true :=
      (inv.gridRelHist r 0 0 (by decide)).mpr ⟨iR, by omega, hR⟩
    have hinDone : inOffDone (rankOf (fin2Of tn) (fin2Of lr)) (g r 0) = Bool.true := by
      cases hg' : g r 0 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩; rw [hg'] at hmetaGR1
        cases pc' <;> simp [gridRelDone, ghostRank, pcRank] at hmetaGR1 <;>
          simp [inOffDone, ghostRank, pcRank] <;> omega
    have hvalEq : decodeNatRes [some (c.mem.cell (inOffCell r (rankOf (fin2Of tn) (fin2Of lr))))] =
        p.sendOffset r (rankOf (fin2Of tn) (fin2Of lr)) := by
      rw [inv.memInOff r _ (Or.inr hinDone)]; rfl
    exact mkFireLoad inv hgr ⟨rfl, htn, hlr, rfl, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun h => by cases h) (fun _ _ => rfl) (fun h => by cases h) (fun ph _ => by cases ph <;> rfl) (fun h => by cases h))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun h => by cases h) (fun h => by cases h) rfl)
      (sameData_of_entry p g hgr (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun _ _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ _ h => h) (fun h => by cases h) (fun _ _ _ _ h => h))
      (by
        cases hio : hasInputOff
        · exact .inOffR r (rankOf (fin2Of tn) (fin2Of lr)) rfl rfl rfl rfl rfl iR iW hRW hWlen
            (by rw [List.getElem?_append_left (by omega)]; exact hR)
            (by rw [List.getElem?_append_left hWlen]; exact hW)
        · exact .readOnly (Or.inr (Or.inr ⟨rfl, r, _, rfl⟩)) rfl rfl)
  · -- hop1LoadPerNodeOff tn lr cnt inOff
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn, hlr, rfl, rfl⟩; cases hfire with | load _ _ _ =>
    obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.gridWaitHist r 0 1 (by decide) (by rw [hgr]; rfl)
    have hmetaGR1 : gridRelDone 0 (g r 0) = Bool.true :=
      (inv.gridRelHist r 0 0 (by decide)).mpr ⟨iR, by omega, hR⟩
    have hpnDone : perNodeDone (rankOf (fin2Of tn) (fin2Of lr)) (g r 0) = Bool.true := by
      cases hg' : g r 0 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩; rw [hg'] at hmetaGR1
        cases pc' <;> simp [gridRelDone, ghostRank, pcRank] at hmetaGR1 <;> rfl
    have hvalEq : decodeNatRes [some (c.mem.cell (perNodeOffCell r (rankOf (fin2Of tn) (fin2Of lr))))] =
        p.perNodeOffset r (rankOf (fin2Of tn) (fin2Of lr)) := by
      rw [inv.memPerNode r _ hpnDone]; rfl
    exact mkFireLoad inv hgr ⟨rfl, htn, hlr, rfl, rfl, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun h => by cases h) (fun _ _ => rfl) (fun h => by cases h) (fun ph _ => by cases ph <;> rfl) (fun h => by cases h))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun h => by cases h) (fun h => by cases h) rfl)
      (sameData_of_entry p g hgr (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun _ _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ _ h => h) (fun h => by cases h) (fun _ _ _ _ h => h))
      (.perNodeR r (rankOf (fin2Of tn) (fin2Of lr)) 1 rfl rfl rfl rfl
        (Or.inr ⟨rfl, iR, iW, hRW, hWlen,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left hWlen]; exact hW⟩))
  · -- hop1StoreRelaySplit tn lr cnt inOff pnOff
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn, hlr, rfl, rfl, rfl⟩; cases hfire with | store _ _ _ _ =>
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.relayRelHist r (fin2Of tn)).mpr h; rw [hgr] at this; simp [relayRelDone, fin2Of_val_lt htn] at this
    refine mkFirePlainStore inv hgr ⟨rfl, htn, hlr, rfl, rfl, rfl⟩ (by simp [pcRem]; omega) rfl
      (Or.inr (Or.inr (Or.inl ⟨relayOf r (fin2Of tn), nodeOf r, fin2Of lr, Or.inl rfl⟩))) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr (fun h => by cases h) (fun _ _ => rfl) (fun h => by cases h) (fun ph _ => by cases ph <;> rfl) (fun h => by cases h))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun h => by cases h) (fun h => by cases h) rfl)
      (fun r' d h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memPerNode r' d h)
      (fun r' d h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d; exact h.imp id fun h2 => by simpa [ghostUpdate] using h2)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRecvSplits d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRecvOff d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memOutSplits d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memOutOff d s h)
      (fun rl sn lr' h => by
        by_cases hq : tsRelaySplitsCell rl sn lr' = tsRelaySplitsCell (relayOf r (fin2Of tn)) (nodeOf r) (fin2Of lr)
        · obtain ⟨rfl, rfl, rfl⟩ := tsRelaySplitsCell_inj hq
          rw [w.read_same]; simp [relayOf]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memRelaySplits rl sn lr'
          by_cases hs : rankOf sn (localRankOf rl) = r
          · rw [hs, ghostUpdate_self] at h; rw [hs, hgr]
            simp only [hop1DescSplitDone, decide_eq_true_eq] at h ⊢
            rcases h with hlt | ⟨heq, hle⟩
            · exact Or.inl hlt
            · refine Or.inr ⟨heq, ?_⟩
              have hne : lr'.val ≠ lr := fun hlrEq => hq (by
                have htnEq : nodeOf rl = fin2Of tn := Fin.ext (by rw [heq, fin2Of_val_lt htn])
                have hsnEq : sn = nodeOf r := by rw [← hs, nodeOf_rankOf]
                have hlrEq' : lr' = fin2Of lr := Fin.ext (by rw [hlrEq, fin2Of_val_lt hlr])
                have hrlEq : rl = relayOf r (fin2Of tn) := by
                  have hlr2 : localRankOf rl = localRankOf r := by rw [← hs, localRankOf_rankOf]
                  rw [← rankOf_node_local rl, htnEq, hlr2]; rfl
                rw [hrlEq, hsnEq, hlrEq'])
              omega
          · simpa [ghostUpdate, hs] using h)
      (fun rl sn lr' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelayOff rl sn lr'
        by_cases hs : rankOf sn (localRankOf rl) = r
        · rw [hs, ghostUpdate_self] at h; rw [hs, hgr]; exact h
        · simpa [ghostUpdate, hs] using h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelayData s d k hk
        by_cases hs : s = r
        · subst hs; rw [hgr]; simpa [ghostUpdate_self] using h
        · simpa [ghostUpdate, hs] using h)
      (fun s d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memFwdData s d k hk h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d k hk
        by_cases hp : d = r ∧ localRankOf s = 1
        · rw [hp.1, hp.2] at h; simp [pullElemDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hp] using h)
      (.relayDescW (relayOf r (fin2Of tn)) (nodeOf r) (fin2Of lr) (Or.inl rfl)
        (by simp [Occurrence.program?, relayOf, rankOf_node_local]) rfl rfl fun j hj => by
          rw [List.getElem?_append_left hj]; simpa [relayOf, rankOf_node_local] using hnoRel j hj)
  · -- hop1StoreRelayOff tn lr cnt inOff pnOff
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn, hlr, rfl, rfl, rfl⟩; cases hfire with | store _ _ _ _ =>
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.relayRelHist r (fin2Of tn)).mpr h; rw [hgr] at this; simp [relayRelDone, fin2Of_val_lt htn] at this
    let cnt := p.count r (rankOf (fin2Of tn) (fin2Of lr))
    let nextPC : TSPC := if 0 < cnt * p.H
      then .hop1ElemLoad tn lr cnt (p.sendOffset r (rankOf (fin2Of tn) (fin2Of lr))) (p.perNodeOffset r (rankOf (fin2Of tn) (fin2Of lr))) 0
      else afterHop1Split tn lr
    have hval' : ValidPC hasInputOff p init r 1 nextPC := by
      dsimp only [nextPC]; split_ifs with hpos
      · exact ⟨rfl, htn, hlr, rfl, rfl, rfl, hpos⟩
      · unfold afterHop1Split; split_ifs with h1 <;> exact ⟨rfl, by omega⟩
    have hrem : pcRem hasInputOff p r 1 (.hop1StoreRelayOff tn lr cnt (p.sendOffset r (rankOf (fin2Of tn) (fin2Of lr))) (p.perNodeOffset r (rankOf (fin2Of tn) (fin2Of lr)))) =
        pcRem hasInputOff p r 1 nextPC + 2 := by
      dsimp only [nextPC]; by_cases hpos : 0 < cnt * p.H
      · simp only [hpos, ↓reduceIte, pcRem]; omega
      · have h0 : cnt * p.H = 0 := by omega
        simp only [h0]
        unfold afterHop1Split; by_cases h1 : lr + 1 < 2
        · have : lr = 0 := by omega
          subst this; simp [pcRem, hop1NodeCost]; omega
        · have : lr = 1 := by omega
          subst this; simp [pcRem, hop1NodeCost]; omega
    refine mkFirePlainStore inv hgr hval' hrem rfl
      (Or.inr (Or.inr (Or.inl ⟨relayOf r (fin2Of tn), nodeOf r, fin2Of lr, Or.inr rfl⟩))) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr (fun h => by cases h)
        (fun _ tn' => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop1Split; split_ifs <;> rfl)
        (fun h => by cases h)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterHop1Split; split_ifs <;> rfl))
        (fun h => by cases h))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterHop1Split; split_ifs <;> rfl))
        (fun h => by cases h) (fun h => by cases h)
        (by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop1Split; split_ifs <;> rfl))
      (fun r' d h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memPerNode r' d h)
      (fun r' d h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d; exact h.imp id fun h2 => by simpa [ghostUpdate] using h2)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRecvSplits d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRecvOff d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memOutSplits d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memOutOff d s h)
      (fun rl sn lr' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelaySplits rl sn lr'
        by_cases hs : rankOf sn (localRankOf rl) = r
        · rw [hs, ghostUpdate_self] at h; rw [hs, hgr]
          simp only [hop1DescSplitDone, decide_eq_true_eq]
          dsimp only [nextPC] at h; split_ifs at h with hpos
          · simpa [hop1DescSplitDone] using h
          · unfold afterHop1Split at h; split_ifs at h with h1
            · simp only [hop1DescSplitDone, decide_eq_true_eq] at h; omega
            · simp only [hop1DescSplitDone, decide_eq_true_eq] at h; have := lr'.isLt; omega
        · simpa [ghostUpdate, hs] using h)
      (fun rl sn lr' h => by
        by_cases hq : tsRelayOffsetsCell rl sn lr' = tsRelayOffsetsCell (relayOf r (fin2Of tn)) (nodeOf r) (fin2Of lr)
        · obtain ⟨rfl, rfl, rfl⟩ := tsRelayOffsetsCell_inj hq; rw [w.read_same]; simp [relayOf]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memRelayOff rl sn lr'
          by_cases hs : rankOf sn (localRankOf rl) = r
          · rw [hs, ghostUpdate_self] at h; rw [hs, hgr]
            simp only [hop1DescOffDone, decide_eq_true_eq]
            have hne : ¬ (nodeOf rl = fin2Of tn ∧ lr' = fin2Of lr) := by
              rintro ⟨htnEq, hlrEq⟩; apply hq
              have hsnEq : sn = nodeOf r := by rw [← hs, nodeOf_rankOf]
              have hrlEq : rl = relayOf r (fin2Of tn) := by
                have hlr2 : localRankOf rl = localRankOf r := by rw [← hs, localRankOf_rankOf]
                rw [← rankOf_node_local rl, htnEq, hlr2]; rfl
              rw [hrlEq, hsnEq, hlrEq]
            dsimp only [nextPC] at h; split_ifs at h with hpos
            · simp only [hop1DescOffDone, decide_eq_true_eq] at h
              rcases h with hlt | ⟨heq, hle⟩
              · exact Or.inl hlt
              · refine Or.inr ⟨heq, ?_⟩
                have hneLr : lr'.val ≠ lr := fun hEq => hne ⟨Fin.ext (by rw [heq, fin2Of_val_lt htn]), Fin.ext (by rw [hEq, fin2Of_val_lt hlr])⟩
                omega
            · unfold afterHop1Split at h; split_ifs at h with h1
              · simp only [hop1DescOffDone, decide_eq_true_eq] at h
                rcases h with hlt | ⟨heq, hlt'⟩
                · exact Or.inl hlt
                · refine Or.inr ⟨heq, ?_⟩
                  have hneLr : lr'.val ≠ lr := fun hEq => hne ⟨Fin.ext (by rw [heq, fin2Of_val_lt htn]), Fin.ext (by rw [hEq, fin2Of_val_lt hlr])⟩
                  omega
              · simp only [hop1DescOffDone, decide_eq_true_eq] at h
                have : lr = 1 := by omega
                have hlt' : (nodeOf rl).val < tn ∨ (nodeOf rl).val = tn := by omega
                rcases hlt' with hlt | heq
                · exact Or.inl hlt
                · refine Or.inr ⟨heq, ?_⟩
                  have hneLr : lr'.val ≠ 1 := fun hEq => hne ⟨Fin.ext (by rw [heq, fin2Of_val_lt htn]), Fin.ext (by rw [hEq, fin2Of_val_lt hlr, this])⟩
                  have := lr'.isLt; omega
          · simpa [ghostUpdate, hs] using h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelayData s d k hk
        by_cases hs : s = r
        · subst hs; rw [ghostUpdate_self] at h; rw [hgr]
          dsimp only [nextPC] at h; split_ifs at h with hpos
          · simp only [hop1ElemDone, decide_eq_true_eq] at h ⊢
            rcases h with hlt | hlt | ⟨_, _, h0⟩
            · exact Or.inl hlt
            · exact Or.inr hlt
            · omega
          · have hneD : d ≠ rankOf (fin2Of tn) (fin2Of lr) := by
              intro heq; rw [heq] at hk; omega
            unfold afterHop1Split at h; split_ifs at h with h1
            · simp only [hop1ElemDone, decide_eq_true_eq] at h ⊢
              rcases h with hlt | ⟨heq, hlt⟩
              · exact Or.inl hlt
              · refine Or.inr ⟨heq, ?_⟩
                have hneLr : (localRankOf d).val ≠ lr := fun hEq => hneD (by
                  rw [← rankOf_node_local d]
                  congr 1
                  · exact Fin.ext (by rw [heq, fin2Of_val_lt htn])
                  · exact Fin.ext (by rw [hEq, fin2Of_val_lt hlr]))
                omega
            · simp only [hop1ElemDone, decide_eq_true_eq] at h ⊢
              have : lr = 1 := by omega
              have hlt' : (nodeOf d).val < tn ∨ (nodeOf d).val = tn := by omega
              rcases hlt' with hlt | heq
              · exact Or.inl hlt
              · refine Or.inr ⟨heq, ?_⟩
                have hneLr : (localRankOf d).val ≠ 1 := fun hEq => hneD (by
                  rw [← rankOf_node_local d]; congr 1
                  · exact Fin.ext (by rw [heq, fin2Of_val_lt htn])
                  · exact Fin.ext (by rw [hEq, fin2Of_val_lt hlr, this]))
                have := (localRankOf d).isLt; omega
        · simpa [ghostUpdate, hs] using h)
      (fun s d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memFwdData s d k hk h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d k hk
        by_cases hp : d = r ∧ localRankOf s = 1
        · rw [hp.1, hp.2, ghostUpdate_self] at h
          dsimp only [nextPC] at h; split_ifs at h <;> try simp [pullElemDone, ghostRank, pcRank] at h
          unfold afterHop1Split at h; split_ifs at h <;> simp at h
        · simpa [ghostUpdate, hp] using h)
      (.relayDescW (relayOf r (fin2Of tn)) (nodeOf r) (fin2Of lr) (Or.inr rfl)
        (by simp [Occurrence.program?, relayOf, rankOf_node_local]) rfl rfl fun j hj => by
          rw [List.getElem?_append_left hj]; simpa [relayOf, rankOf_node_local] using hnoRel j hj)
  · -- hop1ElemLoad tn lr cnt inOff pnOff i
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn, hlr, rfl, rfl, rfl, hi⟩; cases hfire with | load _ _ _ =>
    have hvalEq : decodeCellRes [some (c.mem.cell (inputCell r (p.sendOffset r (rankOf (fin2Of tn) (fin2Of lr)) * p.H + i)))] =
        init.cell (p.sendDataCell r (rankOf (fin2Of tn) (fin2Of lr)) i) := by
      rw [inv.memInput]; rfl
    exact mkFireLoad inv hgr ⟨rfl, htn, hlr, rfl, rfl, rfl, hi, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun h => by cases h) (fun _ _ => rfl) (fun h => by cases h) (fun ph _ => by cases ph <;> rfl) (fun h => by cases h))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun h => by cases h) (fun h => by cases h) rfl)
      (sameData_of_entry p g hgr (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun _ _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ _ h => h) (fun h => by cases h) (fun _ _ _ _ h => h))
      (.readOnly (Or.inr (Or.inl ⟨r, _, rfl⟩)) rfl rfl)
  · -- hop1ElemStore tn lr cnt inOff pnOff i val
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn, hlr, rfl, rfl, rfl, hi, rfl⟩; cases hfire with | store _ _ _ _ =>
    let dTarget := rankOf (fin2Of tn) (fin2Of lr)
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.relayRelHist r (fin2Of tn)).mpr h; rw [hgr] at this; simp [relayRelDone, fin2Of_val_lt htn] at this
    let nextPC : TSPC := if i + 1 < p.count r dTarget * p.H
      then .hop1ElemLoad tn lr (p.count r dTarget) (p.sendOffset r dTarget) (p.perNodeOffset r dTarget) (i + 1)
      else afterHop1Split tn lr
    have hval' : ValidPC hasInputOff p init r 1 nextPC := by
      dsimp only [nextPC]; split_ifs with h1
      · exact ⟨rfl, htn, hlr, rfl, rfl, rfl, h1⟩
      · unfold afterHop1Split; split_ifs <;> exact ⟨rfl, by omega⟩
    have hrem : pcRem hasInputOff p r 1 (.hop1ElemStore tn lr (p.count r dTarget) (p.sendOffset r dTarget) (p.perNodeOffset r dTarget) i (init.cell (p.sendDataCell r dTarget i))) =
        pcRem hasInputOff p r 1 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : i + 1 < p.count r dTarget * p.H
      · simp only [h1, ↓reduceIte, pcRem]; omega
      · have h0 : p.count r dTarget * p.H - (i + 1) = 0 := by omega
        simp only [h1, ↓reduceIte, pcRem, h0, Nat.mul_zero, Nat.add_zero]
        unfold afterHop1Split; by_cases h2 : lr + 1 < 2
        · have : lr = 0 := by omega
          subst this; simp [hop1NodeCost]; omega
        · have : lr = 1 := by omega
          subst this; simp [hop1NodeCost]; omega
    have hqEq : relayCell (relayOf r (fin2Of tn)) (((nodeOf r).val * p.maxNumToken + p.perNodeOffset r dTarget) * p.H + i) =
        p.relayDataCell 0 r dTarget i := relayDataCell_hop1_eq p r (fin2Of tn) (fin2Of lr) i
    refine mkFirePlainStore inv hgr hval' hrem rfl
      (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, dTarget, i, hi, Or.inl hqEq⟩)))) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr (fun h => by cases h)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop1Split; split_ifs <;> rfl)
        (fun h => by cases h)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterHop1Split; split_ifs <;> rfl))
        (fun h => by cases h))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterHop1Split; split_ifs <;> rfl))
        (fun h => by cases h) (fun h => by cases h)
        (by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop1Split; split_ifs <;> rfl))
      (fun r' d h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memPerNode r' d h)
      (fun r' d h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d; exact h.imp id fun h2 => by simpa [ghostUpdate] using h2)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRecvSplits d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRecvOff d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memOutSplits d s h)
      (fun d s h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memOutOff d s h)
      (fun rl sn lr' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelaySplits rl sn lr'
        by_cases hs : rankOf sn (localRankOf rl) = r
        · rw [hs, ghostUpdate_self] at h; rw [hs, hgr]
          dsimp only [nextPC] at h; split_ifs at h with h1
          · simpa [hop1DescSplitDone] using h
          · unfold afterHop1Split at h; split_ifs at h with h2
            · simp only [hop1DescSplitDone, decide_eq_true_eq] at h ⊢; omega
            · simp only [hop1DescSplitDone, decide_eq_true_eq] at h ⊢; have := lr'.isLt; omega
        · simpa [ghostUpdate, hs] using h)
      (fun rl sn lr' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelayOff rl sn lr'
        by_cases hs : rankOf sn (localRankOf rl) = r
        · rw [hs, ghostUpdate_self] at h; rw [hs, hgr]
          dsimp only [nextPC] at h; split_ifs at h with h1
          · simpa [hop1DescOffDone] using h
          · unfold afterHop1Split at h; split_ifs at h with h2
            · simp only [hop1DescOffDone, decide_eq_true_eq] at h ⊢; omega
            · simp only [hop1DescOffDone, decide_eq_true_eq] at h ⊢; have := lr'.isLt; omega
        · simpa [ghostUpdate, hs] using h)
      (fun s d k hk h => by
        rw [hqEq]
        by_cases hq : p.relayDataCell 0 s d k = p.relayDataCell 0 r dTarget i
        · obtain ⟨_, rfl, rfl, rfl⟩ := p.relayDataCell_inj hfits hH hk hi hq; rw [w.read_same]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memRelayData s d k hk
          by_cases hs : s = r
          · subst hs; rw [ghostUpdate_self] at h; rw [hgr]
            simp only [hop1ElemDone, decide_eq_true_eq]
            dsimp only [nextPC] at h; split_ifs at h with h1
            · simp only [hop1ElemDone, decide_eq_true_eq] at h
              rcases h with hlt | hlt | ⟨ht, hl, hik⟩
              · exact Or.inl hlt
              · exact Or.inr (Or.inl hlt)
              · refine Or.inr (Or.inr ⟨ht, hl, ?_⟩)
                have hdeq : d = dTarget := by
                  rw [← rankOf_node_local d]; congr 1
                  · exact Fin.ext (by rw [ht, fin2Of_val_lt htn])
                  · exact Fin.ext (by rw [hl, fin2Of_val_lt hlr])
                have hne : k ≠ i := fun heq => hq (by rw [hdeq, heq])
                omega
            · unfold afterHop1Split at h; split_ifs at h with h2
              · simp only [hop1ElemDone, decide_eq_true_eq] at h
                rcases h with hlt | ⟨ht, hlt⟩
                · exact Or.inl hlt
                · by_cases hlrEq : (localRankOf d).val = lr
                  · have hdeq : d = dTarget := by
                      rw [← rankOf_node_local d]; congr 1
                      · exact Fin.ext (by rw [ht, fin2Of_val_lt htn])
                      · exact Fin.ext (by rw [hlrEq, fin2Of_val_lt hlr])
                    have hne : k ≠ i := fun heq => hq (by rw [hdeq, heq])
                    rw [hdeq] at hk; dsimp only [dTarget] at hk h1; exact Or.inr (Or.inr ⟨ht, hlrEq, by omega⟩)
                  · exact Or.inr (Or.inl ⟨ht, by omega⟩)
              · simp only [hop1ElemDone, decide_eq_true_eq] at h
                have hlr1 : lr = 1 := by omega
                by_cases ht : (nodeOf d).val = tn
                · by_cases hl : (localRankOf d).val = lr
                  · have hdeq : d = dTarget := by
                      rw [← rankOf_node_local d]; congr 1
                      · exact Fin.ext (by rw [ht, fin2Of_val_lt htn])
                      · exact Fin.ext (by rw [hl, fin2Of_val_lt hlr])
                    have hne : k ≠ i := fun heq => hq (by rw [hdeq, heq])
                    rw [hdeq] at hk; dsimp only [dTarget] at hk h1; exact Or.inr (Or.inr ⟨ht, hl, by omega⟩)
                  · have := (localRankOf d).isLt; exact Or.inr (Or.inl ⟨ht, by omega⟩)
                · exact Or.inl (by omega)
          · simpa [ghostUpdate, hs] using h)
      (fun s d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memFwdData s d k hk h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d k hk
        by_cases hp : d = r ∧ localRankOf s = 1
        · rw [hp.1, hp.2, ghostUpdate_self] at h
          dsimp only [nextPC] at h; split_ifs at h <;> try simp [pullElemDone, ghostRank, pcRank] at h
          unfold afterHop1Split at h; split_ifs at h <;> simp at h
        · simpa [ghostUpdate, hp] using h)
      (.relayDataW r dTarget i hi hqEq rfl rfl rfl fun j hj => by
        rw [List.getElem?_append_left hj]; simpa [dTarget] using hnoRel j hj)
  · -- relayRel tn
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, htn⟩; cases hfire with | store _ _ _ _ =>
    let nextPC : TSPC := if tn + 1 < 2 then .hop1LoadSplit (tn + 1) 0 else .gridRel 1
    have hnotRel0 : relayRelDone (fin2Of tn) (g r 1) = Bool.false := by
      rw [hgr]; simp [relayRelDone, fin2Of_val_lt htn]
    have hnoPrior : ∀ (i : Nat) (occ : Occurrence) (ak : AccessKind) (m : Mode), c.history[i]? = some occ → occ.access (tsRelayFlagCell (relayOf r (fin2Of tn)) (nodeOf r)) ak m → ak.writes = Bool.true → False := by
      intro i occ ak m hi hacc hw
      have hrel := (inv.flagWriteImpliesRel i occ _ ak m hi hacc hw).2.1 (relayOf r (fin2Of tn)) (nodeOf r) rfl
      simp only [relayOf, nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local] at hrel
      rw [hnotRel0] at hrel; cases hrel
    have hval' : ValidPC hasInputOff p init r 1 nextPC := by
      dsimp only [nextPC]; split_ifs with h1
      · exact ⟨rfl, h1, by decide⟩
      · simp [ValidPC]
    have hrem : pcRem hasInputOff p r 1 (.relayRel tn) = pcRem hasInputOff p r 1 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : tn + 1 < 2
      · have : tn = 0 := by omega
        subst this; simp [pcRem, tailFromHop1]; omega
      · have : tn = 1 := by omega
        subst this; simp [pcRem, tailFromHop1]; omega
    refine mkFireFlagRel inv hgr hval' hrem rfl
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨relayOf r (fin2Of tn), nodeOf r, rfl⟩)))))) hnoPrior
      (sameData_of_entry p g hgr (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun _ tn' lr' h => by dsimp only [nextPC] at h; split_ifs at h <;> simp only [hop1DescSplitDone, ghostRank, pcRank, decide_eq_true_eq] at h ⊢ <;> omega)
        (fun _ tn' lr' h => by dsimp only [nextPC] at h; split_ifs at h <;> simp only [hop1DescOffDone, ghostRank, pcRank, decide_eq_true_eq] at h ⊢ <;> omega)
        (fun _ d k _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp only [hop1ElemDone, ghostRank, pcRank, decide_eq_true_eq] at h ⊢ <;> omega)
        (fun h => by cases h)
        (fun _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun h => by cases h) (fun h => by cases h)
        (by dsimp only [nextPC]; split_ifs <;> rfl))
      (fun d s => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate]; exact inv.memMetaFlag d s)
      (fun rl sn => by
        by_cases hq : tsRelayFlagCell rl sn = tsRelayFlagCell (relayOf r (fin2Of tn)) (nodeOf r)
        · obtain ⟨rfl, rfl⟩ := tsRelayFlagCell_inj hq
          rw [w.read_same]; simp only [relayOf, nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, ghostUpdate_self]
          have hT : relayRelDone (fin2Of tn) (some (nextPC, Bool.false)) = Bool.true := by
            dsimp only [nextPC]; split_ifs <;> simp [relayRelDone, ghostRank, pcRank, fin2Of_val_lt htn]
          rw [hT]; rfl
        · rw [w.read_other _ _ _ _ hq]
          have heq : relayRelDone (nodeOf rl) (ghostUpdate g r 1 (some (nextPC, Bool.false)) (rankOf sn (localRankOf rl)) 1) =
                     relayRelDone (nodeOf rl) (g (rankOf sn (localRankOf rl)) 1) := by
            by_cases hs : rankOf sn (localRankOf rl) = r
            · rw [hs, ghostUpdate_self, hgr]
              have hne : (nodeOf rl).val ≠ tn := fun hEq => hq (by
                have htnEq : nodeOf rl = fin2Of tn := Fin.ext (by rw [hEq, fin2Of_val_lt htn])
                have hsnEq : sn = nodeOf r := by rw [← hs, nodeOf_rankOf]
                have hrlEq : rl = relayOf r (fin2Of tn) := by
                  have hlr2 : localRankOf rl = localRankOf r := by rw [← hs, localRankOf_rankOf]
                  rw [← rankOf_node_local rl, htnEq, hlr2]; rfl
                rw [hrlEq, hsnEq])
              dsimp only [nextPC]; split_ifs with h1
              · simp only [relayRelDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp only [relayRelDone, ghostRank, pcRank]; have := (nodeOf rl).isLt
                exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
            · simp [ghostUpdate, hs]
          rw [heq]; exact inv.memRelayFlag rl sn)
      (fun d lr => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate]; exact inv.memFwdFlag d lr)
      (fun r' ph hph pid' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : gridRelDone ph (ghostUpdate g r 1 (some (nextPC, Bool.false)) r' pid') = gridRelDone ph (g r' pid') := by
          by_cases h : r' = r ∧ pid' = 1
          · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; exact inv.memGridFlag r' ph hph pid')
      (fun d s => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate]; exact inv.memCompFlag d s)
      (fun r' ph pid' hph => by
        have heq : gridRelDone ph (ghostUpdate g r 1 (some (nextPC, Bool.false)) r' pid') = gridRelDone ph (g r' pid') := by
          by_cases h : r' = r ∧ pid' = 1
          · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.gridRelHist r' ph pid' hph).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.gridRelHist r' ph pid' hph).mpr ⟨i, hlt, hi'⟩
          · simp [gridRelEmit, tsRelayFlagCell, tsGridFlagCell] at hEq)
      (fun s d => by
        simp only [ghostUpdate_ne g _ (Or.inr (show (0 : Fin 2) ≠ 1 by decide))]
        constructor
        · intro h; exact lift_exists_append ((inv.metaRelHist s d).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.metaRelHist s d).mpr ⟨i, hlt, hi'⟩
          · simp [metaRelEmit, tsRelayFlagCell, tsMetaFlagCell] at hEq)
      (fun s tn' => by
        by_cases hq : s = r ∧ tn' = fin2Of tn
        · rcases hq with ⟨rfl, rfl⟩
          rw [ghostUpdate_self]
          have hT : relayRelDone (fin2Of tn) (some (nextPC, Bool.false)) = Bool.true := by
            dsimp only [nextPC]; split_ifs <;> simp [relayRelDone, ghostRank, pcRank, fin2Of_val_lt htn]
          rw [hT]; simp only [true_iff]
          exact ⟨c.history.length, by simp, by simp [relayRelEmit]⟩
        · have heq : relayRelDone tn' (ghostUpdate g r 1 (some (nextPC, Bool.false)) s 1) = relayRelDone tn' (g s 1) := by
            by_cases hs : s = r
            · subst hs; rw [ghostUpdate_self, hgr]
              have hne : tn'.val ≠ tn := fun hEq => hq ⟨rfl, Fin.ext (by rw [hEq, fin2Of_val_lt htn])⟩
              dsimp only [nextPC]; split_ifs with h1
              · simp only [relayRelDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp only [relayRelDone, ghostRank, pcRank]; have := tn'.isLt
                exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
            · simp [ghostUpdate, hs]
          rw [heq]; constructor
          · intro h; exact lift_exists_append ((inv.relayRelHist s tn').mp h)
          · rintro ⟨i, _, hi⟩
            rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
            · exact (inv.relayRelHist s tn').mpr ⟨i, hlt, hi'⟩
            · simp only [Occurrence.issued.injEq, relayRelEmit, Emission.mk.injEq, Event.access.injEq] at hEq
              have hsEq : s = r := (tsCta_inj hEq.1).1
              subst hsEq
              obtain ⟨hrelEq, _⟩ := tsRelayFlagCell_inj hEq.2.2.1.2.1.symm
              have htnEq : tn' = fin2Of tn := (relayOf_eq_iff.mp hrelEq).1.symm
              exact (hq ⟨rfl, htnEq⟩).elim)
      (fun rl lr => by
        simp only [ghostUpdate_ne g _ (Or.inr (show (0 : Fin 2) ≠ 1 by decide))]
        constructor
        · intro h; exact lift_exists_append ((inv.fwdRelHist rl lr).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.fwdRelHist rl lr).mpr ⟨i, hlt, hi'⟩
          · simp [fwdRelEmit, tsRelayFlagCell, tsFwdFlagCell] at hEq)
      ⟨fun d s h => by simpa [ghostUpdate] using h,
       fun tn' s h => by
        by_cases hs : s = r
        · subst hs; rw [ghostUpdate_self]; rw [hgr] at h; simp only [relayRelDone, decide_eq_true_eq] at h
          dsimp only [nextPC]; split_ifs <;> simp only [relayRelDone, ghostRank, pcRank, decide_eq_true_eq] <;> omega
        · simpa [ghostUpdate, hs] using h,
       fun lr rl h => by simpa [ghostUpdate] using h,
       fun ph r' pid' hph h => by
        by_cases he : r' = r ∧ pid' = 1
        · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self]; rw [hgr] at h
          dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> exact h
        · simpa [ghostUpdate, if_neg he] using h,
       fun d s h => by simpa [ghostUpdate] using h⟩
      ⟨fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun rl sn h => by
        obtain ⟨rfl, rfl⟩ := tsRelayFlagCell_inj h.symm
        simp only [relayOf, nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, ghostUpdate_self]
        split_ifs <;> simp [relayRelDone, ghostRank, pcRank, fin2Of_val_lt htn],
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim⟩
      (.syncSys (Or.inr (Or.inl ⟨relayOf r (fin2Of tn), nodeOf r, rfl⟩)) rfl)

private theorem inv_step_fire_hop2 {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (hfits : p.FitsRelay) (hH : 0 < p.H)
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc : TSPC}
    (hgr : g r pid = some (pc, Bool.true))
    (hpc : (∃ sn, pc = .relayWait sn) ∨ (∃ lr sn, pc = .hop2LoadSplit lr sn) ∨
           (∃ lr sn cnt, pc = .hop2LoadOff lr sn cnt) ∨
           (∃ lr sn cnt pnOff i, pc = .hop2ElemLoad lr sn cnt pnOff i) ∨
           (∃ lr sn cnt pnOff i val, pc = .hop2ElemStore lr sn cnt pnOff i val) ∨
           (∃ lr, pc = .fwdRel lr))
    {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff normalCfg p r pid pc = .emitGroup e [] k)
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hfire : Fire (tsLaunch hasInputOff p w) c.toMachine e mem' pend' v) :
    let nextPC := k [v]
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := mem'
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := pend'
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  have hvG := inv.valid r pid; rw [hgr] at hvG
  obtain ⟨hval, _⟩ := hvG
  rcases hpc with ⟨sn, rfl⟩ | ⟨lr, sn, rfl⟩ | ⟨lr, sn, cnt, rfl⟩ |
                  ⟨lr, sn, cnt, pnOff, i, rfl⟩ | ⟨lr, sn, cnt, pnOff, i, val, rfl⟩ | ⟨lr, rfl⟩
  · -- relayWait sn
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hsn⟩
    cases hfire with
    | wait _ _ _ _ _ _ hcnt hcmp =>
      have hflag := inv.memRelayFlag r (fin2Of sn)
      have hrel : relayRelDone (nodeOf r) (g (rankOf (fin2Of sn) (localRankOf r)) 1) = Bool.true := by
        cases hr : relayRelDone (nodeOf r) (g (rankOf (fin2Of sn) (localRankOf r)) 1)
        · rw [hr] at hflag; simp only [Bool.false_eq_true, ↓reduceIte] at hflag
          simp [Machine.count?, hflag] at hcnt
          subst hcnt; simp [Cmp.holds] at hcmp
        · rfl
      obtain ⟨iR, hiR, hR⟩ := (inv.relayRelHist (rankOf (fin2Of sn) (localRankOf r)) (nodeOf r)).mp hrel
      let nextPC : TSPC := if sn + 1 < 2 then .relayWait (sn + 1) else .hop2LoadSplit 0 0
      have hval' : ValidPC hasInputOff p init r 0 nextPC := by
        dsimp only [nextPC]; split_ifs with h1
        · exact ⟨rfl, h1⟩
        · exact ⟨rfl, by decide, by decide⟩
      have hrem : pcRem hasInputOff p r 0 (.relayWait sn) = pcRem hasInputOff p r 0 nextPC + 2 := by
        dsimp only [nextPC]; by_cases h1 : sn + 1 < 2
        · have : sn = 0 := by omega
          subst this; simp [pcRem]; omega
        · have : sn = 1 := by omega
          subst this; simp [pcRem, tailFromHop2]; omega
      refine mkFireNoMem inv hgr hval' hrem
        (fun _ _ _ ha => by simp [Event.accesses] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl)
        ⟨fun _ _ _ h => by simp [gridRelEmit] at h, fun _ _ h => by simp [metaRelEmit] at h,
         fun _ _ h => by simp [relayRelEmit] at h, fun _ _ h => by simp [fwdRelEmit] at h⟩
        (sameRel_of_entry g hgr
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl) (fun h => by cases h)
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> simp [fwdRelDone, ghostRank, pcRank])
          (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl))
        (sameData_of_entry p g hgr
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> rfl)
          (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
          (fun _ _ _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [hop2ElemDone, ghostRank, pcRank] at h)
          (fun _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h))
        (fun r' ph pid' hph h => by
          have heq : gridWaitDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridWaitDone ph (g r' pid') := by
            by_cases he : r' = r ∧ pid' = 0
            · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.gridWaitHist r' ph pid' hph h))
        (fun d s h => by
          have heq : metaWaitDone s (ghostUpdate g r 0 (some (nextPC, Bool.false)) d 0) = metaWaitDone s (g d 0) := by
            by_cases hd : d = r
            · subst hd; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
            · simp [ghostUpdate, hd]
          rw [heq] at h; exact lift_pair_append (inv.metaWaitHist d s h))
        (fun rl sn' h => by
          by_cases hq : rl = r ∧ sn' = fin2Of sn
          · rcases hq with ⟨rfl, rfl⟩
            exact ⟨iR, c.history.length, hiR, by simp,
              by rw [List.getElem?_append_left hiR]; exact hR, by simp [relayWaitEmit]⟩
          · have heq : relayWaitDone sn' (ghostUpdate g r 0 (some (nextPC, Bool.false)) rl 0) = relayWaitDone sn' (g rl 0) := by
              by_cases hr : rl = r
              · subst hr; rw [ghostUpdate_self, hgr]
                have hne : sn'.val ≠ sn := fun hEq => hq ⟨rfl, Fin.ext (by rw [hEq, fin2Of_val_lt hsn])⟩
                dsimp only [nextPC]; split_ifs with h1
                · simp only [relayWaitDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
                · simp only [relayWaitDone, ghostRank, pcRank]; have := sn'.isLt
                  exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp [ghostUpdate, hr]
            rw [heq] at h; exact lift_pair_append (inv.relayWaitHist rl sn' h))
        (fun d pid' h => by
          have heq : fwdWaitDone (ghostUpdate g r 0 (some (nextPC, Bool.false)) d pid') = fwdWaitDone (g d pid') := by
            by_cases he : d = r ∧ pid' = 0
            · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.fwdWaitHist d pid' h))
        (fun _ _ _ ha => by
          simp [Event.accesses] at ha; obtain ⟨rfl, rfl, rfl⟩ := ha
          exact .syncSys (Or.inr (Or.inl ⟨r, fin2Of sn, rfl⟩)) rfl)
  · -- hop2LoadSplit lr sn
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hlr, hsn⟩; cases hfire with | load _ _ _ =>
    obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.relayWaitHist r (fin2Of sn) (by rw [hgr]; rfl)
    have hrelDone : relayRelDone (nodeOf r) (g (rankOf (fin2Of sn) (localRankOf r)) 1) = Bool.true :=
      (inv.relayRelHist (rankOf (fin2Of sn) (localRankOf r)) (nodeOf r)).mpr ⟨iR, by omega, hR⟩
    have hdescDone : hop1DescSplitDone (nodeOf r) (fin2Of lr) (g (rankOf (fin2Of sn) (localRankOf r)) 1) = Bool.true := by
      cases hg' : g (rankOf (fin2Of sn) (localRankOf r)) 1 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩; rw [hg'] at hrelDone
        cases pc' <;> simp only [relayRelDone, ghostRank, pcRank, decide_eq_true_eq] at hrelDone <;>
          simp only [hop1DescSplitDone, ghostRank, pcRank, decide_eq_true_eq] <;> omega
    have hvalEq : decodeNatRes [some (c.mem.cell (tsRelaySplitsCell r (fin2Of sn) (fin2Of lr)))] =
        p.count (rankOf (fin2Of sn) (localRankOf r)) (rankOf (nodeOf r) (fin2Of lr)) := by
      rw [inv.memRelaySplits r (fin2Of sn) (fin2Of lr) hdescDone]; rfl
    have hrem : pcRem hasInputOff p r 0 (.hop2LoadSplit lr sn) =
        pcRem hasInputOff p r 0 (.hop2LoadOff lr sn (p.count (rankOf (fin2Of sn) (localRankOf r)) (rankOf (nodeOf r) (fin2Of lr)))) + 2 := by
      have : sn = 0 ∨ sn = 1 := by omega
      rcases this with rfl | rfl <;> simp [pcRem, hop2NodeCost, hop2SplitCost] <;> omega
    exact mkFireLoad inv hgr ⟨rfl, hlr, hsn, hvalEq⟩ (by dsimp only; rw [hvalEq]; exact hrem)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.relayDescR r (fin2Of sn) (fin2Of lr) (Or.inl rfl) rfl rfl rfl iR iW hRW hWlen
        (by rw [List.getElem?_append_left (by omega)]; exact hR)
        (by rw [List.getElem?_append_left hWlen]; exact hW))
  · -- hop2LoadOff lr sn cnt
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hlr, hsn, rfl⟩; cases hfire with | load _ _ _ =>
    let src := rankOf (fin2Of sn) (localRankOf r)
    let dst := rankOf (nodeOf r) (fin2Of lr)
    obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.relayWaitHist r (fin2Of sn) (by rw [hgr]; rfl)
    have hrelDone : relayRelDone (nodeOf r) (g src 1) = Bool.true :=
      (inv.relayRelHist src (nodeOf r)).mpr ⟨iR, by omega, hR⟩
    have hdescDone : hop1DescOffDone (nodeOf r) (fin2Of lr) (g src 1) = Bool.true := by
      cases hg' : g src 1 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩; rw [hg'] at hrelDone
        cases pc' <;> simp only [relayRelDone, ghostRank, pcRank, decide_eq_true_eq] at hrelDone <;>
          simp only [hop1DescOffDone, ghostRank, pcRank, decide_eq_true_eq] <;> omega
    have hvalEq : decodeNatRes [some (c.mem.cell (tsRelayOffsetsCell r (fin2Of sn) (fin2Of lr)))] =
        p.perNodeOffset src dst := by
      rw [inv.memRelayOff r (fin2Of sn) (fin2Of lr) hdescDone]; rfl
    let nextPC : TSPC := if 0 < p.count src dst * p.H
      then .hop2ElemLoad lr sn (p.count src dst) (decodeNatRes [some (c.mem.cell (tsRelayOffsetsCell r (fin2Of sn) (fin2Of lr)))]) 0
      else afterHop2Split lr sn
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; split_ifs with hpos
      · exact ⟨rfl, hlr, hsn, rfl, hvalEq, hpos⟩
      · unfold afterHop2Split; split_ifs with h1 <;> exact ⟨rfl, by omega⟩
    have hrem : pcRem hasInputOff p r 0 (.hop2LoadOff lr sn (p.count src dst)) =
        pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases hpos : 0 < p.count src dst * p.H
      · simp only [hpos, ↓reduceIte, pcRem]; omega
      · have h0 : p.count src dst * p.H = 0 := by omega
        simp only [↓reduceIte, pcRem, h0, Nat.mul_zero, Nat.add_zero]
        unfold afterHop2Split; by_cases h1 : sn + 1 < 2
        · have : sn = 0 := by omega
          subst this; simp [hop2NodeCost]; omega
        · have : sn = 1 := by omega
          subst this; simp [hop2NodeCost]; omega
    exact mkFireLoad inv hgr hval' hrem
      (sameRel_of_entry g hgr
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl)
        (fun h => by cases h)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterHop2Split; split_ifs <;> rfl))
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterHop2Split; split_ifs <;> rfl))
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl))
      (sameData_of_entry p g hgr
        (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ _ => rfl) (fun _ _ _ => rfl)
        (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun _ s' d' k hrelEq hk h => by
          dsimp only [nextPC] at h; split_ifs at h with hpos
          · simp only [hop2ElemDone, decide_eq_true_eq] at h ⊢
            rcases h with hlt | hlt | ⟨_, _, h0⟩
            · exact Or.inl hlt
            · exact Or.inr hlt
            · omega
          · have hnePair : ¬ (localRankOf d' = fin2Of lr ∧ nodeOf s' = fin2Of sn) := by
              rintro ⟨hlrEq, hsnEq⟩
              have hsEq : s' = src := by
                rw [← rankOf_node_local s', hsnEq]
                have hlrS := (relayOf_eq_iff.mp (hrelEq.trans (rankOf_node_local r).symm)).2
                -- Actually `localRankOf s' = localRankOf r` from `relayOf s' (nodeOf d') = r`:
                have h2 := congrArg localRankOf hrelEq
                simp [relayOf] at h2; rw [h2]
              have hdEq : d' = dst := by
                rw [← rankOf_node_local d', hlrEq]
                have h2 := congrArg nodeOf hrelEq
                simp [relayOf] at h2; rw [h2]
              rw [hsEq, hdEq] at hk; dsimp only [src, dst] at hk hpos; omega
            unfold afterHop2Split at h; split_ifs at h with h1
            · simp only [hop2ElemDone, decide_eq_true_eq] at h ⊢
              rcases h with hlt | ⟨heq, hlt⟩
              · exact Or.inl hlt
              · refine Or.inr ⟨heq, ?_⟩
                have hneSn : (nodeOf s').val ≠ sn := fun hEq => hnePair ⟨Fin.ext (by rw [heq, fin2Of_val_lt hlr]), Fin.ext (by rw [hEq, fin2Of_val_lt hsn])⟩
                omega
            · simp only [hop2ElemDone, decide_eq_true_eq] at h ⊢
              have : sn = 1 := by omega
              by_cases heq : (localRankOf d').val = lr
              · refine Or.inr ⟨heq, ?_⟩
                have hneSn : (nodeOf s').val ≠ 1 := fun hEq => hnePair ⟨Fin.ext (by rw [heq, fin2Of_val_lt hlr]), Fin.ext (by rw [hEq, fin2Of_val_lt hsn, this])⟩
                have := (nodeOf s').isLt; omega
              · exact Or.inl (by omega))
        (fun _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> (try simp [pullElemDone, ghostRank, pcRank] at h); unfold afterHop2Split at h; split_ifs at h <;> simp at h))
      (.relayDescR r (fin2Of sn) (fin2Of lr) (Or.inr rfl) rfl rfl rfl iR iW hRW hWlen
        (by rw [List.getElem?_append_left (by omega)]; exact hR)
        (by rw [List.getElem?_append_left hWlen]; exact hW))
  · -- hop2ElemLoad lr sn cnt pnOff i
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hlr, hsn, rfl, rfl, hi⟩; cases hfire with | load _ _ _ =>
    let src := rankOf (fin2Of sn) (localRankOf r)
    let dst := rankOf (nodeOf r) (fin2Of lr)
    obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.relayWaitHist r (fin2Of sn) (by rw [hgr]; rfl)
    have hrelDone : relayRelDone (nodeOf r) (g src 1) = Bool.true :=
      (inv.relayRelHist src (nodeOf r)).mpr ⟨iR, by omega, hR⟩
    have helemDone : hop1ElemDone (nodeOf dst) (localRankOf dst) i (g src 1) = Bool.true := by
      have hnd : nodeOf dst = nodeOf r := nodeOf_rankOf _ _
      rw [hnd]
      cases hg' : g src 1 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩; rw [hg'] at hrelDone
        cases pc' <;> simp only [relayRelDone, ghostRank, pcRank, decide_eq_true_eq] at hrelDone <;>
          simp only [hop1ElemDone, ghostRank, pcRank, decide_eq_true_eq] <;> omega
    have hqEq : relayCell r (((fin2Of sn).val * p.maxNumToken + p.perNodeOffset src dst) * p.H + i) =
        p.relayDataCell 0 src dst i := relayDataCell_hop2_eq p r (fin2Of sn) (fin2Of lr) i
    have hvalEq : decodeCellRes [some (c.mem.cell (relayCell r (((fin2Of sn).val * p.maxNumToken + p.perNodeOffset src dst) * p.H + i)))] =
        init.cell (p.sendDataCell src dst i) := by
      rw [hqEq, inv.memRelayData src dst i hi helemDone]; rfl
    exact mkFireLoad inv hgr ⟨rfl, hlr, hsn, rfl, rfl, hi, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun h => by cases h) (fun _ _ => rfl) (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by cases ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.relayDataR src dst i hi hqEq (by simp [Occurrence.program?, relayOf, src, dst, rankOf_node_local]) rfl rfl iR iW hRW hWlen
        (by rw [List.getElem?_append_left (by omega)]; simpa [src, dst] using hR)
        (by rw [List.getElem?_append_left hWlen]; simpa [relayOf, src, dst, rankOf_node_local] using hW))
  · -- hop2ElemStore lr sn cnt pnOff i val
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hlr, hsn, rfl, rfl, hi, rfl⟩; cases hfire with | store _ _ _ _ =>
    let src := rankOf (fin2Of sn) (localRankOf r)
    let dst := rankOf (nodeOf r) (fin2Of lr)
    have hnoRel := not_rel_in_hist fun h => by
      have := (inv.fwdRelHist r (fin2Of lr)).mpr h; rw [hgr] at this; simp [fwdRelDone, fin2Of_val_lt hlr] at this
    let nextPC : TSPC := if i + 1 < p.count src dst * p.H
      then .hop2ElemLoad lr sn (p.count src dst) (p.perNodeOffset src dst) (i + 1)
      else afterHop2Split lr sn
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; split_ifs with h1
      · exact ⟨rfl, hlr, hsn, rfl, rfl, h1⟩
      · unfold afterHop2Split; split_ifs <;> exact ⟨rfl, by omega⟩
    have hrem : pcRem hasInputOff p r 0 (.hop2ElemStore lr sn (p.count src dst) (p.perNodeOffset src dst) i (init.cell (p.sendDataCell src dst i))) =
        pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : i + 1 < p.count src dst * p.H
      · simp only [h1, ↓reduceIte, pcRem]; omega
      · have h0 : p.count src dst * p.H - (i + 1) = 0 := by omega
        simp only [h1, ↓reduceIte, pcRem, h0, Nat.mul_zero, Nat.add_zero]
        unfold afterHop2Split; by_cases h2 : sn + 1 < 2
        · have : sn = 0 := by omega
          subst this; simp [hop2NodeCost]; omega
        · have : sn = 1 := by omega
          subst this; simp [hop2NodeCost]; omega
    have hqEq : recvCell dst ((src.val * p.maxNumToken) * p.H + i) = p.recvDataCell 0 src dst i :=
      recvDataCell_eq p src dst i
    refine mkFirePlainStore inv hgr hval' hrem rfl
      (Or.inr (Or.inr (Or.inr (Or.inl ⟨src, dst, i, hi, Or.inr (Or.inl hqEq)⟩)))) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl)
        (fun h => by cases h)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterHop2Split; split_ifs <;> rfl))
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterHop2Split; split_ifs <;> rfl))
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterHop2Split; split_ifs <;> rfl))
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memPerNode r' d; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h)
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d; refine h.imp id fun h2 => ?_; by_cases hr : r' = r
        · subst hr; rw [hgr]; rfl
        · simpa [ghostUpdate, hr] using h2)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvSplits d s; by_cases hs : s = r
        · subst hs; rw [hgr]; rfl
        · simpa [ghostUpdate, hs] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvOff d s; by_cases hs : s = r
        · subst hs; rw [hgr]; rfl
        · simpa [ghostUpdate, hs] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutSplits d s; by_cases hd : d = r
        · subst hd; rw [hgr]; rfl
        · simpa [ghostUpdate, hd] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutOff d s; by_cases hd : d = r
        · subst hd; rw [hgr]; rfl
        · simpa [ghostUpdate, hd] using h)
      (fun rl sn' lr' h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelaySplits rl sn' lr' h)
      (fun rl sn' lr' h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayOff rl sn' lr' h)
      (fun s d k hk h => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate] at h; exact inv.memRelayData s d k hk h)
      (fun s d k hk h => by
        rw [hqEq]
        by_cases hq : p.recvDataCell 0 s d k = p.recvDataCell 0 src dst i
        · obtain ⟨_, rfl, rfl, rfl⟩ := p.recvDataCell_inj hfits hH hk hi hq; rw [w.read_same]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memFwdData s d k hk
          by_cases hrel : relayOf s (nodeOf d) = r
          · rw [hrel, ghostUpdate_self] at h; rw [hrel, hgr]
            simp only [hop2ElemDone, decide_eq_true_eq]
            have hsd_of_eq : (localRankOf d).val = lr → (nodeOf s).val = sn → s = src ∧ d = dst := by
              intro hl hs'
              have h1 := congrArg localRankOf hrel; simp [relayOf] at h1
              have h2 := congrArg nodeOf hrel; simp [relayOf] at h2
              exact ⟨by rw [← rankOf_node_local s, h1]; congr 1; exact Fin.ext (by rw [hs', fin2Of_val_lt hsn]),
                     by rw [← rankOf_node_local d, h2]; congr 1; exact Fin.ext (by rw [hl, fin2Of_val_lt hlr])⟩
            dsimp only [nextPC] at h; split_ifs at h with h1
            · simp only [hop2ElemDone, decide_eq_true_eq] at h
              rcases h with hlt | hlt | ⟨hl, hs', hik⟩
              · exact Or.inl hlt
              · exact Or.inr (Or.inl hlt)
              · obtain ⟨rfl, rfl⟩ := hsd_of_eq hl hs'
                have hne : k ≠ i := fun heq => hq (by rw [heq])
                exact Or.inr (Or.inr ⟨hl, hs', by omega⟩)
            · unfold afterHop2Split at h; split_ifs at h with h2
              · simp only [hop2ElemDone, decide_eq_true_eq] at h
                rcases h with hlt | ⟨hl, hlt⟩
                · exact Or.inl hlt
                · by_cases hs' : (nodeOf s).val = sn
                  · obtain ⟨rfl, rfl⟩ := hsd_of_eq hl hs'
                    have hne : k ≠ i := fun heq => hq (by rw [heq])
                    dsimp only [src, dst] at hk h1; exact Or.inr (Or.inr ⟨hl, hs', by omega⟩)
                  · exact Or.inr (Or.inl ⟨hl, by omega⟩)
              · simp only [hop2ElemDone, decide_eq_true_eq] at h
                have : sn = 1 := by omega
                by_cases hl : (localRankOf d).val = lr
                · by_cases hs' : (nodeOf s).val = sn
                  · obtain ⟨rfl, rfl⟩ := hsd_of_eq hl hs'
                    have hne : k ≠ i := fun heq => hq (by rw [heq])
                    dsimp only [src, dst] at hk h1; exact Or.inr (Or.inr ⟨hl, hs', by omega⟩)
                  · have := (nodeOf s).isLt; exact Or.inr (Or.inl ⟨hl, by omega⟩)
                · exact Or.inl (by omega)
          · simpa [ghostUpdate, hrel] using h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutData s d k hk
        by_cases hp : d = r ∧ localRankOf s = 0
        · rw [hp.1, hp.2, ghostUpdate_self] at h
          dsimp only [nextPC] at h; split_ifs at h <;> (try simp [pullElemDone, ghostRank, pcRank] at h); unfold afterHop2Split at h; split_ifs at h <;> simp at h
        · simpa [ghostUpdate, hp] using h)
      (.fwdDataW src dst i hi hqEq (by simp [Occurrence.program?, relayOf, src, dst, rankOf_node_local]) rfl rfl fun j hj => by
        rw [List.getElem?_append_left hj]; simpa [relayOf, src, dst, rankOf_node_local] using hnoRel j hj)
  · -- fwdRel lr
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hlr⟩; cases hfire with | store _ _ _ _ =>
    let dst := rankOf (nodeOf r) (fin2Of lr)
    let nextPC : TSPC := if lr + 1 < 2 then .hop2LoadSplit (lr + 1) 0 else .gridRel 1
    have hnotRel0 : fwdRelDone (fin2Of lr) (g r 0) = Bool.false := by
      rw [hgr]; simp [fwdRelDone, fin2Of_val_lt hlr]
    have hnoPrior : ∀ (i : Nat) (occ : Occurrence) (ak : AccessKind) (m : Mode), c.history[i]? = some occ → occ.access (tsFwdFlagCell dst (localRankOf r)) ak m → ak.writes = Bool.true → False := by
      intro i occ ak m hi hacc hw
      have hrel := (inv.flagWriteImpliesRel i occ _ ak m hi hacc hw).2.2.1 dst (localRankOf r) rfl
      simp only [dst, nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local] at hrel
      rw [hnotRel0] at hrel; cases hrel
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; split_ifs with h1
      · exact ⟨rfl, h1, by decide⟩
      · simp [ValidPC]
    have hrem : pcRem hasInputOff p r 0 (.fwdRel lr) = pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : lr + 1 < 2
      · have : lr = 0 := by omega
        subst this; simp [pcRem, tailFromHop2]; omega
      · have : lr = 1 := by omega
        subst this; simp [pcRem, tailFromHop2]; omega
    refine mkFireFlagRel inv hgr hval' hrem rfl
      (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨dst, localRankOf r, rfl⟩))))))) hnoPrior
      (sameData_of_entry p g hgr
        (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ _ => rfl) (fun _ _ _ => rfl)
        (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
        (fun _ s d k _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp only [hop2ElemDone, ghostRank, pcRank, decide_eq_true_eq] at h ⊢ <;> omega)
        (fun _ _ _ _ h => by dsimp only [nextPC] at h; split_ifs at h <;> simp [pullElemDone, ghostRank, pcRank] at h))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> rfl))
      (fun d s => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : metaRelDone d (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = metaRelDone d (g s 0) := by
          by_cases hs : s = r
          · subst hs; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hs]
        rw [heq]; exact inv.memMetaFlag d s)
      (fun rl sn => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate]; exact inv.memRelayFlag rl sn)
      (fun d lr' => by
        by_cases hq : tsFwdFlagCell d lr' = tsFwdFlagCell dst (localRankOf r)
        · obtain ⟨rfl, rfl⟩ := tsFwdFlagCell_inj hq
          rw [w.read_same]; simp only [dst, nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, ghostUpdate_self]
          have hT : fwdRelDone (fin2Of lr) (some (nextPC, Bool.false)) = Bool.true := by
            dsimp only [nextPC]; split_ifs <;> simp [fwdRelDone, ghostRank, pcRank, fin2Of_val_lt hlr]
          rw [hT]; rfl
        · rw [w.read_other _ _ _ _ hq]
          have heq : fwdRelDone (localRankOf d) (ghostUpdate g r 0 (some (nextPC, Bool.false)) (rankOf (nodeOf d) lr') 0) =
                     fwdRelDone (localRankOf d) (g (rankOf (nodeOf d) lr') 0) := by
            by_cases hr : rankOf (nodeOf d) lr' = r
            · rw [hr, ghostUpdate_self, hgr]
              have hne : (localRankOf d).val ≠ lr := fun hEq => hq (by
                have hnd : nodeOf d = nodeOf r := by rw [← hr, nodeOf_rankOf]
                have hlr' : lr' = localRankOf r := by rw [← hr, localRankOf_rankOf]
                have hd : d = dst := by rw [← rankOf_node_local d, hnd]; congr 1; exact Fin.ext (by rw [hEq, fin2Of_val_lt hlr])
                rw [hd, hlr'])
              dsimp only [nextPC]; split_ifs with h1
              · simp only [fwdRelDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp only [fwdRelDone, ghostRank, pcRank]; have := (localRankOf d).isLt
                exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
            · simp [ghostUpdate, hr]
          rw [heq]; exact inv.memFwdFlag d lr')
      (fun r' ph hph pid' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : gridRelDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridRelDone ph (g r' pid') := by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; exact inv.memGridFlag r' ph hph pid')
      (fun d s => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : compRelDone d (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = compRelDone d (g s 0) := by
          by_cases hs : s = r
          · subst hs; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hs]
        rw [heq]; exact inv.memCompFlag d s)
      (fun r' ph pid' hph => by
        have heq : gridRelDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridRelDone ph (g r' pid') := by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.gridRelHist r' ph pid' hph).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.gridRelHist r' ph pid' hph).mpr ⟨i, hlt, hi'⟩
          · simp [gridRelEmit, tsFwdFlagCell, tsGridFlagCell] at hEq)
      (fun s d => by
        have heq : metaRelDone d (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = metaRelDone d (g s 0) := by
          by_cases hs : s = r
          · subst hs; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hs]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.metaRelHist s d).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.metaRelHist s d).mpr ⟨i, hlt, hi'⟩
          · simp [metaRelEmit, tsFwdFlagCell, tsMetaFlagCell] at hEq)
      (fun s tn => by
        simp only [ghostUpdate_ne g _ (Or.inr (show (1 : Fin 2) ≠ 0 by decide))]
        constructor
        · intro h; exact lift_exists_append ((inv.relayRelHist s tn).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.relayRelHist s tn).mpr ⟨i, hlt, hi'⟩
          · simp [relayRelEmit, tsFwdFlagCell, tsRelayFlagCell] at hEq)
      (fun rl lr' => by
        by_cases hq : rl = r ∧ lr' = fin2Of lr
        · rcases hq with ⟨rfl, rfl⟩
          rw [ghostUpdate_self]
          have hT : fwdRelDone (fin2Of lr) (some (nextPC, Bool.false)) = Bool.true := by
            dsimp only [nextPC]; split_ifs <;> simp [fwdRelDone, ghostRank, pcRank, fin2Of_val_lt hlr]
          rw [hT]; simp only [true_iff]
          exact ⟨c.history.length, by simp, by simp [fwdRelEmit]⟩
        · have heq : fwdRelDone lr' (ghostUpdate g r 0 (some (nextPC, Bool.false)) rl 0) = fwdRelDone lr' (g rl 0) := by
            by_cases hr : rl = r
            · subst hr; rw [ghostUpdate_self, hgr]
              have hne : lr'.val ≠ lr := fun hEq => hq ⟨rfl, Fin.ext (by rw [hEq, fin2Of_val_lt hlr])⟩
              dsimp only [nextPC]; split_ifs with h1
              · simp only [fwdRelDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp only [fwdRelDone, ghostRank, pcRank]; have := lr'.isLt
                exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
            · simp [ghostUpdate, hr]
          rw [heq]; constructor
          · intro h; exact lift_exists_append ((inv.fwdRelHist rl lr').mp h)
          · rintro ⟨i, _, hi⟩
            rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
            · exact (inv.fwdRelHist rl lr').mpr ⟨i, hlt, hi'⟩
            · simp only [Occurrence.issued.injEq, fwdRelEmit, Emission.mk.injEq, Event.access.injEq] at hEq
              have hrEq : rl = r := (tsCta_inj hEq.1).1
              subst hrEq
              obtain ⟨hdEq, _⟩ := tsFwdFlagCell_inj hEq.2.2.1.2.1.symm
              have hlrEq : lr' = fin2Of lr := (rankOf_inj hdEq).2.symm
              exact (hq ⟨rfl, hlrEq⟩).elim)
      ⟨fun d s h => by
        by_cases hs : s = r
        · subst hs; rw [ghostUpdate_self]; rw [hgr] at h; dsimp only [nextPC]; split_ifs <;> rfl
        · simpa [ghostUpdate, hs] using h,
       fun tn s h => by simpa [ghostUpdate] using h,
       fun lr' rl h => by
        by_cases hr : rl = r
        · subst hr; rw [ghostUpdate_self]; rw [hgr] at h; simp only [fwdRelDone, decide_eq_true_eq] at h
          dsimp only [nextPC]; split_ifs <;> simp only [fwdRelDone, ghostRank, pcRank, decide_eq_true_eq] <;> omega
        · simpa [ghostUpdate, hr] using h,
       fun ph r' pid' hph h => by
        by_cases he : r' = r ∧ pid' = 0
        · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self]; rw [hgr] at h
          dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> exact h
        · simpa [ghostUpdate, if_neg he] using h,
       fun d s h => by
        by_cases hs : s = r
        · subst hs; rw [ghostUpdate_self]; rw [hgr] at h; simp [compRelDone, ghostRank, pcRank] at h
        · simpa [ghostUpdate, hs] using h⟩
      ⟨fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun d lr' h => by
        obtain ⟨rfl, rfl⟩ := tsFwdFlagCell_inj h.symm
        simp only [nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, ghostUpdate_self]
        split_ifs <;> simp [fwdRelDone, ghostRank, pcRank, fin2Of_val_lt hlr],
       fun _ _ _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim⟩
      (.syncSys (Or.inr (Or.inr ⟨dst, localRankOf r, rfl⟩)) rfl)

private theorem inv_step_fire_pull_comp {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (hH : 0 < p.H)
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc : TSPC}
    (hgr : g r pid = some (pc, Bool.true))
    (hpc : (pc = .fwdWait) ∨ (∃ sn, pc = .pullLoadSplit sn) ∨ (∃ sn cnt, pc = .pullLoadOutOff sn cnt) ∨
           (∃ sn cnt outOff i, pc = .pullElemLoad sn cnt outOff i) ∨
           (∃ sn cnt outOff i val, pc = .pullElemStore sn cnt outOff i val) ∨
           (∃ d, pc = .compRel d) ∨ (∃ s, pc = .compWait s))
    {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff normalCfg p r pid pc = .emitGroup e [] k)
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hfire : Fire (tsLaunch hasInputOff p w) c.toMachine e mem' pend' v) :
    let nextPC := k [v]
    let g' := ghostUpdate g r pid (some (nextPC, Bool.false))
    let c' : Config TSPC :=
      { mem := mem'
        history := c.history ++ [.issued (tsCta r pid) e]
        pending := pend'
        pc := Function.update c.pc (tsCta r pid) (some (.ready nextPC)) }
    InvAt hasInputOff p w init g' c' ∧
    totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  have hvG := inv.valid r pid; rw [hgr] at hvG
  obtain ⟨hval, _⟩ := hvG
  rcases hpc with rfl | ⟨sn, rfl⟩ | ⟨sn, cnt, rfl⟩ | ⟨sn, cnt, outOff, i, rfl⟩ |
                  ⟨sn, cnt, outOff, i, val, rfl⟩ | ⟨d, rfl⟩ | ⟨s, rfl⟩
  · -- fwdWait
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    cases hfire with
    | wait _ _ _ _ _ _ hcnt hcmp =>
      have hflag := inv.memFwdFlag r pid
      have hrel : fwdRelDone (localRankOf r) (g (rankOf (nodeOf r) pid) 0) = Bool.true := by
        cases hf : fwdRelDone (localRankOf r) (g (rankOf (nodeOf r) pid) 0)
        · rw [hf] at hflag; simp only [Bool.false_eq_true, ↓reduceIte] at hflag
          simp [Machine.count?, hflag] at hcnt
          subst hcnt; simp [Cmp.holds] at hcmp
        · rfl
      obtain ⟨iR, hiR, hR⟩ := (inv.fwdRelHist (rankOf (nodeOf r) pid) (localRankOf r)).mp hrel
      refine mkFireNoMem inv hgr (by simp [ValidPC]) (by simp [pcRem]; omega)
        (fun _ _ _ ha => by simp [Event.accesses] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl)
        ⟨fun _ _ _ h => by simp [gridRelEmit] at h, fun _ _ h => by simp [metaRelEmit] at h,
         fun _ _ h => by simp [relayRelEmit] at h, fun _ _ h => by simp [fwdRelEmit] at h⟩
        (sameRel_of_entry g hgr (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun ph _ => by rcases ph with _ | _ | _ | ph <;> rfl) (fun _ _ => rfl))
        (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
          (fun _ _ h => h) (fun _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ _ h => h)
          (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => by simp [pullElemDone] at h))
        (fun r' ph pid' hph h => by
          have heq : gridWaitDone ph (ghostUpdate g r pid (some (.pullLoadSplit 0, Bool.false)) r' pid') = gridWaitDone ph (g r' pid') := by
            by_cases he : r' = r ∧ pid' = pid
            · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; rcases ph with _ | _ | _ | ph <;> rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.gridWaitHist r' ph pid' hph h))
        (fun d s h => by
          have heq : metaWaitDone s (ghostUpdate g r pid (some (.pullLoadSplit 0, Bool.false)) d 0) = metaWaitDone s (g d 0) := by
            by_cases he : d = r ∧ (0 : Fin 2) = pid
            · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.metaWaitHist d s h))
        (fun rl sn h => by
          have heq : relayWaitDone sn (ghostUpdate g r pid (some (.pullLoadSplit 0, Bool.false)) rl 0) = relayWaitDone sn (g rl 0) := by
            by_cases he : rl = r ∧ (0 : Fin 2) = pid
            · rcases he with ⟨rfl, h0⟩; subst h0; rw [ghostUpdate_self, hgr]; rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.relayWaitHist rl sn h))
        (fun d pid' h => by
          by_cases hq : d = r ∧ pid' = pid
          · rcases hq with ⟨rfl, rfl⟩
            exact ⟨iR, c.history.length, hiR, by simp,
              by rw [List.getElem?_append_left hiR]; exact hR, by simp [fwdWaitEmit]⟩
          · simp only [ghostUpdate, if_neg hq] at h; exact lift_pair_append (inv.fwdWaitHist d pid' h))
        (fun _ _ _ ha => by
          simp [Event.accesses] at ha; obtain ⟨rfl, rfl, rfl⟩ := ha
          exact .syncSys (Or.inr (Or.inr ⟨r, pid, rfl⟩)) rfl)
  · -- pullLoadSplit sn
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    have hsn : sn < 2 := hval; cases hfire with | load _ _ _ =>
    let src := rankOf (fin2Of sn) pid
    have hgr2Meta : gridRelDone 1 (g r 0) = Bool.true := by
      rcases fin2_eq_zero_or_one pid with rfl | rfl
      · rw [hgr]; rfl
      · obtain ⟨iR, _, _, hWlen, hR, _⟩ := inv.gridWaitHist r 1 1 (by decide) (by rw [hgr]; rfl)
        exact (inv.gridRelHist r 1 0 (by decide)).mpr ⟨iR, by omega, hR⟩
    have houtDone : outSplitDone src (g r 0) = Bool.true := by
      cases hg' : g r 0 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩; rw [hg'] at hgr2Meta
        cases pc' <;> simp [gridRelDone, ghostRank, pcRank] at hgr2Meta <;> simp [outSplitDone, ghostRank, pcRank] <;> omega
    have hvalEq : decodeNatRes [some (c.mem.cell (outSplitsCell r src))] = p.count src r := by
      rw [inv.memOutSplits r src houtDone]; rfl
    have hrem : pcRem hasInputOff p r pid (.pullLoadSplit sn) =
        pcRem hasInputOff p r pid (.pullLoadOutOff sn (p.count src r)) + 2 := by
      have : sn = 0 ∨ sn = 1 := by omega
      rcases this with rfl | rfl <;> simp [pcRem, tailFromPull, pullSplitCost, src] <;> omega
    have hord : (pid = 0 ∧ ∃ iR < c.history.length, (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .load (outSplitsCell r src) .plain, .noValue⟩])[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 1 0))) ∨
        (pid = 1 ∧ ∃ iR iW, iR < iW ∧ iW < c.history.length ∧
          (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .load (outSplitsCell r src) .plain, .noValue⟩])[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 1 0)) ∧
          (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .load (outSplitsCell r src) .plain, .noValue⟩])[iW]? = some (.issued (tsCta r 1) (gridWaitEmit r 1 1))) := by
      rcases fin2_eq_zero_or_one pid with rfl | rfl
      · obtain ⟨iR, hiR, hR⟩ := (inv.gridRelHist r 1 0 (by decide)).mp hgr2Meta
        exact Or.inl ⟨rfl, iR, hiR, by rw [List.getElem?_append_left hiR]; exact hR⟩
      · obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.gridWaitHist r 1 1 (by decide) (by rw [hgr]; rfl)
        exact Or.inr ⟨rfl, iR, iW, hRW, hWlen,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left hWlen]; exact hW⟩
    exact mkFireLoad inv hgr ⟨hsn, hvalEq⟩ (by dsimp only; rw [hvalEq]; exact hrem)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun ph _ => by rcases ph with _ | _ | _ | ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by rcases ph with _ | _ | _ | ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ _ h => h)
        (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.outMetaR r src pid (Or.inl rfl) rfl rfl rfl hord)
  · -- pullLoadOutOff sn cnt
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨hsn, rfl⟩; cases hfire with | load _ _ _ =>
    let src := rankOf (fin2Of sn) pid
    have hgr2Meta : gridRelDone 1 (g r 0) = Bool.true := by
      rcases fin2_eq_zero_or_one pid with rfl | rfl
      · rw [hgr]; rfl
      · obtain ⟨iR, _, _, hWlen, hR, _⟩ := inv.gridWaitHist r 1 1 (by decide) (by rw [hgr]; rfl)
        exact (inv.gridRelHist r 1 0 (by decide)).mpr ⟨iR, by omega, hR⟩
    have houtDone : outOffDone src (g r 0) = Bool.true := by
      cases hg' : g r 0 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩; rw [hg'] at hgr2Meta
        cases pc' <;> simp [gridRelDone, ghostRank, pcRank] at hgr2Meta <;> simp [outOffDone, ghostRank, pcRank] <;> omega
    have hvalEq : decodeNatRes [some (c.mem.cell (outOffCell r src))] = p.recvOffset r src := by
      rw [inv.memOutOff r src houtDone]; rfl
    let nextPC : TSPC := if 0 < p.count src r * p.H
      then .pullElemLoad sn (p.count src r) (decodeNatRes [some (c.mem.cell (outOffCell r src))]) 0
      else afterPullSplit sn
    have hval' : ValidPC hasInputOff p init r pid nextPC := by
      dsimp only [nextPC]; split_ifs with hpos
      · exact ⟨hsn, rfl, hvalEq, hpos⟩
      · unfold afterPullSplit; split_ifs with h1 <;> (simp [ValidPC]; try omega)
    have hrem : pcRem hasInputOff p r pid (.pullLoadOutOff sn (p.count src r)) =
        pcRem hasInputOff p r pid nextPC + 2 := by
      dsimp only [nextPC]; by_cases hpos : 0 < p.count src r * p.H
      · simp only [hpos, ↓reduceIte, pcRem]; omega
      · have h0 : p.count src r * p.H = 0 := by omega
        simp only [pcRem, h0, Nat.mul_zero, Nat.add_zero]
        unfold afterPullSplit; by_cases h1 : sn + 1 < 2
        · have : sn = 0 := by omega
          subst this; simp; omega
        · have : sn = 1 := by omega
          subst this; simp [tailFromPull]; omega
    have hord : (pid = 0 ∧ ∃ iR < c.history.length, (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .load (outOffCell r src) .plain, .noValue⟩])[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 1 0))) ∨
        (pid = 1 ∧ ∃ iR iW, iR < iW ∧ iW < c.history.length ∧
          (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .load (outOffCell r src) .plain, .noValue⟩])[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 1 0)) ∧
          (c.history ++ [Occurrence.issued (tsCta r pid) ⟨tsCta r pid, .access .load (outOffCell r src) .plain, .noValue⟩])[iW]? = some (.issued (tsCta r 1) (gridWaitEmit r 1 1))) := by
      rcases fin2_eq_zero_or_one pid with rfl | rfl
      · obtain ⟨iR, hiR, hR⟩ := (inv.gridRelHist r 1 0 (by decide)).mp hgr2Meta
        exact Or.inl ⟨rfl, iR, hiR, by rw [List.getElem?_append_left hiR]; exact hR⟩
      · obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.gridWaitHist r 1 1 (by decide) (by rw [hgr]; rfl)
        exact Or.inr ⟨rfl, iR, iW, hRW, hWlen,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left hWlen]; exact hW⟩
    exact mkFireLoad inv hgr hval' hrem
      (sameRel_of_entry g hgr
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterPullSplit; split_ifs <;> rfl))
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterPullSplit; split_ifs <;> rfl))
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl))
      (sameData_of_entry p g hgr
        (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
        (fun _ _ _ _ _ => rfl) (fun _ _ _ _ _ _ _ => rfl)
        (fun s' k hp hk h => by
          dsimp only [nextPC] at h; split_ifs at h with hpos
          · simp only [pullElemDone, decide_eq_true_eq] at h ⊢
            rcases h with hlt | ⟨_, h0⟩
            · exact hlt
            · omega
          · have hneS : nodeOf s' ≠ fin2Of sn := by
              intro hEq; have hsEq : s' = src := by rw [← rankOf_node_local s', hEq, hp]
              rw [hsEq] at hk; dsimp only [src] at hk hpos; omega
            unfold afterPullSplit at h; split_ifs at h with h1
            · simp only [pullElemDone, decide_eq_true_eq] at h ⊢
              have : (nodeOf s').val ≠ sn := fun hEq => hneS (Fin.ext (by rw [hEq, fin2Of_val_lt hsn]))
              omega
            · simp only [pullElemDone, decide_eq_true_eq] at h ⊢
              have : sn = 1 := by omega
              have hne : (nodeOf s').val ≠ 1 := fun hEq => hneS (Fin.ext (by rw [hEq, fin2Of_val_lt hsn, this]))
              have := (nodeOf s').isLt; omega))
      (.outMetaR r src pid (Or.inr rfl) rfl rfl rfl hord)
  · -- pullElemLoad sn cnt outOff i
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨hsn, rfl, rfl, hi⟩; cases hfire with | load _ _ _ =>
    let src := rankOf (fin2Of sn) pid
    obtain ⟨iR, iW, hRW, hWlen, hR, hW⟩ := inv.fwdWaitHist r pid (by rw [hgr]; rfl)
    have hrelDone : fwdRelDone (localRankOf r) (g (rankOf (nodeOf r) pid) 0) = Bool.true :=
      (inv.fwdRelHist (rankOf (nodeOf r) pid) (localRankOf r)).mpr ⟨iR, by omega, hR⟩
    have helemDone : hop2ElemDone (localRankOf r) (nodeOf src) i (g (relayOf src (nodeOf r)) 0) = Bool.true := by
      have hrlEq : relayOf src (nodeOf r) = rankOf (nodeOf r) pid := by simp [relayOf, src]
      rw [hrlEq]
      cases hg' : g (rankOf (nodeOf r) pid) 0 with
      | none => rfl
      | some pb =>
        rcases pb with ⟨pc', b'⟩; rw [hg'] at hrelDone
        cases pc' <;> simp only [fwdRelDone, ghostRank, pcRank, decide_eq_true_eq] at hrelDone <;>
          simp only [hop2ElemDone, ghostRank, pcRank, decide_eq_true_eq] <;> omega
    have hqEq : recvCell r ((src.val * p.maxNumToken) * p.H + i) = p.recvDataCell 0 src r i :=
      recvDataCell_eq p src r i
    have hvalEq : decodeCellRes [some (c.mem.cell (recvCell r ((src.val * p.maxNumToken) * p.H + i)))] =
        init.cell (p.sendDataCell src r i) := by
      rw [hqEq, inv.memFwdData src r i hi helemDone]; rfl
    exact mkFireLoad inv hgr ⟨hsn, rfl, rfl, hi, hvalEq⟩ (by simp [pcRem]; omega)
      (sameRel_of_entry g hgr (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun ph _ => by rcases ph with _ | _ | _ | ph <;> rfl) (fun _ _ => rfl))
      (sameWait_of_entry g hgr (fun ph _ => by rcases ph with _ | _ | _ | ph <;> rfl) (fun _ _ => rfl) (fun _ _ => rfl) rfl)
      (sameData_of_entry p g hgr (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
        (fun _ _ h => h) (fun _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ h => h) (fun _ _ _ _ h => h)
        (fun _ _ _ _ _ _ h => h) (fun _ _ _ _ h => h))
      (.fwdDataR src r i hi hqEq (by simp [Occurrence.program?, src, localRankOf_rankOf]) rfl rfl iR iW hRW hWlen
        (by rw [List.getElem?_append_left (by omega)]; simpa [relayOf, src] using hR)
        (by rw [List.getElem?_append_left hWlen]; simpa [src, localRankOf_rankOf] using hW))
  · -- pullElemStore sn cnt outOff i val
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨hsn, rfl, rfl, hi, rfl⟩; cases hfire with | store _ _ _ _ =>
    let src := rankOf (fin2Of sn) pid
    let nextPC : TSPC := if i + 1 < p.count src r * p.H
      then .pullElemLoad sn (p.count src r) (p.recvOffset r src) (i + 1)
      else afterPullSplit sn
    have hval' : ValidPC hasInputOff p init r pid nextPC := by
      dsimp only [nextPC]; split_ifs with h1
      · exact ⟨hsn, rfl, rfl, h1⟩
      · unfold afterPullSplit; split_ifs with h2 <;> (simp [ValidPC]; try omega)
    have hrem : pcRem hasInputOff p r pid (.pullElemStore sn (p.count src r) (p.recvOffset r src) i (init.cell (p.sendDataCell src r i))) =
        pcRem hasInputOff p r pid nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : i + 1 < p.count src r * p.H
      · simp only [h1, ↓reduceIte, pcRem]; omega
      · have h0 : p.count src r * p.H - (i + 1) = 0 := by omega
        simp only [h1, ↓reduceIte, pcRem, h0, Nat.mul_zero, Nat.add_zero]
        unfold afterPullSplit; by_cases h2 : sn + 1 < 2
        · have : sn = 0 := by omega
          subst this; simp; omega
        · have : sn = 1 := by omega
          subst this; simp [tailFromPull]; omega
    have hqEq : outputCell r (p.recvOffset r src * p.H + i) = p.outputDataCell src r i := rfl
    refine mkFirePlainStore inv hgr hval' hrem rfl
      (Or.inr (Or.inr (Or.inr (Or.inl ⟨src, r, i, hi, Or.inr (Or.inr hqEq)⟩)))) ⟨(by reg_ne), (by reg_ne)⟩
      (sameRel_of_entry g hgr
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterPullSplit; split_ifs <;> rfl))
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> (try rfl) <;> (unfold afterPullSplit; split_ifs <;> rfl))
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> (try rfl); unfold afterPullSplit; split_ifs <;> rfl))
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memPerNode r' d; by_cases he : r' = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun r' d h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memInOff r' d; refine h.imp id fun h2 => ?_; by_cases he : r' = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h2)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvSplits d s; by_cases he : s = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRecvOff d s; by_cases he : s = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutSplits d s; by_cases he : d = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun d s h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memOutOff d s; by_cases he : d = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨rfl, h0⟩; subst h0; rw [hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun rl sn' lr' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelaySplits rl sn' lr'; by_cases he : rankOf sn' (localRankOf rl) = r ∧ (1 : Fin 2) = pid
        · rcases he with ⟨h1, h2⟩; subst h2; rw [h1, hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun rl sn' lr' h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelayOff rl sn' lr'; by_cases he : rankOf sn' (localRankOf rl) = r ∧ (1 : Fin 2) = pid
        · rcases he with ⟨h1, h2⟩; subst h2; rw [h1, hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memRelayData s d k hk; by_cases he : s = r ∧ (1 : Fin 2) = pid
        · rcases he with ⟨rfl, h2⟩; subst h2; rw [hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun s d k hk h => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; apply inv.memFwdData s d k hk; by_cases he : relayOf s (nodeOf d) = r ∧ (0 : Fin 2) = pid
        · rcases he with ⟨h1, h2⟩; subst h2; rw [h1, hgr]; rfl
        · simpa [ghostUpdate, if_neg he] using h)
      (fun s d k hk h => by
        rw [hqEq]
        by_cases hq : p.outputDataCell s d k = p.outputDataCell src r i
        · obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk hi hq; rw [w.read_same]
        · rw [w.read_other _ _ _ _ hq]; apply inv.memOutData s d k hk
          by_cases hp : d = r ∧ localRankOf s = pid
          · rcases hp with ⟨rfl, hlr⟩
            rw [hlr, ghostUpdate_self] at h; rw [hlr, hgr]
            simp only [pullElemDone, decide_eq_true_eq]
            dsimp only [nextPC] at h; split_ifs at h with h1
            · simp only [pullElemDone, decide_eq_true_eq] at h
              rcases h with hlt | ⟨hs', hik⟩
              · exact Or.inl hlt
              · have hsEq : s = src := by
                  rw [← rankOf_node_local s, hlr]; congr 1; exact Fin.ext (by rw [hs', fin2Of_val_lt hsn])
                have hne : k ≠ i := fun heq => hq (by rw [hsEq, heq])
                exact Or.inr ⟨hs', by omega⟩
            · unfold afterPullSplit at h; split_ifs at h with h2
              · simp only [pullElemDone, decide_eq_true_eq] at h
                by_cases hs' : (nodeOf s).val = sn
                · have hsEq : s = src := by
                    rw [← rankOf_node_local s, hlr]; congr 1; exact Fin.ext (by rw [hs', fin2Of_val_lt hsn])
                  have hne : k ≠ i := fun heq => hq (by rw [hsEq, heq])
                  rw [hsEq] at hk; dsimp only [src] at hk h1; exact Or.inr ⟨hs', by omega⟩
                · exact Or.inl (by omega)
              · have : sn = 1 := by omega
                by_cases hs' : (nodeOf s).val = sn
                · have hsEq : s = src := by
                    rw [← rankOf_node_local s, hlr]; congr 1; exact Fin.ext (by rw [hs', fin2Of_val_lt hsn])
                  have hne : k ≠ i := fun heq => hq (by rw [hsEq, heq])
                  rw [hsEq] at hk; dsimp only [src] at hk h1; exact Or.inr ⟨hs', by omega⟩
                · have := (nodeOf s).isLt; exact Or.inl (by omega)
          · simpa [ghostUpdate, if_neg hp] using h)
      (.outDataW src r i hi hqEq (by simp [Occurrence.program?, src, localRankOf_rankOf]) rfl rfl)
  · -- compRel d
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hd⟩; cases hfire with | store _ _ _ _ =>
    let nextPC : TSPC := if d + 1 < 4 then .compRel (d + 1) else .compWait 0
    have hnotRel0 : compRelDone (fin4Of d) (g r 0) = Bool.false := by
      rw [hgr]; simp [compRelDone, fin4Of_val_lt hd]
    have hnoPrior : ∀ (i : Nat) (occ : Occurrence) (ak : AccessKind) (m : Mode), c.history[i]? = some occ → occ.access (tsCompFlagCell (fin4Of d) r) ak m → ak.writes = Bool.true → False := by
      intro i occ ak m hi hacc hw
      have hrel := (inv.flagWriteImpliesRel i occ _ ak m hi hacc hw).2.2.2.2 (fin4Of d) r rfl
      rw [hnotRel0] at hrel; cases hrel
    have hval' : ValidPC hasInputOff p init r 0 nextPC := by
      dsimp only [nextPC]; split_ifs with h1 <;> exact ⟨rfl, by omega⟩
    have hrem : pcRem hasInputOff p r 0 (.compRel d) = pcRem hasInputOff p r 0 nextPC + 2 := by
      dsimp only [nextPC]; by_cases h1 : d + 1 < 4
      · simp [h1, pcRem]; omega
      · have : d = 3 := by omega
        subst this; simp [pcRem]
    refine mkFireFlagRel inv hgr hval' hrem rfl
      (tsTouched_meta_comp ⟨fin4Of d, r, Or.inr rfl⟩) hnoPrior
      (sameData_of_entry p g hgr
        (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
        (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun h => by cases h) (fun h => by cases h)
        (fun h => by cases h) (fun _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl))
      (sameWait_of_entry g hgr
        (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
        (by dsimp only [nextPC]; split_ifs <;> rfl))
      (fun d' s => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : metaRelDone d' (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = metaRelDone d' (g s 0) := by
          by_cases hs : s = r
          · subst hs; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hs]
        rw [heq]; exact inv.memMetaFlag d' s)
      (fun rl sn => by rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]; simp [ghostUpdate]; exact inv.memRelayFlag rl sn)
      (fun d' lr => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : fwdRelDone (localRankOf d') (ghostUpdate g r 0 (some (nextPC, Bool.false)) (rankOf (nodeOf d') lr) 0) =
                   fwdRelDone (localRankOf d') (g (rankOf (nodeOf d') lr) 0) := by
          by_cases hr : rankOf (nodeOf d') lr = r
          · rw [hr, ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hr]
        rw [heq]; exact inv.memFwdFlag d' lr)
      (fun r' ph hph pid' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by reg_ne))]
        have heq : gridRelDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridRelDone ph (g r' pid') := by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; exact inv.memGridFlag r' ph hph pid')
      (fun d' s => by
        by_cases hq : tsCompFlagCell d' s = tsCompFlagCell (fin4Of d) r
        · obtain ⟨rfl, rfl⟩ := tsCompFlagCell_inj hq
          rw [w.read_same, ghostUpdate_self]
          have hT : compRelDone (fin4Of d) (some (nextPC, Bool.false)) = Bool.true := by
            dsimp only [nextPC]; split_ifs <;> simp [compRelDone, ghostRank, pcRank, fin4Of_val_lt hd]
          rw [hT]; rfl
        · rw [w.read_other _ _ _ _ hq]
          have heq : compRelDone d' (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = compRelDone d' (g s 0) := by
            by_cases hs : s = r
            · subst hs; rw [ghostUpdate_self, hgr]
              have hne : d'.val ≠ d := fun heq => hq (by congr 1; exact Fin.ext (by rw [heq, fin4Of_val_lt hd]))
              dsimp only [nextPC]; split_ifs with h1
              · simp only [compRelDone]; exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
              · simp only [compRelDone, ghostRank, pcRank]; have := d'.isLt
                exact Bool.eq_iff_iff.mpr (by simp only [decide_eq_true_eq]; omega)
            · simp [ghostUpdate, hs]
          rw [heq]; exact inv.memCompFlag d' s)
      (fun r' ph pid' hph => by
        have heq : gridRelDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridRelDone ph (g r' pid') := by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
          · simp [ghostUpdate, if_neg h]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.gridRelHist r' ph pid' hph).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.gridRelHist r' ph pid' hph).mpr ⟨i, hlt, hi'⟩
          · simp [gridRelEmit, tsCompFlagCell, tsGridFlagCell] at hEq)
      (fun s d' => by
        have heq : metaRelDone d' (ghostUpdate g r 0 (some (nextPC, Bool.false)) s 0) = metaRelDone d' (g s 0) := by
          by_cases hs : s = r
          · subst hs; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hs]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.metaRelHist s d').mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.metaRelHist s d').mpr ⟨i, hlt, hi'⟩
          · simp [metaRelEmit, tsCompFlagCell, tsMetaFlagCell] at hEq)
      (fun s tn => by
        simp only [ghostUpdate_ne g _ (Or.inr (show (1 : Fin 2) ≠ 0 by decide))]
        constructor
        · intro h; exact lift_exists_append ((inv.relayRelHist s tn).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.relayRelHist s tn).mpr ⟨i, hlt, hi'⟩
          · simp [relayRelEmit, tsCompFlagCell, tsRelayFlagCell] at hEq)
      (fun rl lr => by
        have heq : fwdRelDone lr (ghostUpdate g r 0 (some (nextPC, Bool.false)) rl 0) = fwdRelDone lr (g rl 0) := by
          by_cases hr : rl = r
          · subst hr; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
          · simp [ghostUpdate, hr]
        rw [heq]; constructor
        · intro h; exact lift_exists_append ((inv.fwdRelHist rl lr).mp h)
        · rintro ⟨i, _, hi⟩
          rcases getElem?_append_cases hi with ⟨hlt, hi'⟩ | ⟨_, hEq⟩
          · exact (inv.fwdRelHist rl lr).mpr ⟨i, hlt, hi'⟩
          · simp [fwdRelEmit, tsCompFlagCell, tsFwdFlagCell] at hEq)
      ⟨fun d' s h => by
        by_cases hs : s = r
        · subst hs; rw [ghostUpdate_self]; dsimp only [nextPC]; split_ifs <;> rfl
        · simpa [ghostUpdate, hs] using h,
       fun tn s h => by simpa [ghostUpdate] using h,
       fun lr rl h => by
         by_cases hr : rl = r
         · subst hr; rw [ghostUpdate_self]; dsimp only [nextPC]; split_ifs <;> rfl
         · simpa [ghostUpdate, hr] using h,
       fun ph r' pid' hph h => by
        by_cases he : r' = r ∧ pid' = 0
        · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self]; rw [hgr] at h; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> exact h
        · simpa [ghostUpdate, if_neg he] using h,
       fun d' s h => by
        by_cases hs : s = r
        · subst hs; rw [ghostUpdate_self]; rw [hgr] at h; simp only [compRelDone, decide_eq_true_eq] at h
          dsimp only [nextPC]; split_ifs <;> simp only [compRelDone, ghostRank, pcRank, decide_eq_true_eq] <;> omega
        · simpa [ghostUpdate, hs] using h⟩
      ⟨fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun _ _ _ _ h => (addr_ne_of_region (by reg_ne) h).elim,
       fun d' s h => by
        obtain ⟨rfl, rfl⟩ := tsCompFlagCell_inj h.symm
        rw [ghostUpdate_self]; dsimp only [nextPC]; split_ifs <;> simp [compRelDone, ghostRank, pcRank, fin4Of_val_lt hd]⟩
      (.syncSys (Or.inl ⟨fin4Of d, r, Or.inr rfl⟩) rfl)
  · -- compWait s
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, rfl⟩ := hnext
    rcases hval with ⟨rfl, hs⟩
    cases hfire with
    | wait _ _ _ _ =>
      let nextPC : TSPC := if s + 1 < 4 then .compWait (s + 1) else .done
      have hval' : ValidPC hasInputOff p init r 0 nextPC := by
        dsimp only [nextPC]; split_ifs with h1
        · exact ⟨rfl, h1⟩
        · trivial
      have hrem : pcRem hasInputOff p r 0 (.compWait s) = pcRem hasInputOff p r 0 nextPC + 2 := by
        dsimp only [nextPC]; by_cases h1 : s + 1 < 4
        · simp [h1, pcRem]; omega
        · have : s = 3 := by omega
          subst this; simp [pcRem]
      refine mkFireNoMem inv hgr hval' hrem
        (fun _ _ _ ha => by simp [Event.accesses] at ha; obtain ⟨rfl, _, _⟩ := ha; rfl)
        ⟨fun _ _ _ h => by simp [gridRelEmit] at h, fun _ _ h => by simp [metaRelEmit] at h,
         fun _ _ h => by simp [relayRelEmit] at h, fun _ _ h => by simp [fwdRelEmit] at h⟩
        (sameRel_of_entry g hgr
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl) (fun h => by cases h)
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl)
          (fun ph _ => by dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl)
          (fun _ _ => by dsimp only [nextPC]; split_ifs <;> rfl))
        (sameData_of_entry p g hgr
          (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
          (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun h => by cases h) (fun h => by cases h)
          (fun h => by cases h) (fun _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl))
        (fun r' ph pid' hph h => by
          have heq : gridWaitDone ph (ghostUpdate g r 0 (some (nextPC, Bool.false)) r' pid') = gridWaitDone ph (g r' pid') := by
            by_cases he : r' = r ∧ pid' = 0
            · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; rcases ph with _ | _ | _ | ph <;> split_ifs <;> rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.gridWaitHist r' ph pid' hph h))
        (fun d s' h => by
          have heq : metaWaitDone s' (ghostUpdate g r 0 (some (nextPC, Bool.false)) d 0) = metaWaitDone s' (g d 0) := by
            by_cases hd : d = r
            · subst hd; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
            · simp [ghostUpdate, hd]
          rw [heq] at h; exact lift_pair_append (inv.metaWaitHist d s' h))
        (fun rl sn h => by
          have heq : relayWaitDone sn (ghostUpdate g r 0 (some (nextPC, Bool.false)) rl 0) = relayWaitDone sn (g rl 0) := by
            by_cases hr : rl = r
            · subst hr; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
            · simp [ghostUpdate, hr]
          rw [heq] at h; exact lift_pair_append (inv.relayWaitHist rl sn h))
        (fun d pid' h => by
          have heq : fwdWaitDone (ghostUpdate g r 0 (some (nextPC, Bool.false)) d pid') = fwdWaitDone (g d pid') := by
            by_cases he : d = r ∧ pid' = 0
            · rcases he with ⟨rfl, rfl⟩; rw [ghostUpdate_self, hgr]; dsimp only [nextPC]; split_ifs <;> rfl
            · simp [ghostUpdate, if_neg he]
          rw [heq] at h; exact lift_pair_append (inv.fwdWaitHist d pid' h))
        (fun _ _ _ ha => by
          simp [Event.accesses] at ha; obtain ⟨rfl, rfl, rfl⟩ := ha
          exact .syncSys (Or.inl ⟨r, fin4Of s, Or.inr rfl⟩) rfl)

/-! ## 5. Top-level `InvAt.step`, `InvAt.of_run`, `RunInv.of_run`, and `ts_step_bound` -/

theorem InvAt.step {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c c' : Config TSPC} {ch : Choice}
    (hfits : p.FitsRelay) (hH : 0 < p.H)
    (inv : InvAt hasInputOff p w init g c)
    (hst : step (tsLaunch hasInputOff p w) c ch c') :
    ∃ g', InvAt hasInputOff p w init g' c' ∧
      totalBudget hasInputOff p g = totalBudget hasInputOff p g' + 1 := by
  cases hst with
  | segment atPC hseg _ _ hrun =>
    exact inv.step_segment atPC hseg.symm hrun rfl
  | deliver hmem _ _ _ _ _ _ =>
    rw [inv.noPending] at hmem; simp at hmem
  | @fire a e es k final vs atPC _ fg =>
    have hpcA := inv.pcs a
    rw [atPC] at hpcA
    cases hc : tsCtaOf a with
    | none => rw [hc] at hpcA; cases hpcA
    | some rp =>
      rcases rp with ⟨r, pid⟩
      rw [hc] at hpcA; dsimp only at hpcA
      have haEq := tsCtaOf_eq_some hc
      subst haEq
      cases hg : g r pid with
      | none => rw [hg] at hpcA; simp [ghostCursor] at hpcA
      | some pb =>
        rcases pb with ⟨pc, b⟩
        cases b
        · rw [hg] at hpcA; simp [ghostCursor] at hpcA
        ·
          rw [hg] at hpcA; simp only [ghostCursor] at hpcA
          cases hne : tsStepNext hasInputOff normalCfg p r pid pc with
          | finish => rw [hne] at hpcA; simp [Next.cursor] at hpcA
          | emitGroup h0 t0 k0 =>
            rw [hne] at hpcA; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcA
            obtain ⟨rfl, rfl, rfl⟩ := hpcA
            obtain ⟨rfl, _, _⟩ := tsStepNext_emits_self hasInputOff normalCfg p r pid pc hne
            obtain ⟨mem', pend', v, hfire, hfin, rfl⟩ := fireGroup_singleton fg
            rw [hfin]
            cases pc with
            | done =>
              have hv := inv.valid r pid; rw [hg] at hv; exact (hv.2 rfl).elim
            | p1StorePerNode0 _ | p1LoadPerNode _ | p1StorePerNode1 _ _ | p1ScanInLoad _ _ | p1ScanInStore _ _ _ =>
              exact ⟨_, inv_step_fire_p1 inv hg (by simp) hne hfire⟩
            | gridRel _ | gridWait _ =>
              exact ⟨_, inv_step_fire_grid inv hg (by simp) hne hfire⟩
            | exLoadSplit _ | exLoadPerNodeOff _ _ | exStoreSplit _ _ _ | exStoreOff _ _
            | metaRel _ | metaWait _ | outScanLoad _ _ | outScanStoreSplit _ _ _ | outScanStoreOff _ _ _ =>
              exact ⟨_, inv_step_fire_meta inv hg (by simp) hne hfire⟩
            | hop1LoadSplit _ _ | hop1LoadInOff _ _ _ | hop1LoadPerNodeOff _ _ _ _
            | hop1StoreRelaySplit _ _ _ _ _ | hop1StoreRelayOff _ _ _ _ _
            | hop1ElemLoad _ _ _ _ _ _ | hop1ElemStore _ _ _ _ _ _ _ | relayRel _ =>
              exact ⟨_, inv_step_fire_hop1 hfits hH inv hg (by simp) hne hfire⟩
            | relayWait _ | hop2LoadSplit _ _ | hop2LoadOff _ _ _
            | hop2ElemLoad _ _ _ _ _ | hop2ElemStore _ _ _ _ _ _ | fwdRel _ =>
              exact ⟨_, inv_step_fire_hop2 hfits hH inv hg (by simp) hne hfire⟩
            | fwdWait | pullLoadSplit _ | pullLoadOutOff _ _ | pullElemLoad _ _ _ _
            | pullElemStore _ _ _ _ _ | compRel _ | compWait _ =>
              exact ⟨_, inv_step_fire_pull_comp hH inv hg (by simp) hne hfire⟩

theorem InvAt.of_run_from {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c₁ c₂ : Config TSPC} {sched : Schedule}
    (hfits : p.FitsRelay) (hH : 0 < p.H)
    (inv : InvAt hasInputOff p w init g c₁)
    (run : Run (tsLaunch hasInputOff p w) c₁ sched c₂) :
    ∃ g₂, InvAt hasInputOff p w init g₂ c₂ ∧
      totalBudget hasInputOff p g = totalBudget hasInputOff p g₂ + sched.length := by
  induction run generalizing g with
  | nil => exact ⟨g, inv, by simp⟩
  | cons st _ ih =>
    obtain ⟨g', inv', hdec⟩ := inv.step hfits hH st
    obtain ⟨g₂, inv₂, hlen⟩ := ih inv'
    exact ⟨g₂, inv₂, by simp only [List.length_cons]; omega⟩

theorem InvAt.of_run {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {sched : Schedule} {c : Config TSPC}
    (hfits : p.FitsRelay) (hH : 0 < p.H) (hpre : TSPre hasInputOff p init)
    (run : Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched c) :
    ∃ g, InvAt hasInputOff p w init g c ∧
      tsStepBound hasInputOff p = totalBudget hasInputOff p g + sched.length :=
  (InvAt.initial hasInputOff p w hpre).of_run_from hfits hH run

theorem RunInv.of_run {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {sched : Schedule} {c : Config TSPC}
    (hfits : p.FitsRelay) (hH : 0 < p.H) (hpre : TSPre hasInputOff p init)
    (run : Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched c) :
    RunInv hasInputOff p w init c :=
  let ⟨g, inv, _⟩ := InvAt.of_run hfits hH hpre run
  ⟨g, inv⟩

/-- Closed-form universal step bound for `tsLaunch hasInputOff p w` (both `hasInputOff` routes). -/
theorem ts_step_bound {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {sched : Schedule} {c : Config TSPC}
    (hfits : p.FitsRelay) (hH : 0 < p.H) (hpre : TSPre hasInputOff p init)
    (run : Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched c) :
    sched.length ≤ tsStepBound hasInputOff p := by
  obtain ⟨g, _, hEq⟩ := InvAt.of_run hfits hH hpre run
  omega

#axiomsClean ts_step_bound
/--
info: Trust assumptions used by ts_step_bound:
  none
-/
#guard_msgs in #print_trust_assumptions ts_step_bound

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
