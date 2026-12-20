import bench.tilelang.moe.moe_reduce_ar.Inv
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.22 (`#287`): TileScale `moe_reduce_ar` — Step Preservation (`InvStep.lean`)

Proves `inv_step` and `run_inv`: every `step` (and therefore every `Run`) of
`tsLaunch .sys true reach w vals` from `ClearedTSFlags s₀` preserves `TSInvAt`.
-/

namespace VeriTile.Bench.TileScale.MoeReduceAR.Proof

open VeriTile VeriTile.Triton VeriTile.Dist

noncomputable section

/-! ## 1. Small Phase & Occurrence Helpers -/

private theorem phase_mono_occ {ph ph' : PhaseState} {x : Occurrence} (hk : OccKind ph x)
    (hStore : ∀ r s, (ph.stP r s).isPostStore = Bool.true → (ph'.stP r s).isPostStore = Bool.true)
    (hRmw : ∀ r s, (ph.stP r s).isPostRmw = Bool.true → (ph'.stP r s).isPostRmw = Bool.true)
    (hFlag : ∀ r s, (ph.stP r s).isPostFlag = Bool.true → (ph'.stP r s).isPostFlag = Bool.true)
    (hReset : ∀ r s, (ph.stP r s).isPostReset = Bool.true → (ph'.stP r s).isPostReset = Bool.true)
    (hWaitF : ∀ r, (ph.stC r).isPostWaitFlag = Bool.true → (ph'.stC r).isPostWaitFlag = Bool.true)
    (hLocR : ∀ r, (ph.stC r).isPostLocalReduce = Bool.true → (ph'.stC r).isPostLocalReduce = Bool.true)
    (hPub : ∀ r, (ph.stC r).isPostPubReady = Bool.true → (ph'.stC r).isPostPubReady = Bool.true)
    (hWaitP : ∀ r, (ph.stC r).isPostWaitPeer = Bool.true → (ph'.stC r).isPostWaitPeer = Bool.true)
    (hDone : ∀ r, ph.stC r = .c7_done → ph'.stC r = .c7_done) :
    OccKind ph' x := by
  cases hk with
  | idle a => exact .idle a
  | prodStore r s h => exact .prodStore r s (hStore r s h)
  | prodRmw r s h => exact .prodRmw r s (hRmw r s h)
  | prodFlag r s h => exact .prodFlag r s (hFlag r s h)
  | prodReset r s h => exact .prodReset r s (hReset r s h)
  | consWaitFlag r h => exact .consWaitFlag r (hWaitF r h)
  | consLocalReduce r h => exact .consLocalReduce r (hLocR r h)
  | consPubReady r h => exact .consPubReady r (hPub r h)
  | consWaitPeer r h => exact .consWaitPeer r (hWaitP r h)
  | consAllReduce r h => exact .consAllReduce r (hDone r h)

private theorem getElem?_append_cases {α : Type} {xs : List α} {y : α} {i : Nat} {x : α}
    (h : (xs ++ [y])[i]? = some x) :
    (i < xs.length ∧ xs[i]? = some x) ∨ (i = xs.length ∧ x = y) := by
  by_cases hlt : i < xs.length
  · rw [List.getElem?_append_left hlt] at h
    exact Or.inl ⟨hlt, h⟩
  · have hge : xs.length ≤ i := Nat.le_of_not_lt hlt
    rw [List.getElem?_append_right hge] at h
    cases hi : i - xs.length with
    | zero =>
      rw [hi] at h; simp at h
      exact Or.inr ⟨by omega, h.symm⟩
    | succ k =>
      rw [hi] at h; simp at h

private theorem getElem?_append_old {α : Type} {xs : List α} {y : α} {i : Nat} {x : α}
    (h : xs[i]? = some x) : (xs ++ [y])[i]? = some x := by
  have hi : i < xs.length := (List.getElem?_eq_some_iff.mp h).1
  rw [List.getElem?_append_left hi]
  exact h

private theorem getElem?_append_last {α : Type} (xs : List α) (y : α) :
    (xs ++ [y])[xs.length]? = some y := by
  rw [List.getElem?_append_right (Nat.le_refl _)]
  simp

private theorem hist_lt_of_getElem? {h : History} {i : Nat} {x : Occurrence}
    (hx : h[i]? = some x) : i < h.length :=
  (List.getElem?_eq_some_iff.mp hx).1

private theorem fireGroup_singleton_inv {l : Launch PC} {a : Agent} {m final : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e] final vs) :
    ∃ mem' pend' v,
      Fire l m e mem' pend' v ∧
      final = ⟨mem', m.history ++ [.issued a e], pend'⟩ ∧
      vs = [v] := by
  cases fg with
  | cons _ _ _ hf tail =>
    cases tail with
    | nil => exact ⟨_, _, _, hf, rfl, rfl⟩

/-- Every occurrence in a history before `prodReset` on rank `r` extends release on `cntAddr r`. -/
private theorem occKind_extendsRelease_cnt {ph : PhaseState} {r : Fin 2}
    (hNoReset : ∀ s : Fin 2, (ph.stP r s).isPostReset = Bool.false)
    {x : Occurrence} (hk : OccKind ph x) :
    x.extendsRelease (.word (cntAddr r)) := by
  intro k m hacc hw
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [cntAddr, gemmAddr] at hr)
  | prodRmw _ _ _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc
    exact ⟨rfl, .gpu, .acqRel, rfl⟩
  | prodFlag _ _ _ =>
    simp [Occurrence.access, prodFlagEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [cntAddr, flagAddr] at hr
  | prodReset r' s' hPost =>
    simp [Occurrence.access, prodResetEmit, Event.accesses] at hacc
    have hrEq : r = r' := cntAddr_inj hacc.2.1
    subst hrEq
    rw [hNoReset s'] at hPost; cases hPost
  | consWaitFlag _ _ =>
    simp [Occurrence.access, consWaitFlagEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consLocalReduce _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consLocalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [cntAddr, reduceAddr] at hr)
  | consPubReady _ _ =>
    simp [Occurrence.access, consPubReadyEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [cntAddr, topkDoneAddr] at hr
  | consWaitPeer _ _ =>
    simp [Occurrence.access, consWaitPeerEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consAllReduce _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [cntAddr, outAddr] at hr)

/-- Only `prodFlagEmit r s` writes `flagAddr r`. -/
private theorem occKind_writes_flag {ph : PhaseState} {r : Fin 2} {x : Occurrence}
    (hk : OccKind ph x) {k m} (hacc : x.access (flagAddr r) k m) (hw : k.writes = Bool.true) :
    ∃ s, x = .issued (tsProd r s) (prodFlagEmit r s) := by
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [flagAddr, gemmAddr] at hr)
  | prodRmw _ _ _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [flagAddr, cntAddr] at hr
  | prodFlag r' s' _ =>
    simp [Occurrence.access, prodFlagEmit, Event.accesses] at hacc
    have hrEq : r = r' := flagAddr_inj hacc.2.1
    subst hrEq
    exact ⟨s', rfl⟩
  | prodReset _ _ _ =>
    simp [Occurrence.access, prodResetEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [flagAddr, cntAddr] at hr
  | consWaitFlag _ _ =>
    simp [Occurrence.access, consWaitFlagEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consLocalReduce _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consLocalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [flagAddr, reduceAddr] at hr)
  | consPubReady _ _ =>
    simp [Occurrence.access, consPubReadyEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [flagAddr, topkDoneAddr] at hr
  | consWaitPeer _ _ =>
    simp [Occurrence.access, consWaitPeerEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consAllReduce _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [flagAddr, outAddr] at hr)

/-- Only `consPubReadyEmit .sys src` writes `topkDoneAddr (otherRank src) src`. -/
private theorem occKind_writes_topkDone {ph : PhaseState} {dst src : Fin 2} {x : Occurrence}
    (hk : OccKind ph x) {k m} (hacc : x.access (topkDoneAddr dst src) k m) (hw : k.writes = Bool.true) :
    dst = otherRank src ∧ x = .issued (tsCons src) (consPubReadyEmit .sys src) := by
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [topkDoneAddr, gemmAddr] at hr)
  | prodRmw _ _ _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [topkDoneAddr, cntAddr] at hr
  | prodFlag _ _ _ =>
    simp [Occurrence.access, prodFlagEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [topkDoneAddr, flagAddr] at hr
  | prodReset _ _ _ =>
    simp [Occurrence.access, prodResetEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [topkDoneAddr, cntAddr] at hr
  | consWaitFlag _ _ =>
    simp [Occurrence.access, consWaitFlagEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consLocalReduce _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consLocalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [topkDoneAddr, reduceAddr] at hr)
  | consPubReady r' _ =>
    simp [Occurrence.access, consPubReadyEmit, Event.accesses] at hacc
    obtain ⟨hd, hs⟩ := topkDoneAddr_inj hacc.2.1
    subst hs; exact ⟨hd, rfl⟩
  | consWaitPeer _ _ =>
    simp [Occurrence.access, consWaitPeerEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consAllReduce _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [topkDoneAddr, outAddr] at hr)

private theorem occKind_prodRmw_inv {ph : PhaseState} {r s : Fin 2}
    (hk : OccKind ph (.issued (tsProd r s) (prodRmwEmit Bool.true r s))) :
    (ph.stP r s).isPostRmw = Bool.true := by
  generalize heq : Occurrence.issued (tsProd r s) (prodRmwEmit Bool.true r s) = x at hk
  cases hk with
  | prodRmw r' s' hPost =>
    obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner heq)
    exact hPost
  | prodFlag _ _ _ => simp [prodRmwEmit, prodFlagEmit] at heq
  | prodReset _ _ _ => simp [prodRmwEmit, prodResetEmit] at heq
  | consWaitFlag r' _ => exact (tsProd_ne_tsCons r s r' (congrArg Occurrence.owner heq)).elim
  | consPubReady r' _ => exact (tsProd_ne_tsCons r s r' (congrArg Occurrence.owner heq)).elim
  | consWaitPeer r' _ => exact (tsProd_ne_tsCons r s r' (congrArg Occurrence.owner heq)).elim
  | _ => cases heq

private theorem occKind_prodFlag_inv {ph : PhaseState} {r s : Fin 2}
    (hk : OccKind ph (.issued (tsProd r s) (prodFlagEmit r s))) :
    (ph.stP r s).isPostFlag = Bool.true := by
  generalize heq : Occurrence.issued (tsProd r s) (prodFlagEmit r s) = x at hk
  cases hk with
  | prodFlag r' s' hPost =>
    obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner heq)
    exact hPost
  | prodRmw _ _ _ => simp [prodRmwEmit, prodFlagEmit] at heq
  | prodReset _ _ _ => simp [prodFlagEmit, prodResetEmit] at heq
  | consWaitFlag r' _ => exact (tsProd_ne_tsCons r s r' (congrArg Occurrence.owner heq)).elim
  | consPubReady r' _ => exact (tsProd_ne_tsCons r s r' (congrArg Occurrence.owner heq)).elim
  | consWaitPeer r' _ => exact (tsProd_ne_tsCons r s r' (congrArg Occurrence.owner heq)).elim
  | _ => cases heq

private theorem occKind_consWaitFlag_inv {ph : PhaseState} {r : Fin 2}
    (hk : OccKind ph (.issued (tsCons r) (consWaitFlagEmit r))) :
    (ph.stC r).isPostWaitFlag = Bool.true := by
  generalize heq : Occurrence.issued (tsCons r) (consWaitFlagEmit r) = x at hk
  cases hk with
  | consWaitFlag r' hPost =>
    have hr := tsCons_inj (congrArg Occurrence.owner heq); subst hr; exact hPost
  | consPubReady _ _ => simp [consWaitFlagEmit, consPubReadyEmit] at heq
  | consWaitPeer _ _ => simp [consWaitFlagEmit, consWaitPeerEmit] at heq
  | prodRmw r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | prodFlag r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | prodReset r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | _ => cases heq

private theorem occKind_consLocalReduce_inv {ph : PhaseState} {r : Fin 2}
    (hk : OccKind ph (.segment (tsCons r) { p | p ∈ consLocalReadAddrs r } { p | p ∈ consLocalWriteAddrs r })) :
    (ph.stC r).isPostLocalReduce = Bool.true := by
  generalize heq : Occurrence.segment (tsCons r) { p | p ∈ consLocalReadAddrs r } { p | p ∈ consLocalWriteAddrs r } = x at hk
  cases hk with
  | consLocalReduce r' hPost =>
    have hr := tsCons_inj (congrArg Occurrence.owner heq); subst hr; exact hPost
  | idle _ =>
    have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
    dsimp at hw
    have hm : reduceAddr r 0 ∈ (∅ : Set Addr) := by rw [← hw]; simp [consLocalWriteAddrs]
    exact hm.elim
  | prodStore r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | consAllReduce r' _ =>
    have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
    dsimp at hw
    have hm : reduceAddr r 0 ∈ { p | p ∈ consAllReduceWriteAddrs r' } := by rw [← hw]; simp [consLocalWriteAddrs]
    simp only [Set.mem_setOf_eq, consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with h | h <;> (have := congrArg Addr.region h; simp [reduceAddr, outAddr] at this)
  | _ => cases heq

private theorem occKind_consPubReady_inv {ph : PhaseState} {r : Fin 2}
    (hk : OccKind ph (.issued (tsCons r) (consPubReadyEmit .sys r))) :
    (ph.stC r).isPostPubReady = Bool.true := by
  generalize heq : Occurrence.issued (tsCons r) (consPubReadyEmit .sys r) = x at hk
  cases hk with
  | consPubReady r' hPost =>
    have hr := tsCons_inj (congrArg Occurrence.owner heq); subst hr; exact hPost
  | consWaitFlag _ _ => simp [consWaitFlagEmit, consPubReadyEmit] at heq
  | consWaitPeer _ _ => simp [consWaitPeerEmit, consPubReadyEmit] at heq
  | prodRmw r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | prodFlag r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | prodReset r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | _ => cases heq

private theorem occKind_consWaitPeer_inv {ph : PhaseState} {r : Fin 2}
    (hk : OccKind ph (.issued (tsCons r) (consWaitPeerEmit .sys r))) :
    (ph.stC r).isPostWaitPeer = Bool.true := by
  generalize heq : Occurrence.issued (tsCons r) (consWaitPeerEmit .sys r) = x at hk
  cases hk with
  | consWaitPeer r' hPost =>
    have hr := tsCons_inj (congrArg Occurrence.owner heq); subst hr; exact hPost
  | consWaitFlag _ _ => simp [consWaitFlagEmit, consWaitPeerEmit] at heq
  | consPubReady _ _ => simp [consPubReadyEmit, consWaitPeerEmit] at heq
  | prodRmw r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | prodFlag r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | prodReset r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | _ => cases heq

private theorem occKind_consAllReduce_inv {ph : PhaseState} {r : Fin 2}
    (hk : OccKind ph (.segment (tsCons r) { p | p ∈ consAllReduceReadAddrs } { p | p ∈ consAllReduceWriteAddrs r })) :
    ph.stC r = .c7_done := by
  generalize heq : Occurrence.segment (tsCons r) { p | p ∈ consAllReduceReadAddrs } { p | p ∈ consAllReduceWriteAddrs r } = x at hk
  cases hk with
  | consAllReduce r' hDone =>
    have hr := tsCons_inj (congrArg Occurrence.owner heq); subst hr; exact hDone
  | idle _ =>
    have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
    dsimp at hw
    have hm : outAddr r 0 ∈ (∅ : Set Addr) := by rw [← hw]; simp [consAllReduceWriteAddrs]
    exact hm.elim
  | prodStore r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | consLocalReduce r' _ =>
    have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
    dsimp at hw
    have hm : outAddr r 0 ∈ { p | p ∈ consLocalWriteAddrs r' } := by rw [← hw]; simp [consAllReduceWriteAddrs]
    simp only [Set.mem_setOf_eq, consLocalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with h | h <;> (have := congrArg Addr.region h; simp [outAddr, reduceAddr] at this)
  | _ => cases heq

private theorem prod_both_postStore_of_flag {vals s₀ ph c} (hInv : TSInvAt vals s₀ ph c)
    {r : Fin 2} (hF : (ph.stP r 0).isPostFlag = Bool.true ∨ (ph.stP r 1).isPostFlag = Bool.true) :
    ∀ s : Fin 2, (ph.stP r s).isPostStore = Bool.true := by
  intro s
  rcases hF with h0 | h1
  · have hw0 : (ph.stP r 0).isWinner = Bool.true := by
      cases h : ph.stP r 0 <;> simp [h, ProdPhase.isPostFlag, ProdPhase.isWinner] at h0 ⊢
    have hl1 := hInv.prod_win_other_loser r 0 hw0
    rcases fin2_cases s with rfl | rfl
    · cases h : ph.stP r 0 <;> simp [h, ProdPhase.isWinner, ProdPhase.isPostStore] at hw0 ⊢
    · have hl1' : (ph.stP r 1).isLoser = Bool.true := by simpa [otherRank] using hl1
      cases h : ph.stP r 1 <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostStore] at hl1' ⊢
  · have hw1 : (ph.stP r 1).isWinner = Bool.true := by
      cases h : ph.stP r 1 <;> simp [h, ProdPhase.isPostFlag, ProdPhase.isWinner] at h1 ⊢
    have hl0 := hInv.prod_win_other_loser r 1 hw1
    rcases fin2_cases s with rfl | rfl
    · have hl0' : (ph.stP r 0).isLoser = Bool.true := by simpa [otherRank] using hl0
      cases h : ph.stP r 0 <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostStore] at hl0' ⊢
    · cases h : ph.stP r 1 <;> simp [h, ProdPhase.isWinner, ProdPhase.isPostStore] at hw1 ⊢

private theorem no_postReset_before_rmw {vals s₀ ph c} (hInv : TSInvAt vals s₀ ph c)
    {r s : Fin 2} (hRmw : ph.stP r s = .p1_rmw) :
    ∀ s' : Fin 2, (ph.stP r s').isPostReset = Bool.false := by
  intro s'
  by_cases hEq : s' = s
  · subst hEq; simp [hRmw, ProdPhase.isPostReset]
  · have hOth : otherRank s' = s := otherRank_of_ne hEq
    cases hp : ph.stP r s' <;> simp [ProdPhase.isPostReset]
    all_goals
      exfalso
      have hw : (ph.stP r s').isWinner = Bool.true := by simp [hp, ProdPhase.isWinner]
      have hl := hInv.prod_win_other_loser r s' hw
      rw [hOth, hRmw] at hl; cases hl

/-! ## 2. Memory Write Helpers -/

private theorem applyWrites_putCell_2 (σ : DistState) (p0 p1 : Addr) (v0 v1 : MemCell) :
    applyWrites σ [(p0, v0), (p1, v1)] = (σ.putCell p0 v0).putCell p1 v1 := rfl

private theorem cell_putCell_ne_region (σ : DistState) {p q : Addr} (h : q.region ≠ p.region)
    (v : MemCell) : (σ.putCell p v).cell q = σ.cell q :=
  DistState.cell_putCell_ne σ (fun e => h (congrArg Addr.region e)) v

/-! ## 3. Idle Segment Transition Helpers -/

private theorem inv_step_idle_prod {vals s₀ ph c} (hInv : TSInvAt vals s₀ ph c)
    {r0 s0 : Fin 2} {pNew : ProdPhase}
    (hCase : (ph.stP r0 s0 = .p2_loserFin ∧ pNew = .p3_loserDone) ∨
             (ph.stP r0 s0 = .p4_winFlag ∧ pNew = .p5_winFlagEmit) ∨
             (ph.stP r0 s0 = .p6_winReset ∧ pNew = .p7_winResetEmit) ∨
             (ph.stP r0 s0 = .p8_winFin ∧ pNew = .p9_winDone)) :
    let ph' : PhaseState :=
      { ph with stP := fun r s => if r = r0 ∧ s = s0 then pNew else ph.stP r s }
    TSInvAt vals s₀ ph'
      { c with
        history := c.history ++ [.segment (tsProd r0 s0) ∅ ∅]
        pc := Function.update c.pc (tsProd r0 s0) (pNew.cursor r0 s0) } := by
  let ph' : PhaseState :=
    { ph with stP := fun r s => if r = r0 ∧ s = s0 then pNew else ph.stP r s }
  have hSameFlags : ∀ r s,
      (ph'.stP r s).isPostStore = (ph.stP r s).isPostStore ∧
      (ph'.stP r s).isPostRmw = (ph.stP r s).isPostRmw ∧
      (ph'.stP r s).isLoser = (ph.stP r s).isLoser ∧
      (ph'.stP r s).isWinner = (ph.stP r s).isWinner ∧
      (ph'.stP r s).isPostFlag = (ph.stP r s).isPostFlag ∧
      (ph'.stP r s).isPostReset = (ph.stP r s).isPostReset := by
    intro r s; dsimp only [ph']
    split_ifs with h
    · obtain ⟨rfl, rfl⟩ := h
      rcases hCase with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ | ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;> rw [h1] <;>
        exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hNoSeg : ∀ a rs ws, ws ≠ ∅ →
      Occurrence.segment (tsProd r0 s0) ∅ ∅ ≠ Occurrence.segment a rs ws := fun _ _ _ hne e => by
    cases e; exact hne rfl
  refine
    { pending_nil := hInv.pending_nil
      pc_prod := fun r s => by
        dsimp only [ph']
        by_cases h : r = r0 ∧ s = s0
        · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self]
        · have hne : tsProd r s ≠ tsProd r0 s0 := fun e => h (tsProd_inj e)
          simp [Function.update_of_ne hne, h, hInv.pc_prod]
      pc_cons := fun r => by
        simp [Function.update_of_ne (tsProd_ne_tsCons r0 s0 r).symm, hInv.pc_cons]
      pc_other := fun a hP hC => by
        simp [Function.update_of_ne (hP r0 s0), hInv.pc_other a hP hC]
      hist_kind := fun i x hx => by
        rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
        · exact phase_mono_occ (hInv.hist_kind i x hOld)
            (fun r s h => by rw [(hSameFlags r s).1]; exact h)
            (fun r s h => by rw [(hSameFlags r s).2.1]; exact h)
            (fun r s h => by rw [(hSameFlags r s).2.2.2.2.1]; exact h)
            (fun r s h => by rw [(hSameFlags r s).2.2.2.2.2]; exact h)
            (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h)
        · exact .idle _
      prod_not_both_loser := fun r ⟨h0, h1⟩ => by
        rw [(hSameFlags r 0).2.2.1] at h0; rw [(hSameFlags r 1).2.2.1] at h1
        exact hInv.prod_not_both_loser r ⟨h0, h1⟩
      prod_win_other_loser := fun r s hw => by
        rw [(hSameFlags r s).2.2.2.1] at hw; rw [(hSameFlags r (otherRank s)).2.2.1]
        exact hInv.prod_win_other_loser r s hw
      cons_waitFlag_requires_flag := fun r hw => by
        rw [(hSameFlags r 0).2.2.2.2.1, (hSameFlags r 1).2.2.2.2.1]
        exact hInv.cons_waitFlag_requires_flag r hw
      cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
      mem_gemm := fun r s col h => by rw [(hSameFlags r s).1] at h; exact hInv.mem_gemm r s col h
      mem_cnt := fun r => by
        have hEq : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = expectedCnt (ph.stP r 0) (ph.stP r 1) := by
          simp [expectedCnt, (hSameFlags r 0).2.1, (hSameFlags r 1).2.1,
                (hSameFlags r 0).2.2.2.2.2, (hSameFlags r 1).2.2.2.2.2]
        rw [hEq]; exact hInv.mem_cnt r
      mem_flag := fun r => by
        rw [(hSameFlags r 0).2.2.2.2.1, (hSameFlags r 1).2.2.2.2.1]; exact hInv.mem_flag r
      mem_reduce := hInv.mem_reduce
      mem_topkDone_diag := hInv.mem_topkDone_diag
      mem_topkDone_off := hInv.mem_topkDone_off
      mem_out := hInv.mem_out
      mem_frame := hInv.mem_frame
      has_prodStore := fun r s h => by
        rw [(hSameFlags r s).1] at h; obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
      has_prodRmw := fun r s h => by
        rw [(hSameFlags r s).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
      has_prodFlag := fun r s h => by
        rw [(hSameFlags r s).2.2.2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
      has_consWaitFlag := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
      has_consLocalReduce := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
      has_consPubReady := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
      has_consWaitPeer := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
      uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
        rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
        rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
        exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
      uniq_consPubReady := fun r i1 i2 h1 h2 => by
        rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
        rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
        exact hInv.uniq_consPubReady r i1 i2 h1' h2'
      hb_store_rmw := fun r s i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : gemmAddr r s 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [prodWriteAddrs] }; exact hm) e.symm).elim
      hb_loserRmw_winRmw := fun r s i j hw hi hj => by
        rw [(hSameFlags r s).2.2.2.1] at hw
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
        rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
        exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
      hb_store_flag := fun r w s i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : gemmAddr r s 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [prodWriteAddrs] }; exact hm) e.symm).elim
      hb_store_waitFlag := fun r s i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : gemmAddr r s 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [prodWriteAddrs] }; exact hm) e.symm).elim
      hb_store_localReduce := fun r s i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
          · exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
          · exact (hNoSeg _ _ _ (fun h => by have hm : reduceAddr r 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consLocalWriteAddrs] }; exact hm) e2.symm).elim
        · exact (hNoSeg _ _ _ (fun h => by have hm : gemmAddr r s 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [prodWriteAddrs] }; exact hm) e.symm).elim
      hb_localReduce_pubReady := fun r i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : reduceAddr r 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consLocalWriteAddrs] }; exact hm) e.symm).elim
      hb_localReduce_waitPeer := fun r i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : reduceAddr (otherRank r) 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consLocalWriteAddrs] }; exact hm) e.symm).elim
      hb_localReduce_allReduce := fun src dst i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
          · exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _
          · exact (hNoSeg _ _ _ (fun h => by have hm : outAddr dst 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consAllReduceWriteAddrs] }; exact hm) e2.symm).elim
        · exact (hNoSeg _ _ _ (fun h => by have hm : reduceAddr src 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consLocalWriteAddrs] }; exact hm) e.symm).elim }

private theorem inv_step_idle_cons {vals s₀ ph c} (hInv : TSInvAt vals s₀ ph c)
    {r0 : Fin 2} {cNew : ConsPhase}
    (hCase : (ph.stC r0 = .c0_waitFlag ∧ cNew = .c1_waitFlagEmit) ∨
             (ph.stC r0 = .c4_waitPeer ∧ cNew = .c5_waitPeerEmit)) :
    let ph' : PhaseState :=
      { ph with stC := fun r => if r = r0 then cNew else ph.stC r }
    TSInvAt vals s₀ ph'
      { c with
        history := c.history ++ [.segment (tsCons r0) ∅ ∅]
        pc := Function.update c.pc (tsCons r0) (cNew.cursor r0) } := by
  let ph' : PhaseState :=
    { ph with stC := fun r => if r = r0 then cNew else ph.stC r }
  have hSameFlags : ∀ r,
      (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
      (ph'.stC r).isPostLocalReduce = (ph.stC r).isPostLocalReduce ∧
      (ph'.stC r).isPostPubReady = (ph.stC r).isPostPubReady ∧
      (ph'.stC r).isPostWaitPeer = (ph.stC r).isPostWaitPeer ∧
      (ph'.stC r = .c7_done ↔ ph.stC r = .c7_done) := by
    intro r; dsimp only [ph']
    split_ifs with h
    · subst h
      rcases hCase with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;> rw [h1] <;>
        exact ⟨rfl, rfl, rfl, rfl, by simp⟩
    · exact ⟨rfl, rfl, rfl, rfl, Iff.rfl⟩
  have hNoSeg : ∀ a rs ws, ws ≠ ∅ →
      Occurrence.segment (tsCons r0) ∅ ∅ ≠ Occurrence.segment a rs ws := fun _ _ _ hne e => by
    cases e; exact hne rfl
  refine
    { pending_nil := hInv.pending_nil
      pc_prod := fun r s => by
        simp [Function.update_of_ne (tsProd_ne_tsCons r s r0), hInv.pc_prod]
      pc_cons := fun r => by
        dsimp only [ph']
        by_cases h : r = r0
        · subst h; simp [Function.update_self]
        · have hne : tsCons r ≠ tsCons r0 := fun e => h (tsCons_inj e)
          simp [Function.update_of_ne hne, h, hInv.pc_cons]
      pc_other := fun a hP hC => by
        simp [Function.update_of_ne (hC r0), hInv.pc_other a hP hC]
      hist_kind := fun i x hx => by
        rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
        · exact phase_mono_occ (hInv.hist_kind i x hOld)
            (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
            (fun r h => by rw [(hSameFlags r).1]; exact h)
            (fun r h => by rw [(hSameFlags r).2.1]; exact h)
            (fun r h => by rw [(hSameFlags r).2.2.1]; exact h)
            (fun r h => by rw [(hSameFlags r).2.2.2.1]; exact h)
            (fun r h => (hSameFlags r).2.2.2.2.mpr h)
        · exact .idle _
      prod_not_both_loser := hInv.prod_not_both_loser
      prod_win_other_loser := hInv.prod_win_other_loser
      cons_waitFlag_requires_flag := fun r hw => by
        rw [(hSameFlags r).1] at hw; exact hInv.cons_waitFlag_requires_flag r hw
      cons_waitPeer_requires_peerPub := fun r hw => by
        rw [(hSameFlags r).2.2.2.1] at hw; rw [(hSameFlags (otherRank r)).2.2.1]
        exact hInv.cons_waitPeer_requires_peerPub r hw
      mem_gemm := hInv.mem_gemm
      mem_cnt := hInv.mem_cnt
      mem_flag := hInv.mem_flag
      mem_reduce := fun src col h => by rw [(hSameFlags src).2.1] at h; exact hInv.mem_reduce src col h
      mem_topkDone_diag := hInv.mem_topkDone_diag
      mem_topkDone_off := fun src => by rw [(hSameFlags src).2.2.1]; exact hInv.mem_topkDone_off src
      mem_out := fun r col h => hInv.mem_out r col ((hSameFlags r).2.2.2.2.mp h)
      mem_frame := hInv.mem_frame
      has_prodStore := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
      has_prodRmw := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
      has_prodFlag := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
      has_consWaitFlag := fun r h => by
        rw [(hSameFlags r).1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
      has_consLocalReduce := fun r h => by
        rw [(hSameFlags r).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
      has_consPubReady := fun r h => by
        rw [(hSameFlags r).2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
      has_consWaitPeer := fun r h => by
        rw [(hSameFlags r).2.2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
      uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
        rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
        rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
        exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
      uniq_consPubReady := fun r i1 i2 h1 h2 => by
        rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
        rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
        exact hInv.uniq_consPubReady r i1 i2 h1' h2'
      hb_store_rmw := fun r s i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : gemmAddr r s 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [prodWriteAddrs] }; exact hm) e.symm).elim
      hb_loserRmw_winRmw := fun r s i j hw hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
        rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
        exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
      hb_store_flag := fun r w s i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : gemmAddr r s 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [prodWriteAddrs] }; exact hm) e.symm).elim
      hb_store_waitFlag := fun r s i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : gemmAddr r s 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [prodWriteAddrs] }; exact hm) e.symm).elim
      hb_store_localReduce := fun r s i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
          · exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
          · exact (hNoSeg _ _ _ (fun h => by have hm : reduceAddr r 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consLocalWriteAddrs] }; exact hm) e2.symm).elim
        · exact (hNoSeg _ _ _ (fun h => by have hm : gemmAddr r s 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [prodWriteAddrs] }; exact hm) e.symm).elim
      hb_localReduce_pubReady := fun r i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : reduceAddr r 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consLocalWriteAddrs] }; exact hm) e.symm).elim
      hb_localReduce_waitPeer := fun r i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩; swap; cases e2
          exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
        · exact (hNoSeg _ _ _ (fun h => by have hm : reduceAddr (otherRank r) 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consLocalWriteAddrs] }; exact hm) e.symm).elim
      hb_localReduce_allReduce := fun src dst i j hi hj => by
        rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
        · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
          · exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _
          · exact (hNoSeg _ _ _ (fun h => by have hm : outAddr dst 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consAllReduceWriteAddrs] }; exact hm) e2.symm).elim
        · exact (hNoSeg _ _ _ (fun h => by have hm : reduceAddr src 0 ∈ (∅ : Set Addr) := by { rw [← h]; simp [consLocalWriteAddrs] }; exact hm) e.symm).elim }

/-! ## 4. Main Step Preservation Theorem `inv_step` and `run_inv` -/

/-- Every `step` of `tsLaunch .sys true reach w vals` preserves `TSInvAt`. -/
theorem inv_step {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    {ph : PhaseState} {c next : Config PC} {act : Choice}
    (hInv : TSInvAt vals s₀ ph c)
    (hStep : step (tsLaunch .sys Bool.true reach w vals) c act next) :
    ∃ ph', TSInvAt vals s₀ ph' next := by
  cases hStep with
  | @segment a pc seg mem hat hcode _ _ hrun =>
    by_cases hp : ∃ r s, a = tsProd r s
    · obtain ⟨r0, s0, rfl⟩ := hp
      rw [hInv.pc_prod r0 s0] at hat
      cases hst : ph.stP r0 s0 <;> rw [hst] at hat <;> simp [ProdPhase.cursor] at hat
      · -- p0_store -> p1_rmw
        subst hat
        rw [tsLaunch_prog_prod] at hcode
        dsimp [prodProg] at hcode; subst hcode
        simp only [prodStoreSeg, globalPartialSeg, Option.map_some, Option.some.injEq] at hrun
        subst hrun
        let ph' : PhaseState :=
          { ph with stP := fun r s => if r = r0 ∧ s = s0 then .p1_rmw else ph.stP r s }
        refine ⟨ph', ?_⟩
        have hNewCell : ∀ r s col : Fin 2,
            (applyWrites c.mem
              [(gemmAddr r0 s0 0, .of .bf16 (some (vals r0 s0 0))),
               (gemmAddr r0 s0 1, .of .bf16 (some (vals r0 s0 1)))]).cell (gemmAddr r s col) =
            if r = r0 ∧ s = s0 then .of .bf16 (some (vals r s col))
            else c.mem.cell (gemmAddr r s col) := by
          intro r s col
          rw [applyWrites_putCell_2]
          by_cases hrs : r = r0 ∧ s = s0
          · obtain ⟨rfl, rfl⟩ := hrs
            simp only [and_self, ↓reduceIte]
            rcases fin2_cases col with rfl | rfl
            · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.2),
                  DistState.cell_putCell]
            · rw [DistState.cell_putCell]
          · simp only [hrs, ↓reduceIte]
            have hne : ∀ c', gemmAddr r s col ≠ gemmAddr r0 s0 c' := fun c' e =>
              hrs ⟨(gemmAddr_inj e).1, (gemmAddr_inj e).2.1⟩
            rw [DistState.cell_putCell_ne _ (hne 1), DistState.cell_putCell_ne _ (hne 0)]
        have hOtherReg : ∀ p : Addr, p.region ≠ "grouped_gemm_out" →
            (applyWrites c.mem
              [(gemmAddr r0 s0 0, .of .bf16 (some (vals r0 s0 0))),
               (gemmAddr r0 s0 1, .of .bf16 (some (vals r0 s0 1)))]).cell p = c.mem.cell p := by
          intro p hpReg
          rw [applyWrites_putCell_2,
              cell_putCell_ne_region _ (by simpa [gemmAddr] using hpReg),
              cell_putCell_ne_region _ (by simpa [gemmAddr] using hpReg)]
        have hSameNonStore : ∀ r s,
            (ph'.stP r s).isPostRmw = (ph.stP r s).isPostRmw ∧
            (ph'.stP r s).isLoser = (ph.stP r s).isLoser ∧
            (ph'.stP r s).isWinner = (ph.stP r s).isWinner ∧
            (ph'.stP r s).isPostFlag = (ph.stP r s).isPostFlag ∧
            (ph'.stP r s).isPostReset = (ph.stP r s).isPostReset := by
          intro r s; dsimp only [ph']; split_ifs with h
          · obtain ⟨rfl, rfl⟩ := h; rw [hst]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
          · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        have hNoPreRmw : ∀ j, ¬ atProdRmw c.history j r0 s0 := fun j hj => by
          have hPost := occKind_prodRmw_inv (hInv.hist_kind j _ hj)
          rw [hst] at hPost; cases hPost
        have hNoPreFlag : ∀ w j, ¬ atProdFlag c.history j r0 w := fun w j hj => by
          have hPost := occKind_prodFlag_inv (hInv.hist_kind j _ hj)
          have hW : (ph.stP r0 w).isWinner = Bool.true := by
            cases h : ph.stP r0 w <;> simp [h, ProdPhase.isPostFlag, ProdPhase.isWinner] at hPost ⊢
          by_cases heq : w = s0
          · subst heq; rw [hst] at hW; cases hW
          · have hl := hInv.prod_win_other_loser r0 w hW
            rw [otherRank_of_ne heq, hst] at hl; cases hl
        have hNoPreWaitF : ∀ j, ¬ atConsWaitFlag c.history j r0 := fun j hj => by
          have hPost := occKind_consWaitFlag_inv (hInv.hist_kind j _ hj)
          rcases hInv.cons_waitFlag_requires_flag r0 hPost with h0 | h1
          · obtain ⟨jf, hjf⟩ := hInv.has_prodFlag r0 0 h0; exact hNoPreFlag 0 jf hjf
          · obtain ⟨jf, hjf⟩ := hInv.has_prodFlag r0 1 h1; exact hNoPreFlag 1 jf hjf
        have hNoPreLocR : ∀ j, ¬ atConsLocalReduce c.history j r0 := fun j hj => by
          have hPost := occKind_consLocalReduce_inv (hInv.hist_kind j _ hj)
          have hWF : (ph.stC r0).isPostWaitFlag = Bool.true := by
            cases h : ph.stC r0 <;> simp [h, ConsPhase.isPostLocalReduce, ConsPhase.isPostWaitFlag] at hPost ⊢
          obtain ⟨jw, hjw⟩ := hInv.has_consWaitFlag r0 hWF
          exact hNoPreWaitF jw hjw
        refine
          { pending_nil := hInv.pending_nil
            pc_prod := fun r s => by
              dsimp only [ph']
              by_cases h : r = r0 ∧ s = s0
              · obtain ⟨rfl, rfl⟩ := h
                simp [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor]
              · have hne : tsProd r s ≠ tsProd r0 s0 := fun e => h (tsProd_inj e)
                simp [Function.update_of_ne hne, h, hInv.pc_prod]
            pc_cons := fun r => by
              simp [ph', Function.update_of_ne (tsProd_ne_tsCons r0 s0 r).symm, hInv.pc_cons]
            pc_other := fun a hP hC => by
              simp [Function.update_of_ne (hP r0 s0), hInv.pc_other a hP hC]
            hist_kind := fun i x hx => by
              rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
              · exact phase_mono_occ (hInv.hist_kind i x hOld)
                  (fun r s h => by dsimp only [ph']; split_ifs; rfl; exact h)
                  (fun r s h => by rw [(hSameNonStore r s).1]; exact h)
                  (fun r s h => by rw [(hSameNonStore r s).2.2.2.1]; exact h)
                  (fun r s h => by rw [(hSameNonStore r s).2.2.2.2]; exact h)
                  (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h)
              · exact .prodStore r0 s0 (by simp [ph', ProdPhase.isPostStore])
            prod_not_both_loser := fun r ⟨h0, h1⟩ => by
              rw [(hSameNonStore r 0).2.1] at h0; rw [(hSameNonStore r 1).2.1] at h1
              exact hInv.prod_not_both_loser r ⟨h0, h1⟩
            prod_win_other_loser := fun r s hw => by
              rw [(hSameNonStore r s).2.2.1] at hw
              rw [(hSameNonStore r (otherRank s)).2.1]
              exact hInv.prod_win_other_loser r s hw
            cons_waitFlag_requires_flag := fun r hw => by
              rw [(hSameNonStore r 0).2.2.2.1, (hSameNonStore r 1).2.2.2.1]
              exact hInv.cons_waitFlag_requires_flag r hw
            cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
            mem_gemm := fun r s col h => by
              rw [hNewCell r s col]
              split_ifs with hrs
              · rfl
              · dsimp only [ph'] at h; simp [hrs] at h
                exact hInv.mem_gemm r s col h
            mem_cnt := fun r => by
              rw [hOtherReg _ (by simp [cntAddr])]
              have hEq : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = expectedCnt (ph.stP r 0) (ph.stP r 1) := by
                simp [expectedCnt, (hSameNonStore r 0).1, (hSameNonStore r 1).1,
                      (hSameNonStore r 0).2.2.2.2, (hSameNonStore r 1).2.2.2.2]
              rw [hEq]; exact hInv.mem_cnt r
            mem_flag := fun r => by
              rw [hOtherReg _ (by simp [flagAddr]),
                  (hSameNonStore r 0).2.2.2.1, (hSameNonStore r 1).2.2.2.1]
              exact hInv.mem_flag r
            mem_reduce := fun src col h => by
              rw [hOtherReg _ (by simp [reduceAddr])]; exact hInv.mem_reduce src col h
            mem_topkDone_diag := fun r => by
              rw [hOtherReg _ (by simp [topkDoneAddr])]; exact hInv.mem_topkDone_diag r
            mem_topkDone_off := fun src => by
              rw [hOtherReg _ (by simp [topkDoneAddr])]; exact hInv.mem_topkDone_off src
            mem_out := fun r col h => by
              rw [hOtherReg _ (by simp [outAddr])]; exact hInv.mem_out r col h
            mem_frame := fun p hp => by
              apply Eq.trans (applyWrites_cell_not_mem _ _ _) (hInv.mem_frame p hp)
              intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl <;> exact hp (.gemm _ _ _)
            has_prodStore := fun r s h => by
              by_cases hrs : r = r0 ∧ s = s0
              · obtain ⟨rfl, rfl⟩ := hrs
                exact ⟨c.history.length, getElem?_append_last _ _⟩
              · dsimp only [ph'] at h; simp [hrs] at h
                obtain ⟨i, hi⟩ := hInv.has_prodStore r s h
                exact ⟨i, getElem?_append_old hi⟩
            has_prodRmw := fun r s h => by
              rw [(hSameNonStore r s).1] at h
              obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodFlag := fun r s h => by
              rw [(hSameNonStore r s).2.2.2.1] at h
              obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitFlag := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
            has_consLocalReduce := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
            has_consPubReady := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitPeer := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
            uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
              exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
            uniq_consPubReady := fun r i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
              exact hInv.uniq_consPubReady r i1 i2 h1' h2'
            hb_store_rmw := fun r s i j hi hj => by
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
              · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ei)
                exact (hNoPreRmw j hj').elim
            hb_loserRmw_winRmw := fun r s i j hw hi hj => by
              rw [(hSameNonStore r s).2.2.1] at hw
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
              exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
            hb_store_flag := fun r w s i j hi hj => by
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
              · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ei)
                exact (hNoPreFlag w j hj').elim
            hb_store_waitFlag := fun r s i j hi hj => by
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
              · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ei)
                exact (hNoPreWaitF j hj').elim
            hb_store_localReduce := fun r s i j hi hj => by
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
              · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
                · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ei)
                  exact (hNoPreLocR j hj').elim
              · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner ej).symm).elim
            hb_localReduce_pubReady := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
              · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner ei).symm).elim
            hb_localReduce_waitPeer := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
              · exact (tsProd_ne_tsCons r0 s0 (otherRank r) (congrArg Occurrence.owner ei).symm).elim
            hb_localReduce_allReduce := fun src dst i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                · exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r0 s0 dst (congrArg Occurrence.owner ej).symm).elim
              · exact (tsProd_ne_tsCons r0 s0 src (congrArg Occurrence.owner ei).symm).elim }
      · -- p2_loserFin -> p3_loserDone
        subst hat; rw [tsLaunch_prog_prod] at hcode; dsimp [prodProg] at hcode; subst hcode
        cases hrun
        exact ⟨_, by simpa [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor, idleSeg]
          using inv_step_idle_prod hInv (Or.inl ⟨hst, rfl⟩)⟩
      · -- p4_winFlag -> p5_winFlagEmit
        subst hat; rw [tsLaunch_prog_prod] at hcode; dsimp [prodProg] at hcode; subst hcode
        cases hrun
        exact ⟨_, by simpa [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor, idleSeg]
          using inv_step_idle_prod hInv (Or.inr (Or.inl ⟨hst, rfl⟩))⟩
      · -- p6_winReset -> p7_winResetEmit
        subst hat; rw [tsLaunch_prog_prod] at hcode; dsimp [prodProg] at hcode; subst hcode
        cases hrun
        exact ⟨_, by simpa [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor, idleSeg]
          using inv_step_idle_prod hInv (Or.inr (Or.inr (Or.inl ⟨hst, rfl⟩)))⟩
      · -- p8_winFin -> p9_winDone
        subst hat; rw [tsLaunch_prog_prod] at hcode; dsimp [prodProg] at hcode; subst hcode
        cases hrun
        exact ⟨_, by simpa [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor, idleSeg]
          using inv_step_idle_prod hInv (Or.inr (Or.inr (Or.inr ⟨hst, rfl⟩)))⟩
    · by_cases hc : ∃ r, a = tsCons r
      · obtain ⟨r0, rfl⟩ := hc
        rw [hInv.pc_cons r0] at hat
        cases hst : ph.stC r0 <;> rw [hst] at hat <;> simp [ConsPhase.cursor] at hat
        · -- c0_waitFlag -> c1_waitFlagEmit
          subst hat; rw [tsLaunch_prog_cons] at hcode; dsimp [consProg] at hcode; subst hcode
          cases hrun
          exact ⟨_, by simpa [tsLaunch_prog_cons, consProg, Next.cursor, ConsPhase.cursor, idleSeg]
            using inv_step_idle_cons hInv (Or.inl ⟨hst, rfl⟩)⟩
        · -- c2_localReduce -> c3_pubReadyEmit
          subst hat; rw [tsLaunch_prog_cons] at hcode; dsimp [consProg] at hcode; subst hcode
          have hPostStore := prod_both_postStore_of_flag hInv
            (hInv.cons_waitFlag_requires_flag r0 (by simp [hst, ConsPhase.isPostWaitFlag]))
          unfold consLocalReduceSeg globalPartialSeg consLocalReadAddrs at hrun
          simp only [List.map_cons, List.map_nil,
            hInv.mem_gemm r0 0 0 (hPostStore 0), hInv.mem_gemm r0 1 0 (hPostStore 1),
            hInv.mem_gemm r0 0 1 (hPostStore 0), hInv.mem_gemm r0 1 1 (hPostStore 1),
            readBF16Real?_of, Option.map_some, Option.some.injEq] at hrun
          subst hrun
          let ph' : PhaseState :=
            { ph with stC := fun r => if r = r0 then .c3_pubReadyEmit else ph.stC r }
          refine ⟨ph', ?_⟩
          have hNewRed : ∀ src col : Fin 2,
              (applyWrites c.mem
                [(reduceAddr r0 0, .of .bf16 (some (tsSlotOrder.eval ![vals r0 0 0, vals r0 1 0]))),
                 (reduceAddr r0 1, .of .bf16 (some (tsSlotOrder.eval ![vals r0 0 1, vals r0 1 1])))]).cell
                (reduceAddr src col) =
              if src = r0 then .of .bf16 (some (tsSlotOrder.eval (fun slot => vals r0 slot col)))
              else c.mem.cell (reduceAddr src col) := by
            intro src col
            rw [applyWrites_putCell_2]
            by_cases hsrc : src = r0
            · subst hsrc; simp only [↓reduceIte]
              rcases fin2_cases col with rfl | rfl
              · rw [DistState.cell_putCell_ne _ (fun e => by cases (reduceAddr_inj e).2),
                    DistState.cell_putCell]
                congr 2
              · rw [DistState.cell_putCell]
                congr 2
            · simp only [hsrc, ↓reduceIte]
              have hne : ∀ c', reduceAddr src col ≠ reduceAddr r0 c' := fun c' e =>
                hsrc (reduceAddr_inj e).1
              rw [DistState.cell_putCell_ne _ (hne 1), DistState.cell_putCell_ne _ (hne 0)]
          have hOtherReg : ∀ p : Addr, p.region ≠ "symm_reduce_buffer" →
              (applyWrites c.mem
                [(reduceAddr r0 0, .of .bf16 (some (tsSlotOrder.eval ![vals r0 0 0, vals r0 1 0]))),
                 (reduceAddr r0 1, .of .bf16 (some (tsSlotOrder.eval ![vals r0 0 1, vals r0 1 1])))]).cell p =
              c.mem.cell p := by
            intro p hpReg
            rw [applyWrites_putCell_2,
                cell_putCell_ne_region _ (by simpa [reduceAddr] using hpReg),
                cell_putCell_ne_region _ (by simpa [reduceAddr] using hpReg)]
          have hSameNonLocR : ∀ r,
              (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
              (ph'.stC r).isPostPubReady = (ph.stC r).isPostPubReady ∧
              (ph'.stC r).isPostWaitPeer = (ph.stC r).isPostWaitPeer ∧
              (ph'.stC r = .c7_done ↔ ph.stC r = .c7_done) := by
            intro r; dsimp only [ph']; split_ifs with h
            · subst h; rw [hst]; exact ⟨rfl, rfl, rfl, by simp⟩
            · exact ⟨rfl, rfl, rfl, Iff.rfl⟩
          have hNoPrePub : ∀ j, ¬ atConsPubReady c.history j r0 := fun j hj => by
            have hP := occKind_consPubReady_inv (hInv.hist_kind j _ hj)
            rw [hst] at hP; cases hP
          have hNoPreWaitP : ∀ j, ¬ atConsWaitPeer c.history j (otherRank r0) := fun j hj => by
            have hP := occKind_consWaitPeer_inv (hInv.hist_kind j _ hj)
            have hPub := hInv.cons_waitPeer_requires_peerPub (otherRank r0) hP
            rw [otherRank_invol, hst] at hPub; cases hPub
          have hNoPreAllR : ∀ dst j, ¬ atConsAllReduce c.history j dst := fun dst j hj => by
            have hD := occKind_consAllReduce_inv (hInv.hist_kind j _ hj)
            by_cases hd : dst = r0
            · subst hd; rw [hst] at hD; cases hD
            · have hOth : dst = otherRank r0 := (otherRank_of_ne (Ne.symm hd)).symm
              subst hOth
              have hWP : (ph.stC (otherRank r0)).isPostWaitPeer = Bool.true := by
                rw [hD]; rfl
              obtain ⟨jw, hjw⟩ := hInv.has_consWaitPeer (otherRank r0) hWP
              exact hNoPreWaitP jw hjw
          refine
            { pending_nil := hInv.pending_nil
              pc_prod := fun r s => by
                simp [ph', Function.update_of_ne (tsProd_ne_tsCons r s r0), hInv.pc_prod]
              pc_cons := fun r => by
                dsimp only [ph']
                by_cases h : r = r0
                · subst h; simp [tsLaunch_prog_cons, consProg, Next.cursor, ConsPhase.cursor]
                · have hne : tsCons r ≠ tsCons r0 := fun e => h (tsCons_inj e)
                  simp [Function.update_of_ne hne, h, hInv.pc_cons]
              pc_other := fun a hP hC => by
                simp [Function.update_of_ne (hC r0), hInv.pc_other a hP hC]
              hist_kind := fun i x hx => by
                rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
                · exact phase_mono_occ (hInv.hist_kind i x hOld)
                    (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
                    (fun r h => by rw [(hSameNonLocR r).1]; exact h)
                    (fun r h => by dsimp only [ph']; split_ifs; rfl; exact h)
                    (fun r h => by rw [(hSameNonLocR r).2.1]; exact h)
                    (fun r h => by rw [(hSameNonLocR r).2.2.1]; exact h)
                    (fun r h => (hSameNonLocR r).2.2.2.mpr h)
                · exact .consLocalReduce r0 (by simp [ph', ConsPhase.isPostLocalReduce])
              prod_not_both_loser := hInv.prod_not_both_loser
              prod_win_other_loser := hInv.prod_win_other_loser
              cons_waitFlag_requires_flag := fun r hw => by
                rw [(hSameNonLocR r).1] at hw; exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := fun r hw => by
                rw [(hSameNonLocR r).2.2.1] at hw; rw [(hSameNonLocR (otherRank r)).2.1]
                exact hInv.cons_waitPeer_requires_peerPub r hw
              mem_gemm := fun r s col h => by
                rw [hOtherReg _ (by simp [gemmAddr])]; exact hInv.mem_gemm r s col h
              mem_cnt := fun r => by
                rw [hOtherReg _ (by simp [cntAddr])]; exact hInv.mem_cnt r
              mem_flag := fun r => by
                rw [hOtherReg _ (by simp [flagAddr])]; exact hInv.mem_flag r
              mem_reduce := fun src col h => by
                rw [hNewRed src col]
                split_ifs with hsrc
                · subst hsrc; rfl
                · dsimp only [ph'] at h; simp [hsrc] at h
                  exact hInv.mem_reduce src col h
              mem_topkDone_diag := fun r => by
                rw [hOtherReg _ (by simp [topkDoneAddr])]; exact hInv.mem_topkDone_diag r
              mem_topkDone_off := fun src => by
                rw [hOtherReg _ (by simp [topkDoneAddr]), (hSameNonLocR src).2.1]
                exact hInv.mem_topkDone_off src
              mem_out := fun r col h => by
                rw [hOtherReg _ (by simp [outAddr])]
                exact hInv.mem_out r col ((hSameNonLocR r).2.2.2.mp h)
              mem_frame := fun p hp => by
                apply Eq.trans (applyWrites_cell_not_mem _ _ _) (hInv.mem_frame p hp)
                intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
                rcases hm with rfl | rfl <;> exact hp (.reduce _ _)
              has_prodStore := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by
                rw [(hSameNonLocR r).1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consLocalReduce := fun r h => by
                by_cases hr : r = r0
                · subst hr; exact ⟨c.history.length, getElem?_append_last _ _⟩
                · dsimp only [ph'] at h; simp [hr] at h
                  obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by
                rw [(hSameNonLocR r).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by
                rw [(hSameNonLocR r).2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
                exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
                exact hInv.uniq_consPubReady r i1 i2 h1' h2'
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                  exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                  exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                  exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_store_localReduce := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
                  · exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
                  · have hr := tsCons_inj (congrArg Occurrence.owner ej); subst hr
                    obtain ⟨jw, hjw⟩ := hInv.has_consWaitFlag r (by simp [hst, ConsPhase.isPostWaitFlag])
                    have h1 := (hInv.hb_store_waitFlag r s i jw hi' hjw).mono_append
                      [.segment (tsCons r) { p | p ∈ consLocalReadAddrs r } { p | p ∈ consLocalWriteAddrs r }]
                    have h2 : TSHB (c.history ++ [.segment (tsCons r) { p | p ∈ consLocalReadAddrs r } { p | p ∈ consLocalWriteAddrs r }])
                        jw c.history.length :=
                      .po (hist_lt_of_getElem? hjw) (getElem?_append_old hjw)
                        (getElem?_append_last _ _) rfl rfl
                    exact .trans h1 h2
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_localReduce_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
                · have hr := tsCons_inj (congrArg Occurrence.owner ei); subst hr
                  exact (hNoPrePub j hj').elim
              hb_localReduce_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
                · have hr := tsCons_inj (congrArg Occurrence.owner ei)
                  have hr' : r = otherRank r0 := by rw [← otherRank_invol r, hr]
                  subst hr'
                  exact (hNoPreWaitP j hj').elim
              hb_localReduce_allReduce := fun src dst i j hi hj => by
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                  · exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _
                  · have hr := tsCons_inj (congrArg Occurrence.owner ei); subst hr
                    exact (hNoPreAllR dst j hj').elim
                · have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) ej
                  dsimp [consLocalReduceSeg, globalPartialSeg] at hw
                  have hm : outAddr dst 0 ∈ { p | p ∈ consLocalWriteAddrs r0 } := by
                    rw [← hw]; simp [consAllReduceWriteAddrs]
                  simp only [Set.mem_setOf_eq, consLocalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
                  rcases hm with h | h <;> (have := congrArg Addr.region h; simp [outAddr, reduceAddr] at this) }
        · -- c4_waitPeer -> c5_waitPeerEmit
          subst hat; rw [tsLaunch_prog_cons] at hcode; dsimp [consProg] at hcode; subst hcode
          cases hrun
          exact ⟨_, by simpa [tsLaunch_prog_cons, consProg, Next.cursor, ConsPhase.cursor, idleSeg]
            using inv_step_idle_cons hInv (Or.inr ⟨hst, rfl⟩)⟩
        · -- c6_allReduce -> c7_done
          subst hat; rw [tsLaunch_prog_cons] at hcode; dsimp [consProg] at hcode; subst hcode
          have hPeerPub := hInv.cons_waitPeer_requires_peerPub r0 (by simp [hst, ConsPhase.isPostWaitPeer])
          have hPeerLocR : (ph.stC (otherRank r0)).isPostLocalReduce = Bool.true := by
            cases h : ph.stC (otherRank r0) <;> simp [h, ConsPhase.isPostPubReady, ConsPhase.isPostLocalReduce] at hPeerPub ⊢
          have hAllLocR : ∀ src : Fin 2, (ph.stC src).isPostLocalReduce = Bool.true := fun src => by
            by_cases hs : src = r0
            · subst hs; simp [hst, ConsPhase.isPostLocalReduce]
            · rw [← otherRank_of_ne (Ne.symm hs)]; exact hPeerLocR
          unfold consAllReduceSeg globalPartialSeg consAllReduceReadAddrs at hrun
          simp only [List.map_cons, List.map_nil,
            hInv.mem_reduce 0 0 (hAllLocR 0), hInv.mem_reduce 1 0 (hAllLocR 1),
            hInv.mem_reduce 0 1 (hAllLocR 0), hInv.mem_reduce 1 1 (hAllLocR 1),
            readBF16Real?_of, Option.map_some, Option.some.injEq] at hrun
          subst hrun
          let ph' : PhaseState :=
            { ph with stC := fun r => if r = r0 then .c7_done else ph.stC r }
          refine ⟨ph', ?_⟩
          have hNewOut : ∀ r col : Fin 2,
              (applyWrites c.mem
                [(outAddr r0 0, .of .bf16 (some ((tsRankOrder r0 (0, 0)).eval
                    ![tsSlotOrder.eval (fun slot => vals 0 slot 0),
                      tsSlotOrder.eval (fun slot => vals 1 slot 0)]))),
                 (outAddr r0 1, .of .bf16 (some ((tsRankOrder r0 (0, 1)).eval
                    ![tsSlotOrder.eval (fun slot => vals 0 slot 1),
                      tsSlotOrder.eval (fun slot => vals 1 slot 1)])))]).cell (outAddr r col) =
              if r = r0 then .of .bf16 (some ((tsRankOrder r (0, col)).eval
                (fun src => tsSlotOrder.eval (fun slot => vals src slot col))))
              else c.mem.cell (outAddr r col) := by
            intro r col
            rw [applyWrites_putCell_2]
            by_cases hr : r = r0
            · subst hr; simp only [↓reduceIte]
              rcases fin2_cases col with rfl | rfl
              · rw [DistState.cell_putCell_ne _ (fun e => by cases (outAddr_inj e).2), DistState.cell_putCell]
                congr 2
              · rw [DistState.cell_putCell]
                congr 2
            · simp only [hr, ↓reduceIte]
              have hne : ∀ c', outAddr r col ≠ outAddr r0 c' := fun c' e => hr (outAddr_inj e).1
              rw [DistState.cell_putCell_ne _ (hne 1), DistState.cell_putCell_ne _ (hne 0)]
          have hOtherReg : ∀ p : Addr, p.region ≠ "symm_output_buffer" →
              (applyWrites c.mem
                [(outAddr r0 0, .of .bf16 (some ((tsRankOrder r0 (0, 0)).eval
                    ![tsSlotOrder.eval (fun slot => vals 0 slot 0),
                      tsSlotOrder.eval (fun slot => vals 1 slot 0)]))),
                 (outAddr r0 1, .of .bf16 (some ((tsRankOrder r0 (0, 1)).eval
                    ![tsSlotOrder.eval (fun slot => vals 0 slot 1),
                      tsSlotOrder.eval (fun slot => vals 1 slot 1)])))]).cell p = c.mem.cell p := by
            intro p hpReg
            rw [applyWrites_putCell_2,
                cell_putCell_ne_region _ (by simpa [outAddr] using hpReg),
                cell_putCell_ne_region _ (by simpa [outAddr] using hpReg)]
          have hSameFlags : ∀ r,
              (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
              (ph'.stC r).isPostLocalReduce = (ph.stC r).isPostLocalReduce ∧
              (ph'.stC r).isPostPubReady = (ph.stC r).isPostPubReady ∧
              (ph'.stC r).isPostWaitPeer = (ph.stC r).isPostWaitPeer := by
            intro r; dsimp only [ph']; split_ifs with h
            · subst h; rw [hst]; exact ⟨rfl, rfl, rfl, rfl⟩
            · exact ⟨rfl, rfl, rfl, rfl⟩
          refine
            { pending_nil := hInv.pending_nil
              pc_prod := fun r s => by
                simp [ph', Function.update_of_ne (tsProd_ne_tsCons r s r0), hInv.pc_prod]
              pc_cons := fun r => by
                dsimp only [ph']
                by_cases h : r = r0
                · subst h; simp [tsLaunch_prog_cons, consProg, Next.cursor, ConsPhase.cursor]
                · have hne : tsCons r ≠ tsCons r0 := fun e => h (tsCons_inj e)
                  simp [Function.update_of_ne hne, h, hInv.pc_cons]
              pc_other := fun a hP hC => by
                simp [Function.update_of_ne (hC r0), hInv.pc_other a hP hC]
              hist_kind := fun i x hx => by
                rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
                · exact phase_mono_occ (hInv.hist_kind i x hOld)
                    (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
                    (fun r h => by rw [(hSameFlags r).1]; exact h)
                    (fun r h => by rw [(hSameFlags r).2.1]; exact h)
                    (fun r h => by rw [(hSameFlags r).2.2.1]; exact h)
                    (fun r h => by rw [(hSameFlags r).2.2.2]; exact h)
                    (fun r h => by dsimp only [ph']; split_ifs; rfl; exact h)
                · exact .consAllReduce r0 (by simp [ph'])
              prod_not_both_loser := hInv.prod_not_both_loser
              prod_win_other_loser := hInv.prod_win_other_loser
              cons_waitFlag_requires_flag := fun r hw => by
                rw [(hSameFlags r).1] at hw; exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := fun r hw => by
                rw [(hSameFlags r).2.2.2] at hw; rw [(hSameFlags (otherRank r)).2.2.1]
                exact hInv.cons_waitPeer_requires_peerPub r hw
              mem_gemm := fun r s col h => by
                rw [hOtherReg _ (by simp [gemmAddr])]; exact hInv.mem_gemm r s col h
              mem_cnt := fun r => by
                rw [hOtherReg _ (by simp [cntAddr])]; exact hInv.mem_cnt r
              mem_flag := fun r => by
                rw [hOtherReg _ (by simp [flagAddr])]; exact hInv.mem_flag r
              mem_reduce := fun src col h => by
                rw [hOtherReg _ (by simp [reduceAddr]), (hSameFlags src).2.1] at *
                exact hInv.mem_reduce src col h
              mem_topkDone_diag := fun r => by
                rw [hOtherReg _ (by simp [topkDoneAddr])]; exact hInv.mem_topkDone_diag r
              mem_topkDone_off := fun src => by
                rw [hOtherReg _ (by simp [topkDoneAddr]), (hSameFlags src).2.2.1]
                exact hInv.mem_topkDone_off src
              mem_out := fun r col h => by
                rw [hNewOut r col]
                split_ifs with hr
                · rfl
                · dsimp only [ph'] at h; simp [hr] at h
                  exact hInv.mem_out r col h
              mem_frame := fun p hp => by
                apply Eq.trans (applyWrites_cell_not_mem _ _ _) (hInv.mem_frame p hp)
                intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
                rcases hm with rfl | rfl <;> exact hp (.out _ _)
              has_prodStore := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by
                rw [(hSameFlags r).1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consLocalReduce := fun r h => by
                rw [(hSameFlags r).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by
                rw [(hSameFlags r).2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by
                rw [(hSameFlags r).2.2.2] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
                exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; cases e
                exact hInv.uniq_consPubReady r i1 i2 h1' h2'
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                  exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                  exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                  exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_store_localReduce := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                  · exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
                  · have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) ej
                    dsimp [consAllReduceSeg, globalPartialSeg] at hw
                    have hm : reduceAddr r 0 ∈ { p | p ∈ consAllReduceWriteAddrs r0 } := by
                      rw [← hw]; simp [consLocalWriteAddrs]
                    simp only [Set.mem_setOf_eq, consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
                    rcases hm with h | h <;> (have := congrArg Addr.region h; simp [reduceAddr, outAddr] at this)
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_localReduce_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                  exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
                · have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) ei
                  dsimp [consAllReduceSeg, globalPartialSeg] at hw
                  have hm : reduceAddr r 0 ∈ { p | p ∈ consAllReduceWriteAddrs r0 } := by
                    rw [← hw]; simp [consLocalWriteAddrs]
                  simp only [Set.mem_setOf_eq, consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
                  rcases hm with h | h <;> (have := congrArg Addr.region h; simp [reduceAddr, outAddr] at this)
              hb_localReduce_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩; swap; cases ej
                  exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
                · have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) ei
                  dsimp [consAllReduceSeg, globalPartialSeg] at hw
                  have hm : reduceAddr (otherRank r) 0 ∈ { p | p ∈ consAllReduceWriteAddrs r0 } := by
                    rw [← hw]; simp [consLocalWriteAddrs]
                  simp only [Set.mem_setOf_eq, consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
                  rcases hm with h | h <;> (have := congrArg Addr.region h; simp [reduceAddr, outAddr] at this)
              hb_localReduce_allReduce := fun src dst i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
                  · exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _
                  · have hd := tsCons_inj (congrArg Occurrence.owner ej); subst hd
                    by_cases hEq : src = dst
                    · subst hEq
                      exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi')
                        (getElem?_append_last _ _) rfl rfl
                    · have hsrc : src = otherRank dst := (otherRank_of_ne (Ne.symm hEq)).symm
                      subst hsrc
                      obtain ⟨jw, hjw⟩ := hInv.has_consWaitPeer dst (by simp [hst, ConsPhase.isPostWaitPeer])
                      have h1 := (hInv.hb_localReduce_waitPeer dst i jw hi' hjw).mono_append
                        [.segment (tsCons dst) { p | p ∈ consAllReduceReadAddrs } { p | p ∈ consAllReduceWriteAddrs dst }]
                      have h2 : TSHB (c.history ++ [.segment (tsCons dst) { p | p ∈ consAllReduceReadAddrs } { p | p ∈ consAllReduceWriteAddrs dst }])
                          jw c.history.length :=
                        .po (hist_lt_of_getElem? hjw) (getElem?_append_old hjw)
                          (getElem?_append_last _ _) rfl rfl
                      exact .trans h1 h2
                · have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) ei
                  dsimp [consAllReduceSeg, globalPartialSeg] at hw
                  have hm : reduceAddr src 0 ∈ { p | p ∈ consAllReduceWriteAddrs r0 } := by
                    rw [← hw]; simp [consLocalWriteAddrs]
                  simp only [Set.mem_setOf_eq, consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
                  rcases hm with h | h <;> (have := congrArg Addr.region h; simp [reduceAddr, outAddr] at this) }
      · rw [hInv.pc_other a (fun r s h => hp ⟨r, s, h⟩) (fun r h => hc ⟨r, h⟩)] at hat
        cases hat
  | @fire a h t k final vs hat _ hfg =>
    by_cases hp : ∃ r s, a = tsProd r s
    · obtain ⟨r0, s0, rfl⟩ := hp
      rw [hInv.pc_prod r0 s0] at hat
      cases hst : ph.stP r0 s0 <;> rw [hst] at hat <;> simp [ProdPhase.cursor] at hat
      · -- p1_rmw -> p2_loserFin (old=0) or p4_winFlag (old=1)
        obtain ⟨rfl, rfl, rfl⟩ := hat
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hfg
        cases hfire
        have hNoReset := no_postReset_before_rmw hInv hst
        have hCntEq := hInv.mem_cnt r0
        have hOtherRmw : (ph.stP r0 (otherRank s0)).isPostRmw = Bool.false ∨
                         (ph.stP r0 (otherRank s0)).isPostRmw = Bool.true := by
          cases (ph.stP r0 (otherRank s0)).isPostRmw <;> simp
        rcases hOtherRmw with hOthF | hOthT
        · -- Case A: other slot has NOT done RMW yet -> old = 0 -> loser -> p2_loserFin
          have hExp0 : expectedCnt (ph.stP r0 0) (ph.stP r0 1) = 0 := by
            rcases fin2_cases s0 with rfl | rfl
            · have h1 : (ph.stP r0 1).isPostRmw = Bool.false := by simpa [otherRank] using hOthF
              rw [expectedCnt, hNoReset 0, hNoReset 1, hst, h1]; rfl
            · have h0 : (ph.stP r0 0).isPostRmw = Bool.false := by simpa [otherRank] using hOthF
              rw [expectedCnt, hNoReset 0, hNoReset 1, hst, h0]; rfl
          rw [hExp0] at hCntEq
          have hNextPc : prodAfterRmw [some (c.mem.cell (cntAddr r0))] = .prodFinish := by
            rw [hCntEq]; rfl
          let ph' : PhaseState :=
            { ph with stP := fun r s => if r = r0 ∧ s = s0 then .p2_loserFin else ph.stP r s }
          refine ⟨ph', ?_⟩
          have hSame : ∀ r s,
              (ph'.stP r s).isPostStore = (ph.stP r s).isPostStore ∧
              (ph'.stP r s).isWinner = (ph.stP r s).isWinner ∧
              (ph'.stP r s).isPostFlag = (ph.stP r s).isPostFlag ∧
              (ph'.stP r s).isPostReset = (ph.stP r s).isPostReset := by
            intro r s; dsimp only [ph']; split_ifs with h
            · obtain ⟨rfl, rfl⟩ := h; rw [hst]; exact ⟨rfl, rfl, rfl, rfl⟩
            · exact ⟨rfl, rfl, rfl, rfl⟩
          have hOtherNotLoser : (ph.stP r0 (otherRank s0)).isLoser = Bool.false := by
            cases h : ph.stP r0 (otherRank s0) <;> simp [h, ProdPhase.isPostRmw, ProdPhase.isLoser] at hOthF ⊢
          have hOtherNotWinner : (ph.stP r0 (otherRank s0)).isWinner = Bool.false := by
            cases h : ph.stP r0 (otherRank s0) <;> simp [h, ProdPhase.isPostRmw, ProdPhase.isWinner] at hOthF ⊢
          refine
            { pending_nil := hInv.pending_nil
              pc_prod := fun r s => by
                dsimp only [ph']
                by_cases h : r = r0 ∧ s = s0
                · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, hNextPc, ProdPhase.cursor]
                · have hne : tsProd r s ≠ tsProd r0 s0 := fun e => h (tsProd_inj e)
                  simp [Function.update_of_ne hne, h, hInv.pc_prod]
              pc_cons := fun r => by
                simp [ph', Function.update_of_ne (tsProd_ne_tsCons r0 s0 r).symm, hInv.pc_cons]
              pc_other := fun a hP hC => by
                simp [Function.update_of_ne (hP r0 s0), hInv.pc_other a hP hC]
              hist_kind := fun i x hx => by
                rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
                · exact phase_mono_occ (hInv.hist_kind i x hOld)
                    (fun r s h => by rw [(hSame r s).1]; exact h)
                    (fun r s h => by dsimp only [ph']; split_ifs; rfl; exact h)
                    (fun r s h => by rw [(hSame r s).2.2.1]; exact h)
                    (fun r s h => by rw [(hSame r s).2.2.2]; exact h)
                    (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h)
                · exact .prodRmw r0 s0 (by simp [ph', ProdPhase.isPostRmw])
              prod_not_both_loser := fun r ⟨h0, h1⟩ => by
                by_cases hr : r = r0
                · subst hr
                  rcases fin2_cases s0 with rfl | rfl
                  · dsimp only [ph'] at h1; simp at h1
                    have h1' : (ph.stP r 1).isLoser = Bool.false := by simpa [otherRank] using hOtherNotLoser
                    rw [h1'] at h1; cases h1
                  · dsimp only [ph'] at h0; simp at h0
                    have h0' : (ph.stP r 0).isLoser = Bool.false := by simpa [otherRank] using hOtherNotLoser
                    rw [h0'] at h0; cases h0
                · dsimp only [ph'] at h0 h1; simp [hr] at h0 h1
                  exact hInv.prod_not_both_loser r ⟨h0, h1⟩
              prod_win_other_loser := fun r s hw => by
                rw [(hSame r s).2.1] at hw
                dsimp only [ph']
                split_ifs with h
                · rfl
                · exact hInv.prod_win_other_loser r s hw
              cons_waitFlag_requires_flag := fun r hw => by
                rw [(hSame r 0).2.2.1, (hSame r 1).2.2.1]; exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
              mem_gemm := fun r s col h => by
                rw [(hSame r s).1] at h; dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, cntAddr] at this)]
                exact hInv.mem_gemm r s col h
              mem_cnt := fun r => by
                dsimp only [tsLaunch]
                by_cases hr : r = r0
                · subst hr
                  rw [w.read_same, hCntEq]
                  have hExp1 : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = 1 := by
                    rcases fin2_cases s0 with rfl | rfl
                    · have h1 : (ph.stP r 1).isPostRmw = Bool.false := by simpa [otherRank] using hOthF
                      dsimp only [ph']; rw [expectedCnt]
                      simp only [true_and, ↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]
                      rw [hNoReset 1, h1]; rfl
                    · have h0 : (ph.stP r 0).isPostRmw = Bool.false := by simpa [otherRank] using hOthF
                      dsimp only [ph']; rw [expectedCnt]
                      simp only [true_and, ↓reduceIte, show (0 : Fin 2) ≠ 1 by decide]
                      rw [hNoReset 0, h0]; rfl
                  rw [hExp1]; rfl
                · rw [w.read_other _ _ _ _ (fun e => hr (cntAddr_inj e))]
                  have hEq : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = expectedCnt (ph.stP r 0) (ph.stP r 1) := by
                    simp [ph', hr, expectedCnt]
                  rw [hEq]; exact hInv.mem_cnt r
              mem_flag := fun r => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [flagAddr, cntAddr] at this),
                    (hSame r 0).2.2.1, (hSame r 1).2.2.1]
                exact hInv.mem_flag r
              mem_reduce := fun src col h => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [reduceAddr, cntAddr] at this)]
                exact hInv.mem_reduce src col h
              mem_topkDone_diag := fun r => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [topkDoneAddr, cntAddr] at this)]
                exact hInv.mem_topkDone_diag r
              mem_topkDone_off := fun src => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [topkDoneAddr, cntAddr] at this)]
                exact hInv.mem_topkDone_off src
              mem_out := fun r col h => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, cntAddr] at this)]
                exact hInv.mem_out r col h
              mem_frame := fun p hp => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => hp (by rw [e]; exact .cnt r0))]
                exact hInv.mem_frame p hp
              has_prodStore := fun r s h => by
                rw [(hSame r s).1] at h; obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by
                by_cases hrs : r = r0 ∧ s = s0
                · obtain ⟨rfl, rfl⟩ := hrs; exact ⟨c.history.length, getElem?_append_last _ _⟩
                · dsimp only [ph'] at h; simp [hrs] at h
                  obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by
                rw [(hSame r s).2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consLocalReduce := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodRmwEmit] at e
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodRmwEmit] at e
                exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                exact hInv.uniq_consPubReady r i1 i2 h1' h2'
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
                · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                  exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi') (getElem?_append_last _ _) rfl rfl
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rw [(hSame r s).2.1] at hw
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                  · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                  · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                    rw [hst] at hw; cases hw
                · obtain ⟨rfl, hs⟩ := tsProd_inj (congrArg Occurrence.owner ei)
                  have hs' : s = otherRank s0 := by rw [← otherRank_invol s, hs]
                  subst hs'; rw [hOtherNotWinner] at hw; cases hw
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodRmwEmit] at e
                exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
              hb_store_localReduce := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
              hb_localReduce_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
              hb_localReduce_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
              hb_localReduce_allReduce := fun src dst i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _ }
        · -- Case B: other slot HAS done RMW -> old = 1 -> winner -> p4_winFlag
          have hExp1 : expectedCnt (ph.stP r0 0) (ph.stP r0 1) = 1 := by
            rcases fin2_cases s0 with rfl | rfl
            · have h1 : (ph.stP r0 1).isPostRmw = Bool.true := by simpa [otherRank] using hOthT
              rw [expectedCnt, hNoReset 0, hNoReset 1, hst, h1]; rfl
            · have h0 : (ph.stP r0 0).isPostRmw = Bool.true := by simpa [otherRank] using hOthT
              rw [expectedCnt, hNoReset 0, hNoReset 1, hst, h0]; rfl
          rw [hExp1] at hCntEq
          have hNextPc : prodAfterRmw [some (c.mem.cell (cntAddr r0))] = .prodFlag := by
            rw [hCntEq]; rfl
          have hOtherLoser : (ph.stP r0 (otherRank s0)).isLoser = Bool.true := by
            cases h : ph.stP r0 (otherRank s0) <;> simp [h, ProdPhase.isPostRmw, ProdPhase.isLoser] at hOthT ⊢
            all_goals
              have hw : (ph.stP r0 (otherRank s0)).isWinner = Bool.true := by simp [h, ProdPhase.isWinner]
              have hl := hInv.prod_win_other_loser r0 (otherRank s0) hw
              rw [otherRank_invol, hst] at hl; cases hl
          let ph' : PhaseState :=
            { ph with stP := fun r s => if r = r0 ∧ s = s0 then .p4_winFlag else ph.stP r s }
          refine ⟨ph', ?_⟩
          have hSame : ∀ r s,
              (ph'.stP r s).isPostStore = (ph.stP r s).isPostStore ∧
              (ph'.stP r s).isLoser = (ph.stP r s).isLoser ∧
              (ph'.stP r s).isPostFlag = (ph.stP r s).isPostFlag ∧
              (ph'.stP r s).isPostReset = (ph.stP r s).isPostReset := by
            intro r s; dsimp only [ph']; split_ifs with h
            · obtain ⟨rfl, rfl⟩ := h; rw [hst]; exact ⟨rfl, rfl, rfl, rfl⟩
            · exact ⟨rfl, rfl, rfl, rfl⟩
          refine
            { pending_nil := hInv.pending_nil
              pc_prod := fun r s => by
                dsimp only [ph']
                by_cases h : r = r0 ∧ s = s0
                · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, hNextPc, ProdPhase.cursor]
                · have hne : tsProd r s ≠ tsProd r0 s0 := fun e => h (tsProd_inj e)
                  simp [Function.update_of_ne hne, h, hInv.pc_prod]
              pc_cons := fun r => by
                simp [ph', Function.update_of_ne (tsProd_ne_tsCons r0 s0 r).symm, hInv.pc_cons]
              pc_other := fun a hP hC => by
                simp [Function.update_of_ne (hP r0 s0), hInv.pc_other a hP hC]
              hist_kind := fun i x hx => by
                rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
                · exact phase_mono_occ (hInv.hist_kind i x hOld)
                    (fun r s h => by rw [(hSame r s).1]; exact h)
                    (fun r s h => by dsimp only [ph']; split_ifs; rfl; exact h)
                    (fun r s h => by rw [(hSame r s).2.2.1]; exact h)
                    (fun r s h => by rw [(hSame r s).2.2.2]; exact h)
                    (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h)
                · exact .prodRmw r0 s0 (by simp [ph', ProdPhase.isPostRmw])
              prod_not_both_loser := fun r ⟨h0, h1⟩ => by
                rw [(hSame r 0).2.1] at h0; rw [(hSame r 1).2.1] at h1
                exact hInv.prod_not_both_loser r ⟨h0, h1⟩
              prod_win_other_loser := fun r s hw => by
                rw [(hSame r (otherRank s)).2.1]
                by_cases hrs : r = r0 ∧ s = s0
                · obtain ⟨rfl, rfl⟩ := hrs; exact hOtherLoser
                · dsimp only [ph'] at hw; simp [hrs] at hw
                  exact hInv.prod_win_other_loser r s hw
              cons_waitFlag_requires_flag := fun r hw => by
                rw [(hSame r 0).2.2.1, (hSame r 1).2.2.1]; exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
              mem_gemm := fun r s col h => by
                rw [(hSame r s).1] at h; dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, cntAddr] at this)]
                exact hInv.mem_gemm r s col h
              mem_cnt := fun r => by
                dsimp only [tsLaunch]
                by_cases hr : r = r0
                · subst hr
                  rw [w.read_same, hCntEq]
                  have hExp2 : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = 2 := by
                    rcases fin2_cases s0 with rfl | rfl
                    · have h1 : (ph.stP r 1).isPostRmw = Bool.true := by simpa [otherRank] using hOthT
                      dsimp only [ph']; rw [expectedCnt]
                      simp only [true_and, ↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]
                      rw [hNoReset 1, h1]; rfl
                    · have h0 : (ph.stP r 0).isPostRmw = Bool.true := by simpa [otherRank] using hOthT
                      dsimp only [ph']; rw [expectedCnt]
                      simp only [true_and, ↓reduceIte, show (0 : Fin 2) ≠ 1 by decide]
                      rw [hNoReset 0, h0]; rfl
                  rw [hExp2]; rfl
                · rw [w.read_other _ _ _ _ (fun e => hr (cntAddr_inj e))]
                  have hEq : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = expectedCnt (ph.stP r 0) (ph.stP r 1) := by
                    simp [ph', hr, expectedCnt]
                  rw [hEq]; exact hInv.mem_cnt r
              mem_flag := fun r => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [flagAddr, cntAddr] at this),
                    (hSame r 0).2.2.1, (hSame r 1).2.2.1]
                exact hInv.mem_flag r
              mem_reduce := fun src col h => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [reduceAddr, cntAddr] at this)]
                exact hInv.mem_reduce src col h
              mem_topkDone_diag := fun r => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [topkDoneAddr, cntAddr] at this)]
                exact hInv.mem_topkDone_diag r
              mem_topkDone_off := fun src => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [topkDoneAddr, cntAddr] at this)]
                exact hInv.mem_topkDone_off src
              mem_out := fun r col h => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, cntAddr] at this)]
                exact hInv.mem_out r col h
              mem_frame := fun p hp => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => hp (by rw [e]; exact .cnt r0))]
                exact hInv.mem_frame p hp
              has_prodStore := fun r s h => by
                rw [(hSame r s).1] at h; obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by
                by_cases hrs : r = r0 ∧ s = s0
                · obtain ⟨rfl, rfl⟩ := hrs; exact ⟨c.history.length, getElem?_append_last _ _⟩
                · dsimp only [ph'] at h; simp [hrs] at h
                  obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by
                rw [(hSame r s).2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consLocalReduce := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodRmwEmit] at e
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodRmwEmit] at e
                exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                exact hInv.uniq_consPubReady r i1 i2 h1' h2'
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
                · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                  exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi') (getElem?_append_last _ _) rfl rfl
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
                  · by_cases hrs : r = r0 ∧ s = s0
                    · obtain ⟨rfl, rfl⟩ := hrs
                      have hP := occKind_prodRmw_inv (hInv.hist_kind j _ hj')
                      rw [hst] at hP; cases hP
                    · dsimp only [ph'] at hw; simp [hrs] at hw
                      exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                  · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                    have hlt : i < c.history.length := hist_lt_of_getElem? hi'
                    have hrf : ReadsFrom (c.history ++ [.issued (tsProd r s) (prodRmwEmit Bool.true r s)])
                        i c.history.length (.word (cntAddr r)) := by
                      refine ⟨hlt, fun m z hmi hmj hz => ?_, by simp [Counter.IsBarrier]⟩
                      rw [List.getElem?_append_left hmj] at hz
                      exact occKind_extendsRelease_cnt hNoReset (hInv.hist_kind m z hz)
                    exact .rf (getElem?_append_old hi') (getElem?_append_last _ _)
                      rfl rfl rfl rfl rfl rfl rfl rfl hrf
                · obtain ⟨rfl, hs⟩ := tsProd_inj (congrArg Occurrence.owner ei)
                  have hs' : s = otherRank s0 := by rw [← otherRank_invol s, hs]
                  subst hs'
                  dsimp only [ph'] at hw
                  simp [otherRank_ne s0] at hw
                  have hNotW : (ph.stP r (otherRank s0)).isWinner = Bool.false := by
                    cases h : ph.stP r (otherRank s0) <;> simp [h, ProdPhase.isLoser, ProdPhase.isWinner] at hOtherLoser ⊢
                  rw [hNotW] at hw; cases hw
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodRmwEmit] at e
                exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
              hb_store_localReduce := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
              hb_localReduce_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
              hb_localReduce_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
                exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
              hb_localReduce_allReduce := fun src dst i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _ }
      · -- p5_winFlagEmit -> p6_winReset
        obtain ⟨rfl, rfl, rfl⟩ := hat
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hfg
        cases hfire
        have hOtherLoser := hInv.prod_win_other_loser r0 s0 (by simp [hst, ProdPhase.isWinner])
        have hOtherNotPostFlag : (ph.stP r0 (otherRank s0)).isPostFlag = Bool.false := by
          cases h : ph.stP r0 (otherRank s0) <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostFlag] at hOtherLoser ⊢
        have hOtherPostRmw : (ph.stP r0 (otherRank s0)).isPostRmw = Bool.true := by
          cases h : ph.stP r0 (otherRank s0) <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostRmw] at hOtherLoser ⊢
        have hNoPreFlag : ∀ s j, ¬ atProdFlag c.history j r0 s := fun s j hj => by
          have hP := occKind_prodFlag_inv (hInv.hist_kind j _ hj)
          by_cases hs : s = s0
          · subst hs; rw [hst] at hP; cases hP
          · rw [← otherRank_of_ne (Ne.symm hs), hOtherNotPostFlag] at hP; cases hP
        let ph' : PhaseState :=
          { ph with stP := fun r s => if r = r0 ∧ s = s0 then .p6_winReset else ph.stP r s }
        refine ⟨ph', ?_⟩
        have hSame : ∀ r s,
            (ph'.stP r s).isPostStore = (ph.stP r s).isPostStore ∧
            (ph'.stP r s).isPostRmw = (ph.stP r s).isPostRmw ∧
            (ph'.stP r s).isLoser = (ph.stP r s).isLoser ∧
            (ph'.stP r s).isWinner = (ph.stP r s).isWinner ∧
            (ph'.stP r s).isPostReset = (ph.stP r s).isPostReset := by
          intro r s; dsimp only [ph']; split_ifs with h
          · obtain ⟨rfl, rfl⟩ := h; rw [hst]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
          · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        refine
          { pending_nil := hInv.pending_nil
            pc_prod := fun r s => by
              dsimp only [ph']
              by_cases h : r = r0 ∧ s = s0
              · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, ProdPhase.cursor]
              · have hne : tsProd r s ≠ tsProd r0 s0 := fun e => h (tsProd_inj e)
                simp [Function.update_of_ne hne, h, hInv.pc_prod]
            pc_cons := fun r => by
              simp [ph', Function.update_of_ne (tsProd_ne_tsCons r0 s0 r).symm, hInv.pc_cons]
            pc_other := fun a hP hC => by
              simp [Function.update_of_ne (hP r0 s0), hInv.pc_other a hP hC]
            hist_kind := fun i x hx => by
              rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
              · exact phase_mono_occ (hInv.hist_kind i x hOld)
                  (fun r s h => by rw [(hSame r s).1]; exact h)
                  (fun r s h => by rw [(hSame r s).2.1]; exact h)
                  (fun r s h => by dsimp only [ph']; split_ifs; rfl; exact h)
                  (fun r s h => by rw [(hSame r s).2.2.2.2]; exact h)
                  (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h)
              · exact .prodFlag r0 s0 (by simp [ph', ProdPhase.isPostFlag])
            prod_not_both_loser := fun r ⟨h0, h1⟩ => by
              rw [(hSame r 0).2.2.1] at h0; rw [(hSame r 1).2.2.1] at h1
              exact hInv.prod_not_both_loser r ⟨h0, h1⟩
            prod_win_other_loser := fun r s hw => by
              rw [(hSame r s).2.2.2.1] at hw; rw [(hSame r (otherRank s)).2.2.1]
              exact hInv.prod_win_other_loser r s hw
            cons_waitFlag_requires_flag := fun r hw => by
              rcases hInv.cons_waitFlag_requires_flag r hw with h0 | h1
              · exact Or.inl (by dsimp only [ph']; split_ifs; rfl; exact h0)
              · exact Or.inr (by dsimp only [ph']; split_ifs; rfl; exact h1)
            cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
            mem_gemm := fun r s col h => by
              rw [(hSame r s).1] at h; dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, flagAddr] at this)]
              exact hInv.mem_gemm r s col h
            mem_cnt := fun r => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [cntAddr, flagAddr] at this)]
              have hEq : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = expectedCnt (ph.stP r 0) (ph.stP r 1) := by
                simp [expectedCnt, (hSame r 0).2.1, (hSame r 1).2.1, (hSame r 0).2.2.2.2, (hSame r 1).2.2.2.2]
              rw [hEq]; exact hInv.mem_cnt r
            mem_flag := fun r => by
              dsimp only [tsLaunch]
              by_cases hr : r = r0
              · subst hr; rw [w.read_same]
                rcases fin2_cases s0 with rfl | rfl <;> simp [ph', ProdPhase.isPostFlag]
              · rw [w.read_other _ _ _ _ (fun e => hr (flagAddr_inj e))]
                have h0 : (ph'.stP r 0).isPostFlag = (ph.stP r 0).isPostFlag := by simp [ph', hr]
                have h1 : (ph'.stP r 1).isPostFlag = (ph.stP r 1).isPostFlag := by simp [ph', hr]
                rw [h0, h1]; exact hInv.mem_flag r
            mem_reduce := fun src col h => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [reduceAddr, flagAddr] at this)]
              exact hInv.mem_reduce src col h
            mem_topkDone_diag := fun r => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [topkDoneAddr, flagAddr] at this)]
              exact hInv.mem_topkDone_diag r
            mem_topkDone_off := fun src => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [topkDoneAddr, flagAddr] at this)]
              exact hInv.mem_topkDone_off src
            mem_out := fun r col h => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, flagAddr] at this)]
              exact hInv.mem_out r col h
            mem_frame := fun p hp => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => hp (by rw [e]; exact .flag r0))]
              exact hInv.mem_frame p hp
            has_prodStore := fun r s h => by
              rw [(hSame r s).1] at h; obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodRmw := fun r s h => by
              rw [(hSame r s).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodFlag := fun r s h => by
              by_cases hrs : r = r0 ∧ s = s0
              · obtain ⟨rfl, rfl⟩ := hrs; exact ⟨c.history.length, getElem?_append_last _ _⟩
              · dsimp only [ph'] at h; simp [hrs] at h
                obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitFlag := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
            has_consLocalReduce := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
            has_consPubReady := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitPeer := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
            uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨rfl, e1⟩
              · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner e2)
                  exact (hNoPreFlag s1 i1 h1').elim
              · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨rfl, e2⟩
                · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner e1)
                  exact (hNoPreFlag s2 i2 h2').elim
                · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner e1)
                  obtain ⟨_, rfl⟩ := tsProd_inj (congrArg Occurrence.owner e2)
                  exact ⟨rfl, rfl⟩
            uniq_consPubReady := fun r i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              exact hInv.uniq_consPubReady r i1 i2 h1' h2'
            hb_store_rmw := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [prodRmwEmit, prodFlagEmit] at e
              exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
            hb_loserRmw_winRmw := fun r s i j hw hi hj => by
              rw [(hSame r s).2.2.2.1] at hw
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; simp [prodRmwEmit, prodFlagEmit] at e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [prodRmwEmit, prodFlagEmit] at e
              exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
            hb_store_flag := fun r w s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
              · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
              · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                by_cases hEq : s = w
                · subst hEq
                  exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi') (getElem?_append_last _ _) rfl rfl
                · have hs : s = otherRank w := (otherRank_of_ne (Ne.symm hEq)).symm
                  subst hs
                  obtain ⟨jL, hjL⟩ := hInv.has_prodRmw r (otherRank w) hOtherPostRmw
                  obtain ⟨jW, hjW⟩ := hInv.has_prodRmw r w (by simp [hst, ProdPhase.isPostRmw])
                  have h1 := (hInv.hb_store_rmw r (otherRank w) i jL hi' hjL).mono_append [.issued (tsProd r w) (prodFlagEmit r w)]
                  have h2 := (hInv.hb_loserRmw_winRmw r w jL jW (by simp [hst, ProdPhase.isWinner]) hjL hjW).mono_append [.issued (tsProd r w) (prodFlagEmit r w)]
                  have h3 : TSHB (c.history ++ [.issued (tsProd r w) (prodFlagEmit r w)]) jW c.history.length :=
                    .po (hist_lt_of_getElem? hjW) (getElem?_append_old hjW) (getElem?_append_last _ _) rfl rfl
                  exact .trans (.trans h1 h2) h3
            hb_store_waitFlag := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
            hb_store_localReduce := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
              exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
            hb_localReduce_pubReady := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
            hb_localReduce_waitPeer := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
            hb_localReduce_allReduce := fun src dst i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
              exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _ }
      · -- p7_winResetEmit -> p8_winFin
        obtain ⟨rfl, rfl, rfl⟩ := hat
        obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hfg
        cases hfire
        let ph' : PhaseState :=
          { ph with stP := fun r s => if r = r0 ∧ s = s0 then .p8_winFin else ph.stP r s }
        refine ⟨ph', ?_⟩
        have hSame : ∀ r s,
            (ph'.stP r s).isPostStore = (ph.stP r s).isPostStore ∧
            (ph'.stP r s).isPostRmw = (ph.stP r s).isPostRmw ∧
            (ph'.stP r s).isLoser = (ph.stP r s).isLoser ∧
            (ph'.stP r s).isWinner = (ph.stP r s).isWinner ∧
            (ph'.stP r s).isPostFlag = (ph.stP r s).isPostFlag := by
          intro r s; dsimp only [ph']; split_ifs with h
          · obtain ⟨rfl, rfl⟩ := h; rw [hst]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
          · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        refine
          { pending_nil := hInv.pending_nil
            pc_prod := fun r s => by
              dsimp only [ph']
              by_cases h : r = r0 ∧ s = s0
              · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, ProdPhase.cursor]
              · have hne : tsProd r s ≠ tsProd r0 s0 := fun e => h (tsProd_inj e)
                simp [Function.update_of_ne hne, h, hInv.pc_prod]
            pc_cons := fun r => by
              simp [ph', Function.update_of_ne (tsProd_ne_tsCons r0 s0 r).symm, hInv.pc_cons]
            pc_other := fun a hP hC => by
              simp [Function.update_of_ne (hP r0 s0), hInv.pc_other a hP hC]
            hist_kind := fun i x hx => by
              rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
              · exact phase_mono_occ (hInv.hist_kind i x hOld)
                  (fun r s h => by rw [(hSame r s).1]; exact h)
                  (fun r s h => by rw [(hSame r s).2.1]; exact h)
                  (fun r s h => by rw [(hSame r s).2.2.2.2]; exact h)
                  (fun r s h => by dsimp only [ph']; split_ifs; rfl; exact h)
                  (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h) (fun _ h => h)
              · exact .prodReset r0 s0 (by simp [ph', ProdPhase.isPostReset])
            prod_not_both_loser := fun r ⟨h0, h1⟩ => by
              rw [(hSame r 0).2.2.1] at h0; rw [(hSame r 1).2.2.1] at h1
              exact hInv.prod_not_both_loser r ⟨h0, h1⟩
            prod_win_other_loser := fun r s hw => by
              rw [(hSame r s).2.2.2.1] at hw; rw [(hSame r (otherRank s)).2.2.1]
              exact hInv.prod_win_other_loser r s hw
            cons_waitFlag_requires_flag := fun r hw => by
              rw [(hSame r 0).2.2.2.2, (hSame r 1).2.2.2.2]; exact hInv.cons_waitFlag_requires_flag r hw
            cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
            mem_gemm := fun r s col h => by
              rw [(hSame r s).1] at h; dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, cntAddr] at this)]
              exact hInv.mem_gemm r s col h
            mem_cnt := fun r => by
              dsimp only [tsLaunch]
              by_cases hr : r = r0
              · subst hr; rw [w.read_same]
                rcases fin2_cases s0 with rfl | rfl <;> simp [ph', expectedCnt, ProdPhase.isPostReset]
              · rw [w.read_other _ _ _ _ (fun e => hr (cntAddr_inj e))]
                have hEq : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = expectedCnt (ph.stP r 0) (ph.stP r 1) := by
                  simp [ph', hr, expectedCnt]
                rw [hEq]; exact hInv.mem_cnt r
            mem_flag := fun r => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [flagAddr, cntAddr] at this),
                  (hSame r 0).2.2.2.2, (hSame r 1).2.2.2.2]
              exact hInv.mem_flag r
            mem_reduce := fun src col h => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [reduceAddr, cntAddr] at this)]
              exact hInv.mem_reduce src col h
            mem_topkDone_diag := fun r => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [topkDoneAddr, cntAddr] at this)]
              exact hInv.mem_topkDone_diag r
            mem_topkDone_off := fun src => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [topkDoneAddr, cntAddr] at this)]
              exact hInv.mem_topkDone_off src
            mem_out := fun r col h => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, cntAddr] at this)]
              exact hInv.mem_out r col h
            mem_frame := fun p hp => by
              dsimp only [tsLaunch]
              rw [w.read_other _ _ _ _ (fun e => hp (by rw [e]; exact .cnt r0))]
              exact hInv.mem_frame p hp
            has_prodStore := fun r s h => by
              rw [(hSame r s).1] at h; obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodRmw := fun r s h => by
              rw [(hSame r s).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodFlag := fun r s h => by
              rw [(hSame r s).2.2.2.2] at h; obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitFlag := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
            has_consLocalReduce := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
            has_consPubReady := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitPeer := fun r h => by obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
            uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodResetEmit] at e
              rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodResetEmit] at e
              exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
            uniq_consPubReady := fun r i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              exact hInv.uniq_consPubReady r i1 i2 h1' h2'
            hb_store_rmw := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [prodRmwEmit, prodResetEmit] at e
              exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
            hb_loserRmw_winRmw := fun r s i j hw hi hj => by
              rw [(hSame r s).2.2.2.1] at hw
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; simp [prodRmwEmit, prodResetEmit] at e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [prodRmwEmit, prodResetEmit] at e
              exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
            hb_store_flag := fun r w s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [prodFlagEmit, prodResetEmit] at e
              exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
            hb_store_waitFlag := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
            hb_store_localReduce := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
              exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
            hb_localReduce_pubReady := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
            hb_localReduce_waitPeer := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
            hb_localReduce_allReduce := fun src dst i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
              exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _ }
    · by_cases hc : ∃ r, a = tsCons r
      · obtain ⟨r0, rfl⟩ := hc
        rw [hInv.pc_cons r0] at hat
        cases hst : ph.stC r0 <;> rw [hst] at hat <;> simp [ConsPhase.cursor] at hat
        · -- c1_waitFlagEmit -> c2_localReduce
          obtain ⟨rfl, rfl, rfl⟩ := hat
          obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hfg
          cases hfire with
          | wait _ _ _ _ _ actual hcnt hholds =>
            have hFlagOne : ((ph.stP r0 0).isPostFlag || (ph.stP r0 1).isPostFlag) = Bool.true := by
              have hmf := hInv.mem_flag r0
              dsimp [Machine.count?] at hcnt; rw [hmf] at hcnt
              cases hf : ((ph.stP r0 0).isPostFlag || (ph.stP r0 1).isPostFlag)
              · rw [hf] at hcnt; simp [MemCell.readAs, MemCell.of] at hcnt; subst hcnt; simp [Cmp.holds] at hholds
              · rfl
            have hFlagOr : (ph.stP r0 0).isPostFlag = Bool.true ∨ (ph.stP r0 1).isPostFlag = Bool.true := by
              simpa [Bool.or_eq_true] using hFlagOne
            let ph' : PhaseState :=
              { ph with stC := fun r => if r = r0 then .c2_localReduce else ph.stC r }
            refine ⟨ph', ?_⟩
            have hSame : ∀ r,
                (ph'.stC r).isPostLocalReduce = (ph.stC r).isPostLocalReduce ∧
                (ph'.stC r).isPostPubReady = (ph.stC r).isPostPubReady ∧
                (ph'.stC r).isPostWaitPeer = (ph.stC r).isPostWaitPeer ∧
                (ph'.stC r = .c7_done ↔ ph.stC r = .c7_done) := by
              intro r; dsimp only [ph']; split_ifs with h
              · subst h; rw [hst]; exact ⟨rfl, rfl, rfl, by simp⟩
              · exact ⟨rfl, rfl, rfl, Iff.rfl⟩
            refine
              { pending_nil := hInv.pending_nil
                pc_prod := fun r s => by
                  simp [ph', Function.update_of_ne (tsProd_ne_tsCons r s r0), hInv.pc_prod]
                pc_cons := fun r => by
                  dsimp only [ph']
                  by_cases h : r = r0
                  · subst h; simp [Function.update_self, ConsPhase.cursor]
                  · have hne : tsCons r ≠ tsCons r0 := fun e => h (tsCons_inj e)
                    simp [Function.update_of_ne hne, h, hInv.pc_cons]
                pc_other := fun a hP hC => by
                  simp [Function.update_of_ne (hC r0), hInv.pc_other a hP hC]
                hist_kind := fun i x hx => by
                  rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
                  · exact phase_mono_occ (hInv.hist_kind i x hOld)
                      (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
                      (fun r h => by dsimp only [ph']; split_ifs; rfl; exact h)
                      (fun r h => by rw [(hSame r).1]; exact h)
                      (fun r h => by rw [(hSame r).2.1]; exact h)
                      (fun r h => by rw [(hSame r).2.2.1]; exact h)
                      (fun r h => (hSame r).2.2.2.mpr h)
                  · exact .consWaitFlag r0 (by simp [ph', ConsPhase.isPostWaitFlag])
                prod_not_both_loser := hInv.prod_not_both_loser
                prod_win_other_loser := hInv.prod_win_other_loser
                cons_waitFlag_requires_flag := fun r hw => by
                  by_cases hr : r = r0
                  · subst hr; exact hFlagOr
                  · dsimp only [ph'] at hw; simp [hr] at hw; exact hInv.cons_waitFlag_requires_flag r hw
                cons_waitPeer_requires_peerPub := fun r hw => by
                  rw [(hSame r).2.2.1] at hw; rw [(hSame (otherRank r)).2.1]
                  exact hInv.cons_waitPeer_requires_peerPub r hw
                mem_gemm := hInv.mem_gemm
                mem_cnt := hInv.mem_cnt
                mem_flag := hInv.mem_flag
                mem_reduce := fun src col h => by rw [(hSame src).1] at h; exact hInv.mem_reduce src col h
                mem_topkDone_diag := hInv.mem_topkDone_diag
                mem_topkDone_off := fun src => by rw [(hSame src).2.1]; exact hInv.mem_topkDone_off src
                mem_out := fun r col h => hInv.mem_out r col ((hSame r).2.2.2.mp h)
                mem_frame := hInv.mem_frame
                has_prodStore := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
                has_prodRmw := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
                has_prodFlag := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
                has_consWaitFlag := fun r h => by
                  by_cases hr : r = r0
                  · subst hr; exact ⟨c.history.length, getElem?_append_last _ _⟩
                  · dsimp only [ph'] at h; simp [hr] at h
                    obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
                has_consLocalReduce := fun r h => by
                  rw [(hSame r).1] at h; obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
                has_consPubReady := fun r h => by
                  rw [(hSame r).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
                has_consWaitPeer := fun r h => by
                  rw [(hSame r).2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
                uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                  rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s1 r0 (congrArg Occurrence.owner e)).elim
                  rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s2 r0 (congrArg Occurrence.owner e)).elim
                  exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                uniq_consPubReady := fun r i1 i2 h1 h2 => by
                  rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; simp [consPubReadyEmit, consWaitFlagEmit] at e
                  rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; simp [consPubReadyEmit, consWaitFlagEmit] at e
                  exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                hb_store_rmw := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
                  exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r (otherRank s) r0 (congrArg Occurrence.owner e)).elim
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
                  exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                hb_store_flag := fun r w s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r w r0 (congrArg Occurrence.owner e)).elim
                  exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                hb_store_waitFlag := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
                  · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                  · have hr := tsCons_inj (congrArg Occurrence.owner ej); subst hr
                    have hWinFlag : ∃ w jf, atProdFlag c.history jf r w := by
                      rcases hFlagOr with h0 | h1
                      · obtain ⟨jf, hjf⟩ := hInv.has_prodFlag r 0 h0; exact ⟨0, jf, hjf⟩
                      · obtain ⟨jf, hjf⟩ := hInv.has_prodFlag r 1 h1; exact ⟨1, jf, hjf⟩
                    obtain ⟨wS, jf, hjf⟩ := hWinFlag
                    have h1 := (hInv.hb_store_flag r wS s i jf hi' hjf).mono_append [.issued (tsCons r) (consWaitFlagEmit r)]
                    have hlt : jf < c.history.length := hist_lt_of_getElem? hjf
                    have hrf : ReadsFrom (c.history ++ [.issued (tsCons r) (consWaitFlagEmit r)])
                        jf c.history.length (.word (flagAddr r)) := by
                      refine ⟨hlt, fun m z hmj hml hz => ?_, by simp [Counter.IsBarrier]⟩
                      rw [List.getElem?_append_left hml] at hz
                      intro k' m' hacc hw'
                      obtain ⟨s', hs'⟩ := occKind_writes_flag (hInv.hist_kind m z hz) hacc hw'
                      subst hs'
                      have hEq := (hInv.uniq_prodFlag r wS s' jf m hjf hz).2
                      omega
                    have h2 : TSHB (c.history ++ [.issued (tsCons r) (consWaitFlagEmit r)]) jf c.history.length :=
                      .rf (getElem?_append_old hjf) (getElem?_append_last _ _)
                        rfl rfl rfl rfl rfl rfl rfl rfl hrf
                    exact .trans h1 h2
                hb_store_localReduce := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                  exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
                hb_localReduce_pubReady := fun r i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [consPubReadyEmit, consWaitFlagEmit] at e
                  exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
                hb_localReduce_waitPeer := fun r i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [consWaitPeerEmit, consWaitFlagEmit] at e
                  exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
                hb_localReduce_allReduce := fun src dst i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                  exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _ }
        · -- c3_pubReadyEmit -> c4_waitPeer
          obtain ⟨rfl, rfl, rfl⟩ := hat
          obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hfg
          cases hfire
          have hNoPrePub : ∀ j, ¬ atConsPubReady c.history j r0 := fun j hj => by
            have hP := occKind_consPubReady_inv (hInv.hist_kind j _ hj)
            rw [hst] at hP; cases hP
          let ph' : PhaseState :=
            { ph with stC := fun r => if r = r0 then .c4_waitPeer else ph.stC r }
          refine ⟨ph', ?_⟩
          have hSame : ∀ r,
              (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
              (ph'.stC r).isPostLocalReduce = (ph.stC r).isPostLocalReduce ∧
              (ph'.stC r).isPostWaitPeer = (ph.stC r).isPostWaitPeer ∧
              (ph'.stC r = .c7_done ↔ ph.stC r = .c7_done) := by
            intro r; dsimp only [ph']; split_ifs with h
            · subst h; rw [hst]; exact ⟨rfl, rfl, rfl, by simp⟩
            · exact ⟨rfl, rfl, rfl, Iff.rfl⟩
          refine
            { pending_nil := hInv.pending_nil
              pc_prod := fun r s => by
                simp [ph', Function.update_of_ne (tsProd_ne_tsCons r s r0), hInv.pc_prod]
              pc_cons := fun r => by
                dsimp only [ph']
                by_cases h : r = r0
                · subst h; simp [Function.update_self, ConsPhase.cursor]
                · have hne : tsCons r ≠ tsCons r0 := fun e => h (tsCons_inj e)
                  simp [Function.update_of_ne hne, h, hInv.pc_cons]
              pc_other := fun a hP hC => by
                simp [Function.update_of_ne (hC r0), hInv.pc_other a hP hC]
              hist_kind := fun i x hx => by
                rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
                · exact phase_mono_occ (hInv.hist_kind i x hOld)
                    (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
                    (fun r h => by rw [(hSame r).1]; exact h)
                    (fun r h => by rw [(hSame r).2.1]; exact h)
                    (fun r h => by dsimp only [ph']; split_ifs; rfl; exact h)
                    (fun r h => by rw [(hSame r).2.2.1]; exact h)
                    (fun r h => (hSame r).2.2.2.mpr h)
                · exact .consPubReady r0 (by simp [ph', ConsPhase.isPostPubReady])
              prod_not_both_loser := hInv.prod_not_both_loser
              prod_win_other_loser := hInv.prod_win_other_loser
              cons_waitFlag_requires_flag := fun r hw => by
                rw [(hSame r).1] at hw; exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := fun r hw => by
                rw [(hSame r).2.2.1] at hw
                dsimp only [ph']; split_ifs; rfl
                exact hInv.cons_waitPeer_requires_peerPub r hw
              mem_gemm := fun r s col h => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, topkDoneAddr] at this)]
                exact hInv.mem_gemm r s col h
              mem_cnt := fun r => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [cntAddr, topkDoneAddr] at this)]
                exact hInv.mem_cnt r
              mem_flag := fun r => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [flagAddr, topkDoneAddr] at this)]
                exact hInv.mem_flag r
              mem_reduce := fun src col h => by
                rw [(hSame src).2.1] at h; dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [reduceAddr, topkDoneAddr] at this)]
                exact hInv.mem_reduce src col h
              mem_topkDone_diag := fun r => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by
                  obtain ⟨h1, h2⟩ := topkDoneAddr_inj e; exact otherRank_ne r0 (h2.symm.trans h1).symm)]
                exact hInv.mem_topkDone_diag r
              mem_topkDone_off := fun src => by
                dsimp only [tsLaunch]
                by_cases hs : src = r0
                · subst hs; rw [w.read_same]; simp [ph', ConsPhase.isPostPubReady]
                · rw [w.read_other _ _ _ _ (fun e => hs (topkDoneAddr_inj e).2)]
                  dsimp only [ph']; simp [hs]; exact hInv.mem_topkDone_off src
              mem_out := fun r col h => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, topkDoneAddr] at this)]
                exact hInv.mem_out r col ((hSame r).2.2.2.mp h)
              mem_frame := fun p hp => by
                dsimp only [tsLaunch]
                rw [w.read_other _ _ _ _ (fun e => hp (by rw [e]; exact .topkDone (otherRank r0) r0))]
                exact hInv.mem_frame p hp
              has_prodStore := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by
                rw [(hSame r).1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consLocalReduce := fun r h => by
                rw [(hSame r).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by
                by_cases hr : r = r0
                · subst hr; exact ⟨c.history.length, getElem?_append_last _ _⟩
                · dsimp only [ph'] at h; simp [hr] at h
                  obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by
                rw [(hSame r).2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s1 r0 (congrArg Occurrence.owner e)).elim
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s2 r0 (congrArg Occurrence.owner e)).elim
                exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨rfl, e1⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                  · have hr := tsCons_inj (congrArg Occurrence.owner e2); subst hr
                    exact (hNoPrePub i1 h1').elim
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨rfl, _⟩
                  · have hr := tsCons_inj (congrArg Occurrence.owner e1); subst hr
                    exact (hNoPrePub i2 h2').elim
                  · rfl
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
                exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r (otherRank s) r0 (congrArg Occurrence.owner e)).elim
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
                exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r w r0 (congrArg Occurrence.owner e)).elim
                exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [consWaitFlagEmit, consPubReadyEmit] at e
                exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
              hb_store_localReduce := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
              hb_localReduce_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
                · exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
                · have hr := tsCons_inj (congrArg Occurrence.owner ej); subst hr
                  exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi') (getElem?_append_last _ _) rfl rfl
              hb_localReduce_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [consWaitPeerEmit, consPubReadyEmit] at e
                exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
              hb_localReduce_allReduce := fun src dst i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _ }
        · -- c5_waitPeerEmit -> c6_allReduce
          obtain ⟨rfl, rfl, rfl⟩ := hat
          obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv hfg
          cases hfire with
          | wait _ _ _ _ _ actual hcnt hholds =>
            have hPeerPub : (ph.stC (otherRank r0)).isPostPubReady = Bool.true := by
              have hms := hInv.mem_topkDone_off (otherRank r0)
              rw [otherRank_invol] at hms
              dsimp [Machine.count?] at hcnt; rw [hms] at hcnt
              cases hp' : (ph.stC (otherRank r0)).isPostPubReady
              · rw [hp'] at hcnt; simp [MemCell.readAs, MemCell.of] at hcnt; subst hcnt; simp [Cmp.holds] at hholds
              · rfl
            let ph' : PhaseState :=
              { ph with stC := fun r => if r = r0 then .c6_allReduce else ph.stC r }
            refine ⟨ph', ?_⟩
            have hSame : ∀ r,
                (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
                (ph'.stC r).isPostLocalReduce = (ph.stC r).isPostLocalReduce ∧
                (ph'.stC r).isPostPubReady = (ph.stC r).isPostPubReady ∧
                (ph'.stC r = .c7_done ↔ ph.stC r = .c7_done) := by
              intro r; dsimp only [ph']; split_ifs with h
              · subst h; rw [hst]; exact ⟨rfl, rfl, rfl, by simp⟩
              · exact ⟨rfl, rfl, rfl, Iff.rfl⟩
            refine
              { pending_nil := hInv.pending_nil
                pc_prod := fun r s => by
                  simp [ph', Function.update_of_ne (tsProd_ne_tsCons r s r0), hInv.pc_prod]
                pc_cons := fun r => by
                  dsimp only [ph']
                  by_cases h : r = r0
                  · subst h; simp [Function.update_self, ConsPhase.cursor]
                  · have hne : tsCons r ≠ tsCons r0 := fun e => h (tsCons_inj e)
                    simp [Function.update_of_ne hne, h, hInv.pc_cons]
                pc_other := fun a hP hC => by
                  simp [Function.update_of_ne (hC r0), hInv.pc_other a hP hC]
                hist_kind := fun i x hx => by
                  rcases getElem?_append_cases hx with ⟨_, hOld⟩ | ⟨_, rfl⟩
                  · exact phase_mono_occ (hInv.hist_kind i x hOld)
                      (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
                      (fun r h => by rw [(hSame r).1]; exact h)
                      (fun r h => by rw [(hSame r).2.1]; exact h)
                      (fun r h => by rw [(hSame r).2.2.1]; exact h)
                      (fun r h => by dsimp only [ph']; split_ifs; rfl; exact h)
                      (fun r h => (hSame r).2.2.2.mpr h)
                  · exact .consWaitPeer r0 (by simp [ph', ConsPhase.isPostWaitPeer])
                prod_not_both_loser := hInv.prod_not_both_loser
                prod_win_other_loser := hInv.prod_win_other_loser
                cons_waitFlag_requires_flag := fun r hw => by
                  rw [(hSame r).1] at hw; exact hInv.cons_waitFlag_requires_flag r hw
                cons_waitPeer_requires_peerPub := fun r hw => by
                  rw [(hSame (otherRank r)).2.2.1]
                  by_cases hr : r = r0
                  · subst hr; exact hPeerPub
                  · dsimp only [ph'] at hw; simp [hr] at hw; exact hInv.cons_waitPeer_requires_peerPub r hw
                mem_gemm := hInv.mem_gemm
                mem_cnt := hInv.mem_cnt
                mem_flag := hInv.mem_flag
                mem_reduce := fun src col h => by rw [(hSame src).2.1] at h; exact hInv.mem_reduce src col h
                mem_topkDone_diag := hInv.mem_topkDone_diag
                mem_topkDone_off := fun src => by rw [(hSame src).2.2.1]; exact hInv.mem_topkDone_off src
                mem_out := fun r col h => hInv.mem_out r col ((hSame r).2.2.2.mp h)
                mem_frame := hInv.mem_frame
                has_prodStore := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
                has_prodRmw := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
                has_prodFlag := fun r s h => by obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
                has_consWaitFlag := fun r h => by
                  rw [(hSame r).1] at h; obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
                has_consLocalReduce := fun r h => by
                  rw [(hSame r).2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consLocalReduce r h; exact ⟨i, getElem?_append_old hi⟩
                has_consPubReady := fun r h => by
                  rw [(hSame r).2.2.1] at h; obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
                has_consWaitPeer := fun r h => by
                  by_cases hr : r = r0
                  · subst hr; exact ⟨c.history.length, getElem?_append_last _ _⟩
                  · dsimp only [ph'] at h; simp [hr] at h
                    obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
                uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                  rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s1 r0 (congrArg Occurrence.owner e)).elim
                  rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s2 r0 (congrArg Occurrence.owner e)).elim
                  exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                uniq_consPubReady := fun r i1 i2 h1 h2 => by
                  rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩; swap; simp [consPubReadyEmit, consWaitPeerEmit] at e
                  rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e⟩; swap; simp [consPubReadyEmit, consWaitPeerEmit] at e
                  exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                hb_store_rmw := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
                  exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r (otherRank s) r0 (congrArg Occurrence.owner e)).elim
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
                  exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                hb_store_flag := fun r w s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; exact (tsProd_ne_tsCons r w r0 (congrArg Occurrence.owner e)).elim
                  exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                hb_store_waitFlag := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [consWaitFlagEmit, consWaitPeerEmit] at e
                  exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                hb_store_localReduce := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                  exact (hInv.hb_store_localReduce r s i j hi' hj').mono_append _
                hb_localReduce_pubReady := fun r i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; simp [consPubReadyEmit, consWaitPeerEmit] at e
                  exact (hInv.hb_localReduce_pubReady r i j hi' hj').mono_append _
                hb_localReduce_waitPeer := fun r i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, ej⟩
                  · exact (hInv.hb_localReduce_waitPeer r i j hi' hj').mono_append _
                  · have hr := tsCons_inj (congrArg Occurrence.owner ej); subst hr
                    obtain ⟨jp, hjp⟩ := hInv.has_consPubReady (otherRank r) hPeerPub
                    have h1 := (hInv.hb_localReduce_pubReady (otherRank r) i jp hi' hjp).mono_append [.issued (tsCons r) (consWaitPeerEmit .sys r)]
                    have hlt : jp < c.history.length := hist_lt_of_getElem? hjp
                    have hrf : ReadsFrom (c.history ++ [.issued (tsCons r) (consWaitPeerEmit .sys r)])
                        jp c.history.length (.word (topkDoneAddr r (otherRank r))) := by
                      refine ⟨hlt, fun m z hmj hml hz => ?_, by simp [Counter.IsBarrier]⟩
                      rw [List.getElem?_append_left hml] at hz
                      intro k' m' hacc hw'
                      have hW := (occKind_writes_topkDone (hInv.hist_kind m z hz) hacc hw').2
                      subst hW
                      have hEq := hInv.uniq_consPubReady (otherRank r) jp m hjp hz
                      omega
                    have hrel : (consPubReadyEmit .sys (otherRank r)).event.releaseOf? =
                        some (.word (topkDoneAddr r (otherRank r)), .atomic .sys .release) := by
                      simp [consPubReadyEmit, Event.releaseOf?, otherRank_invol, AccessKind.writes]
                    have h2 : TSHB (c.history ++ [.issued (tsCons r) (consWaitPeerEmit .sys r)]) jp c.history.length :=
                      .rf (getElem?_append_old hjp) (getElem?_append_last _ _)
                        rfl rfl hrel rfl rfl rfl trivial trivial hrf
                    exact .trans h1 h2
                hb_localReduce_allReduce := fun src dst i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩; swap; cases e
                  rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩; swap; cases e
                  exact (hInv.hb_localReduce_allReduce src dst i j hi' hj').mono_append _ }
      · rw [hInv.pc_other a (fun r s h => hp ⟨r, s, h⟩) (fun r h => hc ⟨r, h⟩)] at hat
        cases hat
  | deliver hOut =>
    rw [hInv.pending_nil] at hOut
    exact (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _) hOut.symm).elim

/-- Every reachable configuration of `tsLaunch .sys true reach w vals` from `ClearedTSFlags s₀`
satisfies `TSInvAt`. -/
theorem run_inv {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    (hClr : ClearedTSFlags s₀) {sched : Schedule} {f : Config PC}
    (hRun : Run (tsLaunch .sys Bool.true reach w vals)
      ((tsLaunch .sys Bool.true reach w vals).initial s₀) sched f) :
    ∃ ph, TSInvAt vals s₀ ph f := by
  have go {c1 c2 cs} (h : ∃ ph, TSInvAt vals s₀ ph c1)
      (r : Run (tsLaunch .sys Bool.true reach w vals) c1 cs c2) :
      ∃ ph, TSInvAt vals s₀ ph c2 := by
    induction r with
    | nil => exact h
    | cons stp _ ih =>
      obtain ⟨ph, hInv⟩ := h
      exact ih (inv_step hInv stp)
  exact go ⟨initPhase, init_inv hClr⟩ hRun

#axiomsClean inv_step
#axiomsClean run_inv

end
end VeriTile.Bench.TileScale.MoeReduceAR.Proof
