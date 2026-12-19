import bench.tilelang.moe.moe_reduce_rs_proof.Inv
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.17 (`#196`): TileScale `moe_reduce_rs` — Step Preservation (`InvStep.lean`)

Proves `inv_step` and `run_inv`: every `step` (and therefore every `Run`) of
`tsLaunch .sys true reach w vals` from `ClearedTSFlags s₀` preserves `TSInvAt`.
-/

namespace VeriTile.Bench.TileScale.MoeReduceRS.Proof

open VeriTile VeriTile.Triton VeriTile.Dist

noncomputable section

/-! ## 1. Small Phase & Occurrence Helpers -/

private theorem phase_mono_occ {ph ph' : PhaseState} {x : Occurrence} (hk : OccKind ph x)
    (hStore : ∀ r s, (ph.stP r s).isPostStore = Bool.true → (ph'.stP r s).isPostStore = Bool.true)
    (hRmw : ∀ r s, (ph.stP r s).isPostRmw = Bool.true → (ph'.stP r s).isPostRmw = Bool.true)
    (hFlag : ∀ r s, (ph.stP r s).isPostFlag = Bool.true → (ph'.stP r s).isPostFlag = Bool.true)
    (hReset : ∀ r s, (ph.stP r s).isPostReset = Bool.true → (ph'.stP r s).isPostReset = Bool.true)
    (hWaitF : ∀ r, (ph.stC r).isPostWaitFlag = Bool.true → (ph'.stC r).isPostWaitFlag = Bool.true)
    (hScat : ∀ r, (ph.stC r).isPostScatter = Bool.true → (ph'.stC r).isPostScatter = Bool.true)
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
  | consScatter r h => exact .consScatter r (hScat r h)
  | consPubReady r h => exact .consPubReady r (hPub r h)
  | consWaitPeer r h => exact .consWaitPeer r (hWaitP r h)
  | consFinalReduce r h => exact .consFinalReduce r (hDone r h)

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

/-- Every occurrence in a history before `prodReset` on rank `r` extends release on `cntAddr r`
(the only writers of `cntAddr r` are `prodRmwEmit true r *` with `.atomic .gpu .acqRel` and
`prodResetEmit r *`). -/
private theorem occKind_extendsRelease_cnt {ph : PhaseState} {r : Fin 2}
    (hNoReset : ∀ s : Fin 2, (ph.stP r s).isPostReset = Bool.false)
    {x : Occurrence} (hk : OccKind ph x) :
    x.extendsRelease (.word (cntAddr r)) := by
  intro k m hacc hw
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore r' s' _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h | h | h <;>
      (have hr := congrArg Addr.region h; simp [cntAddr, gemmAddr] at hr)
  | prodRmw r' s' _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc
    exact ⟨rfl, .gpu, .acqRel, rfl⟩
  | prodFlag r' s' _ =>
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
  | consScatter r' _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h | h | h <;>
      (have hr := congrArg Addr.region h; simp [cntAddr, symmAddr] at hr)
  | consPubReady _ _ =>
    simp [Occurrence.access, consPubReadyEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [cntAddr, symmReadyAddr] at hr
  | consWaitPeer _ _ =>
    simp [Occurrence.access, consWaitPeerEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consFinalReduce r' _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consFinalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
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
    rcases hacc with h | h | h | h <;>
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
  | consScatter _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h | h | h <;>
      (have hr := congrArg Addr.region h; simp [flagAddr, symmAddr] at hr)
  | consPubReady _ _ =>
    simp [Occurrence.access, consPubReadyEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [flagAddr, symmReadyAddr] at hr
  | consWaitPeer _ _ =>
    simp [Occurrence.access, consWaitPeerEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consFinalReduce _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consFinalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [flagAddr, outAddr] at hr)

/-- Only `consPubReadyEmit .sys src` writes `symmReadyAddr (otherRank src) src`. -/
private theorem occKind_writes_symmReady {ph : PhaseState} {dst src : Fin 2} {x : Occurrence}
    (hk : OccKind ph x) {k m} (hacc : x.access (symmReadyAddr dst src) k m) (hw : k.writes = Bool.true) :
    dst = otherRank src ∧ x = .issued (tsCons src) (consPubReadyEmit .sys src) := by
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h | h | h <;>
      (have hr := congrArg Addr.region h; simp [symmReadyAddr, gemmAddr] at hr)
  | prodRmw _ _ _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [symmReadyAddr, cntAddr] at hr
  | prodFlag _ _ _ =>
    simp [Occurrence.access, prodFlagEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [symmReadyAddr, flagAddr] at hr
  | prodReset _ _ _ =>
    simp [Occurrence.access, prodResetEmit, Event.accesses] at hacc
    have hr := congrArg Addr.region hacc.2.1; simp [symmReadyAddr, cntAddr] at hr
  | consWaitFlag _ _ =>
    simp [Occurrence.access, consWaitFlagEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consScatter _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h | h | h <;>
      (have hr := congrArg Addr.region h; simp [symmReadyAddr, symmAddr] at hr)
  | consPubReady r' _ =>
    simp [Occurrence.access, consPubReadyEmit, Event.accesses] at hacc
    obtain ⟨hd, hs⟩ := symmReadyAddr_inj hacc.2.1
    subst hs; exact ⟨hd, rfl⟩
  | consWaitPeer _ _ =>
    simp [Occurrence.access, consWaitPeerEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  | consFinalReduce _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    simp only [consFinalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with h | h <;>
      (have hr := congrArg Addr.region h; simp [symmReadyAddr, outAddr] at hr)

private theorem occKind_prodRmw_inv {ph : PhaseState} {r s : Fin 2}
    (hk : OccKind ph (.issued (tsProd r s) (prodRmwEmit Bool.true r s))) :
    (ph.stP r s).isPostRmw = Bool.true := by
  generalize heq : Occurrence.issued (tsProd r s) (prodRmwEmit Bool.true r s) = x at hk
  cases hk with
  | prodRmw r' s' hPost =>
    obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner heq)
    exact hPost
  | prodFlag r' s' _ => simp [prodRmwEmit, prodFlagEmit] at heq
  | prodReset r' s' _ => simp [prodRmwEmit, prodResetEmit] at heq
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

private theorem occKind_consScatter_inv {ph : PhaseState} {r : Fin 2}
    (hk : OccKind ph (.segment (tsCons r) { p | p ∈ consScatterReadAddrs r } { p | p ∈ consScatterWriteAddrs r })) :
    (ph.stC r).isPostScatter = Bool.true := by
  generalize heq : Occurrence.segment (tsCons r) { p | p ∈ consScatterReadAddrs r } { p | p ∈ consScatterWriteAddrs r } = x at hk
  cases hk with
  | consScatter r' hPost =>
    have hr := tsCons_inj (congrArg Occurrence.owner heq); subst hr; exact hPost
  | idle _ =>
    have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
    dsimp at hw
    have hm : symmAddr 0 r 0 ∈ (∅ : Set Addr) := by rw [← hw]; simp [consScatterWriteAddrs]
    exact hm.elim
  | prodStore r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | consFinalReduce r' _ =>
    have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
    dsimp at hw
    have hm : symmAddr 0 r 0 ∈ { p | p ∈ consFinalWriteAddrs r' } := by rw [← hw]; simp [consScatterWriteAddrs]
    simp only [Set.mem_setOf_eq, consFinalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with h | h <;> (have := congrArg Addr.region h; simp [symmAddr, outAddr] at this)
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

private theorem occKind_consFinal_inv {ph : PhaseState} {r : Fin 2}
    (hk : OccKind ph (.segment (tsCons r) { p | p ∈ consFinalReadAddrs r } { p | p ∈ consFinalWriteAddrs r })) :
    ph.stC r = .c7_done := by
  generalize heq : Occurrence.segment (tsCons r) { p | p ∈ consFinalReadAddrs r } { p | p ∈ consFinalWriteAddrs r } = x at hk
  cases hk with
  | consFinalReduce r' hDone =>
    have hr := tsCons_inj (congrArg Occurrence.owner heq); subst hr; exact hDone
  | idle _ =>
    have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
    dsimp at hw
    have hm : outAddr r 0 ∈ (∅ : Set Addr) := by rw [← hw]; simp [consFinalWriteAddrs]
    exact hm.elim
  | prodStore r' s' _ => exact (tsProd_ne_tsCons r' s' r (congrArg Occurrence.owner heq).symm).elim
  | consScatter r' _ =>
    have hw := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
    dsimp at hw
    have hm : outAddr r 0 ∈ { p | p ∈ consScatterWriteAddrs r' } := by rw [← hw]; simp [consFinalWriteAddrs]
    simp only [Set.mem_setOf_eq, consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with h | h | h | h <;> (have := congrArg Addr.region h; simp [outAddr, symmAddr] at this)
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

/-! ## 2. Helper for Memory Reads after `applyWrites` -/

private theorem applyWrites_putCell_4 (σ : DistState) (p0 p1 p2 p3 : Addr) (v0 v1 v2 v3 : MemCell) :
    applyWrites σ [(p0, v0), (p1, v1), (p2, v2), (p3, v3)] =
      (((σ.putCell p0 v0).putCell p1 v1).putCell p2 v2).putCell p3 v3 := rfl

private theorem applyWrites_putCell_2 (σ : DistState) (p0 p1 : Addr) (v0 v1 : MemCell) :
    applyWrites σ [(p0, v0), (p1, v1)] = (σ.putCell p0 v0).putCell p1 v1 := rfl

private theorem cell_putCell_ne_region (σ : DistState) {p q : Addr} (h : q.region ≠ p.region)
    (v : MemCell) : (σ.putCell p v).cell q = σ.cell q :=
  DistState.cell_putCell_ne σ (fun e => h (congrArg Addr.region e)) v

/-! ## 3. Helper for Idle Segment Transitions -/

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
    intro r s
    dsimp only [ph']
    split_ifs with h
    · obtain ⟨rfl, rfl⟩ := h
      rcases hCase with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ | ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;> rw [h1] <;>
        exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hNotNew : ∀ {x : Occurrence}, x ≠ .segment (tsProd r0 s0) ∅ ∅ →
      ∀ (i : Nat), (c.history ++ [.segment (tsProd r0 s0) ∅ ∅])[i]? = some x → c.history[i]? = some x := by
    intro x hne i hi
    rcases getElem?_append_cases hi with ⟨_, hOld⟩ | ⟨_, hEq⟩
    · exact hOld
    · exact (hne hEq).elim
  refine
    { pending_nil := hInv.pending_nil
      pc_prod := fun r s => by
        dsimp only [ph']
        by_cases h : r = r0 ∧ s = s0
        · obtain ⟨rfl, rfl⟩ := h; simp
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
        rw [(hSameFlags r s).2.2.2.1] at hw
        rw [(hSameFlags r (otherRank s)).2.2.1]
        exact hInv.prod_win_other_loser r s hw
      cons_waitFlag_requires_flag := fun r hw => by
        rw [(hSameFlags r 0).2.2.2.2.1, (hSameFlags r 1).2.2.2.2.1]
        exact hInv.cons_waitFlag_requires_flag r hw
      cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
      mem_gemm := fun r tok s col h => by
        rw [(hSameFlags r s).1] at h; exact hInv.mem_gemm r tok s col h
      mem_cnt := fun r => by
        have hEq : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = expectedCnt (ph.stP r 0) (ph.stP r 1) := by
          simp [expectedCnt, (hSameFlags r 0).2.1, (hSameFlags r 1).2.1,
                (hSameFlags r 0).2.2.2.2.2, (hSameFlags r 1).2.2.2.2.2]
        rw [hEq]; exact hInv.mem_cnt r
      mem_flag := fun r => by
        rw [(hSameFlags r 0).2.2.2.2.1, (hSameFlags r 1).2.2.2.2.1]
        exact hInv.mem_flag r
      mem_symm := hInv.mem_symm
      mem_symmReady_diag := hInv.mem_symmReady_diag
      mem_symmReady_off := hInv.mem_symmReady_off
      mem_out := hInv.mem_out
      mem_frame := hInv.mem_frame
      has_prodStore := fun r s h => by
        rw [(hSameFlags r s).1] at h
        obtain ⟨i, hi⟩ := hInv.has_prodStore r s h
        exact ⟨i, getElem?_append_old hi⟩
      has_prodRmw := fun r s h => by
        rw [(hSameFlags r s).2.1] at h
        obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h
        exact ⟨i, getElem?_append_old hi⟩
      has_prodFlag := fun r s h => by
        rw [(hSameFlags r s).2.2.2.2.1] at h
        obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h
        exact ⟨i, getElem?_append_old hi⟩
      has_consWaitFlag := fun r h => by
        obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
      has_consScatter := fun r h => by
        obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
      has_consPubReady := fun r h => by
        obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
      has_consWaitPeer := fun r h => by
        obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
      uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_prodFlag r s1 s2 i1 i2 (hNotNew (by simp) i1 h1) (hNotNew (by simp) i2 h2)
      uniq_consPubReady := fun r i1 i2 h1 h2 =>
        hInv.uniq_consPubReady r i1 i2 (hNotNew (by simp) i1 h1) (hNotNew (by simp) i2 h2)
      hb_store_rmw := fun r s i j hi hj =>
        (hInv.hb_store_rmw r s i j (hNotNew (fun e => by
          have := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) e
          dsimp at this
          have hm : gemmAddr r 0 s 0 ∈ (∅ : Set Addr) := by rw [← this]; simp [prodWriteAddrs]
          exact hm.elim) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_loserRmw_winRmw := fun r s i j hw hi hj => by
        rw [(hSameFlags r s).2.2.2.1] at hw
        exact (hInv.hb_loserRmw_winRmw r s i j hw (hNotNew (by simp) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_store_flag := fun r w s i j hi hj =>
        (hInv.hb_store_flag r w s i j (hNotNew (fun e => by
          have := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) e
          dsimp at this
          have hm : gemmAddr r 0 s 0 ∈ (∅ : Set Addr) := by rw [← this]; simp [prodWriteAddrs]
          exact hm.elim) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_store_waitFlag := fun r s i j hi hj =>
        (hInv.hb_store_waitFlag r s i j (hNotNew (fun e => by
          have := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) e
          dsimp at this
          have hm : gemmAddr r 0 s 0 ∈ (∅ : Set Addr) := by rw [← this]; simp [prodWriteAddrs]
          exact hm.elim) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_store_scatter := fun r s i j hi hj =>
        (hInv.hb_store_scatter r s i j (hNotNew (fun e => by
          have := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) e
          dsimp at this
          have hm : gemmAddr r 0 s 0 ∈ (∅ : Set Addr) := by rw [← this]; simp [prodWriteAddrs]
          exact hm.elim) i hi) (hNotNew (fun e => by
          have := congrArg Occurrence.owner e
          exact tsProd_ne_tsCons r0 s0 r this.symm) j hj)).mono_append _
      hb_scatter_pubReady := fun r i j hi hj =>
        (hInv.hb_scatter_pubReady r i j (hNotNew (fun e => by
          have := congrArg Occurrence.owner e
          exact tsProd_ne_tsCons r0 s0 r this.symm) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_scatter_waitPeer := fun r i j hi hj =>
        (hInv.hb_scatter_waitPeer r i j (hNotNew (fun e => by
          have := congrArg Occurrence.owner e
          exact tsProd_ne_tsCons r0 s0 (otherRank r) this.symm) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_scatter_final := fun src dst i j hi hj =>
        (hInv.hb_scatter_final src dst i j (hNotNew (fun e => by
          have := congrArg Occurrence.owner e
          exact tsProd_ne_tsCons r0 s0 src this.symm) i hi) (hNotNew (fun e => by
          have := congrArg Occurrence.owner e
          exact tsProd_ne_tsCons r0 s0 dst this.symm) j hj)).mono_append _ }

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
      (ph'.stC r).isPostScatter = (ph.stC r).isPostScatter ∧
      (ph'.stC r).isPostPubReady = (ph.stC r).isPostPubReady ∧
      (ph'.stC r).isPostWaitPeer = (ph.stC r).isPostWaitPeer ∧
      (ph'.stC r = .c7_done ↔ ph.stC r = .c7_done) := by
    intro r
    dsimp only [ph']
    split_ifs with h
    · subst h
      rcases hCase with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;> rw [h1] <;>
        exact ⟨rfl, rfl, rfl, rfl, by simp⟩
    · exact ⟨rfl, rfl, rfl, rfl, Iff.rfl⟩
  have hNotNew : ∀ {x : Occurrence}, x ≠ .segment (tsCons r0) ∅ ∅ →
      ∀ (i : Nat), (c.history ++ [.segment (tsCons r0) ∅ ∅])[i]? = some x → c.history[i]? = some x := by
    intro x hne i hi
    rcases getElem?_append_cases hi with ⟨_, hOld⟩ | ⟨_, hEq⟩
    · exact hOld
    · exact (hne hEq).elim
  have hNeScat : ∀ r, Occurrence.segment (tsCons r) { p | p ∈ consScatterReadAddrs r }
      { p | p ∈ consScatterWriteAddrs r } ≠ .segment (tsCons r0) ∅ ∅ := fun r e => by
    have := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) e
    dsimp at this
    have hm : symmAddr 0 r 0 ∈ (∅ : Set Addr) := by rw [← this]; simp [consScatterWriteAddrs]
    exact hm.elim
  have hNeFinal : ∀ r, Occurrence.segment (tsCons r) { p | p ∈ consFinalReadAddrs r }
      { p | p ∈ consFinalWriteAddrs r } ≠ .segment (tsCons r0) ∅ ∅ := fun r e => by
    have := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) e
    dsimp at this
    have hm : outAddr r 0 ∈ (∅ : Set Addr) := by rw [← this]; simp [consFinalWriteAddrs]
    exact hm.elim
  refine
    { pending_nil := hInv.pending_nil
      pc_prod := fun r s => by
        simp [Function.update_of_ne (tsProd_ne_tsCons r s r0), hInv.pc_prod]
      pc_cons := fun r => by
        dsimp only [ph']
        by_cases h : r = r0
        · subst h; simp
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
        rw [(hSameFlags r).2.2.2.1] at hw
        rw [(hSameFlags (otherRank r)).2.2.1]
        exact hInv.cons_waitPeer_requires_peerPub r hw
      mem_gemm := hInv.mem_gemm
      mem_cnt := hInv.mem_cnt
      mem_flag := hInv.mem_flag
      mem_symm := fun src dst col h => by
        rw [(hSameFlags src).2.1] at h; exact hInv.mem_symm src dst col h
      mem_symmReady_diag := hInv.mem_symmReady_diag
      mem_symmReady_off := fun src => by
        rw [(hSameFlags src).2.2.1]; exact hInv.mem_symmReady_off src
      mem_out := fun r col h => by
        rw [(hSameFlags r).2.2.2.2] at h; exact hInv.mem_out r col h
      mem_frame := hInv.mem_frame
      has_prodStore := fun r s h => by
        obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
      has_prodRmw := fun r s h => by
        obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
      has_prodFlag := fun r s h => by
        obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
      has_consWaitFlag := fun r h => by
        rw [(hSameFlags r).1] at h
        obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
      has_consScatter := fun r h => by
        rw [(hSameFlags r).2.1] at h
        obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
      has_consPubReady := fun r h => by
        rw [(hSameFlags r).2.2.1] at h
        obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
      has_consWaitPeer := fun r h => by
        rw [(hSameFlags r).2.2.2.1] at h
        obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
      uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_prodFlag r s1 s2 i1 i2 (hNotNew (by simp) i1 h1) (hNotNew (by simp) i2 h2)
      uniq_consPubReady := fun r i1 i2 h1 h2 =>
        hInv.uniq_consPubReady r i1 i2 (hNotNew (by simp) i1 h1) (hNotNew (by simp) i2 h2)
      hb_store_rmw := fun r s i j hi hj =>
        (hInv.hb_store_rmw r s i j (hNotNew (fun e => by
          have := congrArg Occurrence.owner e; exact tsProd_ne_tsCons r s r0 this) i hi)
          (hNotNew (by simp) j hj)).mono_append _
      hb_loserRmw_winRmw := fun r s i j hw hi hj =>
        (hInv.hb_loserRmw_winRmw r s i j hw (hNotNew (by simp) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_store_flag := fun r w s i j hi hj =>
        (hInv.hb_store_flag r w s i j (hNotNew (fun e => by
          have := congrArg Occurrence.owner e; exact tsProd_ne_tsCons r s r0 this) i hi)
          (hNotNew (by simp) j hj)).mono_append _
      hb_store_waitFlag := fun r s i j hi hj =>
        (hInv.hb_store_waitFlag r s i j (hNotNew (fun e => by
          have := congrArg Occurrence.owner e; exact tsProd_ne_tsCons r s r0 this) i hi)
          (hNotNew (by simp) j hj)).mono_append _
      hb_store_scatter := fun r s i j hi hj =>
        (hInv.hb_store_scatter r s i j (hNotNew (fun e => by
          have := congrArg Occurrence.owner e; exact tsProd_ne_tsCons r s r0 this) i hi)
          (hNotNew (hNeScat r) j hj)).mono_append _
      hb_scatter_pubReady := fun r i j hi hj =>
        (hInv.hb_scatter_pubReady r i j (hNotNew (hNeScat r) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_scatter_waitPeer := fun r i j hi hj =>
        (hInv.hb_scatter_waitPeer r i j (hNotNew (hNeScat (otherRank r)) i hi) (hNotNew (by simp) j hj)).mono_append _
      hb_scatter_final := fun src dst i j hi hj =>
        (hInv.hb_scatter_final src dst i j (hNotNew (hNeScat src) i hi) (hNotNew (hNeFinal dst) j hj)).mono_append _ }

/-! ## 4. Main Step Preservation Theorem `inv_step` and `run_inv` -/

/-- Every `step` of `tsLaunch .sys true reach w vals` preserves `TSInvAt`. -/
theorem inv_step {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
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
        have hNewCell : ∀ r tok s col : Fin 2,
            (applyWrites c.mem
              [(gemmAddr r0 0 s0 0, .of .bf16 (some (vals r0 0 s0 0))),
               (gemmAddr r0 0 s0 1, .of .bf16 (some (vals r0 0 s0 1))),
               (gemmAddr r0 1 s0 0, .of .bf16 (some (vals r0 1 s0 0))),
               (gemmAddr r0 1 s0 1, .of .bf16 (some (vals r0 1 s0 1)))]).cell (gemmAddr r tok s col) =
            if r = r0 ∧ s = s0 then .of .bf16 (some (vals r tok s col))
            else c.mem.cell (gemmAddr r tok s col) := by
          intro r tok s col
          rw [applyWrites_putCell_4]
          by_cases hrs : r = r0 ∧ s = s0
          · obtain ⟨rfl, rfl⟩ := hrs
            simp only [and_self, ↓reduceIte]
            rcases fin2_cases tok with rfl | rfl <;> rcases fin2_cases col with rfl | rfl
            · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
                  DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
                  DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.2.2),
                  DistState.cell_putCell]
            · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
                  DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.1),
                  DistState.cell_putCell]
            · rw [DistState.cell_putCell_ne _ (fun e => by cases (gemmAddr_inj e).2.2.2),
                  DistState.cell_putCell]
            · rw [DistState.cell_putCell]
          · simp only [hrs, ↓reduceIte]
            have hne : ∀ t c', gemmAddr r tok s col ≠ gemmAddr r0 t s0 c' := fun t c' e =>
              hrs ⟨(gemmAddr_inj e).1, (gemmAddr_inj e).2.2.1⟩
            rw [DistState.cell_putCell_ne _ (hne 1 1), DistState.cell_putCell_ne _ (hne 1 0),
                DistState.cell_putCell_ne _ (hne 0 1), DistState.cell_putCell_ne _ (hne 0 0)]
        have hOtherReg : ∀ p : Addr, p.region ≠ "gemm_out" →
            (applyWrites c.mem
              [(gemmAddr r0 0 s0 0, .of .bf16 (some (vals r0 0 s0 0))),
               (gemmAddr r0 0 s0 1, .of .bf16 (some (vals r0 0 s0 1))),
               (gemmAddr r0 1 s0 0, .of .bf16 (some (vals r0 1 s0 0))),
               (gemmAddr r0 1 s0 1, .of .bf16 (some (vals r0 1 s0 1)))]).cell p = c.mem.cell p := by
          intro p hpReg
          rw [applyWrites_putCell_4,
              cell_putCell_ne_region _ (by simpa [gemmAddr] using hpReg),
              cell_putCell_ne_region _ (by simpa [gemmAddr] using hpReg),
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
        have hNoPreScat : ∀ j, ¬ atConsScatter c.history j r0 := fun j hj => by
          have hPost := occKind_consScatter_inv (hInv.hist_kind j _ hj)
          have hWF : (ph.stC r0).isPostWaitFlag = Bool.true := by
            cases h : ph.stC r0 <;> simp [h, ConsPhase.isPostScatter, ConsPhase.isPostWaitFlag] at hPost ⊢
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
            mem_gemm := fun r tok s col h => by
              rw [hNewCell r tok s col]
              split_ifs with hrs
              · rfl
              · dsimp only [ph'] at h; simp [hrs] at h
                exact hInv.mem_gemm r tok s col h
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
            mem_symm := fun src dst col h => by
              rw [hOtherReg _ (by simp [symmAddr])]; exact hInv.mem_symm src dst col h
            mem_symmReady_diag := fun r => by
              rw [hOtherReg _ (by simp [symmReadyAddr])]; exact hInv.mem_symmReady_diag r
            mem_symmReady_off := fun src => by
              rw [hOtherReg _ (by simp [symmReadyAddr])]; exact hInv.mem_symmReady_off src
            mem_out := fun r col h => by
              rw [hOtherReg _ (by simp [outAddr])]; exact hInv.mem_out r col h
            mem_frame := fun p hp => by
              apply Eq.trans (applyWrites_cell_not_mem _ _ _) (hInv.mem_frame p hp)
              intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with rfl | rfl | rfl | rfl <;> exact hp (.gemm _ _ _ _)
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
            has_consScatter := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
            has_consPubReady := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitPeer := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
            uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                · cases e2
              · cases e
            uniq_consPubReady := fun r i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                · cases e2
              · cases e
            hb_store_rmw := fun r s i j hi hj => by
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                · have hOwn := congrArg Occurrence.owner ei
                  obtain ⟨rfl, rfl⟩ := tsProd_inj hOwn
                  exact (hNoPreRmw j hj').elim
              · cases e
            hb_loserRmw_winRmw := fun r s i j hw hi hj => by
              rw [(hSameNonStore r s).2.2.1] at hw
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                · cases e2
              · cases e
            hb_store_flag := fun r w s i j hi hj => by
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                · have hOwn := congrArg Occurrence.owner ei
                  obtain ⟨rfl, rfl⟩ := tsProd_inj hOwn
                  exact (hNoPreFlag w j hj').elim
              · cases e
            hb_store_waitFlag := fun r s i j hi hj => by
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                · have hOwn := congrArg Occurrence.owner ei
                  obtain ⟨rfl, rfl⟩ := tsProd_inj hOwn
                  exact (hNoPreWaitF j hj').elim
              · cases e
            hb_store_scatter := fun r s i j hi hj => by
              rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
              · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                · have hOwn := congrArg Occurrence.owner ei
                  obtain ⟨rfl, rfl⟩ := tsProd_inj hOwn
                  exact (hNoPreScat j hj').elim
              · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner ej).symm).elim
            hb_scatter_pubReady := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                · cases ej
              · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner ei).symm).elim
            hb_scatter_waitPeer := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                · cases ej
              · exact (tsProd_ne_tsCons r0 s0 (otherRank r) (congrArg Occurrence.owner ei).symm).elim
            hb_scatter_final := fun src dst i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r0 s0 dst (congrArg Occurrence.owner ej).symm).elim
              · exact (tsProd_ne_tsCons r0 s0 src (congrArg Occurrence.owner ei).symm).elim }
      · -- p2_loserFin -> p3_loserDone
        subst hat; rw [tsLaunch_prog_prod] at hcode; dsimp [prodProg] at hcode; subst hcode
        cases hrun
        have h := inv_step_idle_prod hInv (r0 := r0) (s0 := s0) (pNew := .p3_loserDone) (Or.inl ⟨hst, rfl⟩)
        exact ⟨_, by simpa [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor, idleSeg] using h⟩
      · -- p4_winFlag -> p5_winFlagEmit
        subst hat; rw [tsLaunch_prog_prod] at hcode; dsimp [prodProg] at hcode; subst hcode
        cases hrun
        have h := inv_step_idle_prod hInv (r0 := r0) (s0 := s0) (pNew := .p5_winFlagEmit) (Or.inr (Or.inl ⟨hst, rfl⟩))
        exact ⟨_, by simpa [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor, idleSeg] using h⟩
      · -- p6_winReset -> p7_winResetEmit
        subst hat; rw [tsLaunch_prog_prod] at hcode; dsimp [prodProg] at hcode; subst hcode
        cases hrun
        have h := inv_step_idle_prod hInv (r0 := r0) (s0 := s0) (pNew := .p7_winResetEmit) (Or.inr (Or.inr (Or.inl ⟨hst, rfl⟩)))
        exact ⟨_, by simpa [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor, idleSeg] using h⟩
      · -- p8_winFin -> p9_winDone
        subst hat; rw [tsLaunch_prog_prod] at hcode; dsimp [prodProg] at hcode; subst hcode
        cases hrun
        have h := inv_step_idle_prod hInv (r0 := r0) (s0 := s0) (pNew := .p9_winDone) (Or.inr (Or.inr (Or.inr ⟨hst, rfl⟩)))
        exact ⟨_, by simpa [tsLaunch_prog_prod, prodProg, Next.cursor, ProdPhase.cursor, idleSeg] using h⟩
    · by_cases hc : ∃ r, a = tsCons r
      · obtain ⟨r0, rfl⟩ := hc
        rw [hInv.pc_cons r0] at hat
        cases hst : ph.stC r0 <;> rw [hst] at hat <;> simp [ConsPhase.cursor] at hat
        · -- c0_waitFlag -> c1_waitFlagEmit
          subst hat; rw [tsLaunch_prog_cons] at hcode; dsimp [consProg] at hcode; subst hcode
          cases hrun
          exact ⟨_, by simpa [tsLaunch_prog_cons, consProg, Next.cursor, ConsPhase.cursor, idleSeg] using
            inv_step_idle_cons hInv (r0 := r0) (cNew := .c1_waitFlagEmit) (Or.inl ⟨hst, rfl⟩)⟩
        · -- c2_scatter -> c3_pubReadyEmit
          subst hat; rw [tsLaunch_prog_cons] at hcode; dsimp [consProg] at hcode; subst hcode
          have hFlag := hInv.cons_waitFlag_requires_flag r0 (by simp [hst, ConsPhase.isPostWaitFlag])
          have hBoth := prod_both_postStore_of_flag hInv hFlag
          have hg000 := hInv.mem_gemm r0 0 0 0 (hBoth 0)
          have hg010 := hInv.mem_gemm r0 0 1 0 (hBoth 1)
          have hg001 := hInv.mem_gemm r0 0 0 1 (hBoth 0)
          have hg011 := hInv.mem_gemm r0 0 1 1 (hBoth 1)
          have hg100 := hInv.mem_gemm r0 1 0 0 (hBoth 0)
          have hg110 := hInv.mem_gemm r0 1 1 0 (hBoth 1)
          have hg101 := hInv.mem_gemm r0 1 0 1 (hBoth 0)
          have hg111 := hInv.mem_gemm r0 1 1 1 (hBoth 1)
          simp only [consScatterSeg, globalPartialSeg, consScatterReadAddrs, List.map,
            hg000, hg010, hg001, hg011, hg100, hg110, hg101, hg111, readBF16Real?_of,
            Option.map_some, Option.some.injEq] at hrun
          subst hrun
          let ph' : PhaseState :=
            { ph with stC := fun r => if r = r0 then .c3_pubReadyEmit else ph.stC r }
          refine ⟨ph', ?_⟩
          have hNewSymm : ∀ src dst col : Fin 2,
              (applyWrites c.mem
                [(symmAddr 0 r0 0, .of .bf16 (some (tsSlotOrder.eval ![vals r0 0 0 0, vals r0 0 1 0]))),
                 (symmAddr 0 r0 1, .of .bf16 (some (tsSlotOrder.eval ![vals r0 0 0 1, vals r0 0 1 1]))),
                 (symmAddr 1 r0 0, .of .bf16 (some (tsSlotOrder.eval ![vals r0 1 0 0, vals r0 1 1 0]))),
                 (symmAddr 1 r0 1, .of .bf16 (some (tsSlotOrder.eval ![vals r0 1 0 1, vals r0 1 1 1])))]).cell
                (symmAddr dst src col) =
              if src = r0 then .of .bf16 (some (tsSlotOrder.eval (fun slot => vals src dst slot col)))
              else c.mem.cell (symmAddr dst src col) := by
            intro src dst col
            rw [applyWrites_putCell_4]
            by_cases hsr : src = r0
            · subst hsr
              simp only [↓reduceIte]
              have hEv : ∀ d c', tsSlotOrder.eval ![vals src d 0 c', vals src d 1 c'] =
                  tsSlotOrder.eval (fun slot => vals src d slot c') := fun d c' => by
                simp [tsSlotOrder, ReduceOrder.eval]
              rcases fin2_cases dst with rfl | rfl <;> rcases fin2_cases col with rfl | rfl
              · rw [DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).1),
                    DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).1),
                    DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).2.2),
                    DistState.cell_putCell, hEv]
              · rw [DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).1),
                    DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).1),
                    DistState.cell_putCell, hEv]
              · rw [DistState.cell_putCell_ne _ (fun e => by cases (symmAddr_inj e).2.2),
                    DistState.cell_putCell, hEv]
              · rw [DistState.cell_putCell, hEv]
            · simp only [hsr, ↓reduceIte]
              have hne : ∀ d c', symmAddr dst src col ≠ symmAddr d r0 c' := fun d c' e =>
                hsr (symmAddr_inj e).2.1
              rw [DistState.cell_putCell_ne _ (hne 1 1), DistState.cell_putCell_ne _ (hne 1 0),
                  DistState.cell_putCell_ne _ (hne 0 1), DistState.cell_putCell_ne _ (hne 0 0)]
          have hOtherReg : ∀ p : Addr, p.region ≠ "symm_reduced_topk" →
              (applyWrites c.mem
                [(symmAddr 0 r0 0, .of .bf16 (some (tsSlotOrder.eval ![vals r0 0 0 0, vals r0 0 1 0]))),
                 (symmAddr 0 r0 1, .of .bf16 (some (tsSlotOrder.eval ![vals r0 0 0 1, vals r0 0 1 1]))),
                 (symmAddr 1 r0 0, .of .bf16 (some (tsSlotOrder.eval ![vals r0 1 0 0, vals r0 1 1 0]))),
                 (symmAddr 1 r0 1, .of .bf16 (some (tsSlotOrder.eval ![vals r0 1 0 1, vals r0 1 1 1])))]).cell p =
              c.mem.cell p := by
            intro p hpReg
            rw [applyWrites_putCell_4,
                cell_putCell_ne_region _ (by simpa [symmAddr] using hpReg),
                cell_putCell_ne_region _ (by simpa [symmAddr] using hpReg),
                cell_putCell_ne_region _ (by simpa [symmAddr] using hpReg),
                cell_putCell_ne_region _ (by simpa [symmAddr] using hpReg)]
          have hSameNonScat : ∀ r,
              (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
              (ph'.stC r).isPostPubReady = (ph.stC r).isPostPubReady ∧
              (ph'.stC r).isPostWaitPeer = (ph.stC r).isPostWaitPeer ∧
              (ph'.stC r = .c7_done ↔ ph.stC r = .c7_done) := by
            intro r; dsimp only [ph']; split_ifs with h
            · subst h; rw [hst]; exact ⟨rfl, rfl, rfl, by simp⟩
            · exact ⟨rfl, rfl, rfl, Iff.rfl⟩
          have hNoPrePub : ∀ j, ¬ atConsPubReady c.history j r0 := fun j hj => by
            have hPost := occKind_consPubReady_inv (hInv.hist_kind j _ hj)
            rw [hst] at hPost; cases hPost
          have hNoPrePeerWait : ∀ j, ¬ atConsWaitPeer c.history j (otherRank r0) := fun j hj => by
            have hPost := occKind_consWaitPeer_inv (hInv.hist_kind j _ hj)
            have hp := hInv.cons_waitPeer_requires_peerPub (otherRank r0) hPost
            rw [otherRank_invol, hst] at hp; cases hp
          have hNoPreFinal : ∀ dst j, ¬ atConsFinal c.history j dst := fun dst j hj => by
            have hDone := occKind_consFinal_inv (hInv.hist_kind j _ hj)
            by_cases hd : dst = r0
            · subst hd; rw [hst] at hDone; cases hDone
            · have hOth : dst = otherRank r0 := (otherRank_of_ne (Ne.symm hd)).symm
              subst hOth
              have hWP : (ph.stC (otherRank r0)).isPostWaitPeer = Bool.true := by rw [hDone]; rfl
              obtain ⟨jw, hjw⟩ := hInv.has_consWaitPeer (otherRank r0) hWP
              exact hNoPrePeerWait jw hjw
          have hNeFinalScat : ∀ dst,
              Occurrence.segment (tsCons dst) { p | p ∈ consFinalReadAddrs dst } { p | p ∈ consFinalWriteAddrs dst } ≠
              Occurrence.segment (tsCons r0) { p | p ∈ consScatterReadAddrs r0 } { p | p ∈ consScatterWriteAddrs r0 } := by
            intro dst e
            have := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) e
            dsimp at this
            have hm : outAddr dst 0 ∈ { p | p ∈ consScatterWriteAddrs r0 } := by
              rw [← this]; simp [consFinalWriteAddrs]
            simp only [Set.mem_setOf_eq, consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
            rcases hm with h | h | h | h <;>
              (have hr := congrArg Addr.region h; simp [outAddr, symmAddr] at hr)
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
                    (fun r h => by rw [(hSameNonScat r).1]; exact h)
                    (fun r h => by dsimp only [ph']; split_ifs; rfl; exact h)
                    (fun r h => by rw [(hSameNonScat r).2.1]; exact h)
                    (fun r h => by rw [(hSameNonScat r).2.2.1]; exact h)
                    (fun r h => (hSameNonScat r).2.2.2.mpr h)

                · exact .consScatter r0 (by simp [ph', ConsPhase.isPostScatter])
              prod_not_both_loser := hInv.prod_not_both_loser
              prod_win_other_loser := hInv.prod_win_other_loser
              cons_waitFlag_requires_flag := fun r hw => by
                rw [(hSameNonScat r).1] at hw; exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := fun r hw => by
                rw [(hSameNonScat r).2.2.1] at hw
                rw [(hSameNonScat (otherRank r)).2.1]
                exact hInv.cons_waitPeer_requires_peerPub r hw
              mem_gemm := fun r tok s col h => by
                rw [hOtherReg _ (by simp [gemmAddr])]; exact hInv.mem_gemm r tok s col h
              mem_cnt := fun r => by
                rw [hOtherReg _ (by simp [cntAddr])]; exact hInv.mem_cnt r
              mem_flag := fun r => by
                rw [hOtherReg _ (by simp [flagAddr])]; exact hInv.mem_flag r
              mem_symm := fun src dst col h => by
                rw [hNewSymm src dst col]
                split_ifs with hsr
                · rfl
                · dsimp only [ph'] at h; simp [hsr] at h
                  exact hInv.mem_symm src dst col h
              mem_symmReady_diag := fun r => by
                rw [hOtherReg _ (by simp [symmReadyAddr])]; exact hInv.mem_symmReady_diag r
              mem_symmReady_off := fun src => by
                rw [hOtherReg _ (by simp [symmReadyAddr]), (hSameNonScat src).2.1]
                exact hInv.mem_symmReady_off src
              mem_out := fun r col h => by
                rw [(hSameNonScat r).2.2.2] at h; rw [hOtherReg _ (by simp [outAddr])]
                exact hInv.mem_out r col h
              mem_frame := fun p hp => by
                apply Eq.trans (applyWrites_cell_not_mem _ _ _) (hInv.mem_frame p hp)
                intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
                rcases hm with rfl | rfl | rfl | rfl <;> exact hp (.symm _ _ _)
              has_prodStore := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by
                rw [(hSameNonScat r).1] at h
                obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consScatter := fun r h => by
                by_cases hr : r = r0
                · subst hr; exact ⟨c.history.length, getElem?_append_last _ _⟩
                · dsimp only [ph'] at h; simp [hr] at h
                  obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by
                rw [(hSameNonScat r).2.1] at h
                obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by
                rw [(hSameNonScat r).2.2.1] at h
                obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                  · cases e2
                · cases e
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                  · cases e2
                · cases e
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                  · cases e2
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                  · cases e2
                · cases e
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                  · cases e2
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                  · cases e2
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
              hb_store_scatter := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                  · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                  · have hOwn := congrArg Occurrence.owner ej
                    have hrEq : r = r0 := tsCons_inj hOwn
                    subst hrEq; subst hjLen
                    obtain ⟨iw, hiw⟩ := hInv.has_consWaitFlag r (by simp [hst, ConsPhase.isPostWaitFlag])
                    have h2 : TSHB (c.history ++ [.segment (tsCons r) { p | p ∈ consScatterReadAddrs r }
                        { p | p ∈ consScatterWriteAddrs r }]) iw c.history.length :=
                      .po (hist_lt_of_getElem? hiw) (getElem?_append_old hiw)
                        (getElem?_append_last _ _) rfl rfl
                    exact .trans ((hInv.hb_store_waitFlag r s i iw hi' hiw).mono_append _) h2
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner ei)).elim
              hb_scatter_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                  · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                  · have hrEq : r = r0 := tsCons_inj (congrArg Occurrence.owner ei)
                    subst hrEq; exact (hNoPrePub j hj').elim
                · cases e
              hb_scatter_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                  · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                  · have hrEq : otherRank r = r0 := tsCons_inj (congrArg Occurrence.owner ei)
                    have hr' : r = otherRank r0 := by rw [← hrEq, otherRank_invol]
                    subst hr'; exact (hNoPrePeerWait j hj').elim
                · cases e
              hb_scatter_final := fun src dst i j hi hj => by
                rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                · rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                  · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                  · exact (hNoPreFinal dst j hj').elim
                · exact (hNeFinalScat dst ej).elim }
        · -- c4_waitPeer -> c5_waitPeerEmit
          subst hat; rw [tsLaunch_prog_cons] at hcode; dsimp [consProg] at hcode; subst hcode
          cases hrun
          exact ⟨_, by simpa [tsLaunch_prog_cons, consProg, Next.cursor, ConsPhase.cursor, idleSeg] using
            inv_step_idle_cons hInv (r0 := r0) (cNew := .c5_waitPeerEmit) (Or.inr ⟨hst, rfl⟩)⟩
        · -- c6_finalReduce -> c7_done
          subst hat; rw [tsLaunch_prog_cons] at hcode; dsimp [consProg] at hcode; subst hcode
          have hPeerPub := hInv.cons_waitPeer_requires_peerPub r0 (by simp [hst, ConsPhase.isPostWaitPeer])
          have hSelfScat : (ph.stC r0).isPostScatter = Bool.true := by simp [hst, ConsPhase.isPostScatter]
          have hPeerScat : (ph.stC (otherRank r0)).isPostScatter = Bool.true := by
            cases h : ph.stC (otherRank r0) <;>
              simp [h, ConsPhase.isPostPubReady, ConsPhase.isPostScatter] at hPeerPub ⊢
          have hAllScat : ∀ src : Fin 2, (ph.stC src).isPostScatter = Bool.true := fun src => by
            by_cases hs : src = r0
            · subst hs; exact hSelfScat
            · rw [← otherRank_of_ne (Ne.symm hs)]; exact hPeerScat
          have hs00 := hInv.mem_symm 0 r0 0 (hAllScat 0)
          have hs10 := hInv.mem_symm 1 r0 0 (hAllScat 1)
          have hs01 := hInv.mem_symm 0 r0 1 (hAllScat 0)
          have hs11 := hInv.mem_symm 1 r0 1 (hAllScat 1)
          simp only [consFinalReduceSeg, globalPartialSeg, consFinalReadAddrs, List.map,
            hs00, hs10, hs01, hs11, readBF16Real?_of, Option.map_some, Option.some.injEq] at hrun
          subst hrun
          let ph' : PhaseState :=
            { ph with stC := fun r => if r = r0 then .c7_done else ph.stC r }
          refine ⟨ph', ?_⟩
          have hNewOut : ∀ r col : Fin 2,
              (applyWrites c.mem
                [(outAddr r0 0, .of .bf16 (some ((tsRankOrder r0 (0, 0)).eval
                    ![tsSlotOrder.eval (fun slot => vals 0 r0 slot 0),
                      tsSlotOrder.eval (fun slot => vals 1 r0 slot 0)]))),
                 (outAddr r0 1, .of .bf16 (some ((tsRankOrder r0 (0, 1)).eval
                    ![tsSlotOrder.eval (fun slot => vals 0 r0 slot 1),
                      tsSlotOrder.eval (fun slot => vals 1 r0 slot 1)])))]).cell (outAddr r col) =
              if r = r0 then
                .of .bf16 (some ((tsRankOrder r (0, col)).eval (fun src =>
                  tsSlotOrder.eval (fun slot => vals src r slot col))))
              else c.mem.cell (outAddr r col) := by
            intro r col
            rw [applyWrites_putCell_2]
            by_cases hr : r = r0
            · subst hr
              simp only [↓reduceIte]
              have hEv : ∀ c', (tsRankOrder r (0, c')).eval
                  ![tsSlotOrder.eval (fun slot => vals 0 r slot c'),
                    tsSlotOrder.eval (fun slot => vals 1 r slot c')] =
                  (tsRankOrder r (0, c')).eval (fun src =>
                    tsSlotOrder.eval (fun slot => vals src r slot c')) := fun c' => by
                simp [tsRankOrder, ReduceOrder.eval]
              rcases fin2_cases col with rfl | rfl
              · rw [DistState.cell_putCell_ne _ (fun e => by cases (outAddr_inj e).2),
                    DistState.cell_putCell, hEv]
              · rw [DistState.cell_putCell, hEv]
            · simp only [hr, ↓reduceIte]
              have hne : ∀ c', outAddr r col ≠ outAddr r0 c' := fun c' e => hr (outAddr_inj e).1
              rw [DistState.cell_putCell_ne _ (hne 1), DistState.cell_putCell_ne _ (hne 0)]
          have hOtherReg : ∀ p : Addr, p.region ≠ "moe_out" →
              (applyWrites c.mem
                [(outAddr r0 0, .of .bf16 (some ((tsRankOrder r0 (0, 0)).eval
                    ![tsSlotOrder.eval (fun slot => vals 0 r0 slot 0),
                      tsSlotOrder.eval (fun slot => vals 1 r0 slot 0)]))),
                 (outAddr r0 1, .of .bf16 (some ((tsRankOrder r0 (0, 1)).eval
                    ![tsSlotOrder.eval (fun slot => vals 0 r0 slot 1),
                      tsSlotOrder.eval (fun slot => vals 1 r0 slot 1)])))]).cell p = c.mem.cell p := by
            intro p hpReg
            rw [applyWrites_putCell_2,
                cell_putCell_ne_region _ (by simpa [outAddr] using hpReg),
                cell_putCell_ne_region _ (by simpa [outAddr] using hpReg)]
          have hSameFlags : ∀ r,
              (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
              (ph'.stC r).isPostScatter = (ph.stC r).isPostScatter ∧
              (ph'.stC r).isPostPubReady = (ph.stC r).isPostPubReady ∧
              (ph'.stC r).isPostWaitPeer = (ph.stC r).isPostWaitPeer := by
            intro r; dsimp only [ph']; split_ifs with h
            · subst h; rw [hst]; exact ⟨rfl, rfl, rfl, rfl⟩
            · exact ⟨rfl, rfl, rfl, rfl⟩
          have hNeScatFinal : ∀ src,
              Occurrence.segment (tsCons src) { p | p ∈ consScatterReadAddrs src } { p | p ∈ consScatterWriteAddrs src } ≠
              Occurrence.segment (tsCons r0) { p | p ∈ consFinalReadAddrs r0 } { p | p ∈ consFinalWriteAddrs r0 } := by
            intro src e
            have := congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) e
            dsimp at this
            have hm : symmAddr 0 src 0 ∈ { p | p ∈ consFinalWriteAddrs r0 } := by
              rw [← this]; simp [consScatterWriteAddrs]
            simp only [Set.mem_setOf_eq, consFinalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hm
            rcases hm with h | h <;>
              (have hr := congrArg Addr.region h; simp [symmAddr, outAddr] at hr)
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

                · exact .consFinalReduce r0 (by simp [ph'])
              prod_not_both_loser := hInv.prod_not_both_loser
              prod_win_other_loser := hInv.prod_win_other_loser
              cons_waitFlag_requires_flag := fun r hw => by
                rw [(hSameFlags r).1] at hw; exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := fun r hw => by
                rw [(hSameFlags r).2.2.2] at hw
                rw [(hSameFlags (otherRank r)).2.2.1]
                exact hInv.cons_waitPeer_requires_peerPub r hw
              mem_gemm := fun r tok s col h => by
                rw [hOtherReg _ (by simp [gemmAddr])]; exact hInv.mem_gemm r tok s col h
              mem_cnt := fun r => by
                rw [hOtherReg _ (by simp [cntAddr])]; exact hInv.mem_cnt r
              mem_flag := fun r => by
                rw [hOtherReg _ (by simp [flagAddr])]; exact hInv.mem_flag r
              mem_symm := fun src dst col h => by
                rw [(hSameFlags src).2.1] at h; rw [hOtherReg _ (by simp [symmAddr])]
                exact hInv.mem_symm src dst col h
              mem_symmReady_diag := fun r => by
                rw [hOtherReg _ (by simp [symmReadyAddr])]; exact hInv.mem_symmReady_diag r
              mem_symmReady_off := fun src => by
                rw [hOtherReg _ (by simp [symmReadyAddr]), (hSameFlags src).2.2.1]
                exact hInv.mem_symmReady_off src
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
              has_prodStore := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by
                rw [(hSameFlags r).1] at h
                obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consScatter := fun r h => by
                rw [(hSameFlags r).2.1] at h
                obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by
                rw [(hSameFlags r).2.2.1] at h
                obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by
                rw [(hSameFlags r).2.2.2] at h
                obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                  · cases e2
                · cases e
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                  · cases e2
                · cases e
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                  · cases e2
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                  · cases e2
                · cases e
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                  · cases e2
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                  · cases e2
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
              hb_store_scatter := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                  · exact (hNeScatFinal r e2).elim
                · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e)).elim
              hb_scatter_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                  · cases e2
                · exact (hNeScatFinal r e).elim
              hb_scatter_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                  · cases e2
                · exact (hNeScatFinal (otherRank r) e).elim
              hb_scatter_final := fun src dst i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                  · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                  · have hdEq : dst = r0 := tsCons_inj (congrArg Occurrence.owner ej)
                    subst hdEq; subst hjLen
                    by_cases hsd : src = dst
                    · subst hsd
                      exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi')
                        (getElem?_append_last _ _) rfl rfl
                    · have hsOth : src = otherRank dst := (otherRank_of_ne (Ne.symm hsd)).symm
                      subst hsOth
                      obtain ⟨iw, hiw⟩ := hInv.has_consWaitPeer dst (by simp [hst, ConsPhase.isPostWaitPeer])
                      have h2 : TSHB (c.history ++ [.segment (tsCons dst)
                          { p | p ∈ consFinalReadAddrs dst } { p | p ∈ consFinalWriteAddrs dst }])
                          iw c.history.length :=
                        .po (hist_lt_of_getElem? hiw) (getElem?_append_old hiw)
                          (getElem?_append_last _ _) rfl rfl
                      exact .trans ((hInv.hb_scatter_waitPeer dst i iw hi' hiw).mono_append _) h2
                · exact (hNeScatFinal src ei).elim }
      · rw [hInv.pc_other a (fun r s h => hp ⟨r, s, h⟩) (fun r h => hc ⟨r, h⟩)] at hat
        cases hat
  | @fire a h t k final values hat _ events =>
    by_cases hp : ∃ r s, a = tsProd r s
    · obtain ⟨r0, s0, rfl⟩ := hp
      rw [hInv.pc_prod r0 s0] at hat
      cases hst : ph.stP r0 s0 <;> rw [hst] at hat <;> simp [ProdPhase.cursor] at hat
      · -- p1_rmw: prodRmwEmit true r0 s0
        obtain ⟨rfl, rfl, rfl⟩ := hat
        obtain ⟨mem', pend', v, hf, hfin, rfl⟩ := fireGroup_singleton_inv events
        cases hf
        subst hfin
        have hNoReset := no_postReset_before_rmw hInv hst
        have hOtherNotWin : (ph.stP r0 (otherRank s0)).isWinner = Bool.false := by
          cases h : ph.stP r0 (otherRank s0) <;> simp [ProdPhase.isWinner]
          all_goals
            exfalso
            have hl := hInv.prod_win_other_loser r0 (otherRank s0) (by simp [h, ProdPhase.isWinner])
            rw [otherRank_invol, hst] at hl; cases hl
        have hCntEq := hInv.mem_cnt r0
        have hOtherRmwCases : (ph.stP r0 (otherRank s0)).isPostRmw = Bool.false ∨
            (ph.stP r0 (otherRank s0)).isLoser = Bool.true := by
          cases h : ph.stP r0 (otherRank s0) <;> simp [ProdPhase.isPostRmw, ProdPhase.isLoser]
          all_goals (rw [h] at hOtherNotWin; cases hOtherNotWin)
        have hNoPreFlagR0 : ∀ w j, ¬ atProdFlag c.history j r0 w := fun w j hj => by
          have hPost := occKind_prodFlag_inv (hInv.hist_kind j _ hj)
          have hW : (ph.stP r0 w).isWinner = Bool.true := by
            cases h : ph.stP r0 w <;> simp [h, ProdPhase.isPostFlag, ProdPhase.isWinner] at hPost ⊢
          by_cases heq : w = s0
          · subst heq; rw [hst] at hW; cases hW
          · rw [← otherRank_of_ne (Ne.symm heq)] at hW; rw [hOtherNotWin] at hW; cases hW
        rcases hOtherRmwCases with hOtherPre | hOtherLoser
        · -- Loser branch: old cnt = 0 -> 1, next phase = p2_loserFin
          have hExp0 : expectedCnt (ph.stP r0 0) (ph.stP r0 1) = 0 := by
            rcases fin2_cases s0 with rfl | rfl
            · rw [expectedCnt, hNoReset 0, hNoReset 1, hst,
                show ph.stP r0 1 = ph.stP r0 (otherRank 0) from rfl, hOtherPre]; rfl
            · rw [expectedCnt, hNoReset 0, hNoReset 1, hst,
                show ph.stP r0 0 = ph.stP r0 (otherRank 1) from rfl, hOtherPre]; rfl
          have hCnt0 : c.mem.cell (cntAddr r0) = .of .nat 0 := by rw [hCntEq, hExp0]
          have hAfter : prodAfterRmw [some (c.mem.cell (cntAddr r0))] = .prodFinish := by
            rw [hCnt0]; rfl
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
          refine
            { pending_nil := hInv.pending_nil
              pc_prod := fun r s => by
                dsimp only [ph']
                by_cases h : r = r0 ∧ s = s0
                · obtain ⟨rfl, rfl⟩ := h; simp [hAfter, ProdPhase.cursor]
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
                    have hP1 : (ph.stP r 1).isPostRmw = Bool.true := by
                      cases h : ph.stP r 1 <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostRmw] at h1 ⊢
                    change (ph.stP r 1).isPostRmw = Bool.false at hOtherPre
                    rw [hOtherPre] at hP1; cases hP1
                  · dsimp only [ph'] at h0; simp at h0
                    have hP0 : (ph.stP r 0).isPostRmw = Bool.true := by
                      cases h : ph.stP r 0 <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostRmw] at h0 ⊢
                    change (ph.stP r 0).isPostRmw = Bool.false at hOtherPre
                    rw [hOtherPre] at hP0; cases hP0
                · dsimp only [ph'] at h0 h1; simp [hr] at h0 h1
                  exact hInv.prod_not_both_loser r ⟨h0, h1⟩
              prod_win_other_loser := fun r s hw => by
                rw [(hSame r s).2.1] at hw
                have hl := hInv.prod_win_other_loser r s hw
                dsimp only [ph']; split_ifs; rfl; exact hl
              cons_waitFlag_requires_flag := fun r hw => by
                rw [(hSame r 0).2.2.1, (hSame r 1).2.2.1]
                exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
              mem_gemm := fun r tok s col h => by
                rw [(hSame r s).1] at h
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, cntAddr] at this)]
                exact hInv.mem_gemm r tok s col h
              mem_cnt := fun r => by
                by_cases hr : r = r0
                · subst hr
                  dsimp only [tsLaunch]; rw [w.read_same, hCnt0]
                  rcases fin2_cases s0 with rfl | rfl
                  · dsimp only [ph', expectedCnt]
                    have hF : ¬((1 : Fin 2) = 0) := by decide
                    simp only [true_and, hF, ↓reduceIte]
                    rw [show ph.stP r 1 = ph.stP r (otherRank 0) from rfl, hOtherPre]
                    have hnr1 : (ph.stP r (otherRank 0)).isPostReset = Bool.false := hNoReset 1
                    rw [hnr1]; rfl
                  · dsimp only [ph', expectedCnt]
                    have hF : ¬((0 : Fin 2) = 1) := by decide
                    simp only [true_and, hF, ↓reduceIte]
                    rw [show ph.stP r 0 = ph.stP r (otherRank 1) from rfl, hOtherPre]
                    have hnr0 : (ph.stP r (otherRank 1)).isPostReset = Bool.false := hNoReset 0
                    rw [hnr0]; rfl
                · dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hr (cntAddr_inj e))]
                  dsimp only [ph']; simp [hr]; exact hInv.mem_cnt r
              mem_flag := fun r => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [flagAddr, cntAddr] at this),
                    (hSame r 0).2.2.1, (hSame r 1).2.2.1]
                exact hInv.mem_flag r
              mem_symm := fun src dst col h => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmAddr, cntAddr] at this)]
                exact hInv.mem_symm src dst col h
              mem_symmReady_diag := fun r => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, cntAddr] at this)]
                exact hInv.mem_symmReady_diag r
              mem_symmReady_off := fun src => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, cntAddr] at this)]
                exact hInv.mem_symmReady_off src
              mem_out := fun r col h => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, cntAddr] at this)]
                exact hInv.mem_out r col h
              mem_frame := fun p hp => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hp (by subst e; exact .cnt r0))]
                exact hInv.mem_frame p hp
              has_prodStore := fun r s h => by
                rw [(hSame r s).1] at h
                obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by
                by_cases hrs : r = r0 ∧ s = s0
                · obtain ⟨rfl, rfl⟩ := hrs; exact ⟨c.history.length, getElem?_append_last _ _⟩
                · dsimp only [ph'] at h; simp [hrs] at h
                  obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by
                rw [(hSame r s).2.2.1] at h
                obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by
                obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consScatter := fun r h => by
                obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by
                obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by
                obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                  · simp [prodFlagEmit, prodRmwEmit] at e2
                · simp [prodFlagEmit, prodRmwEmit] at e
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                  · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                  · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                  · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                    subst hjLen
                    exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi')
                      (getElem?_append_last _ _) rfl rfl
                · cases ei
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rw [(hSame r s).2.1] at hw
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, ej⟩
                  · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                  · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                    rw [hst] at hw; cases hw
                · obtain ⟨rfl, hOthEq⟩ := tsProd_inj (congrArg Occurrence.owner ei)
                  rw [← otherRank_invol s, hOthEq] at hw
                  rw [hOtherNotWin] at hw; cases hw
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                  · simp [prodFlagEmit, prodRmwEmit] at e2
                · cases e
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
                · cases e
              hb_store_scatter := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                  · cases e2
                · cases e
              hb_scatter_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
                · cases e
              hb_scatter_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
                · cases e
              hb_scatter_final := fun src dst i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                  · cases e2
                · cases e }
        · -- Winner branch: old cnt = 1 -> 2, next phase = p4_winFlag, establishes hb_loserRmw_winRmw!
          have hOtherPostRmw : (ph.stP r0 (otherRank s0)).isPostRmw = Bool.true := by
            cases h : ph.stP r0 (otherRank s0) <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostRmw] at hOtherLoser ⊢
          have hExp1 : expectedCnt (ph.stP r0 0) (ph.stP r0 1) = 1 := by
            rcases fin2_cases s0 with rfl | rfl
            · rw [expectedCnt, hNoReset 0, hNoReset 1, hst,
                show ph.stP r0 1 = ph.stP r0 (otherRank 0) from rfl, hOtherPostRmw]; rfl
            · rw [expectedCnt, hNoReset 0, hNoReset 1, hst,
                show ph.stP r0 0 = ph.stP r0 (otherRank 1) from rfl, hOtherPostRmw]; rfl
          have hCnt1 : c.mem.cell (cntAddr r0) = .of .nat 1 := by rw [hCntEq, hExp1]
          have hAfter : prodAfterRmw [some (c.mem.cell (cntAddr r0))] = .prodFlag := by
            rw [hCnt1]; rfl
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
                · obtain ⟨rfl, rfl⟩ := h; simp [hAfter, ProdPhase.cursor]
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
                rw [(hSame r 0).2.2.1, (hSame r 1).2.2.1]
                exact hInv.cons_waitFlag_requires_flag r hw
              cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
              mem_gemm := fun r tok s col h => by
                rw [(hSame r s).1] at h
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, cntAddr] at this)]
                exact hInv.mem_gemm r tok s col h
              mem_cnt := fun r => by
                by_cases hr : r = r0
                · subst hr
                  dsimp only [tsLaunch]; rw [w.read_same, hCnt1]
                  rcases fin2_cases s0 with rfl | rfl
                  · dsimp only [ph', expectedCnt]
                    have hF : ¬((1 : Fin 2) = 0) := by decide
                    simp only [true_and, hF, ↓reduceIte]
                    rw [show ph.stP r 1 = ph.stP r (otherRank 0) from rfl, hOtherPostRmw]
                    have hnr1 : (ph.stP r (otherRank 0)).isPostReset = Bool.false := hNoReset 1
                    rw [hnr1]; rfl
                  · dsimp only [ph', expectedCnt]
                    have hF : ¬((0 : Fin 2) = 1) := by decide
                    simp only [true_and, hF, ↓reduceIte]
                    rw [show ph.stP r 0 = ph.stP r (otherRank 1) from rfl, hOtherPostRmw]
                    have hnr0 : (ph.stP r (otherRank 1)).isPostReset = Bool.false := hNoReset 0
                    rw [hnr0]; rfl
                · dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hr (cntAddr_inj e))]
                  dsimp only [ph']; simp [hr]; exact hInv.mem_cnt r
              mem_flag := fun r => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [flagAddr, cntAddr] at this),
                    (hSame r 0).2.2.1, (hSame r 1).2.2.1]
                exact hInv.mem_flag r
              mem_symm := fun src dst col h => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmAddr, cntAddr] at this)]
                exact hInv.mem_symm src dst col h
              mem_symmReady_diag := fun r => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, cntAddr] at this)]
                exact hInv.mem_symmReady_diag r
              mem_symmReady_off := fun src => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, cntAddr] at this)]
                exact hInv.mem_symmReady_off src
              mem_out := fun r col h => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, cntAddr] at this)]
                exact hInv.mem_out r col h
              mem_frame := fun p hp => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hp (by subst e; exact .cnt r0))]
                exact hInv.mem_frame p hp
              has_prodStore := fun r s h => by
                rw [(hSame r s).1] at h
                obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by
                by_cases hrs : r = r0 ∧ s = s0
                · obtain ⟨rfl, rfl⟩ := hrs; exact ⟨c.history.length, getElem?_append_last _ _⟩
                · dsimp only [ph'] at h; simp [hrs] at h
                  obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by
                rw [(hSame r s).2.2.1] at h
                obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by
                obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consScatter := fun r h => by
                obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by
                obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by
                obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                  · simp [prodFlagEmit, prodRmwEmit] at e2
                · simp [prodFlagEmit, prodRmwEmit] at e
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                  · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                  · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                  · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                    subst hjLen
                    exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi')
                      (getElem?_append_last _ _) rfl rfl
                · cases ei
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, ei⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                  · by_cases hrs : r = r0 ∧ s = s0
                    · obtain ⟨rfl, rfl⟩ := hrs
                      have hPost := occKind_prodRmw_inv (hInv.hist_kind j _ hj')
                      rw [hst] at hPost; cases hPost
                    · dsimp only [ph'] at hw; simp [hrs] at hw
                      exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                  · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                    subst hjLen
                    have hiLt : i < c.history.length := hist_lt_of_getElem? hi'
                    refine .rf (c := .word (cntAddr r)) (s := .gpu) (s' := .gpu) (o := .acqRel) (o' := .acqRel)
                      (getElem?_append_old hi') (getElem?_append_last _ _)
                      rfl rfl rfl rfl rfl rfl rfl rfl ⟨hiLt, ?_, by simp [Counter.IsBarrier]⟩
                    intro k occ _ hklt hocc
                    rw [List.getElem?_append_left hklt] at hocc
                    exact occKind_extendsRelease_cnt hNoReset (hInv.hist_kind k occ hocc)
                · obtain ⟨rfl, hOthEq⟩ := tsProd_inj (congrArg Occurrence.owner ei)
                  have hsw : s = otherRank s0 := by rw [← hOthEq, otherRank_invol]
                  subst hsw
                  dsimp only [ph'] at hw
                  have hne : otherRank s0 ≠ s0 := otherRank_ne s0
                  simp [hne] at hw; rw [hOtherNotWin] at hw; cases hw
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                  · simp [prodFlagEmit, prodRmwEmit] at e2
                · cases e
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
                · cases e
              hb_store_scatter := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                  · cases e2
                · cases e
              hb_scatter_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
                · cases e
              hb_scatter_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
                · cases e
              hb_scatter_final := fun src dst i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                  · cases e2
                · cases e }
      · -- p5_winFlagEmit -> p6_winReset: prodFlagEmit r0 s0
        obtain ⟨rfl, rfl, rfl⟩ := hat
        obtain ⟨mem', pend', v, hf, hfin, rfl⟩ := fireGroup_singleton_inv events
        cases hf
        subst hfin
        have hWin : (ph.stP r0 s0).isWinner = Bool.true := by simp [hst, ProdPhase.isWinner]
        have hOtherLoser := hInv.prod_win_other_loser r0 s0 hWin
        have hNoPreFlagR0 : ∀ w j, ¬ atProdFlag c.history j r0 w := fun w j hj => by
          have hPost := occKind_prodFlag_inv (hInv.hist_kind j _ hj)
          by_cases heq : w = s0
          · subst heq; rw [hst] at hPost; cases hPost
          · rw [← otherRank_of_ne (Ne.symm heq)] at hPost
            cases h : ph.stP r0 (otherRank s0) <;>
              simp [h, ProdPhase.isLoser, ProdPhase.isPostFlag] at hOtherLoser hPost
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
              · obtain ⟨rfl, rfl⟩ := h; simp [ProdPhase.cursor]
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
              · left; dsimp only [ph']; split_ifs; rfl; exact h0
              · right; dsimp only [ph']; split_ifs; rfl; exact h1
            cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
            mem_gemm := fun r tok s col h => by
              rw [(hSame r s).1] at h
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, flagAddr] at this)]
              exact hInv.mem_gemm r tok s col h
            mem_cnt := fun r => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [cntAddr, flagAddr] at this)]
              have hEq : expectedCnt (ph'.stP r 0) (ph'.stP r 1) = expectedCnt (ph.stP r 0) (ph.stP r 1) := by
                simp [expectedCnt, (hSame r 0).2.1, (hSame r 1).2.1,
                      (hSame r 0).2.2.2.2, (hSame r 1).2.2.2.2]
              rw [hEq]; exact hInv.mem_cnt r
            mem_flag := fun r => by
              by_cases hr : r = r0
              · subst hr
                dsimp only [tsLaunch]; rw [w.read_same]
                rcases fin2_cases s0 with rfl | rfl <;> simp [ph', ProdPhase.isPostFlag]
              · dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hr (flagAddr_inj e))]
                dsimp only [ph']; simp only [hr, false_and, ↓reduceIte]; exact hInv.mem_flag r
            mem_symm := fun src dst col h => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmAddr, flagAddr] at this)]
              exact hInv.mem_symm src dst col h
            mem_symmReady_diag := fun r => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, flagAddr] at this)]
              exact hInv.mem_symmReady_diag r
            mem_symmReady_off := fun src => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, flagAddr] at this)]
              exact hInv.mem_symmReady_off src
            mem_out := fun r col h => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, flagAddr] at this)]
              exact hInv.mem_out r col h
            mem_frame := fun p hp => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hp (by subst e; exact .flag r0))]
              exact hInv.mem_frame p hp
            has_prodStore := fun r s h => by
              rw [(hSame r s).1] at h
              obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodRmw := fun r s h => by
              rw [(hSame r s).2.1] at h
              obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodFlag := fun r s h => by
              by_cases hrs : r = r0 ∧ s = s0
              · obtain ⟨rfl, rfl⟩ := hrs; exact ⟨c.history.length, getElem?_append_last _ _⟩
              · dsimp only [ph'] at h; simp [hrs] at h
                obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitFlag := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
            has_consScatter := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
            has_consPubReady := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitPeer := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
            uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨hi1, e1⟩
              · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner e2)
                  exact (hNoPreFlagR0 s1 i1 h1').elim
              · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner e1)
                rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨hi2, e2⟩
                · exact (hNoPreFlagR0 s2 i2 h2').elim
                · obtain ⟨_, rfl⟩ := tsProd_inj (congrArg Occurrence.owner e2)
                  exact ⟨rfl, hi1.trans hi2.symm⟩
            uniq_consPubReady := fun r i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
              · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
            hb_store_rmw := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                · simp [prodRmwEmit, prodFlagEmit] at e2
              · cases e
            hb_loserRmw_winRmw := fun r s i j hw hi hj => by
              rw [(hSame r s).2.2.2.1] at hw
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                · simp [prodRmwEmit, prodFlagEmit] at e2
              · simp [prodRmwEmit, prodFlagEmit] at e
            hb_store_flag := fun r w s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                · obtain ⟨rfl, rfl⟩ := tsProd_inj (congrArg Occurrence.owner ej)
                  subst hjLen
                  by_cases hsw : s = w
                  · subst hsw
                    exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi')
                      (getElem?_append_last _ _) rfl rfl
                  · have hsOth : s = otherRank w := (otherRank_of_ne (Ne.symm hsw)).symm
                    subst hsOth
                    have hLoserPostRmw : (ph.stP r (otherRank w)).isPostRmw = Bool.true := by
                      cases h : ph.stP r (otherRank w) <;>
                        simp [h, ProdPhase.isLoser, ProdPhase.isPostRmw] at hOtherLoser ⊢
                    obtain ⟨iRmwL, hiRmwL⟩ := hInv.has_prodRmw r (otherRank w) hLoserPostRmw
                    obtain ⟨iRmwW, hiRmwW⟩ := hInv.has_prodRmw r w (by simp [hst, ProdPhase.isPostRmw])
                    have h3 : TSHB (c.history ++ [.issued (tsProd r w) (prodFlagEmit r w)])
                        iRmwW c.history.length :=
                      .po (hist_lt_of_getElem? hiRmwW) (getElem?_append_old hiRmwW)
                        (getElem?_append_last _ _) rfl rfl
                    exact .trans ((hInv.hb_store_rmw r (otherRank w) i iRmwL hi' hiRmwL).mono_append _)
                      (.trans ((hInv.hb_loserRmw_winRmw r w iRmwL iRmwW hWin hiRmwL hiRmwW).mono_append _) h3)
              · cases e
            hb_store_waitFlag := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
              · cases e
            hb_store_scatter := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                · cases e2
              · cases e
            hb_scatter_pubReady := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
              · cases e
            hb_scatter_waitPeer := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
              · cases e
            hb_scatter_final := fun src dst i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                · cases e2
              · cases e }
      · -- p7_winResetEmit -> p8_winFin: prodResetEmit r0 s0
        obtain ⟨rfl, rfl, rfl⟩ := hat
        obtain ⟨mem', pend', v, hf, hfin, rfl⟩ := fireGroup_singleton_inv events
        cases hf
        subst hfin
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
              · obtain ⟨rfl, rfl⟩ := h; simp [ProdPhase.cursor]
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
              rw [(hSame r 0).2.2.2.2, (hSame r 1).2.2.2.2]
              exact hInv.cons_waitFlag_requires_flag r hw
            cons_waitPeer_requires_peerPub := hInv.cons_waitPeer_requires_peerPub
            mem_gemm := fun r tok s col h => by
              rw [(hSame r s).1] at h
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, cntAddr] at this)]
              exact hInv.mem_gemm r tok s col h
            mem_cnt := fun r => by
              by_cases hr : r = r0
              · subst hr
                dsimp only [tsLaunch]; rw [w.read_same]
                rcases fin2_cases s0 with rfl | rfl <;>
                  simp [ph', expectedCnt, ProdPhase.isPostReset]
              · dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hr (cntAddr_inj e))]
                dsimp only [ph']; simp [hr]; exact hInv.mem_cnt r
            mem_flag := fun r => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [flagAddr, cntAddr] at this),
                  (hSame r 0).2.2.2.2, (hSame r 1).2.2.2.2]
              exact hInv.mem_flag r
            mem_symm := fun src dst col h => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmAddr, cntAddr] at this)]
              exact hInv.mem_symm src dst col h
            mem_symmReady_diag := fun r => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, cntAddr] at this)]
              exact hInv.mem_symmReady_diag r
            mem_symmReady_off := fun src => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmReadyAddr, cntAddr] at this)]
              exact hInv.mem_symmReady_off src
            mem_out := fun r col h => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, cntAddr] at this)]
              exact hInv.mem_out r col h
            mem_frame := fun p hp => by
              dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hp (by subst e; exact .cnt r0))]
              exact hInv.mem_frame p hp
            has_prodStore := fun r s h => by
              rw [(hSame r s).1] at h
              obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodRmw := fun r s h => by
              rw [(hSame r s).2.1] at h
              obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
            has_prodFlag := fun r s h => by
              rw [(hSame r s).2.2.2.2] at h
              obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitFlag := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
            has_consScatter := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
            has_consPubReady := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
            has_consWaitPeer := fun r h => by
              obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
            uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                · simp [prodFlagEmit, prodResetEmit] at e2
              · simp [prodFlagEmit, prodResetEmit] at e
            uniq_consPubReady := fun r i1 i2 h1 h2 => by
              rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
              · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e).symm).elim
            hb_store_rmw := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                · simp [prodRmwEmit, prodResetEmit] at e2
              · cases e
            hb_loserRmw_winRmw := fun r s i j hw hi hj => by
              rw [(hSame r s).2.2.2.1] at hw
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                · simp [prodRmwEmit, prodResetEmit] at e2
              · simp [prodRmwEmit, prodResetEmit] at e
            hb_store_flag := fun r w s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                · simp [prodFlagEmit, prodResetEmit] at e2
              · cases e
            hb_store_waitFlag := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
              · cases e
            hb_store_scatter := fun r s i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                · cases e2
              · cases e
            hb_scatter_pubReady := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
              · cases e
            hb_scatter_waitPeer := fun r i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                · exact (tsProd_ne_tsCons r0 s0 r (congrArg Occurrence.owner e2).symm).elim
              · cases e
            hb_scatter_final := fun src dst i j hi hj => by
              rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
              · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                · cases e2
              · cases e }
    · by_cases hc : ∃ r, a = tsCons r
      · obtain ⟨r0, rfl⟩ := hc
        rw [hInv.pc_cons r0] at hat
        cases hst : ph.stC r0 <;> rw [hst] at hat <;> simp [ConsPhase.cursor] at hat
        · -- c1_waitFlagEmit -> c2_scatter: consWaitFlagEmit r0
          obtain ⟨rfl, rfl, rfl⟩ := hat
          obtain ⟨mem', pend', v, hf, hfin, rfl⟩ := fireGroup_singleton_inv events
          cases hf with
          | wait _ _ _ _ _ old hRead hEn =>
            subst hfin
            have hFlagTrue : (ph.stP r0 0).isPostFlag = Bool.true ∨ (ph.stP r0 1).isPostFlag = Bool.true := by
              have hF := hInv.mem_flag r0
              dsimp [Machine.count?] at hRead
              rw [hF] at hRead
              cases hb : ((ph.stP r0 0).isPostFlag || (ph.stP r0 1).isPostFlag)
              · rw [hb] at hRead; simp [MemCell.readAs, MemCell.of] at hRead
                subst hRead; simp [Cmp.holds] at hEn
              · exact Bool.or_eq_true_iff.mp hb
            let ph' : PhaseState :=
              { ph with stC := fun r => if r = r0 then .c2_scatter else ph.stC r }
            refine ⟨ph', ?_⟩
            have hSame : ∀ r,
                (ph'.stC r).isPostScatter = (ph.stC r).isPostScatter ∧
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
                  · subst h; simp [ConsPhase.cursor]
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
                  · subst hr; exact hFlagTrue
                  · dsimp only [ph'] at hw; simp [hr] at hw
                    exact hInv.cons_waitFlag_requires_flag r hw
                cons_waitPeer_requires_peerPub := fun r hw => by
                  rw [(hSame r).2.2.1] at hw; rw [(hSame (otherRank r)).2.1]
                  exact hInv.cons_waitPeer_requires_peerPub r hw
                mem_gemm := hInv.mem_gemm
                mem_cnt := hInv.mem_cnt
                mem_flag := hInv.mem_flag
                mem_symm := fun src dst col h => by
                  rw [(hSame src).1] at h; exact hInv.mem_symm src dst col h
                mem_symmReady_diag := hInv.mem_symmReady_diag
                mem_symmReady_off := fun src => by
                  rw [(hSame src).2.1]; exact hInv.mem_symmReady_off src
                mem_out := fun r col h => by
                  rw [(hSame r).2.2.2] at h; exact hInv.mem_out r col h
                mem_frame := hInv.mem_frame
                has_prodStore := fun r s h => by
                  obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
                has_prodRmw := fun r s h => by
                  obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
                has_prodFlag := fun r s h => by
                  obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
                has_consWaitFlag := fun r h => by
                  by_cases hr : r = r0
                  · subst hr; exact ⟨c.history.length, getElem?_append_last _ _⟩
                  · dsimp only [ph'] at h; simp [hr] at h
                    obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
                has_consScatter := fun r h => by
                  rw [(hSame r).1] at h
                  obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
                has_consPubReady := fun r h => by
                  rw [(hSame r).2.1] at h
                  obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
                has_consWaitPeer := fun r h => by
                  rw [(hSame r).2.2.1] at h
                  obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
                uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                  rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                    · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                    · exact (tsProd_ne_tsCons r s2 r0 (congrArg Occurrence.owner e2)).elim
                  · exact (tsProd_ne_tsCons r s1 r0 (congrArg Occurrence.owner e)).elim
                uniq_consPubReady := fun r i1 i2 h1 h2 => by
                  rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                    · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                    · simp [consPubReadyEmit, consWaitFlagEmit] at e2
                  · simp [consPubReadyEmit, consWaitFlagEmit] at e
                hb_store_rmw := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                    · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e2)).elim
                  · cases e
                hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                    · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e2)).elim
                  · exact (tsProd_ne_tsCons r (otherRank s) r0 (congrArg Occurrence.owner e)).elim
                hb_store_flag := fun r w s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                    · exact (tsProd_ne_tsCons r w r0 (congrArg Occurrence.owner e2)).elim
                  · cases e
                hb_store_waitFlag := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                    · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                    · have hrEq : r = r0 := tsCons_inj (congrArg Occurrence.owner ej)
                      subst hrEq; subst hjLen
                      have hExFlag : ∃ w iF, atProdFlag c.history iF r w := by
                        rcases hFlagTrue with h0 | h1
                        · obtain ⟨iF, hiF⟩ := hInv.has_prodFlag r 0 h0; exact ⟨0, iF, hiF⟩
                        · obtain ⟨iF, hiF⟩ := hInv.has_prodFlag r 1 h1; exact ⟨1, iF, hiF⟩
                      obtain ⟨w, iF, hiF⟩ := hExFlag
                      have hiFLt : iF < c.history.length := hist_lt_of_getElem? hiF
                      have h2 : TSHB (c.history ++ [.issued (tsCons r) (consWaitFlagEmit r)])
                          iF c.history.length := by
                        refine .rf (c := .word (flagAddr r)) (s := .gpu) (s' := .gpu)
                          (o := .release) (o' := .acquire)
                          (getElem?_append_old hiF) (getElem?_append_last _ _)
                          rfl rfl (by simp [prodFlagEmit, Event.releaseOf?, AccessKind.writes])
                          (by simp [consWaitFlagEmit, Event.acquireOf?])
                          rfl rfl rfl rfl ⟨hiFLt, ?_, by simp [Counter.IsBarrier]⟩
                        intro k occ hki hkj hocc
                        rw [List.getElem?_append_left hkj] at hocc
                        intro ak m' hacc hw'
                        obtain ⟨s', rfl⟩ := occKind_writes_flag (hInv.hist_kind k occ hocc) hacc hw'
                        have hEq := (hInv.uniq_prodFlag r w s' iF k hiF hocc).2
                        omega
                      exact .trans ((hInv.hb_store_flag r w s i iF hi' hiF).mono_append _) h2
                  · cases e
                hb_store_scatter := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                    · cases e2
                  · cases e
                hb_scatter_pubReady := fun r i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                    · simp [consPubReadyEmit, consWaitFlagEmit] at e2
                  · cases e
                hb_scatter_waitPeer := fun r i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                    · simp [consWaitPeerEmit, consWaitFlagEmit] at e2
                  · cases e
                hb_scatter_final := fun src dst i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                    · cases e2
                  · cases e }
        · -- c3_pubReadyEmit -> c4_waitPeer: consPubReadyEmit .sys r0
          obtain ⟨rfl, rfl, rfl⟩ := hat
          obtain ⟨mem', pend', v, hf, hfin, rfl⟩ := fireGroup_singleton_inv events
          cases hf
          subst hfin
          have hNoPrePub : ∀ j, ¬ atConsPubReady c.history j r0 := fun j hj => by
            have hPost := occKind_consPubReady_inv (hInv.hist_kind j _ hj)
            rw [hst] at hPost; cases hPost
          let ph' : PhaseState :=
            { ph with stC := fun r => if r = r0 then .c4_waitPeer else ph.stC r }
          refine ⟨ph', ?_⟩
          have hSame : ∀ r,
              (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
              (ph'.stC r).isPostScatter = (ph.stC r).isPostScatter ∧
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
                · subst h; simp [ConsPhase.cursor]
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
                have hp := hInv.cons_waitPeer_requires_peerPub r hw
                dsimp only [ph']; split_ifs; rfl; exact hp
              mem_gemm := fun r tok s col h => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [gemmAddr, symmReadyAddr] at this)]
                exact hInv.mem_gemm r tok s col h
              mem_cnt := fun r => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [cntAddr, symmReadyAddr] at this)]
                exact hInv.mem_cnt r
              mem_flag := fun r => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [flagAddr, symmReadyAddr] at this)]
                exact hInv.mem_flag r
              mem_symm := fun src dst col h => by
                rw [(hSame src).2.1] at h
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [symmAddr, symmReadyAddr] at this)]
                exact hInv.mem_symm src dst col h
              mem_symmReady_diag := fun r => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by
                  obtain ⟨h1, h2⟩ := symmReadyAddr_inj e
                  exact otherRank_ne r0 (h1.symm.trans h2))]
                exact hInv.mem_symmReady_diag r
              mem_symmReady_off := fun src => by
                by_cases hs : src = r0
                · subst hs
                  dsimp only [tsLaunch]; rw [w.read_same]; simp [ph', ConsPhase.isPostPubReady]
                · dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hs (symmReadyAddr_inj e).2)]
                  dsimp only [ph']; simp [hs]; exact hInv.mem_symmReady_off src
              mem_out := fun r col h => by
                rw [(hSame r).2.2.2] at h
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [outAddr, symmReadyAddr] at this)]
                exact hInv.mem_out r col h
              mem_frame := fun p hp => by
                dsimp only [tsLaunch]; rw [w.read_other _ _ _ _ (fun e => hp (by subst e; exact .symmReady (otherRank r0) r0))]
                exact hInv.mem_frame p hp
              has_prodStore := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodRmw := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
              has_prodFlag := fun r s h => by
                obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitFlag := fun r h => by
                rw [(hSame r).1] at h
                obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
              has_consScatter := fun r h => by
                rw [(hSame r).2.1] at h
                obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
              has_consPubReady := fun r h => by
                by_cases hr : r = r0
                · subst hr; exact ⟨c.history.length, getElem?_append_last _ _⟩
                · dsimp only [ph'] at h; simp [hr] at h
                  obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
              has_consWaitPeer := fun r h => by
                rw [(hSame r).2.2.1] at h
                obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
              uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                  · exact (tsProd_ne_tsCons r s2 r0 (congrArg Occurrence.owner e2)).elim
                · exact (tsProd_ne_tsCons r s1 r0 (congrArg Occurrence.owner e)).elim
              uniq_consPubReady := fun r i1 i2 h1 h2 => by
                rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨hi1, e1⟩
                · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                  · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                  · have hrEq : r = r0 := tsCons_inj (congrArg Occurrence.owner e2)
                    subst hrEq; exact (hNoPrePub i1 h1').elim
                · have hrEq : r = r0 := tsCons_inj (congrArg Occurrence.owner e1)
                  subst hrEq
                  rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨hi2, _⟩
                  · exact (hNoPrePub i2 h2').elim
                  · exact hi1.trans hi2.symm
              hb_store_rmw := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e2)).elim
                · cases e
              hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e2)).elim
                · exact (tsProd_ne_tsCons r (otherRank s) r0 (congrArg Occurrence.owner e)).elim
              hb_store_flag := fun r w s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                  · exact (tsProd_ne_tsCons r w r0 (congrArg Occurrence.owner e2)).elim
                · cases e
              hb_store_waitFlag := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                  · simp [consWaitFlagEmit, consPubReadyEmit] at e2
                · cases e
              hb_store_scatter := fun r s i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                  · cases e2
                · cases e
              hb_scatter_pubReady := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                  · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                  · have hrEq : r = r0 := tsCons_inj (congrArg Occurrence.owner ej)
                    subst hrEq; subst hjLen
                    exact .po (hist_lt_of_getElem? hi') (getElem?_append_old hi')
                      (getElem?_append_last _ _) rfl rfl
                · cases e
              hb_scatter_waitPeer := fun r i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                  · simp [consWaitPeerEmit, consPubReadyEmit] at e2
                · cases e
              hb_scatter_final := fun src dst i j hi hj => by
                rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                  · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                  · cases e2
                · cases e }
        · -- c5_waitPeerEmit -> c6_finalReduce: consWaitPeerEmit .sys r0
          obtain ⟨rfl, rfl, rfl⟩ := hat
          obtain ⟨mem', pend', v, hf, hfin, rfl⟩ := fireGroup_singleton_inv events
          cases hf with
          | wait _ _ _ _ _ old hRead hEn =>
            subst hfin
            have hPeerPub : (ph.stC (otherRank r0)).isPostPubReady = Bool.true := by
              have hS := hInv.mem_symmReady_off (otherRank r0)
              rw [otherRank_invol] at hS
              dsimp [Machine.count?] at hRead
              rw [hS] at hRead
              cases hb : (ph.stC (otherRank r0)).isPostPubReady
              · rw [hb] at hRead; simp [MemCell.readAs, MemCell.of] at hRead
                subst hRead; simp [Cmp.holds] at hEn
              · rfl
            let ph' : PhaseState :=
              { ph with stC := fun r => if r = r0 then .c6_finalReduce else ph.stC r }
            refine ⟨ph', ?_⟩
            have hSame : ∀ r,
                (ph'.stC r).isPostWaitFlag = (ph.stC r).isPostWaitFlag ∧
                (ph'.stC r).isPostScatter = (ph.stC r).isPostScatter ∧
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
                  · subst h; simp [ConsPhase.cursor]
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
                  · dsimp only [ph'] at hw; simp [hr] at hw
                    exact hInv.cons_waitPeer_requires_peerPub r hw
                mem_gemm := hInv.mem_gemm
                mem_cnt := hInv.mem_cnt
                mem_flag := hInv.mem_flag
                mem_symm := fun src dst col h => by
                  rw [(hSame src).2.1] at h; exact hInv.mem_symm src dst col h
                mem_symmReady_diag := hInv.mem_symmReady_diag
                mem_symmReady_off := fun src => by
                  rw [(hSame src).2.2.1]; exact hInv.mem_symmReady_off src
                mem_out := fun r col h => by
                  rw [(hSame r).2.2.2] at h; exact hInv.mem_out r col h
                mem_frame := hInv.mem_frame
                has_prodStore := fun r s h => by
                  obtain ⟨i, hi⟩ := hInv.has_prodStore r s h; exact ⟨i, getElem?_append_old hi⟩
                has_prodRmw := fun r s h => by
                  obtain ⟨i, hi⟩ := hInv.has_prodRmw r s h; exact ⟨i, getElem?_append_old hi⟩
                has_prodFlag := fun r s h => by
                  obtain ⟨i, hi⟩ := hInv.has_prodFlag r s h; exact ⟨i, getElem?_append_old hi⟩
                has_consWaitFlag := fun r h => by
                  rw [(hSame r).1] at h
                  obtain ⟨i, hi⟩ := hInv.has_consWaitFlag r h; exact ⟨i, getElem?_append_old hi⟩
                has_consScatter := fun r h => by
                  rw [(hSame r).2.1] at h
                  obtain ⟨i, hi⟩ := hInv.has_consScatter r h; exact ⟨i, getElem?_append_old hi⟩
                has_consPubReady := fun r h => by
                  rw [(hSame r).2.2.1] at h
                  obtain ⟨i, hi⟩ := hInv.has_consPubReady r h; exact ⟨i, getElem?_append_old hi⟩
                has_consWaitPeer := fun r h => by
                  by_cases hr : r = r0
                  · subst hr; exact ⟨c.history.length, getElem?_append_last _ _⟩
                  · dsimp only [ph'] at h; simp [hr] at h
                    obtain ⟨i, hi⟩ := hInv.has_consWaitPeer r h; exact ⟨i, getElem?_append_old hi⟩
                uniq_prodFlag := fun r s1 s2 i1 i2 h1 h2 => by
                  rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                    · exact hInv.uniq_prodFlag r s1 s2 i1 i2 h1' h2'
                    · exact (tsProd_ne_tsCons r s2 r0 (congrArg Occurrence.owner e2)).elim
                  · exact (tsProd_ne_tsCons r s1 r0 (congrArg Occurrence.owner e)).elim
                uniq_consPubReady := fun r i1 i2 h1 h2 => by
                  rcases getElem?_append_cases h1 with ⟨_, h1'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases h2 with ⟨_, h2'⟩ | ⟨_, e2⟩
                    · exact hInv.uniq_consPubReady r i1 i2 h1' h2'
                    · simp [consPubReadyEmit, consWaitPeerEmit] at e2
                  · simp [consPubReadyEmit, consWaitPeerEmit] at e
                hb_store_rmw := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_store_rmw r s i j hi' hj').mono_append _
                    · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e2)).elim
                  · cases e
                hb_loserRmw_winRmw := fun r s i j hw hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_loserRmw_winRmw r s i j hw hi' hj').mono_append _
                    · exact (tsProd_ne_tsCons r s r0 (congrArg Occurrence.owner e2)).elim
                  · exact (tsProd_ne_tsCons r (otherRank s) r0 (congrArg Occurrence.owner e)).elim
                hb_store_flag := fun r w s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_store_flag r w s i j hi' hj').mono_append _
                    · exact (tsProd_ne_tsCons r w r0 (congrArg Occurrence.owner e2)).elim
                  · cases e
                hb_store_waitFlag := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_store_waitFlag r s i j hi' hj').mono_append _
                    · simp [consWaitFlagEmit, consWaitPeerEmit] at e2
                  · cases e
                hb_store_scatter := fun r s i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_store_scatter r s i j hi' hj').mono_append _
                    · cases e2
                  · cases e
                hb_scatter_pubReady := fun r i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_scatter_pubReady r i j hi' hj').mono_append _
                    · simp [consPubReadyEmit, consWaitPeerEmit] at e2
                  · cases e
                hb_scatter_waitPeer := fun r i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨hjLen, ej⟩
                    · exact (hInv.hb_scatter_waitPeer r i j hi' hj').mono_append _
                    · have hrEq : r = r0 := tsCons_inj (congrArg Occurrence.owner ej)
                      subst hrEq; subst hjLen
                      obtain ⟨iP, hiP⟩ := hInv.has_consPubReady (otherRank r) hPeerPub
                      have hiPLt : iP < c.history.length := hist_lt_of_getElem? hiP
                      have h2 : TSHB (c.history ++ [.issued (tsCons r) (consWaitPeerEmit .sys r)])
                          iP c.history.length := by
                        refine .rf (c := .word (symmReadyAddr r (otherRank r))) (s := .sys) (s' := .sys)
                          (o := .release) (o' := .acquire)
                          (getElem?_append_old hiP) (getElem?_append_last _ _)
                          rfl rfl (by simp [consPubReadyEmit, Event.releaseOf?, AccessKind.writes, otherRank_invol])
                          (by simp [consWaitPeerEmit, Event.acquireOf?])
                          rfl rfl trivial trivial ⟨hiPLt, ?_, by simp [Counter.IsBarrier]⟩
                        intro k occ hki hkj hocc
                        rw [List.getElem?_append_left hkj] at hocc
                        intro ak m' hacc hw'
                        obtain ⟨_, rfl⟩ := occKind_writes_symmReady (hInv.hist_kind k occ hocc) hacc hw'
                        have hEq := hInv.uniq_consPubReady (otherRank r) iP k hiP hocc
                        omega
                      exact .trans ((hInv.hb_scatter_pubReady (otherRank r) i iP hi' hiP).mono_append _) h2
                  · cases e
                hb_scatter_final := fun src dst i j hi hj => by
                  rcases getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, e⟩
                  · rcases getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, e2⟩
                    · exact (hInv.hb_scatter_final src dst i j hi' hj').mono_append _
                    · cases e2
                  · cases e }
      · rw [hInv.pc_other a (fun r s h => hp ⟨r, s, h⟩) (fun r h => hc ⟨r, h⟩)] at hat
        cases hat
  | deliver hOut =>
    rw [hInv.pending_nil] at hOut
    exact (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _) hOut.symm).elim

/-- Every finite reachable prefix of `tsLaunch .sys true reach w vals` from `ClearedTSFlags s₀`
satisfies `TSInvAt`. -/
theorem run_inv {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    (hClr : ClearedTSFlags s₀) {sched : Schedule} {f : Config PC}
    (hRun : Run (tsLaunch .sys Bool.true reach w vals)
      ((tsLaunch .sys Bool.true reach w vals).initial s₀) sched f) :
    ∃ ph, TSInvAt vals s₀ ph f := by
  suffices h : ∀ {c₁ c₂ : Config PC} {cs : Schedule},
      Run (tsLaunch .sys Bool.true reach w vals) c₁ cs c₂ →
      (∃ ph₁, TSInvAt vals s₀ ph₁ c₁) → ∃ ph₂, TSInvAt vals s₀ ph₂ c₂ from
    h hRun ⟨initPhase, init_inv hClr⟩
  intro c₁ c₂ cs r
  induction r with
  | nil => exact id
  | cons st _ ih =>
    intro ⟨ph₁, hInv₁⟩
    exact ih (inv_step hInv₁ st)

#axiomsClean inv_step
#axiomsClean run_inv

end
end VeriTile.Bench.TileScale.MoeReduceRS.Proof
