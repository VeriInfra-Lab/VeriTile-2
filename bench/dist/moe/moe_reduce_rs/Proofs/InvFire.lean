import bench.dist.moe.moe_reduce_rs.Proofs.InvStep
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Fire-Step Preservation, `inv_step`, and `run_inv` (`#187`)

Completes `inv_step` and `run_inv` for the repaired 14-actor D4 full-mesh launch
`launch Bool.true reach w vals` starting from any `ClearedD4Flags s₀`.

Every synchronization hop (`prodRmw → prodRmw`, `prodSet → consWait`,
`gridSig → redWaitGrid`, `k11RelSet → k11AcqWait`) builds a `D4HB.rf` edge via
CUDA atomic `ReadsFrom` + `Scope.covers`, with zero counting edges, zero
`DirectHB` case-splits, and zero `PendingFence` destructuring.
-/
namespace VeriTile.Bench.MoeReduceRS.Distributed

open VeriTile.Triton VeriTile.Dist

private theorem expectedCnt_p2_left (p1 : ProdPhase) (h : p1.isPostRmw = false) :
    expectedCnt .p2_loserFin p1 = 1 := by
  cases p1 <;> simp [expectedCnt, ProdPhase.isPostRmw] at h ⊢

private theorem expectedCnt_p2_right (p0 : ProdPhase) (h : p0.isPostRmw = false) :
    expectedCnt p0 .p2_loserFin = 1 := by
  cases p0 <;> simp [expectedCnt, ProdPhase.isPostRmw] at h ⊢

private theorem expectedCnt_p4_left (p1 : ProdPhase) (h1 : p1.isPostRmw = true) (h2 : p1 ≠ .p7_winDone) :
    expectedCnt .p4_winSet p1 = 2 := by
  cases p1 <;> simp [expectedCnt, ProdPhase.isPostRmw] at h1 h2 ⊢

private theorem expectedCnt_p4_right (p0 : ProdPhase) (h1 : p0.isPostRmw = true) (h2 : p0 ≠ .p7_winDone) :
    expectedCnt p0 .p4_winSet = 2 := by
  cases p0 <;> simp [expectedCnt, ProdPhase.isPostRmw] at h1 h2 ⊢

private theorem expectedCnt_p1_left_zero (p1 : ProdPhase) (h : p1.isPostRmw = false) :
    expectedCnt .p1_rmw p1 = 0 := by
  cases p1 <;> simp [expectedCnt, ProdPhase.isPostRmw] at h ⊢

private theorem expectedCnt_p1_right_zero (p0 : ProdPhase) (h : p0.isPostRmw = false) :
    expectedCnt p0 .p1_rmw = 0 := by
  cases p0 <;> simp [expectedCnt, ProdPhase.isPostRmw] at h ⊢

private theorem expectedCnt_p1_left_one (p1 : ProdPhase) (h1 : p1.isPostRmw = true) (h2 : p1 ≠ .p7_winDone) :
    expectedCnt .p1_rmw p1 = 1 := by
  cases p1 <;> simp [expectedCnt, ProdPhase.isPostRmw] at h1 h2 ⊢

private theorem expectedCnt_p1_right_one (p0 : ProdPhase) (h1 : p0.isPostRmw = true) (h2 : p0 ≠ .p7_winDone) :
    expectedCnt p0 .p1_rmw = 1 := by
  cases p0 <;> simp [expectedCnt, ProdPhase.isPostRmw] at h1 h2 ⊢

private theorem fin2_cases (x : Fin 2) : x = 0 ∨ x = 1 := by
  fin_cases x <;> simp

/-! ## Small helpers for `Step.fire` transitions -/

private theorem not_done_of_p1 {vals s₀ ph c r g s} (hInv : InvAt vals s₀ ph c)
    (hp : ph.stP r g s = .p1_rmw) :
    ph.stP r g 0 ≠ .p7_winDone ∧ ph.stP r g 1 ≠ .p7_winDone := by
  have hnotWin : ∀ s', (ph.stP r g s').isWinner = false := by
    intro s'
    cases hw : (ph.stP r g s').isWinner with
    | false => rfl
    | true =>
      by_cases hss : s' = s
      · subst hss; rw [hp] at hw; cases hw
      · have hl := hInv.prod_win_other_loser r g s' hw
        rw [otherFin_of_ne (Ne.symm hss), hp] at hl; cases hl
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have := hnotWin 0; rw [h] at this; cases this
  · have := hnotWin 1; rw [h] at this; cases this

private theorem other_isLoser_of_p1_postRmw {vals s₀ ph c r g s} (hInv : InvAt vals s₀ ph c)
    (hp : ph.stP r g s = .p1_rmw) (hoth : (ph.stP r g (otherFin s)).isPostRmw = true) :
    (ph.stP r g (otherFin s)).isLoser = true := by
  cases h : ph.stP r g (otherFin s)
  · rw [h] at hoth; cases hoth
  · rw [h] at hoth; cases hoth
  · rfl
  · rfl
  all_goals
    have hw : (ph.stP r g (otherFin s)).isWinner = true := by rw [h]; rfl
    have hl := hInv.prod_win_other_loser r g (otherFin s) hw
    rw [otherFin_otherFin, hp] at hl; cases hl

private theorem p1_not_other_postSet {vals s₀ ph c r g s} (hInv : InvAt vals s₀ ph c)
    (hp : ph.stP r g s = .p1_rmw) :
    (ph.stP r g 0).isPostSet = false ∧ (ph.stP r g 1).isPostSet = false := by
  have hnotWin : ∀ s', (ph.stP r g s').isWinner = false := by
    intro s'
    cases hw : (ph.stP r g s').isWinner with
    | false => rfl
    | true =>
      by_cases hss : s' = s
      · subst hss; rw [hp] at hw; cases hw
      · have hl := hInv.prod_win_other_loser r g s' hw
        rw [otherFin_of_ne (Ne.symm hss), hp] at hl; cases hl
  refine ⟨?_, ?_⟩
  · cases h : (ph.stP r g 0).isPostSet with
    | false => rfl
    | true => have := postSet_implies_winner h; rw [hnotWin 0] at this; cases this
  · cases h : (ph.stP r g 1).isPostSet with
    | false => rfl
    | true => have := postSet_implies_winner h; rw [hnotWin 1] at this; cases this

/-! ## Fire transition 1a: producer RMW loser (`p1_rmw → p2_loserFin`) -/

private theorem fire_prodRmw_loser {w : CellWrites} {vals s₀ ph c} {r g s : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hp : ph.stP r g s = .p1_rmw)
    (hOth : (ph.stP r g (otherFin s)).isPostRmw = false) :
    let mem' := w.put c.mem (cntAddr r g) (.of .nat 1)
    let occ : Occurrence := .issued (prod r g s) (prodRmwEmit Bool.true r g s)
    InvAt vals s₀ (ph.updP r g s .p2_loserFin)
      ⟨⟨mem', c.history ++ [occ], []⟩,
        Function.update c.pc (prod r g s) (ProdPhase.p2_loserFin.cursor r g s)⟩ := by
  intro mem' occ
  have hNeOcc : ∀ i (y : Occurrence), (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y :=
    fun i y h hne => by
      rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact h1
      · exact (hne rfl).elim
  have hNoDone := not_done_of_p1 hInv hp
  have hNoSet := p1_not_other_postSet hInv hp
  have hStoreEq : ∀ r' g' s', ((ph.updP r g s .p2_loserFin).stP r' g' s').isPostStore = (ph.stP r' g' s').isPostStore := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostStore]
    · rfl
  have hWinEq : ∀ r' g' s', ((ph.updP r g s .p2_loserFin).stP r' g' s').isWinner = (ph.stP r' g' s').isWinner := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isWinner]
    · rfl
  have hSetEq : ∀ r' g' s', ((ph.updP r g s .p2_loserFin).stP r' g' s').isPostSet = (ph.stP r' g' s').isPostSet := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostSet]
    · rfl
  have hDoneEq : ∀ r' g' s', ((ph.updP r g s .p2_loserFin).stP r' g' s' == .p7_winDone) = (ph.stP r' g' s' == .p7_winDone) := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp]
    · rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' →
      (r' = r ∧ g' = g ∧ s' = s ∧ i = c.history.length) ∨ atRmw c.history i r' g' s' := by
    intro i r' g' s' h
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨rfl, heq⟩
    · exact Or.inr h1
    · have ha := Option.some.inj (congrArg Occurrence.program? heq)
      obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
      exact Or.inl ⟨rfl, rfl, rfl, rfl⟩
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ, prodSetEmit, prodRmwEmit] at e)
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by
      exact prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)).symm)
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by
      exact prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)).symm)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  refine
    { pending_nil := rfl
      pc_prod := fun r' g' s' => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq; simp [PhaseState.updP, Function.update_self]
        · have hne : prod r' g' s' ≠ prod r g s := fun h => heq (prod_inj h)
          simp [PhaseState.updP, heq, Function.update_of_ne hne, hInv.pc_prod]
      pc_cons := fun r' g' => by
        simp [PhaseState.updP, Function.update_of_ne (prod_ne_cons r g s r' g').symm, hInv.pc_cons]
      pc_red := fun r' => by
        simp [PhaseState.updP, Function.update_of_ne (prod_ne_red r g s r').symm, hInv.pc_red]
      pc_other := fun a hPa hCa hRa => by
        simp [Function.update_of_ne (hPa r g s), hInv.pc_other a hPa hCa hRa]
      prod_win_other_loser := fun r' g' s' hw => by
        rw [hWinEq] at hw
        have hl := hInv.prod_win_other_loser r' g' s' hw
        simp only [PhaseState.updP]; split; rfl; exact hl
      prod_not_both_loser := fun r' g' ⟨h0, h1⟩ => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq
          fin_cases s
          · simp only [PhaseState.updP] at h1
            have h1' : (ph.stP r' g' 1).isLoser = true := by simpa using h1
            have h1rmw := loser_implies_postRmw h1'
            change (ph.stP r' g' 1).isPostRmw = false at hOth; rw [hOth] at h1rmw; cases h1rmw
          · simp only [PhaseState.updP] at h0
            have h0' : (ph.stP r' g' 0).isLoser = true := by simpa using h0
            have h0rmw := loser_implies_postRmw h0'
            change (ph.stP r' g' 0).isPostRmw = false at hOth; rw [hOth] at h0rmw; cases h0rmw
        · have e0 : (ph.updP r g s .p2_loserFin).stP r' g' 0 = ph.stP r' g' 0 := by
            simp only [PhaseState.updP]; split; rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim; rfl
          have e1 : (ph.updP r g s .p2_loserFin).stP r' g' 1 = ph.stP r' g' 1 := by
            simp only [PhaseState.updP]; split; rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim; rfl
          rw [e0] at h0; rw [e1] at h1
          exact hInv.prod_not_both_loser r' g' ⟨h0, h1⟩
      cons_wait_requires_set := fun r' g' hw => by
        rcases hInv.cons_wait_requires_set r' g' hw with h0 | h1
        · exact Or.inl (by rw [hSetEq]; exact h0)
        · exact Or.inr (by rw [hSetEq]; exact h1)
      red_grid0_requires_sig := hInv.red_grid0_requires_sig
      red_grid1_requires_sig := hInv.red_grid1_requires_sig
      red_k11Acq_requires_peerRel := hInv.red_k11Acq_requires_peerRel
      mem_cnt := fun r' g' => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq
          rw [w.read_same]
          rcases fin2_cases s with rfl | rfl
          · have h1f : (ph.stP r' g' 1).isPostRmw = false := hOth
            have h10 : (1 : Fin 2) ≠ 0 := by decide
            simp only [PhaseState.updP, and_self, ↓reduceIte, h10, and_false]
            rw [expectedCnt_p2_left _ h1f]
          · have h0f : (ph.stP r' g' 0).isPostRmw = false := hOth
            have h01 : (0 : Fin 2) ≠ 1 := by decide
            simp only [PhaseState.updP, and_self, ↓reduceIte, h01, and_false]
            rw [expectedCnt_p2_right _ h0f]
        · have hne : cntAddr r' g' ≠ cntAddr r g := fun h => heq (cntAddr_inj h)
          rw [w.read_other _ _ _ _ hne]
          have e0 : (ph.updP r g s .p2_loserFin).stP r' g' 0 = ph.stP r' g' 0 := by
            simp only [PhaseState.updP]; split; rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim; rfl
          have e1 : (ph.updP r g s .p2_loserFin).stP r' g' 1 = ph.stP r' g' 1 := by
            simp only [PhaseState.updP]; split; rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim; rfl
          rw [e0, e1]; exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_flagAddr _ _ _ _).symm]
        simp only [hSetEq]; exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [w.read_other _ _ _ _ (gemmAddr_ne_cntAddr _ _ _ _ _ _)]
        rw [hStoreEq] at hst; exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hc => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_symmAddr _ _ _ _ _).symm]
        exact hInv.mem_symm r' g' col hc
      mem_gridFlag := fun r' g' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_gridFlagAddr _ _ _ _).symm]
        exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_k11Addr _ _ _ _).symm]
        exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_k11Addr _ _ _ _).symm]
        exact hInv.mem_k11_off r'
      mem_out := fun r' col hr => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_outAddr _ _ _ _).symm]
        exact hInv.mem_out r' col hr
      mem_frame := fun p hnd => by
        have hne : p ≠ cntAddr r g := fun e => hnd (e ▸ isD4_cnt r g)
        rw [w.read_other _ _ _ _ hne]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun r' g' s' => ⟨fun h => by rw [hStoreEq]; exact h,
              fun h => by simp only [PhaseState.updP]; split; rfl; exact h,
              fun h => by rw [hSetEq]; exact h,
              fun h => by have := hDoneEq r' g' s'; simpa [beq_iff_eq, h] using this⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun _ => ⟨id, id, id, id, id⟩)
        · exact .prodRmw r g s (by simp [PhaseState.updP, ProdPhase.isPostRmw])
      hb_store_rmw := fun r' g' s' hrmw => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          refine ⟨c.history.length, getElem?_at_len c.history occ, fun i hi => ?_⟩
          have hiOld := hOldStore i r' g' s' hi
          have hiLt : i < c.history.length := (List.getElem?_eq_some_iff.mp hiOld).1
          exact .po (a := prod r' g' s') hiLt (getElem?_at_append_left_of_some hiOld)
            (getElem?_at_len c.history occ) rfl rfl
        · simp only [PhaseState.updP, heq, ↓reduceIte] at hrmw
          obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun i hi => (hall i (hOldStore i r' g' s' hi)).mono_append _⟩
      hb_rmw_win := fun r' g' s' hwin => by
        rw [hWinEq] at hwin
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
        refine ⟨j, getElem?_at_append_left_of_some hj, fun i hi => ?_,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
        rcases hOldRmw i r' g' (otherFin s') hi with ⟨rfl, rfl, hs', _⟩ | hiOld
        · have hl := hInv.prod_win_other_loser r' g' s' hwin
          rw [hs', hp] at hl; cases hl
        · exact (h1 i hiOld).mono_append _
      hb_win_set := fun r' g' s' hset => by
        rw [hSetEq] at hset
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        refine ⟨j, getElem?_at_append_left_of_some hj, fun s'' i hi => ?_,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
        rcases hOldRmw i r' g' s'' hi with ⟨rfl, rfl, _, _⟩ | hiOld
        · fin_cases s'
          · have h0 : (ph.stP r' g' 0).isPostSet = true := hset; rw [hNoSet.1] at h0; cases h0
          · have h1' : (ph.stP r' g' 1).isPostSet = true := hset; rw [hNoSet.2] at h1'; cases h1'
        · exact (h1 s'' i hiOld).mono_append _
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj => by
        have hjOld := hOldReset j r' g' s1 hj
        rcases hOldRmw i r' g' s2 hi with ⟨rfl, rfl, _, _⟩ | hiOld
        · have hdone := occ_atReset_implies_done hInv hjOld
          fin_cases s1
          · exact (hNoDone.1 hdone).elim
          · exact (hNoDone.2 hdone).elim
        · exact (hInv.hb_rmw_reset r' g' s1 s2 i j hiOld hjOld).mono_append _
      hb_set_consWait := fun r' g' hc => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hc
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (hall s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_store_scatter := fun r' g' s'' i j hi hj =>
        (hInv.hb_store_scatter r' g' s'' i j (hOldStore i r' g' s'' hi) (hOldScatter j r' g' hj)).mono_append _
      hb_scatter_gridSig := fun r' g' hc => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hc
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun g' i hi => (hall g' i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj =>
        (hInv.hb_scatter_redSum src r' i j (hOldScatter i src r' hi) (hOldRedSum j r' hj)).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 => by
        rcases hOldRmw i1 r' g' s' h1 with ⟨rfl, rfl, rfl, rfl⟩ | h1Old
        · rcases hOldRmw i2 r' g' s' h2 with ⟨_, _, _, rfl⟩ | h2Old
          · rfl
          · have hrmw := occ_atRmw_implies_postRmw hInv h2Old; rw [hp] at hrmw; cases hrmw
        · rcases hOldRmw i2 r' g' s' h2 with ⟨rfl, rfl, rfl, _⟩ | h2Old
          · have hrmw := occ_atRmw_implies_postRmw hInv h1Old; rw [hp] at hrmw; cases hrmw
          · exact hInv.uniq_rmw r' g' s' i1 i2 h1Old h2Old
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

/-! ## Fire transition 1b: producer RMW winner (`p1_rmw → p4_winSet`, Hop 1 `D4HB.rf`) -/

private theorem fire_prodRmw_winner {w : CellWrites} {vals s₀ ph c} {r g s : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hp : ph.stP r g s = .p1_rmw)
    (hOth : (ph.stP r g (otherFin s)).isPostRmw = true) :
    let mem' := w.put c.mem (cntAddr r g) (.of .nat 2)
    let occ : Occurrence := .issued (prod r g s) (prodRmwEmit Bool.true r g s)
    InvAt vals s₀ (ph.updP r g s .p4_winSet)
      ⟨⟨mem', c.history ++ [occ], []⟩,
        Function.update c.pc (prod r g s) (ProdPhase.p4_winSet.cursor r g s)⟩ := by
  intro mem' occ
  have hNeOcc : ∀ i (y : Occurrence), (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y :=
    fun i y h hne => by
      rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact h1
      · exact (hne rfl).elim
  have hNoDone := not_done_of_p1 hInv hp
  have hNoSet := p1_not_other_postSet hInv hp
  have hOthLoser := other_isLoser_of_p1_postRmw hInv hp hOth
  have hStoreEq : ∀ r' g' s', ((ph.updP r g s .p4_winSet).stP r' g' s').isPostStore = (ph.stP r' g' s').isPostStore := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostStore]
    · rfl
  have hLoserEq : ∀ r' g' s', ((ph.updP r g s .p4_winSet).stP r' g' s').isLoser = (ph.stP r' g' s').isLoser := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isLoser]
    · rfl
  have hSetEq : ∀ r' g' s', ((ph.updP r g s .p4_winSet).stP r' g' s').isPostSet = (ph.stP r' g' s').isPostSet := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostSet]
    · rfl
  have hDoneEq : ∀ r' g' s', ((ph.updP r g s .p4_winSet).stP r' g' s' == .p7_winDone) = (ph.stP r' g' s' == .p7_winDone) := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp]
    · rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' →
      (r' = r ∧ g' = g ∧ s' = s ∧ i = c.history.length) ∨ atRmw c.history i r' g' s' := by
    intro i r' g' s' h
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨rfl, heq⟩
    · exact Or.inr h1
    · have ha := Option.some.inj (congrArg Occurrence.program? heq)
      obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
      exact Or.inl ⟨rfl, rfl, rfl, rfl⟩
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ, prodSetEmit, prodRmwEmit] at e)
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by
      exact prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)).symm)
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by
      exact prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)).symm)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  refine
    { pending_nil := rfl
      pc_prod := fun r' g' s' => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq; simp [PhaseState.updP, Function.update_self]
        · have hne : prod r' g' s' ≠ prod r g s := fun h => heq (prod_inj h)
          simp [PhaseState.updP, heq, Function.update_of_ne hne, hInv.pc_prod]
      pc_cons := fun r' g' => by
        simp [PhaseState.updP, Function.update_of_ne (prod_ne_cons r g s r' g').symm, hInv.pc_cons]
      pc_red := fun r' => by
        simp [PhaseState.updP, Function.update_of_ne (prod_ne_red r g s r').symm, hInv.pc_red]
      pc_other := fun a hPa hCa hRa => by
        simp [Function.update_of_ne (hPa r g s), hInv.pc_other a hPa hCa hRa]
      prod_win_other_loser := fun r' g' s' hw => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          rw [hLoserEq]; exact hOthLoser
        · simp only [PhaseState.updP, heq, ↓reduceIte] at hw
          rw [hLoserEq]; exact hInv.prod_win_other_loser r' g' s' hw
      prod_not_both_loser := fun r' g' ⟨h0, h1⟩ => by
        rw [hLoserEq] at h0 h1; exact hInv.prod_not_both_loser r' g' ⟨h0, h1⟩
      cons_wait_requires_set := fun r' g' hw => by
        rcases hInv.cons_wait_requires_set r' g' hw with h0 | h1
        · exact Or.inl (by rw [hSetEq]; exact h0)
        · exact Or.inr (by rw [hSetEq]; exact h1)
      red_grid0_requires_sig := hInv.red_grid0_requires_sig
      red_grid1_requires_sig := hInv.red_grid1_requires_sig
      red_k11Acq_requires_peerRel := hInv.red_k11Acq_requires_peerRel
      mem_cnt := fun r' g' => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq
          rw [w.read_same]
          rcases fin2_cases s with rfl | rfl
          · have h1t : (ph.stP r' g' 1).isPostRmw = true := hOth
            have h10 : (1 : Fin 2) ≠ 0 := by decide
            simp only [PhaseState.updP, and_self, ↓reduceIte, h10, and_false]
            rw [expectedCnt_p4_left _ h1t hNoDone.2]
          · have h0t : (ph.stP r' g' 0).isPostRmw = true := hOth
            have h01 : (0 : Fin 2) ≠ 1 := by decide
            simp only [PhaseState.updP, and_self, ↓reduceIte, h01, and_false]
            rw [expectedCnt_p4_right _ h0t hNoDone.1]
        · have hne : cntAddr r' g' ≠ cntAddr r g := fun h => heq (cntAddr_inj h)
          rw [w.read_other _ _ _ _ hne]
          have e0 : (ph.updP r g s .p4_winSet).stP r' g' 0 = ph.stP r' g' 0 := by
            simp only [PhaseState.updP]; split; rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim; rfl
          have e1 : (ph.updP r g s .p4_winSet).stP r' g' 1 = ph.stP r' g' 1 := by
            simp only [PhaseState.updP]; split; rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim; rfl
          rw [e0, e1]; exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_flagAddr _ _ _ _).symm]
        simp only [hSetEq]; exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [w.read_other _ _ _ _ (gemmAddr_ne_cntAddr _ _ _ _ _ _)]
        rw [hStoreEq] at hst; exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hc => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_symmAddr _ _ _ _ _).symm]
        exact hInv.mem_symm r' g' col hc
      mem_gridFlag := fun r' g' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_gridFlagAddr _ _ _ _).symm]
        exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_k11Addr _ _ _ _).symm]
        exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_k11Addr _ _ _ _).symm]
        exact hInv.mem_k11_off r'
      mem_out := fun r' col hr => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_outAddr _ _ _ _).symm]
        exact hInv.mem_out r' col hr
      mem_frame := fun p hnd => by
        have hne : p ≠ cntAddr r g := fun e => hnd (e ▸ isD4_cnt r g)
        rw [w.read_other _ _ _ _ hne]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun r' g' s' => ⟨fun h => by rw [hStoreEq]; exact h,
              fun h => by simp only [PhaseState.updP]; split; rfl; exact h,
              fun h => by rw [hSetEq]; exact h,
              fun h => by have := hDoneEq r' g' s'; simpa [beq_iff_eq, h] using this⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun _ => ⟨id, id, id, id, id⟩)
        · exact .prodRmw r g s (by simp [PhaseState.updP, ProdPhase.isPostRmw])
      hb_store_rmw := fun r' g' s' hrmw => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          refine ⟨c.history.length, getElem?_at_len c.history occ, fun i hi => ?_⟩
          have hiOld := hOldStore i r' g' s' hi
          have hiLt : i < c.history.length := (List.getElem?_eq_some_iff.mp hiOld).1
          exact .po (a := prod r' g' s') hiLt (getElem?_at_append_left_of_some hiOld)
            (getElem?_at_len c.history occ) rfl rfl
        · simp only [PhaseState.updP, heq, ↓reduceIte] at hrmw
          obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun i hi => (hall i (hOldStore i r' g' s' hi)).mono_append _⟩
      hb_rmw_win := fun r' g' s' hwin => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          obtain ⟨k, hk, hStK⟩ := hInv.hb_store_rmw r' g' (otherFin s') hOth
          have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
          have hRf : D4HB (c.history ++ [occ]) k c.history.length := by
            refine .rf
              (rel := (prod r' g' (otherFin s'), (prodRmwEmit Bool.true r' g' (otherFin s')).event))
              (acq := (prod r' g' s', (prodRmwEmit Bool.true r' g' s').event))
              (c := .word (cntAddr r' g')) (s := .gpu) (s' := .gpu) (o := .acqRel) (o' := .acqRel)
              (getElem?_at_append_left_of_some hk) (getElem?_at_len c.history occ)
              rfl rfl rfl rfl
              rfl rfl (by simp [Scope.covers, prod, prodCta, Agent.rankOf])
              (by simp [Scope.covers, prod, prodCta, Agent.rankOf]) ⟨hkLt, ?_, by simp [Counter.IsBarrier]⟩
            intro m z hkm hml hz
            rw [List.getElem?_append_left hml] at hz
            exact extendsRelease_cnt (hInv.hist_kind m z hz) r' g' hNoDone
          refine ⟨c.history.length, getElem?_at_len c.history occ, fun i hi => ?_, fun s'' i hi => ?_⟩
          · rcases hOldRmw i r' g' (otherFin s') hi with ⟨_, _, hss, _⟩ | hiOld
            · exact (otherFin_ne s' hss).elim
            · have hik := hInv.uniq_rmw r' g' (otherFin s') i k hiOld hk
              subst hik; exact hRf
          · have hiOld := hOldStore i r' g' s'' hi
            by_cases hss : s'' = s'
            · subst hss
              have hiLt : i < c.history.length := (List.getElem?_eq_some_iff.mp hiOld).1
              exact .po (a := prod r' g' s'') hiLt (getElem?_at_append_left_of_some hiOld)
                (getElem?_at_len c.history occ) rfl rfl
            · have hoth : s'' = otherFin s' := (otherFin_of_ne hss).symm
              subst hoth
              exact .trans ((hStK i hiOld).mono_append _) hRf
        · simp only [PhaseState.updP, heq, ↓reduceIte] at hwin
          obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
          refine ⟨j, getElem?_at_append_left_of_some hj, fun i hi => ?_,
            fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
          rcases hOldRmw i r' g' (otherFin s') hi with ⟨rfl, rfl, hs', _⟩ | hiOld
          · have hl := hInv.prod_win_other_loser r' g' s' hwin
            rw [hs', hp] at hl; cases hl
          · exact (h1 i hiOld).mono_append _
      hb_win_set := fun r' g' s' hset => by
        rw [hSetEq] at hset
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        refine ⟨j, getElem?_at_append_left_of_some hj, fun s'' i hi => ?_,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
        rcases hOldRmw i r' g' s'' hi with ⟨rfl, rfl, _, _⟩ | hiOld
        · fin_cases s'
          · have h0 : (ph.stP r' g' 0).isPostSet = true := hset; rw [hNoSet.1] at h0; cases h0
          · have h1' : (ph.stP r' g' 1).isPostSet = true := hset; rw [hNoSet.2] at h1'; cases h1'
        · exact (h1 s'' i hiOld).mono_append _
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj => by
        have hjOld := hOldReset j r' g' s1 hj
        rcases hOldRmw i r' g' s2 hi with ⟨rfl, rfl, _, _⟩ | hiOld
        · have hdone := occ_atReset_implies_done hInv hjOld
          fin_cases s1
          · exact (hNoDone.1 hdone).elim
          · exact (hNoDone.2 hdone).elim
        · exact (hInv.hb_rmw_reset r' g' s1 s2 i j hiOld hjOld).mono_append _
      hb_set_consWait := fun r' g' hc => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hc
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (hall s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_store_scatter := fun r' g' s'' i j hi hj =>
        (hInv.hb_store_scatter r' g' s'' i j (hOldStore i r' g' s'' hi) (hOldScatter j r' g' hj)).mono_append _
      hb_scatter_gridSig := fun r' g' hc => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hc
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun g' i hi => (hall g' i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj =>
        (hInv.hb_scatter_redSum src r' i j (hOldScatter i src r' hi) (hOldRedSum j r' hj)).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 => by
        rcases hOldRmw i1 r' g' s' h1 with ⟨rfl, rfl, rfl, rfl⟩ | h1Old
        · rcases hOldRmw i2 r' g' s' h2 with ⟨_, _, _, rfl⟩ | h2Old
          · rfl
          · have hrmw := occ_atRmw_implies_postRmw hInv h2Old; rw [hp] at hrmw; cases hrmw
        · rcases hOldRmw i2 r' g' s' h2 with ⟨rfl, rfl, rfl, _⟩ | h2Old
          · have hrmw := occ_atRmw_implies_postRmw hInv h1Old; rw [hp] at hrmw; cases hrmw
          · exact hInv.uniq_rmw r' g' s' i1 i2 h1Old h2Old
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

/-! ## Fire transition 2: producer flag SET (`p5_winWaitSet → p6_winReset`) -/

private theorem fire_prodSet {w : CellWrites} {vals s₀ ph c} {r g s : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hp : ph.stP r g s = .p5_winWaitSet) :
    let mem' := w.put c.mem (flagAddr r g) (.of .nat 1)
    let occ : Occurrence := .issued (prod r g s) (prodSetEmit r g s)
    InvAt vals s₀ (ph.updP r g s .p6_winReset)
      ⟨⟨mem', c.history ++ [occ], []⟩,
        Function.update c.pc (prod r g s) (ProdPhase.p6_winReset.cursor r g s)⟩ := by
  intro mem' occ
  have hWin : (ph.stP r g s).isWinner = true := by simp [hp, ProdPhase.isWinner]
  have hOthLoser := hInv.prod_win_other_loser r g s hWin
  have hOthNotSet : (ph.stP r g (otherFin s)).isPostSet = false := by
    cases h : ph.stP r g (otherFin s) <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostSet] at hOthLoser ⊢
  have hNeOcc : ∀ i (y : Occurrence), (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y :=
    fun i y h hne => by
      rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact h1
      · exact (hne rfl).elim
  have hStoreEq : ∀ r' g' s', ((ph.updP r g s .p6_winReset).stP r' g' s').isPostStore = (ph.stP r' g' s').isPostStore := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostStore]
    · rfl
  have hRmwEq : ∀ r' g' s', ((ph.updP r g s .p6_winReset).stP r' g' s').isPostRmw = (ph.stP r' g' s').isPostRmw := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostRmw]
    · rfl
  have hLoserEq : ∀ r' g' s', ((ph.updP r g s .p6_winReset).stP r' g' s').isLoser = (ph.stP r' g' s').isLoser := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isLoser]
    · rfl
  have hWinEq : ∀ r' g' s', ((ph.updP r g s .p6_winReset).stP r' g' s').isWinner = (ph.stP r' g' s').isWinner := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isWinner]
    · rfl
  have hDoneEq : ∀ r' g' s', ((ph.updP r g s .p6_winReset).stP r' g' s' == .p7_winDone) = (ph.stP r' g' s' == .p7_winDone) := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp]
    · rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ, prodRmwEmit, prodSetEmit] at e)
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' →
      (r' = r ∧ g' = g ∧ s' = s ∧ i = c.history.length) ∨ atSet c.history i r' g' s' := by
    intro i r' g' s' h
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨rfl, heq⟩
    · exact Or.inr h1
    · have ha := Option.some.inj (congrArg Occurrence.program? heq)
      obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
      exact Or.inl ⟨rfl, rfl, rfl, rfl⟩
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by
      exact prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)).symm)
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by
      exact prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)).symm)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  refine
    { pending_nil := rfl
      pc_prod := fun r' g' s' => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq; simp [PhaseState.updP, Function.update_self]
        · have hne : prod r' g' s' ≠ prod r g s := fun h => heq (prod_inj h)
          simp [PhaseState.updP, heq, Function.update_of_ne hne, hInv.pc_prod]
      pc_cons := fun r' g' => by
        simp [PhaseState.updP, Function.update_of_ne (prod_ne_cons r g s r' g').symm, hInv.pc_cons]
      pc_red := fun r' => by
        simp [PhaseState.updP, Function.update_of_ne (prod_ne_red r g s r').symm, hInv.pc_red]
      pc_other := fun a hPa hCa hRa => by
        simp [Function.update_of_ne (hPa r g s), hInv.pc_other a hPa hCa hRa]
      prod_win_other_loser := fun r' g' s' hw => by
        rw [hWinEq] at hw; rw [hLoserEq]; exact hInv.prod_win_other_loser r' g' s' hw
      prod_not_both_loser := fun r' g' ⟨h0, h1⟩ => by
        rw [hLoserEq] at h0 h1; exact hInv.prod_not_both_loser r' g' ⟨h0, h1⟩
      cons_wait_requires_set := fun r' g' hw => by
        rcases hInv.cons_wait_requires_set r' g' hw with h0 | h1
        · exact Or.inl (by simp only [PhaseState.updP]; split; rfl; exact h0)
        · exact Or.inr (by simp only [PhaseState.updP]; split; rfl; exact h1)
      red_grid0_requires_sig := hInv.red_grid0_requires_sig
      red_grid1_requires_sig := hInv.red_grid1_requires_sig
      red_k11Acq_requires_peerRel := hInv.red_k11Acq_requires_peerRel
      mem_cnt := fun r' g' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_flagAddr _ _ _ _)]
        simp only [expectedCnt, hDoneEq, hRmwEq]; exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq
          rw [w.read_same]
          fin_cases s <;> simp [PhaseState.updP, ProdPhase.isPostSet]
        · have hne : flagAddr r' g' ≠ flagAddr r g := fun h => heq (flagAddr_inj h)
          rw [w.read_other _ _ _ _ hne]
          have e0 : (ph.updP r g s .p6_winReset).stP r' g' 0 = ph.stP r' g' 0 := by
            simp only [PhaseState.updP]; split; rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim; rfl
          have e1 : (ph.updP r g s .p6_winReset).stP r' g' 1 = ph.stP r' g' 1 := by
            simp only [PhaseState.updP]; split; rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim; rfl
          rw [e0, e1]; exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [w.read_other _ _ _ _ (gemmAddr_ne_flagAddr _ _ _ _ _ _)]
        rw [hStoreEq] at hst; exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hc => by
        rw [w.read_other _ _ _ _ (flagAddr_ne_symmAddr _ _ _ _ _).symm]
        exact hInv.mem_symm r' g' col hc
      mem_gridFlag := fun r' g' => by
        rw [w.read_other _ _ _ _ (flagAddr_ne_gridFlagAddr _ _ _ _).symm]
        exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        rw [w.read_other _ _ _ _ (flagAddr_ne_k11Addr _ _ _ _).symm]
        exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        rw [w.read_other _ _ _ _ (flagAddr_ne_k11Addr _ _ _ _).symm]
        exact hInv.mem_k11_off r'
      mem_out := fun r' col hr => by
        rw [w.read_other _ _ _ _ (flagAddr_ne_outAddr _ _ _ _).symm]
        exact hInv.mem_out r' col hr
      mem_frame := fun p hnd => by
        have hne : p ≠ flagAddr r g := fun e => hnd (e ▸ isD4_flag r g)
        rw [w.read_other _ _ _ _ hne]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun r' g' s' => ⟨fun h => by rw [hStoreEq]; exact h,
              fun h => by rw [hRmwEq]; exact h,
              fun h => by simp only [PhaseState.updP]; split; rfl; exact h,
              fun h => by have := hDoneEq r' g' s'; simpa [beq_iff_eq, h] using this⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun _ => ⟨id, id, id, id, id⟩)
        · exact .prodSet r g s (by simp [PhaseState.updP, ProdPhase.isPostSet])
      hb_store_rmw := fun r' g' s' hrmw => by
        rw [hRmwEq] at hrmw
        obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldStore i r' g' s' hi)).mono_append _⟩
      hb_rmw_win := fun r' g' s' hwin => by
        rw [hWinEq] at hwin
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (h1 i (hOldRmw i r' g' (otherFin s') hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_win_set := fun r' g' s' hset => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          obtain ⟨k, hk, hRmwOth, hStAll⟩ := hInv.hb_rmw_win r' g' s' hWin
          have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
          have hPoK : D4HB (c.history ++ [occ]) k c.history.length :=
            .po (a := prod r' g' s') hkLt (getElem?_at_append_left_of_some hk)
              (getElem?_at_len c.history occ) rfl rfl
          refine ⟨c.history.length, getElem?_at_len c.history occ, fun s'' i hi => ?_, fun s'' i hi => ?_⟩
          · have hiOld := hOldRmw i r' g' s'' hi
            by_cases hss : s'' = s'
            · subst hss
              have hik := hInv.uniq_rmw r' g' s'' i k hiOld hk
              subst hik; exact hPoK
            · have hoth : s'' = otherFin s' := (otherFin_of_ne hss).symm
              subst hoth
              exact .trans ((hRmwOth i hiOld).mono_append _) hPoK
          · exact .trans ((hStAll s'' i (hOldStore i r' g' s'' hi)).mono_append _) hPoK
        · simp only [PhaseState.updP, heq, ↓reduceIte] at hset
          obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun s'' i hi => (h1 s'' i (hOldRmw i r' g' s'' hi)).mono_append _,
            fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj =>
        (hInv.hb_rmw_reset r' g' s1 s2 i j (hOldRmw i r' g' s2 hi) (hOldReset j r' g' s1 hj)).mono_append _
      hb_set_consWait := fun r' g' hc => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hc
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (hall s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_store_scatter := fun r' g' s'' i j hi hj =>
        (hInv.hb_store_scatter r' g' s'' i j (hOldStore i r' g' s'' hi) (hOldScatter j r' g' hj)).mono_append _
      hb_scatter_gridSig := fun r' g' hc => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hc
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun g' i hi => (hall g' i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj =>
        (hInv.hb_scatter_redSum src r' i j (hOldScatter i src r' hi) (hOldRedSum j r' hj)).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 =>
        hInv.uniq_rmw r' g' s' i1 i2 (hOldRmw i1 r' g' s' h1) (hOldRmw i2 r' g' s' h2)
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 => by
        have hNoOldSet : ∀ s' i, atSet c.history i r g s' → False := fun s' i h => by
          have hs := occ_atSet_implies_postSet hInv h
          by_cases hss : s' = s
          · subst hss; rw [hp] at hs; cases hs
          · rw [(otherFin_of_ne hss).symm, hOthNotSet] at hs; cases hs
        rcases hOldSet i1 r' g' s1 h1 with ⟨rfl, rfl, rfl, rfl⟩ | h1Old
        · rcases hOldSet i2 r' g' s2 h2 with ⟨_, _, _, rfl⟩ | h2Old
          · rfl
          · exact (hNoOldSet s2 i2 h2Old).elim
        · rcases hOldSet i2 r' g' s2 h2 with ⟨rfl, rfl, rfl, _⟩ | h2Old
          · exact (hNoOldSet s1 i1 h1Old).elim
          · exact hInv.uniq_set r' g' s1 s2 i1 i2 h1Old h2Old
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

/-! ## Fire transition 3: consumer flag wait (`c1_waitFlag → c2_scatter`, Hop 2 `D4HB.rf`) -/

private theorem fire_consWait {vals s₀ ph c} {r g : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hc : ph.stC r g = .c1_waitFlag)
    (hFlag : (ph.stP r g 0).isPostSet = true ∨ (ph.stP r g 1).isPostSet = true) :
    let occ : Occurrence := .issued (cons r g) (consWaitEmit r g)
    InvAt vals s₀ (ph.updC r g .c2_scatter)
      ⟨⟨c.mem, c.history ++ [occ], []⟩,
        Function.update c.pc (cons r g) (ConsPhase.c2_scatter.cursor r g)⟩ := by
  intro occ
  have hNeOcc : ∀ i (y : Occurrence), (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y :=
    fun i y h hne => by
      rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact h1
      · exact (hne rfl).elim
  have hScatEq : ∀ r' g', ((ph.updC r g .c2_scatter).stC r' g').isPostScatter = (ph.stC r' g').isPostScatter := by
    intro r' g'; simp only [PhaseState.updC]; split
    · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; simp [hc, ConsPhase.isPostScatter]
    · rfl
  have hSigEq : ∀ r' g', ((ph.updC r g .c2_scatter).stC r' g').isPostSig = (ph.stC r' g').isPostSig := by
    intro r' g'; simp only [PhaseState.updC]; split
    · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; simp [hc, ConsPhase.isPostSig]
    · rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      exact prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      exact prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ, gridSigEmit, consWaitEmit] at e)
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by
      exact cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? e)).symm)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  refine
    { pending_nil := rfl
      pc_prod := fun r' g' s' => by
        simp [PhaseState.updC, Function.update_of_ne (prod_ne_cons r' g' s' r g), hInv.pc_prod]
      pc_cons := fun r' g' => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq; simp [PhaseState.updC, Function.update_self]
        · have hne : cons r' g' ≠ cons r g := fun h => heq (cons_inj h)
          simp [PhaseState.updC, heq, Function.update_of_ne hne, hInv.pc_cons]
      pc_red := fun r' => by
        simp [PhaseState.updC, Function.update_of_ne (cons_ne_red r g r').symm, hInv.pc_red]
      pc_other := fun a hPa hCa hRa => by
        simp [Function.update_of_ne (hCa r g), hInv.pc_other a hPa hCa hRa]
      prod_win_other_loser := hInv.prod_win_other_loser
      prod_not_both_loser := hInv.prod_not_both_loser
      cons_wait_requires_set := fun r' g' hw => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq; exact hFlag
        · simp only [PhaseState.updC, heq, ↓reduceIte] at hw; exact hInv.cons_wait_requires_set r' g' hw
      red_grid0_requires_sig := fun r' hr => by rw [hSigEq]; exact hInv.red_grid0_requires_sig r' hr
      red_grid1_requires_sig := fun r' hr => by rw [hSigEq]; exact hInv.red_grid1_requires_sig r' hr
      red_k11Acq_requires_peerRel := hInv.red_k11Acq_requires_peerRel
      mem_cnt := hInv.mem_cnt
      mem_flag := hInv.mem_flag
      mem_gemm := hInv.mem_gemm
      mem_symm := fun r' g' col hsc => by rw [hScatEq] at hsc; exact hInv.mem_symm r' g' col hsc
      mem_gridFlag := fun r' g' => by rw [hSigEq]; exact hInv.mem_gridFlag r' g'
      mem_k11_diag := hInv.mem_k11_diag
      mem_k11_off := hInv.mem_k11_off
      mem_out := hInv.mem_out
      mem_frame := hInv.mem_frame
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun _ _ _ => ⟨id, id, id, id⟩)
            (fun r' g' => ⟨fun h => by simp only [PhaseState.updC]; split; rfl; exact h,
              fun h => by rw [hScatEq]; exact h,
              fun h => by rw [hSigEq]; exact h⟩)
            (fun _ => ⟨id, id, id, id, id⟩)
        · exact .consWait r g (by simp [PhaseState.updC, ConsPhase.isPostWait])
      hb_store_rmw := fun r' g' s' hrmw => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldStore i r' g' s' hi)).mono_append _⟩
      hb_rmw_win := fun r' g' s' hwin => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (h1 i (hOldRmw i r' g' (otherFin s') hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_win_set := fun r' g' s' hset => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (h1 s'' i (hOldRmw i r' g' s'' hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj =>
        (hInv.hb_rmw_reset r' g' s1 s2 i j (hOldRmw i r' g' s2 hi) (hOldReset j r' g' s1 hj)).mono_append _
      hb_set_consWait := fun r' g' hw => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq
          have ⟨sWin, hsWin⟩ : ∃ sWin : Fin 2, (ph.stP r' g' sWin).isPostSet = true := by
            rcases hFlag with h0 | h1
            · exact ⟨0, h0⟩
            · exact ⟨1, h1⟩
          obtain ⟨k, hk, _, hStK⟩ := hInv.hb_win_set r' g' sWin hsWin
          have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
          have hRf : D4HB (c.history ++ [occ]) k c.history.length := by
            refine .rf
              (rel := (prod r' g' sWin, (prodSetEmit r' g' sWin).event))
              (acq := (cons r' g', (consWaitEmit r' g').event))
              (c := .word (flagAddr r' g')) (s := .sys) (s' := .gpu) (o := .release) (o' := .acquire)
              (getElem?_at_append_left_of_some hk) (getElem?_at_len c.history occ)
              rfl rfl rfl rfl
              rfl rfl (by simp [Scope.covers])
              (by simp [Scope.covers, prod, prodCta, cons, consCta, Agent.rankOf])
              ⟨hkLt, ?_, by simp [Counter.IsBarrier]⟩
            intro m z hkm hml hz
            rw [List.getElem?_append_left hml] at hz
            refine extendsRelease_flag_of_not_set (hInv.hist_kind m z hz) r' g' (fun s' hzeq => ?_)
            have hkmEq := hInv.uniq_set r' g' s' sWin m k (by unfold atSet; rw [← hzeq]; exact hz) hk
            omega
          refine ⟨c.history.length, getElem?_at_len c.history occ, fun s'' i hi => ?_⟩
          exact .trans ((hStK s'' i (hOldStore i r' g' s'' hi)).mono_append _) hRf
        · simp only [PhaseState.updC, heq, ↓reduceIte] at hw
          obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hw
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun s'' i hi => (hall s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_store_scatter := fun r' g' s'' i j hi hj =>
        (hInv.hb_store_scatter r' g' s'' i j (hOldStore i r' g' s'' hi) (hOldScatter j r' g' hj)).mono_append _
      hb_scatter_gridSig := fun r' g' hsig => by
        rw [hSigEq] at hsig
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hsig
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun g' i hi => (hall g' i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj =>
        (hInv.hb_scatter_redSum src r' i j (hOldScatter i src r' hi) (hOldRedSum j r' hj)).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 =>
        hInv.uniq_rmw r' g' s' i1 i2 (hOldRmw i1 r' g' s' h1) (hOldRmw i2 r' g' s' h2)
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

/-! ## Fire transition 4: consumer local grid-barrier signal (`c3_sig → c4_fin`) -/

private theorem fire_gridSig {w : CellWrites} {vals s₀ ph c} {r g : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hc : ph.stC r g = .c3_sig) :
    let mem' := w.put c.mem (gridFlagAddr r g) (.of .nat 1)
    let occ : Occurrence := .issued (cons r g) (gridSigEmit r g)
    InvAt vals s₀ (ph.updC r g .c4_fin)
      ⟨⟨mem', c.history ++ [occ], []⟩,
        Function.update c.pc (cons r g) (ConsPhase.c4_fin.cursor r g)⟩ := by
  intro mem' occ
  have hNeOcc : ∀ i (y : Occurrence), (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y :=
    fun i y h hne => by
      rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact h1
      · exact (hne rfl).elim
  have hWaitEq : ∀ r' g', ((ph.updC r g .c4_fin).stC r' g').isPostWait = (ph.stC r' g').isPostWait := by
    intro r' g'; simp only [PhaseState.updC]; split
    · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; simp [hc, ConsPhase.isPostWait]
    · rfl
  have hScatEq : ∀ r' g', ((ph.updC r g .c4_fin).stC r' g').isPostScatter = (ph.stC r' g').isPostScatter := by
    intro r' g'; simp only [PhaseState.updC]; split
    · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; simp [hc, ConsPhase.isPostScatter]
    · rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      exact prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      exact prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' →
      (r' = r ∧ g' = g ∧ i = c.history.length) ∨ atGridSig c.history i r' g' := by
    intro i r' g' h
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨rfl, heq⟩
    · exact Or.inr h1
    · have ha := Option.some.inj (congrArg Occurrence.program? heq)
      obtain ⟨rfl, rfl⟩ := cons_inj ha
      exact Or.inl ⟨rfl, rfl, rfl⟩
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by
      exact cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? e)).symm)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  refine
    { pending_nil := rfl
      pc_prod := fun r' g' s' => by
        simp [PhaseState.updC, Function.update_of_ne (prod_ne_cons r' g' s' r g), hInv.pc_prod]
      pc_cons := fun r' g' => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq; simp [PhaseState.updC, Function.update_self]
        · have hne : cons r' g' ≠ cons r g := fun h => heq (cons_inj h)
          simp [PhaseState.updC, heq, Function.update_of_ne hne, hInv.pc_cons]
      pc_red := fun r' => by
        simp [PhaseState.updC, Function.update_of_ne (cons_ne_red r g r').symm, hInv.pc_red]
      pc_other := fun a hPa hCa hRa => by
        simp [Function.update_of_ne (hCa r g), hInv.pc_other a hPa hCa hRa]
      prod_win_other_loser := hInv.prod_win_other_loser
      prod_not_both_loser := hInv.prod_not_both_loser
      cons_wait_requires_set := fun r' g' hw => by rw [hWaitEq] at hw; exact hInv.cons_wait_requires_set r' g' hw
      red_grid0_requires_sig := fun r' hr => by
        simp only [PhaseState.updC]; split; rfl; exact hInv.red_grid0_requires_sig r' hr
      red_grid1_requires_sig := fun r' hr => by
        simp only [PhaseState.updC]; split; rfl; exact hInv.red_grid1_requires_sig r' hr
      red_k11Acq_requires_peerRel := hInv.red_k11Acq_requires_peerRel
      mem_cnt := fun r' g' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_gridFlagAddr _ _ _ _)]; exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [w.read_other _ _ _ _ (flagAddr_ne_gridFlagAddr _ _ _ _)]; exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [w.read_other _ _ _ _ (gemmAddr_ne_gridFlagAddr _ _ _ _ _ _)]; exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hsc => by
        rw [w.read_other _ _ _ _ (symmAddr_ne_gridFlagAddr _ _ _ _ _)]
        rw [hScatEq] at hsc; exact hInv.mem_symm r' g' col hsc
      mem_gridFlag := fun r' g' => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq; rw [w.read_same]; simp [PhaseState.updC, ConsPhase.isPostSig]
        · have hne : gridFlagAddr r' g' ≠ gridFlagAddr r g := fun h => heq (gridFlagAddr_inj h)
          rw [w.read_other _ _ _ _ hne]; simp [PhaseState.updC, heq, hInv.mem_gridFlag]
      mem_k11_diag := fun d => by
        rw [w.read_other _ _ _ _ (gridFlagAddr_ne_k11Addr _ _ _ _).symm]; exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        rw [w.read_other _ _ _ _ (gridFlagAddr_ne_k11Addr _ _ _ _).symm]; exact hInv.mem_k11_off r'
      mem_out := fun r' col hr => by
        rw [w.read_other _ _ _ _ (gridFlagAddr_ne_outAddr _ _ _ _).symm]; exact hInv.mem_out r' col hr
      mem_frame := fun p hnd => by
        have hne : p ≠ gridFlagAddr r g := fun e => hnd (e ▸ isD4_gridFlag r g)
        rw [w.read_other _ _ _ _ hne]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun _ _ _ => ⟨id, id, id, id⟩)
            (fun r' g' => ⟨fun h => by rw [hWaitEq]; exact h,
              fun h => by rw [hScatEq]; exact h,
              fun h => by simp only [PhaseState.updC]; split; rfl; exact h⟩)
            (fun _ => ⟨id, id, id, id, id⟩)
        · exact .gridSig r g (by simp [PhaseState.updC, ConsPhase.isPostSig])
      hb_store_rmw := fun r' g' s' hrmw => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldStore i r' g' s' hi)).mono_append _⟩
      hb_rmw_win := fun r' g' s' hwin => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (h1 i (hOldRmw i r' g' (otherFin s') hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_win_set := fun r' g' s' hset => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (h1 s'' i (hOldRmw i r' g' s'' hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj =>
        (hInv.hb_rmw_reset r' g' s1 s2 i j (hOldRmw i r' g' s2 hi) (hOldReset j r' g' s1 hj)).mono_append _
      hb_set_consWait := fun r' g' hw => by
        rw [hWaitEq] at hw
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (hall s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_store_scatter := fun r' g' s'' i j hi hj =>
        (hInv.hb_store_scatter r' g' s'' i j (hOldStore i r' g' s'' hi) (hOldScatter j r' g' hj)).mono_append _
      hb_scatter_gridSig := fun r' g' hsig => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq
          refine ⟨c.history.length, getElem?_at_len c.history occ, fun i hi => ?_⟩
          have hiOld := hOldScatter i r' g' hi
          have hiLt : i < c.history.length := (List.getElem?_eq_some_iff.mp hiOld).1
          exact .po (a := cons r' g') hiLt (getElem?_at_append_left_of_some hiOld)
            (getElem?_at_len c.history occ) rfl rfl
        · simp only [PhaseState.updC, heq, ↓reduceIte] at hsig
          obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hsig
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun i hi => (hall i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun g' i hi => (hall g' i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj =>
        (hInv.hb_scatter_redSum src r' i j (hOldScatter i src r' hi) (hOldRedSum j r' hj)).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 =>
        hInv.uniq_rmw r' g' s' i1 i2 (hOldRmw i1 r' g' s' h1) (hOldRmw i2 r' g' s' h2)
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 => by
        rcases hOldGridSig i1 r' g' h1 with ⟨rfl, rfl, rfl⟩ | h1Old
        · rcases hOldGridSig i2 r' g' h2 with ⟨_, _, rfl⟩ | h2Old
          · rfl
          · have hs := occ_atGridSig_implies_postSig hInv h2Old; rw [hc] at hs; cases hs
        · rcases hOldGridSig i2 r' g' h2 with ⟨rfl, rfl, _⟩ | h2Old
          · have hs := occ_atGridSig_implies_postSig hInv h1Old; rw [hc] at hs; cases hs
          · exact hInv.uniq_gridSig r' g' i1 i2 h1Old h2Old
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

/-! ## Fire transitions 5 & 6: reducer grid-barrier wait (`r1→r2` and `r3→r4`, Hop 3 `D4HB.rf`) -/

private theorem fire_redWaitGrid {vals s₀ ph c} {r g : Fin 2} {pNext : RedPhase}
    (hInv : InvAt vals s₀ ph c)
    (hr : if g.val = 0 then ph.stR r = .r1_wait0Emit ∧ pNext = .r2_wait1
          else ph.stR r = .r3_wait1Emit ∧ pNext = .r4_k11Rel)
    (hSig : (ph.stC r g).isPostSig = true) :
    let occ : Occurrence := .issued (reduce r) (redWaitGridEmit r g)
    InvAt vals s₀ (ph.updR r pNext)
      ⟨⟨c.mem, c.history ++ [occ], []⟩,
        Function.update c.pc (reduce r) (pNext.cursor r)⟩ := by
  intro occ
  have hRelEq : ∀ r', ((ph.updR r pNext).stR r').isPostK11Rel = (ph.stR r').isPostK11Rel := by
    intro r'; simp only [PhaseState.updR]; split
    · subst_vars; fin_cases g <;> simp at hr <;> simp [hr.1, hr.2, RedPhase.isPostK11Rel]
    · rfl
  have hAcqEq : ∀ r', ((ph.updR r pNext).stR r').isPostK11Acq = (ph.stR r').isPostK11Acq := by
    intro r'; simp only [PhaseState.updR]; split
    · subst_vars; fin_cases g <;> simp at hr <;> simp [hr.1, hr.2, RedPhase.isPostK11Acq]
    · rfl
  have hDoneEq : ∀ r', ((ph.updR r pNext).stR r' == .r9_done) = (ph.stR r' == .r9_done) := by
    intro r'; simp only [PhaseState.updR]; split
    · subst_vars; fin_cases g <;> simp at hr <;> simp [hr.1, hr.2]
    · rfl
  have hNeOcc : ∀ i (y : Occurrence), (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y :=
    fun i y h hne => by
      rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact h1
      · exact (hne rfl).elim
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      exact prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      exact prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by
      exact cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ, k11RelSet, redWaitGridEmit] at e)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hBuildRf : ∀ i, atScatter c.history i r g → D4HB (c.history ++ [occ]) i c.history.length := by
    intro i hi
    obtain ⟨k, hk, hScK⟩ := hInv.hb_scatter_gridSig r g hSig
    have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
    have hRf : D4HB (c.history ++ [occ]) k c.history.length := by
      refine .rf
        (rel := (cons r g, (gridSigEmit r g).event))
        (acq := (reduce r, (redWaitGridEmit r g).event))
        (c := .word (gridFlagAddr r g)) (s := .gpu) (s' := .gpu) (o := .release) (o' := .acquire)
        (getElem?_at_append_left_of_some hk) (getElem?_at_len c.history occ)
        rfl rfl rfl rfl
        rfl rfl (by simp [Scope.covers, cons, consCta, reduce, redCta, Agent.rankOf])
        (by simp [Scope.covers, cons, consCta, reduce, redCta, Agent.rankOf])
        ⟨hkLt, ?_, by simp [Counter.IsBarrier]⟩
      intro m z hkm hml hz
      rw [List.getElem?_append_left hml] at hz
      refine extendsRelease_gridFlag_of_not_sig (hInv.hist_kind m z hz) r g (fun hzeq => ?_)
      have hkmEq := hInv.uniq_gridSig r g m k (by unfold atGridSig; rw [← hzeq]; exact hz) hk
      omega
    exact .trans ((hScK i hi).mono_append _) hRf
  refine
    { pending_nil := rfl
      pc_prod := fun r' g' s' => by
        simp [PhaseState.updR, Function.update_of_ne (prod_ne_red r' g' s' r), hInv.pc_prod]
      pc_cons := fun r' g' => by
        simp [PhaseState.updR, Function.update_of_ne (cons_ne_red r' g' r), hInv.pc_cons]
      pc_red := fun r' => by
        by_cases heq : r' = r
        · subst heq; simp [PhaseState.updR, Function.update_self]
        · have hne : reduce r' ≠ reduce r := fun h => heq (red_inj h)
          simp [PhaseState.updR, heq, Function.update_of_ne hne, hInv.pc_red]
      pc_other := fun a hPa hCa hRa => by
        simp [Function.update_of_ne (hRa r), hInv.pc_other a hPa hCa hRa]
      prod_win_other_loser := hInv.prod_win_other_loser
      prod_not_both_loser := hInv.prod_not_both_loser
      cons_wait_requires_set := hInv.cons_wait_requires_set
      red_grid0_requires_sig := fun r' h => by
        by_cases heq : r' = r
        · subst heq
          fin_cases g
          · exact hSig
          · simp at hr; exact hInv.red_grid0_requires_sig r' (by simp [hr.1, RedPhase.isPostGrid0])
        · simp only [PhaseState.updR, heq, ↓reduceIte] at h; exact hInv.red_grid0_requires_sig r' h
      red_grid1_requires_sig := fun r' h => by
        by_cases heq : r' = r
        · subst heq
          fin_cases g
          · simp at hr; rw [PhaseState.updR] at h; simp [hr.2, RedPhase.isPostGrid1] at h
          · exact hSig
        · simp only [PhaseState.updR, heq, ↓reduceIte] at h; exact hInv.red_grid1_requires_sig r' h
      red_k11Acq_requires_peerRel := fun r' h => by
        rw [hAcqEq] at h; rw [hRelEq]; exact hInv.red_k11Acq_requires_peerRel r' h
      mem_cnt := hInv.mem_cnt
      mem_flag := hInv.mem_flag
      mem_gemm := hInv.mem_gemm
      mem_symm := hInv.mem_symm
      mem_gridFlag := hInv.mem_gridFlag
      mem_k11_diag := hInv.mem_k11_diag
      mem_k11_off := fun r' => by rw [hRelEq, hAcqEq]; exact hInv.mem_k11_off r'
      mem_out := fun r' col h => by
        have := hDoneEq r'; rw [h] at this; exact hInv.mem_out r' col (by simpa [beq_iff_eq] using this.symm)
      mem_frame := hInv.mem_frame
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun _ _ _ => ⟨id, id, id, id⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun r' => ⟨fun h => by
                simp only [PhaseState.updR]; split
                · subst_vars; fin_cases g <;> simp at hr <;> simp [hr.2, RedPhase.isPostGrid0]
                · exact h,
              fun h => by
                simp only [PhaseState.updR]; split
                · subst_vars; fin_cases g <;> simp at hr
                  · rw [hr.1] at h; cases h
                  · simp [hr.2, RedPhase.isPostGrid1]
                · exact h,
              fun h => by rw [hRelEq]; exact h,
              fun h => by rw [hAcqEq]; exact h,
              fun h => by have := hDoneEq r'; simpa [beq_iff_eq, h] using this⟩)
        · refine .redWaitGrid r g ?_
          fin_cases g <;> simp at hr <;> simp [PhaseState.updR, hr.2, RedPhase.isPostGrid0, RedPhase.isPostGrid1]
      hb_store_rmw := fun r' g' s' hrmw => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldStore i r' g' s' hi)).mono_append _⟩
      hb_rmw_win := fun r' g' s' hwin => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (h1 i (hOldRmw i r' g' (otherFin s') hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_win_set := fun r' g' s' hset => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (h1 s'' i (hOldRmw i r' g' s'' hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj =>
        (hInv.hb_rmw_reset r' g' s1 s2 i j (hOldRmw i r' g' s2 hi) (hOldReset j r' g' s1 hj)).mono_append _
      hb_set_consWait := fun r' g' hw => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (hall s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_store_scatter := fun r' g' s'' i j hi hj =>
        (hInv.hb_store_scatter r' g' s'' i j (hOldStore i r' g' s'' hi) (hOldScatter j r' g' hj)).mono_append _
      hb_scatter_gridSig := fun r' g' hsig => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hsig
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r' h => by
        by_cases heq : r' = r
        · subst heq
          fin_cases g
          · exact ⟨c.history.length, getElem?_at_len c.history occ, fun i hi => hBuildRf i (hOldScatter i r' 0 hi)⟩
          · simp at hr
            obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' (by simp [hr.1, RedPhase.isPostGrid0])
            exact ⟨j, getElem?_at_append_left_of_some hj,
              fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
        · simp only [PhaseState.updR, heq, ↓reduceIte] at h
          obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' h
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r' h => by
        by_cases heq : r' = r
        · subst heq
          fin_cases g
          · simp at hr; simp [PhaseState.updR, hr.2, RedPhase.isPostGrid1] at h
          · exact ⟨c.history.length, getElem?_at_len c.history occ, fun i hi => hBuildRf i (hOldScatter i r' 1 hi)⟩
        · simp only [PhaseState.updR, heq, ↓reduceIte] at h
          obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' h
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun i hi => (hall i (hOldScatter i r' 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r' h => by
        rw [hRelEq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun g' i hi => (hall g' i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r' h => by
        rw [hAcqEq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj =>
        (hInv.hb_scatter_redSum src r' i j (hOldScatter i src r' hi) (hOldRedSum j r' hj)).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 =>
        hInv.uniq_rmw r' g' s' i1 i2 (hOldRmw i1 r' g' s' h1) (hOldRmw i2 r' g' s' h2)
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

/-! ## Fire transition 7: K11 release-CAS (`r5_k11RelEmit → r6_k11Acq`) -/

private theorem fire_k11Rel {w : CellWrites} {vals s₀ ph c} {r : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hr : ph.stR r = .r5_k11RelEmit) :
    let mem' := w.put c.mem (k11Addr (otherRank r) r) (.of .nat 1)
    let o1 : Occurrence := .issued (reduce r) (k11RelWait r)
    let o2 : Occurrence := .issued (reduce r) (k11RelSet r)
    InvAt vals s₀ (ph.updR r .r6_k11Acq)
      ⟨⟨mem', c.history ++ [o1, o2], []⟩,
        Function.update c.pc (reduce r) (RedPhase.r6_k11Acq.cursor r)⟩ := by
  intro mem' o1 o2
  have hPeerNotAcq : (ph.stR (otherRank r)).isPostK11Acq = false := by
    cases h : (ph.stR (otherRank r)).isPostK11Acq with
    | false => rfl
    | true =>
      have hrel := hInv.red_k11Acq_requires_peerRel (otherRank r) h
      rw [otherRank_invol, hr] at hrel; cases hrel
  have hG0Eq : ∀ r', ((ph.updR r .r6_k11Acq).stR r').isPostGrid0 = (ph.stR r').isPostGrid0 := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostGrid0]; rfl
  have hG1Eq : ∀ r', ((ph.updR r .r6_k11Acq).stR r').isPostGrid1 = (ph.stR r').isPostGrid1 := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostGrid1]; rfl
  have hAcqEq : ∀ r', ((ph.updR r .r6_k11Acq).stR r').isPostK11Acq = (ph.stR r').isPostK11Acq := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostK11Acq]; rfl
  have hDoneEq : ∀ r', ((ph.updR r .r6_k11Acq).stR r' == .r9_done) = (ph.stR r' == .r9_done) := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr]; rfl
  have hNeOcc : ∀ i (y : Occurrence), (c.history ++ [o1, o2])[i]? = some y →
      y ≠ o1 → y ≠ o2 → c.history[i]? = some y := fun i y h h1 h2 => by
    rcases (getElem?_append_two _ _ _ _ _).mp h with ⟨_, ha⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
    · exact ha
    · exact (h1 rfl).elim
    · exact (h2 rfl).elim
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [o1, o2]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [o1] at e) (fun e => by simp [o2] at e)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [o1, o2]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h
      (fun e => prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
      (fun e => prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [o1, o2]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h
      (fun e => prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
      (fun e => prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [o1, o2]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [o1] at e) (fun e => by simp [o2] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [o1, o2]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [o1] at e) (fun e => by simp [o2] at e)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [o1, o2]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h
      (fun e => cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
      (fun e => cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [o1, o2]) i r' →
      (r' = r ∧ i = c.history.length + 1) ∨ atK11RelSet c.history i r' := by
    intro i r' h
    rcases (getElem?_append_two _ _ _ _ _).mp h with ⟨_, ha⟩ | ⟨_, heq⟩ | ⟨rfl, heq⟩
    · exact Or.inr ha
    · simp [o1, k11RelSet, k11RelWait] at heq
    · have ha := Option.some.inj (congrArg Occurrence.program? heq)
      obtain rfl := red_inj ha
      exact Or.inl ⟨rfl, rfl⟩
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [o1, o2]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [o1] at e) (fun e => by simp [o2] at e)
  refine
    { pending_nil := rfl
      pc_prod := fun r' g' s' => by
        simp [PhaseState.updR, Function.update_of_ne (prod_ne_red r' g' s' r), hInv.pc_prod]
      pc_cons := fun r' g' => by
        simp [PhaseState.updR, Function.update_of_ne (cons_ne_red r' g' r), hInv.pc_cons]
      pc_red := fun r' => by
        by_cases heq : r' = r
        · subst heq; simp [PhaseState.updR, Function.update_self]
        · have hne : reduce r' ≠ reduce r := fun h => heq (red_inj h)
          simp [PhaseState.updR, heq, Function.update_of_ne hne, hInv.pc_red]
      pc_other := fun a hPa hCa hRa => by
        simp [Function.update_of_ne (hRa r), hInv.pc_other a hPa hCa hRa]
      prod_win_other_loser := hInv.prod_win_other_loser
      prod_not_both_loser := hInv.prod_not_both_loser
      cons_wait_requires_set := hInv.cons_wait_requires_set
      red_grid0_requires_sig := fun r' h => by rw [hG0Eq] at h; exact hInv.red_grid0_requires_sig r' h
      red_grid1_requires_sig := fun r' h => by rw [hG1Eq] at h; exact hInv.red_grid1_requires_sig r' h
      red_k11Acq_requires_peerRel := fun r' h => by
        rw [hAcqEq] at h
        have := hInv.red_k11Acq_requires_peerRel r' h
        simp only [PhaseState.updR]; split; rfl; exact this
      mem_cnt := fun r' g' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_k11Addr _ _ _ _)]; exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [w.read_other _ _ _ _ (flagAddr_ne_k11Addr _ _ _ _)]; exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [w.read_other _ _ _ _ (gemmAddr_ne_k11Addr _ _ _ _ _ _)]; exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hsc => by
        rw [w.read_other _ _ _ _ (symmAddr_ne_k11Addr _ _ _ _ _)]; exact hInv.mem_symm r' g' col hsc
      mem_gridFlag := fun r' g' => by
        rw [w.read_other _ _ _ _ (gridFlagAddr_ne_k11Addr _ _ _ _)]; exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        have hne : k11Addr d d ≠ k11Addr (otherRank r) r := fun h => by
          obtain ⟨h1, h2⟩ := k11Addr_inj h; exact otherRank_ne r (h1.symm.trans h2)
        rw [w.read_other _ _ _ _ hne]; exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        by_cases heq : r' = r
        · subst heq
          rw [w.read_same]
          have hpa : ((ph.updR r' .r6_k11Acq).stR (otherRank r')).isPostK11Acq = false := by
            rw [hAcqEq]; exact hPeerNotAcq
          rw [hpa]; simp [PhaseState.updR, RedPhase.isPostK11Rel]
        · have hne : k11Addr (otherRank r') r' ≠ k11Addr (otherRank r) r := fun h => heq (k11Addr_inj h).2
          rw [w.read_other _ _ _ _ hne]
          rw [hAcqEq]; simp [PhaseState.updR, heq, hInv.mem_k11_off]
      mem_out := fun r' col h => by
        rw [w.read_other _ _ _ _ (k11Addr_ne_outAddr _ _ _ _).symm]
        have := hDoneEq r'; rw [h] at this; exact hInv.mem_out r' col (by simpa [beq_iff_eq] using this.symm)
      mem_frame := fun p hnd => by
        have hne : p ≠ k11Addr (otherRank r) r := fun e => hnd (e ▸ isD4_k11 (otherRank r) r)
        rw [w.read_other _ _ _ _ hne]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_two _ _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun _ _ _ => ⟨id, id, id, id⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun r' => ⟨fun h => by rw [hG0Eq]; exact h,
              fun h => by rw [hG1Eq]; exact h,
              fun h => by simp only [PhaseState.updR]; split; rfl; exact h,
              fun h => by rw [hAcqEq]; exact h,
              fun h => by have := hDoneEq r'; simpa [beq_iff_eq, h] using this⟩)
        · exact .k11RelWait r (by simp [PhaseState.updR, RedPhase.isPostK11Rel])
        · exact .k11RelSet r (by simp [PhaseState.updR, RedPhase.isPostK11Rel])
      hb_store_rmw := fun r' g' s' hrmw => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldStore i r' g' s' hi)).mono_append _⟩
      hb_rmw_win := fun r' g' s' hwin => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (h1 i (hOldRmw i r' g' (otherFin s') hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_win_set := fun r' g' s' hset => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (h1 s'' i (hOldRmw i r' g' s'' hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj =>
        (hInv.hb_rmw_reset r' g' s1 s2 i j (hOldRmw i r' g' s2 hi) (hOldReset j r' g' s1 hj)).mono_append _
      hb_set_consWait := fun r' g' hw => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (hall s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_store_scatter := fun r' g' s'' i j hi hj =>
        (hInv.hb_store_scatter r' g' s'' i j (hOldStore i r' g' s'' hi) (hOldScatter j r' g' hj)).mono_append _
      hb_scatter_gridSig := fun r' g' hsig => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hsig
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r' h => by
        rw [hG0Eq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r' h => by
        rw [hG1Eq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r' h => by
        by_cases heq : r' = r
        · subst heq
          refine ⟨c.history.length + 1, getElem?_at_len_two1 c.history o1 o2, fun g' i hi => ?_⟩
          have hiOld := hOldScatter i r' g' hi
          fin_cases g'
          · obtain ⟨k, hk, hSc⟩ := hInv.hb_gridSig_redGrid0 r' (by simp [hr, RedPhase.isPostGrid0])
            have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
            exact .trans ((hSc i hiOld).mono_append _)
              (.po (a := reduce r') (Nat.lt_succ_of_lt hkLt) (getElem?_at_append_left_of_some hk)
                (getElem?_at_len_two1 c.history o1 o2) rfl rfl)
          · obtain ⟨k, hk, hSc⟩ := hInv.hb_gridSig_redGrid1 r' (by simp [hr, RedPhase.isPostGrid1])
            have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
            exact .trans ((hSc i hiOld).mono_append _)
              (.po (a := reduce r') (Nat.lt_succ_of_lt hkLt) (getElem?_at_append_left_of_some hk)
                (getElem?_at_len_two1 c.history o1 o2) rfl rfl)
        · simp only [PhaseState.updR, heq, ↓reduceIte] at h
          obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' h
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun g' i hi => (hall g' i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r' h => by
        rw [hAcqEq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj =>
        (hInv.hb_scatter_redSum src r' i j (hOldScatter i src r' hi) (hOldRedSum j r' hj)).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 =>
        hInv.uniq_rmw r' g' s' i1 i2 (hOldRmw i1 r' g' s' h1) (hOldRmw i2 r' g' s' h2)
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 => by
        rcases hOldK11Rel i1 r' h1 with ⟨rfl, rfl⟩ | h1Old
        · rcases hOldK11Rel i2 r' h2 with ⟨_, rfl⟩ | h2Old
          · rfl
          · have hrel := occ_atK11RelSet_implies_postK11Rel hInv h2Old; rw [hr] at hrel; cases hrel
        · rcases hOldK11Rel i2 r' h2 with ⟨rfl, _⟩ | h2Old
          · have hrel := occ_atK11RelSet_implies_postK11Rel hInv h1Old; rw [hr] at hrel; cases hrel
          · exact hInv.uniq_k11RelSet r' i1 i2 h1Old h2Old }

/-! ## Fire transition 8: K11 acquire-reset CAS (`r7_k11AcqEmit → r8_sum`, Hop 4 `D4HB.rf`) -/

private theorem fire_k11Acq {w : CellWrites} {vals s₀ ph c} {r : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hr : ph.stR r = .r7_k11AcqEmit)
    (hPeerRel : (ph.stR (otherRank r)).isPostK11Rel = true) :
    let mem' := w.put c.mem (k11Addr r (otherRank r)) (.of .nat 0)
    let o1 : Occurrence := .issued (reduce r) (k11AcqWait r)
    let o2 : Occurrence := .issued (reduce r) (k11AcqReset r)
    InvAt vals s₀ (ph.updR r .r8_sum)
      ⟨⟨mem', c.history ++ [o1, o2], []⟩,
        Function.update c.pc (reduce r) (RedPhase.r8_sum.cursor r)⟩ := by
  intro mem' o1 o2
  have hG0Eq : ∀ r', ((ph.updR r .r8_sum).stR r').isPostGrid0 = (ph.stR r').isPostGrid0 := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostGrid0]; rfl
  have hG1Eq : ∀ r', ((ph.updR r .r8_sum).stR r').isPostGrid1 = (ph.stR r').isPostGrid1 := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostGrid1]; rfl
  have hRelEq : ∀ r', ((ph.updR r .r8_sum).stR r').isPostK11Rel = (ph.stR r').isPostK11Rel := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostK11Rel]; rfl
  have hDoneEq : ∀ r', ((ph.updR r .r8_sum).stR r' == .r9_done) = (ph.stR r' == .r9_done) := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr]; rfl
  have hNeOcc : ∀ i (y : Occurrence), (c.history ++ [o1, o2])[i]? = some y →
      y ≠ o1 → y ≠ o2 → c.history[i]? = some y := fun i y h h1 h2 => by
    rcases (getElem?_append_two _ _ _ _ _).mp h with ⟨_, ha⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
    · exact ha
    · exact (h1 rfl).elim
    · exact (h2 rfl).elim
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [o1, o2]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [o1] at e) (fun e => by simp [o2] at e)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [o1, o2]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h
      (fun e => prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
      (fun e => prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [o1, o2]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h
      (fun e => prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
      (fun e => prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [o1, o2]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [o1] at e) (fun e => by simp [o2] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [o1, o2]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [o1] at e) (fun e => by simp [o2] at e)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [o1, o2]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h
      (fun e => cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
      (fun e => cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? e)))
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [o1, o2]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h
      (fun e => by simp [o1, k11RelSet, k11AcqWait] at e)
      (fun e => by simp [o2, k11RelSet, k11AcqReset] at e)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [o1, o2]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [o1] at e) (fun e => by simp [o2] at e)
  refine
    { pending_nil := rfl
      pc_prod := fun r' g' s' => by
        simp [PhaseState.updR, Function.update_of_ne (prod_ne_red r' g' s' r), hInv.pc_prod]
      pc_cons := fun r' g' => by
        simp [PhaseState.updR, Function.update_of_ne (cons_ne_red r' g' r), hInv.pc_cons]
      pc_red := fun r' => by
        by_cases heq : r' = r
        · subst heq; simp [PhaseState.updR, Function.update_self]
        · have hne : reduce r' ≠ reduce r := fun h => heq (red_inj h)
          simp [PhaseState.updR, heq, Function.update_of_ne hne, hInv.pc_red]
      pc_other := fun a hPa hCa hRa => by
        simp [Function.update_of_ne (hRa r), hInv.pc_other a hPa hCa hRa]
      prod_win_other_loser := hInv.prod_win_other_loser
      prod_not_both_loser := hInv.prod_not_both_loser
      cons_wait_requires_set := hInv.cons_wait_requires_set
      red_grid0_requires_sig := fun r' h => by rw [hG0Eq] at h; exact hInv.red_grid0_requires_sig r' h
      red_grid1_requires_sig := fun r' h => by rw [hG1Eq] at h; exact hInv.red_grid1_requires_sig r' h
      red_k11Acq_requires_peerRel := fun r' h => by
        by_cases heq : r' = r
        · subst heq; rw [hRelEq]; exact hPeerRel
        · simp only [PhaseState.updR, heq, ↓reduceIte] at h
          rw [hRelEq]; exact hInv.red_k11Acq_requires_peerRel r' h
      mem_cnt := fun r' g' => by
        rw [w.read_other _ _ _ _ (cntAddr_ne_k11Addr _ _ _ _)]; exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [w.read_other _ _ _ _ (flagAddr_ne_k11Addr _ _ _ _)]; exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [w.read_other _ _ _ _ (gemmAddr_ne_k11Addr _ _ _ _ _ _)]; exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hsc => by
        rw [w.read_other _ _ _ _ (symmAddr_ne_k11Addr _ _ _ _ _)]; exact hInv.mem_symm r' g' col hsc
      mem_gridFlag := fun r' g' => by
        rw [w.read_other _ _ _ _ (gridFlagAddr_ne_k11Addr _ _ _ _)]; exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        have hne : k11Addr d d ≠ k11Addr r (otherRank r) := fun h => by
          obtain ⟨h1, h2⟩ := k11Addr_inj h; exact otherRank_ne r (h2.symm.trans h1)
        rw [w.read_other _ _ _ _ hne]; exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        by_cases heq : r' = otherRank r
        · subst heq
          rw [otherRank_invol, w.read_same]
          simp [PhaseState.updR, RedPhase.isPostK11Acq]
        · have hne : k11Addr (otherRank r') r' ≠ k11Addr r (otherRank r) := fun h => heq (k11Addr_inj h).2
          rw [w.read_other _ _ _ _ hne]
          have hneOth : otherRank r' ≠ r := fun h => heq (by rw [← h, otherRank_invol])
          rw [hRelEq]; simp [PhaseState.updR, hneOth, hInv.mem_k11_off]
      mem_out := fun r' col h => by
        rw [w.read_other _ _ _ _ (k11Addr_ne_outAddr _ _ _ _).symm]
        have := hDoneEq r'; rw [h] at this; exact hInv.mem_out r' col (by simpa [beq_iff_eq] using this.symm)
      mem_frame := fun p hnd => by
        have hne : p ≠ k11Addr r (otherRank r) := fun e => hnd (e ▸ isD4_k11 r (otherRank r))
        rw [w.read_other _ _ _ _ hne]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_two _ _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun _ _ _ => ⟨id, id, id, id⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun r' => ⟨fun h => by rw [hG0Eq]; exact h,
              fun h => by rw [hG1Eq]; exact h,
              fun h => by rw [hRelEq]; exact h,
              fun h => by simp only [PhaseState.updR]; split; rfl; exact h,
              fun h => by have := hDoneEq r'; simpa [beq_iff_eq, h] using this⟩)
        · exact .k11AcqWait r (by simp [PhaseState.updR, RedPhase.isPostK11Acq])
        · exact .k11AcqReset r (by simp [PhaseState.updR, RedPhase.isPostK11Acq])
      hb_store_rmw := fun r' g' s' hrmw => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldStore i r' g' s' hi)).mono_append _⟩
      hb_rmw_win := fun r' g' s' hwin => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (h1 i (hOldRmw i r' g' (otherFin s') hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_win_set := fun r' g' s' hset => by
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (h1 s'' i (hOldRmw i r' g' s'' hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj =>
        (hInv.hb_rmw_reset r' g' s1 s2 i j (hOldRmw i r' g' s2 hi) (hOldReset j r' g' s1 hj)).mono_append _
      hb_set_consWait := fun r' g' hw => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hw
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (hall s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_store_scatter := fun r' g' s'' i j hi hj =>
        (hInv.hb_store_scatter r' g' s'' i j (hOldStore i r' g' s'' hi) (hOldScatter j r' g' hj)).mono_append _
      hb_scatter_gridSig := fun r' g' hsig => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hsig
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r' h => by
        rw [hG0Eq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r' h => by
        rw [hG1Eq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i r' 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r' h => by
        rw [hRelEq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun g' i hi => (hall g' i (hOldScatter i r' g' hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r' h => by
        by_cases heq : r' = r
        · subst heq
          obtain ⟨k, hk, hScK⟩ := hInv.hb_redGrid_k11Rel (otherRank r') hPeerRel
          have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
          have hRf : D4HB (c.history ++ [o1, o2]) k c.history.length := by
            refine .rf
              (rel := (reduce (otherRank r'), (k11RelSet (otherRank r')).event))
              (acq := (reduce r', (k11AcqWait r').event))
              (c := .word (k11Addr r' (otherRank r'))) (s := .sys) (s' := .sys) (o := .release) (o' := .acquire)
              (getElem?_at_append_left_of_some hk) (getElem?_at_len_two0 c.history o1 o2)
              rfl rfl
              (by simp [k11RelSet, Event.releaseOf?, otherRank_invol])
              rfl
              rfl rfl (by simp [Scope.covers]) (by simp [Scope.covers])
              ⟨hkLt, ?_, by simp [Counter.IsBarrier]⟩
            intro m z hkm hml hz
            rw [List.getElem?_append_left hml] at hz
            refine extendsRelease_k11 (hInv.hist_kind m z hz) r' (fun hzeq => ?_) (by simp [hr, RedPhase.isPostK11Acq])
            have hkmEq := hInv.uniq_k11RelSet (otherRank r') m k (by unfold atK11RelSet; rw [← hzeq]; exact hz) hk
            omega
          refine ⟨c.history.length, getElem?_at_len_two0 c.history o1 o2, fun i hi => ?_⟩
          exact .trans ((hScK r' i (hOldScatter i (otherRank r') r' hi)).mono_append _) hRf
        · simp only [PhaseState.updR, heq, ↓reduceIte] at h
          obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' h
          exact ⟨j, getElem?_at_append_left_of_some hj,
            fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj =>
        (hInv.hb_scatter_redSum src r' i j (hOldScatter i src r' hi) (hOldRedSum j r' hj)).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 =>
        hInv.uniq_rmw r' g' s' i1 i2 (hOldRmw i1 r' g' s' h1) (hOldRmw i2 r' g' s' h2)
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

/-! ## `inv_step_fire`, `inv_step`, and `run_inv` -/

theorem inv_step_fire {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} {a : Agent} {e : Emission} {es : List Emission}
    {k : List (Option MemCell) → PC} {final : Machine} {vs : List (Option MemCell)}
    (hInv : InvAt vals s₀ ph c)
    (atPC : c.pc a = some (.waiting e es k))
    (events : FireGroup (launch Bool.true reach w vals) a c.toMachine (e :: es) final vs) :
    ∃ ph', InvAt vals s₀ ph'
      ⟨final, Function.update c.pc a (some (.ready (k vs)))⟩ := by
  cases hp : prodLookup a with
  | some u =>
    rcases u with ⟨r, g, s⟩
    have ha := prodLookup_eq_some hp; subst ha
    have hpc := hInv.pc_prod r g s; rw [atPC] at hpc
    cases hst : ph.stP r g s <;> rw [hst] at hpc <;> simp [ProdPhase.cursor] at hpc
    · -- p1_rmw
      obtain ⟨rfl, rfl, rfl⟩ := hpc
      obtain ⟨mem, pend, v, hF, rfl, rfl⟩ := fireGroup_single_inv events
      obtain ⟨rfl, rfl, rfl⟩ := fire_rmw_inv hF hInv.pending_nil
      have hCnt := hInv.mem_cnt r g
      have hNoDone := not_done_of_p1 hInv hst
      cases hOth : (ph.stP r g (otherFin s)).isPostRmw with
      | false =>
        have hVal : expectedCnt (ph.stP r g 0) (ph.stP r g 1) = 0 := by
          rcases fin2_cases s with rfl | rfl
          · rw [hst]; exact expectedCnt_p1_left_zero _ hOth
          · rw [hst]; exact expectedCnt_p1_right_zero _ hOth
        rw [hVal] at hCnt
        have hNext : prodAfterRmw [some (c.mem.cell (cntAddr r g))] = .prodFinish := by
          rw [hCnt]; simp [prodAfterRmw]
        have hAdd : addOne (c.mem.cell (cntAddr r g)) = .of .nat 1 := by
          rw [hCnt]; simp [addOne]
        rw [hNext, hAdd]
        exact ⟨ph.updP r g s .p2_loserFin, fire_prodRmw_loser hInv hst hOth⟩
      | true =>
        have hVal : expectedCnt (ph.stP r g 0) (ph.stP r g 1) = 1 := by
          rcases fin2_cases s with rfl | rfl
          · rw [hst]; exact expectedCnt_p1_left_one _ hOth hNoDone.2
          · rw [hst]; exact expectedCnt_p1_right_one _ hOth hNoDone.1
        rw [hVal] at hCnt
        have hNext : prodAfterRmw [some (c.mem.cell (cntAddr r g))] = .prodSet := by
          rw [hCnt]; simp [prodAfterRmw]
        have hAdd : addOne (c.mem.cell (cntAddr r g)) = .of .nat 2 := by
          rw [hCnt]; simp [addOne]
        rw [hNext, hAdd]
        exact ⟨ph.updP r g s .p4_winSet, fire_prodRmw_winner hInv hst hOth⟩
    · -- p5_winWaitSet
      obtain ⟨rfl, rfl, rfl⟩ := hpc
      obtain ⟨mem, pend, v, hF, rfl, rfl⟩ := fireGroup_single_inv events
      obtain ⟨rfl, rfl, rfl⟩ := fire_bump_set_inv hF hInv.pending_nil
      exact ⟨ph.updP r g s .p6_winReset, fire_prodSet hInv hst⟩
  | none =>
    cases hc : consLookup a with
    | some u =>
      rcases u with ⟨r, g⟩
      have ha := consLookup_eq_some hc; subst ha
      have hpc := hInv.pc_cons r g; rw [atPC] at hpc
      cases hst : ph.stC r g <;> rw [hst] at hpc <;> simp [ConsPhase.cursor] at hpc
      · -- c1_waitFlag
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem, pend, v, hF, rfl, rfl⟩ := fireGroup_single_inv events
        obtain ⟨rfl, rfl, hRead⟩ := fire_wait_eq_inv hF hInv.pending_nil
        have hFl := hInv.mem_flag r g
        rw [hFl] at hRead
        have hFlag : (ph.stP r g 0).isPostSet = true ∨ (ph.stP r g 1).isPostSet = true := by
          cases h0 : (ph.stP r g 0).isPostSet <;> cases h1 : (ph.stP r g 1).isPostSet <;>
            simp [h0, h1] at hRead ⊢
        exact ⟨ph.updC r g .c2_scatter, fire_consWait hInv hst hFlag⟩
      · -- c3_sig
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem, pend, v, hF, rfl, rfl⟩ := fireGroup_single_inv events
        obtain ⟨rfl, rfl, rfl⟩ := fire_bump_set_inv hF hInv.pending_nil
        exact ⟨ph.updC r g .c4_fin, fire_gridSig hInv hst⟩
    | none =>
      cases hr : redLookup a with
      | some r =>
        have ha := redLookup_eq_some hr; subst ha
        have hpc := hInv.pc_red r; rw [atPC] at hpc
        cases hst : ph.stR r <;> rw [hst] at hpc <;> simp [RedPhase.cursor] at hpc
        · -- r1_wait0Emit
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          obtain ⟨mem, pend, v, hF, rfl, rfl⟩ := fireGroup_single_inv events
          obtain ⟨rfl, rfl, hRead⟩ := fire_wait_eq_inv hF hInv.pending_nil
          have hGf := hInv.mem_gridFlag r 0; rw [hGf] at hRead
          have hSig : (ph.stC r 0).isPostSig = true := by
            cases h0 : (ph.stC r 0).isPostSig <;> simp [h0] at hRead ⊢
          exact ⟨ph.updR r .r2_wait1, fire_redWaitGrid (g := 0) (pNext := .r2_wait1) hInv ⟨hst, rfl⟩ hSig⟩
        · -- r3_wait1Emit
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          obtain ⟨mem, pend, v, hF, rfl, rfl⟩ := fireGroup_single_inv events
          obtain ⟨rfl, rfl, hRead⟩ := fire_wait_eq_inv hF hInv.pending_nil
          have hGf := hInv.mem_gridFlag r 1; rw [hGf] at hRead
          have hSig : (ph.stC r 1).isPostSig = true := by
            cases h1 : (ph.stC r 1).isPostSig <;> simp [h1] at hRead ⊢
          exact ⟨ph.updR r .r4_k11Rel, fire_redWaitGrid (g := 1) (pNext := .r4_k11Rel) hInv ⟨hst, rfl⟩ hSig⟩
        · -- r5_k11RelEmit
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          obtain ⟨m1, p1, v1, m2, p2, v2, hF1, hF2, rfl, rfl⟩ := fireGroup_pair_inv events
          obtain ⟨rfl, rfl, _⟩ := fire_wait_eq_inv hF1 hInv.pending_nil
          obtain ⟨rfl, rfl, rfl⟩ := fire_bump_set_inv hF2 rfl
          exact ⟨ph.updR r .r6_k11Acq, fire_k11Rel hInv hst⟩
        · -- r7_k11AcqEmit
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          obtain ⟨m1, p1, v1, m2, p2, v2, hF1, hF2, rfl, rfl⟩ := fireGroup_pair_inv events
          obtain ⟨rfl, rfl, hRead⟩ := fire_wait_eq_inv hF1 hInv.pending_nil
          obtain ⟨rfl, rfl, rfl⟩ := fire_bump_set_inv hF2 rfl
          have hK := hInv.mem_k11_off (otherRank r)
          rw [otherRank_invol] at hK
          rw [hK] at hRead
          have hPeerRel : (ph.stR (otherRank r)).isPostK11Rel = true := by
            cases h0 : (ph.stR (otherRank r)).isPostK11Rel <;>
              simp [h0, hst, RedPhase.isPostK11Acq] at hRead ⊢
          exact ⟨ph.updR r .r8_sum, fire_k11Acq hInv hst hPeerRel⟩
      | none =>
        have hnone := hInv.pc_other a
          (fun r' g' s' e => by subst e; simp [prodLookup_prod] at hp)
          (fun r' g' e => by subst e; simp [consLookup_cons] at hc)
          (fun r' e => by subst e; simp [redLookup_red] at hr)
        rw [hnone] at atPC; cases atPC

/-- Full step preservation for the repaired D4 launch. -/
theorem inv_step {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c c' : Config PC} {act : Choice}
    (hInv : InvAt vals s₀ ph c)
    (hStep : step (launch Bool.true reach w vals) c act c') :
    ∃ ph', InvAt vals s₀ ph' c' := by
  cases hStep with
  | @segment a pc _ mem atPC code _ _ hRun =>
    have hNextEq : ((launch Bool.true reach w vals).program a).next pc mem =
        ((launch Bool.true reach w vals).program a).next pc c.mem := by
      simp only [launch]
      cases prodLookup a with
      | some _ => cases pc <;> rfl
      | none =>
        cases consLookup a with
        | some _ => cases pc <;> rfl
        | none =>
          cases redLookup a with
          | some _ => cases pc <;> rfl
          | none => rfl
    simpa [hNextEq] using inv_step_segment hInv atPC code.symm hRun
  | fire atPC _ events => exact inv_step_fire hInv atPC events
  | deliver hMem => rw [hInv.pending_nil] at hMem; simp at hMem

/-- Every reachable prefix of `launch Bool.true reach w vals` from `ClearedD4Flags s₀`
satisfies `InvAt` for some phase state `ph`. -/
theorem run_inv {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    (hClr : ClearedD4Flags s₀) {sched : Schedule} {f : Config PC}
    (hRun : Run (launch Bool.true reach w vals) ((launch Bool.true reach w vals).initial s₀) sched f) :
    ∃ ph, InvAt vals s₀ ph f := by
  have go {c1 c2 cs} (r : Run (launch Bool.true reach w vals) c1 cs c2) :
      (∃ ph1, InvAt vals s₀ ph1 c1) → ∃ ph2, InvAt vals s₀ ph2 c2 := by
    induction r with
    | nil => exact id
    | cons stp _ ih =>
      rintro ⟨ph1, h1⟩
      exact ih (inv_step h1 stp)
  exact go hRun ⟨initPhase, init_inv reach w vals s₀ hClr⟩

#axiomsClean inv_step_fire
#axiomsClean inv_step
#axiomsClean run_inv
#print_trust_assumptions run_inv

end VeriTile.Bench.MoeReduceRS.Distributed
