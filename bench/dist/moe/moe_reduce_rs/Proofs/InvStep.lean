import bench.dist.moe.moe_reduce_rs.Proofs.Inv
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Step Preservation (`inv_step` and `run_inv`) (`#187`)

Proves `inv_step` and `run_inv` for the repaired 14-actor D4 full-mesh launch
`launch Bool.true reach w vals` starting from any `ClearedD4Flags s₀`.
All 8 idle segments share a single lemma (`inv_of_idle_segment`); the 4
non-idle segments and 7 fire groups establish the 4 CUDA-atomic `D4HB` chains
without using counting edges, `DirectHB` case-splits, or `PendingFence`
destructuring.
-/
namespace VeriTile.Bench.MoeReduceRS.Distributed

open VeriTile.Triton VeriTile.Dist

/-! ## Phase update helpers and list-append helpers -/

def PhaseState.updP (ph : PhaseState) (r g s : Fin 2) (p : ProdPhase) : PhaseState where
  stP r' g' s' := if r' = r ∧ g' = g ∧ s' = s then p else ph.stP r' g' s'
  stC := ph.stC
  stR := ph.stR

def PhaseState.updC (ph : PhaseState) (r g : Fin 2) (p : ConsPhase) : PhaseState where
  stP := ph.stP
  stC r' g' := if r' = r ∧ g' = g then p else ph.stC r' g'
  stR := ph.stR

def PhaseState.updR (ph : PhaseState) (r : Fin 2) (p : RedPhase) : PhaseState where
  stP := ph.stP
  stC := ph.stC
  stR r' := if r' = r then p else ph.stR r'

private theorem getElem?_append_single {α : Type} (l : List α) (x y : α) (i : Nat) :
    (l ++ [x])[i]? = some y ↔ (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hlt : i < l.length
  · rw [List.getElem?_append_left hlt]
    constructor
    · intro h; exact Or.inl ⟨hlt, h⟩
    · rintro (⟨_, h⟩ | ⟨heq, _⟩); exact h; omega
  · by_cases heq : i = l.length
    · subst heq; simp [eq_comm]
    · have hgt : l.length + 1 ≤ i := by omega
      have hnone : (l ++ [x])[i]? = none := List.getElem?_eq_none (by simp; omega)
      rw [hnone]
      constructor
      · intro h; cases h
      · rintro (⟨h1, _⟩ | ⟨h2, _⟩) <;> omega

private theorem getElem?_append_two {α : Type} (l : List α) (x y z : α) (i : Nat) :
    (l ++ [x, y])[i]? = some z ↔
      (i < l.length ∧ l[i]? = some z) ∨ (i = l.length ∧ z = x) ∨ (i = l.length + 1 ∧ z = y) := by
  have heq : l ++ [x, y] = (l ++ [x]) ++ [y] := by simp [List.append_assoc]
  rw [heq, getElem?_append_single]
  simp only [List.length_append, List.length_singleton]
  constructor
  · rintro (⟨hlt, h1⟩ | ⟨h2, h3⟩)
    · rw [getElem?_append_single] at h1
      rcases h1 with ⟨ha, hb⟩ | ⟨ha, hb⟩
      · exact Or.inl ⟨ha, hb⟩
      · exact Or.inr (Or.inl ⟨ha, hb⟩)
    · exact Or.inr (Or.inr ⟨h2, h3⟩)
  · rintro (⟨ha, hb⟩ | ⟨ha, hb⟩ | ⟨ha, hb⟩)
    · exact Or.inl ⟨by omega, (getElem?_append_single l x z i).mpr (Or.inl ⟨ha, hb⟩)⟩
    · exact Or.inl ⟨by omega, (getElem?_append_single l x z i).mpr (Or.inr ⟨ha, hb⟩)⟩
    · exact Or.inr ⟨ha, hb⟩

private theorem getElem?_at_append_left_of_some {α : Type} {l extra : List α} {i : Nat} {x : α}
    (h : l[i]? = some x) : (l ++ extra)[i]? = some x := by
  have hlt : i < l.length := (List.getElem?_eq_some_iff.mp h).1
  rw [List.getElem?_append_left hlt]; exact h

private theorem getElem?_at_len {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by
  simp

private theorem getElem?_at_len_two0 {α : Type} (l : List α) (x y : α) :
    (l ++ [x, y])[l.length]? = some x := by
  rw [List.getElem?_append_right (Nat.le_refl _)]; simp

private theorem getElem?_at_len_two1 {α : Type} (l : List α) (x y : α) :
    (l ++ [x, y])[l.length + 1]? = some y := by
  rw [List.getElem?_append_right (Nat.le_succ _)]; simp

/-! ## Generic idle-segment preservation (handles all 8 idle transitions) -/

private theorem inv_of_idle_segment {vals s₀ ph ph' c a cur'}
    (hInv : InvAt vals s₀ ph c)
    (hPC : ∀ x, Function.update c.pc a cur' x =
      match prodLookup x with
      | some (r, g, s) => (ph'.stP r g s).cursor r g s
      | none => match consLookup x with
        | some (r, g) => (ph'.stC r g).cursor r g
        | none => match redLookup x with
          | some r => (ph'.stR r).cursor r
          | none => none)
    (hP : ∀ r g s,
      (ph'.stP r g s).isPostStore = (ph.stP r g s).isPostStore ∧
      (ph'.stP r g s).isPostRmw = (ph.stP r g s).isPostRmw ∧
      (ph'.stP r g s).isLoser = (ph.stP r g s).isLoser ∧
      (ph'.stP r g s).isWinner = (ph.stP r g s).isWinner ∧
      (ph'.stP r g s).isPostSet = (ph.stP r g s).isPostSet ∧
      (ph'.stP r g s == .p7_winDone) = (ph.stP r g s == .p7_winDone))
    (hC : ∀ r g,
      (ph'.stC r g).isPostWait = (ph.stC r g).isPostWait ∧
      (ph'.stC r g).isPostScatter = (ph.stC r g).isPostScatter ∧
      (ph'.stC r g).isPostSig = (ph.stC r g).isPostSig)
    (hR : ∀ r,
      (ph'.stR r).isPostGrid0 = (ph.stR r).isPostGrid0 ∧
      (ph'.stR r).isPostGrid1 = (ph.stR r).isPostGrid1 ∧
      (ph'.stR r).isPostK11Rel = (ph.stR r).isPostK11Rel ∧
      (ph'.stR r).isPostK11Acq = (ph.stR r).isPostK11Acq ∧
      (ph'.stR r == .r9_done) = (ph.stR r == .r9_done)) :
    InvAt vals s₀ ph'
      ⟨⟨c.mem, c.history ++ [.segment a ∅ ∅], c.pending⟩, Function.update c.pc a cur'⟩ := by
  have hPdone : ∀ r g s, ph'.stP r g s = .p7_winDone ↔ ph.stP r g s = .p7_winDone := fun r g s => by
    have := (hP r g s).2.2.2.2.2; simpa [beq_iff_eq] using congrArg (· = true) this
  have hRdone : ∀ r, ph'.stR r = .r9_done ↔ ph.stR r = .r9_done := fun r => by
    have := (hR r).2.2.2.2; simpa [beq_iff_eq] using congrArg (· = true) this
  have hIdleNe : ∀ i (y : Occurrence), (c.history ++ [.segment a ∅ ∅])[i]? = some y →
      (y ≠ .segment a ∅ ∅) → c.history[i]? = some y := fun i y h hne => by
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
    · exact h1
    · exact (hne rfl).elim
  have hStoreOld : ∀ i r g s, atStore (c.history ++ [.segment a ∅ ∅]) i r g s → atStore c.history i r g s :=
    fun i r g s h => hIdleNe i _ h (fun heq => by
      have hW : ({gemmAddr r g s 0, gemmAddr r g s 1} : Set Addr) = ∅ :=
        congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
      have h0 : gemmAddr r g s 0 ∈ (∅ : Set Addr) := hW ▸ (Or.inl rfl : gemmAddr r g s 0 ∈ _)
      exact h0)
  have hRmwOld : ∀ i r g s, atRmw (c.history ++ [.segment a ∅ ∅]) i r g s → atRmw c.history i r g s :=
    fun i r g s h => hIdleNe i _ h (fun heq => by cases heq)
  have hSetOld : ∀ i r g s, atSet (c.history ++ [.segment a ∅ ∅]) i r g s → atSet c.history i r g s :=
    fun i r g s h => hIdleNe i _ h (fun heq => by cases heq)
  have hResetOld : ∀ i r g s, atReset (c.history ++ [.segment a ∅ ∅]) i r g s → atReset c.history i r g s :=
    fun i r g s h => hIdleNe i _ h (fun heq => by
      have hW : ({cntAddr r g} : Set Addr) = ∅ :=
        congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
      have h0 : cntAddr r g ∈ (∅ : Set Addr) := hW ▸ (rfl : cntAddr r g ∈ ({cntAddr r g} : Set Addr))
      exact h0)
  have hScatterOld : ∀ i r g, atScatter (c.history ++ [.segment a ∅ ∅]) i r g → atScatter c.history i r g :=
    fun i r g h => hIdleNe i _ h (fun heq => by
      have hW : ({symmAddr g r 0, symmAddr g r 1} : Set Addr) = ∅ :=
        congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
      have h0 : symmAddr g r 0 ∈ (∅ : Set Addr) := hW ▸ (Or.inl rfl : symmAddr g r 0 ∈ _)
      exact h0)
  have hGridSigOld : ∀ i r g, atGridSig (c.history ++ [.segment a ∅ ∅]) i r g → atGridSig c.history i r g :=
    fun i r g h => hIdleNe i _ h (fun heq => by cases heq)
  have hK11RelOld : ∀ i r, atK11RelSet (c.history ++ [.segment a ∅ ∅]) i r → atK11RelSet c.history i r :=
    fun i r h => hIdleNe i _ h (fun heq => by cases heq)
  have hRedSumOld : ∀ i r, atRedSum (c.history ++ [.segment a ∅ ∅]) i r → atRedSum c.history i r :=
    fun i r h => hIdleNe i _ h (fun heq => by
      have hW : ({outAddr r 0, outAddr r 1} : Set Addr) = ∅ :=
        congrArg (fun o => match o with | .segment _ _ w => w | _ => ∅) heq
      have h0 : outAddr r 0 ∈ (∅ : Set Addr) := hW ▸ (Or.inl rfl : outAddr r 0 ∈ _)
      exact h0)
  refine
    { pending_nil := hInv.pending_nil
      pc_prod := fun r g s => by simpa [prodLookup_prod] using hPC (prod r g s)
      pc_cons := fun r g => by simpa [prodLookup_cons, consLookup_cons] using hPC (cons r g)
      pc_red := fun r => by simpa [prodLookup_red, consLookup_red, redLookup_red] using hPC (reduce r)
      pc_other := fun x hPx hCx hRx => by
        have h := hPC x
        cases hp : prodLookup x with
        | some u => exact (hPx u.1 u.2.1 u.2.2 (prodLookup_eq_some hp)).elim
        | none =>
          cases hc : consLookup x with
          | some u => exact (hCx u.1 u.2 (consLookup_eq_some hc)).elim
          | none =>
            cases hr : redLookup x with
            | some r => exact (hRx r (redLookup_eq_some hr)).elim
            | none => simpa [hp, hc, hr] using h
      prod_win_other_loser := fun r g s hw => by
        rw [(hP r g s).2.2.2.1] at hw; rw [(hP r g (otherFin s)).2.2.1]
        exact hInv.prod_win_other_loser r g s hw
      prod_not_both_loser := fun r g ⟨h0, h1⟩ => by
        rw [(hP r g 0).2.2.1] at h0; rw [(hP r g 1).2.2.1] at h1
        exact hInv.prod_not_both_loser r g ⟨h0, h1⟩
      cons_wait_requires_set := fun r g hw => by
        rw [(hC r g).1] at hw
        rcases hInv.cons_wait_requires_set r g hw with h0 | h1
        · exact Or.inl (by rw [(hP r g 0).2.2.2.2.1]; exact h0)
        · exact Or.inr (by rw [(hP r g 1).2.2.2.2.1]; exact h1)
      red_grid0_requires_sig := fun r hr => by
        rw [(hR r).1] at hr; rw [(hC r 0).2.2]; exact hInv.red_grid0_requires_sig r hr
      red_grid1_requires_sig := fun r hr => by
        rw [(hR r).2.1] at hr; rw [(hC r 1).2.2]; exact hInv.red_grid1_requires_sig r hr
      red_k11Acq_requires_peerRel := fun r hr => by
        rw [(hR r).2.2.2.1] at hr; rw [(hR (otherRank r)).2.2.1]
        exact hInv.red_k11Acq_requires_peerRel r hr
      mem_cnt := fun r g => by
        have := hInv.mem_cnt r g
        simp only [expectedCnt, (hP r g 0).2.2.2.2.2, (hP r g 1).2.2.2.2.2,
          (hP r g 0).2.1, (hP r g 1).2.1] at this ⊢
        exact this
      mem_flag := fun r g => by
        have := hInv.mem_flag r g
        simp only [(hP r g 0).2.2.2.2.1, (hP r g 1).2.2.2.2.1] at this ⊢
        exact this
      mem_gemm := fun r g s col hp => by
        rw [(hP r g s).1] at hp; exact hInv.mem_gemm r g s col hp
      mem_symm := fun r g col hc => by
        rw [(hC r g).2.1] at hc; exact hInv.mem_symm r g col hc
      mem_gridFlag := fun r g => by
        have := hInv.mem_gridFlag r g; rw [(hC r g).2.2]; exact this
      mem_k11_diag := hInv.mem_k11_diag
      mem_k11_off := fun r => by
        have := hInv.mem_k11_off r
        rw [(hR r).2.2.1, (hR (otherRank r)).2.2.2.1]; exact this
      mem_out := fun r col hr => hInv.mem_out r col ((hRdone r).mp hr)
      mem_frame := hInv.mem_frame
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun r g s => ⟨fun h => by rw [(hP r g s).1]; exact h,
              fun h => by rw [(hP r g s).2.1]; exact h,
              fun h => by rw [(hP r g s).2.2.2.2.1]; exact h,
              (hPdone r g s).mpr⟩)
            (fun r g => ⟨fun h => by rw [(hC r g).1]; exact h,
              fun h => by rw [(hC r g).2.1]; exact h,
              fun h => by rw [(hC r g).2.2]; exact h⟩)
            (fun r => ⟨fun h => by rw [(hR r).1]; exact h,
              fun h => by rw [(hR r).2.1]; exact h,
              fun h => by rw [(hR r).2.2.1]; exact h,
              fun h => by rw [(hR r).2.2.2.1]; exact h,
              (hRdone r).mpr⟩)
        · exact .idle a
      hb_store_rmw := fun r g s hp => by
        rw [(hP r g s).2.1] at hp
        obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r g s hp
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hStoreOld i r g s hi)).mono_append _⟩
      hb_rmw_win := fun r g s hp => by
        rw [(hP r g s).2.2.2.1] at hp
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r g s hp
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (h1 i (hRmwOld i r g (otherFin s) hi)).mono_append _,
          fun s' i hi => (h2 s' i (hStoreOld i r g s' hi)).mono_append _⟩
      hb_win_set := fun r g s hp => by
        rw [(hP r g s).2.2.2.2.1] at hp
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r g s hp
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s' i hi => (h1 s' i (hRmwOld i r g s' hi)).mono_append _,
          fun s' i hi => (h2 s' i (hStoreOld i r g s' hi)).mono_append _⟩
      hb_rmw_reset := fun r g s s' i j hi hj =>
        (hInv.hb_rmw_reset r g s s' i j (hRmwOld i r g s' hi) (hResetOld j r g s hj)).mono_append _
      hb_set_consWait := fun r g hc => by
        rw [(hC r g).1] at hc
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r g hc
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s' i hi => (hall s' i (hStoreOld i r g s' hi)).mono_append _⟩
      hb_store_scatter := fun r g s' i j hi hj =>
        (hInv.hb_store_scatter r g s' i j (hStoreOld i r g s' hi) (hScatterOld j r g hj)).mono_append _
      hb_scatter_gridSig := fun r g hc => by
        rw [(hC r g).2.2] at hc
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r g hc
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hScatterOld i r g hi)).mono_append _⟩
      hb_gridSig_redGrid0 := fun r hr => by
        rw [(hR r).1] at hr
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hScatterOld i r 0 hi)).mono_append _⟩
      hb_gridSig_redGrid1 := fun r hr => by
        rw [(hR r).2.1] at hr
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hScatterOld i r 1 hi)).mono_append _⟩
      hb_redGrid_k11Rel := fun r hr => by
        rw [(hR r).2.2.1] at hr
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun g i hi => (hall g i (hScatterOld i r g hi)).mono_append _⟩
      hb_k11Rel_k11Acq := fun r hr => by
        rw [(hR r).2.2.2.1] at hr
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r hr
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hScatterOld i (otherRank r) r hi)).mono_append _⟩
      hb_scatter_redSum := fun src r i j hi hj =>
        (hInv.hb_scatter_redSum src r i j (hScatterOld i src r hi) (hRedSumOld j r hj)).mono_append _
      uniq_rmw := fun r g s i1 i2 h1 h2 =>
        hInv.uniq_rmw r g s i1 i2 (hRmwOld i1 r g s h1) (hRmwOld i2 r g s h2)
      uniq_set := fun r g s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r g s1 s2 i1 i2 (hSetOld i1 r g s1 h1) (hSetOld i2 r g s2 h2)
      uniq_gridSig := fun r g i1 i2 h1 h2 =>
        hInv.uniq_gridSig r g i1 i2 (hGridSigOld i1 r g h1) (hGridSigOld i2 r g h2)
      uniq_k11RelSet := fun r i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r i1 i2 (hK11RelOld i1 r h1) (hK11RelOld i2 r h2) }

/-! ## Small phase-consequence lemmas -/

private theorem postSet_implies_winner {p : ProdPhase} (h : p.isPostSet = true) : p.isWinner = true := by
  cases p <;> simp [ProdPhase.isPostSet, ProdPhase.isWinner] at h ⊢

private theorem winner_implies_postRmw {p : ProdPhase} (h : p.isWinner = true) : p.isPostRmw = true := by
  cases p <;> simp [ProdPhase.isWinner, ProdPhase.isPostRmw] at h ⊢

private theorem loser_implies_postRmw {p : ProdPhase} (h : p.isLoser = true) : p.isPostRmw = true := by
  cases p <;> simp [ProdPhase.isLoser, ProdPhase.isPostRmw] at h ⊢

private theorem postRmw_implies_postStore {p : ProdPhase} (h : p.isPostRmw = true) : p.isPostStore = true := by
  cases p <;> simp [ProdPhase.isPostRmw, ProdPhase.isPostStore] at h ⊢

private theorem postSet_both_postStore {vals s₀ ph c r g} (hInv : InvAt vals s₀ ph c)
    (hSet : (ph.stP r g 0).isPostSet = true ∨ (ph.stP r g 1).isPostSet = true) :
    (ph.stP r g 0).isPostStore = true ∧ (ph.stP r g 1).isPostStore = true := by
  rcases hSet with h0 | h1
  · have hw0 := postSet_implies_winner h0
    have hl1 := hInv.prod_win_other_loser r g 0 hw0
    exact ⟨postRmw_implies_postStore (winner_implies_postRmw hw0),
      postRmw_implies_postStore (loser_implies_postRmw hl1)⟩
  · have hw1 := postSet_implies_winner h1
    have hl0 := hInv.prod_win_other_loser r g 1 hw1
    exact ⟨postRmw_implies_postStore (loser_implies_postRmw hl0),
      postRmw_implies_postStore (winner_implies_postRmw hw1)⟩

private theorem p0_implies_neither_postSet {vals s₀ ph c r g s} (hInv : InvAt vals s₀ ph c)
    (hp0 : ph.stP r g s = .p0_store) :
    (ph.stP r g 0).isPostSet = false ∧ (ph.stP r g 1).isPostSet = false := by
  refine ⟨?_, ?_⟩
  · cases hval : (ph.stP r g 0).isPostSet with
    | false => rfl
    | true =>
      obtain ⟨h0, h1⟩ := postSet_both_postStore hInv (Or.inl hval)
      fin_cases s
      · change ph.stP r g 0 = .p0_store at hp0; rw [hp0] at h0; cases h0
      · change ph.stP r g 1 = .p0_store at hp0; rw [hp0] at h1; cases h1
  · cases hval : (ph.stP r g 1).isPostSet with
    | false => rfl
    | true =>
      obtain ⟨h0, h1⟩ := postSet_both_postStore hInv (Or.inr hval)
      fin_cases s
      · change ph.stP r g 0 = .p0_store at hp0; rw [hp0] at h0; cases h0
      · change ph.stP r g 1 = .p0_store at hp0; rw [hp0] at h1; cases h1

private theorem p0_implies_not_consWait {vals s₀ ph c r g s} (hInv : InvAt vals s₀ ph c)
    (hp0 : ph.stP r g s = .p0_store) : (ph.stC r g).isPostWait = false := by
  cases h : (ph.stC r g).isPostWait with
  | false => rfl
  | true =>
    have hns := p0_implies_neither_postSet hInv hp0
    rcases hInv.cons_wait_requires_set r g h with h0 | h1
    · rw [hns.1] at h0; cases h0
    · rw [hns.2] at h1; cases h1

private theorem not_postWait_implies_not_postScatter {p : ConsPhase} (h : p.isPostWait = false) :
    p.isPostScatter = false := by
  cases p <;> simp [ConsPhase.isPostWait, ConsPhase.isPostScatter] at h ⊢

private theorem postSig_implies_postScatter {p : ConsPhase} (h : p.isPostSig = true) :
    p.isPostScatter = true := by
  cases p <;> simp [ConsPhase.isPostSig, ConsPhase.isPostScatter] at h ⊢

private theorem postK11Rel_implies_postGrid {p : RedPhase} (h : p.isPostK11Rel = true) :
    p.isPostGrid0 = true ∧ p.isPostGrid1 = true := by
  cases p <;> simp [RedPhase.isPostK11Rel, RedPhase.isPostGrid0, RedPhase.isPostGrid1] at h ⊢

private theorem r8_both_scatters {vals s₀ ph c r} (hInv : InvAt vals s₀ ph c)
    (hr : ph.stR r = .r8_sum) :
    (ph.stC 0 r).isPostScatter = true ∧ (ph.stC 1 r).isPostScatter = true := by
  have hg0 : (ph.stC r 0).isPostSig = true := hInv.red_grid0_requires_sig r (by simp [hr, RedPhase.isPostGrid0])
  have hg1 : (ph.stC r 1).isPostSig = true := hInv.red_grid1_requires_sig r (by simp [hr, RedPhase.isPostGrid1])
  have hpeerRel : (ph.stR (otherRank r)).isPostK11Rel = true :=
    hInv.red_k11Acq_requires_peerRel r (by simp [hr, RedPhase.isPostK11Acq])
  have hpg := postK11Rel_implies_postGrid hpeerRel
  have hpg0 := hInv.red_grid0_requires_sig (otherRank r) hpg.1
  have hpg1 := hInv.red_grid1_requires_sig (otherRank r) hpg.2
  fin_cases r
  · exact ⟨postSig_implies_postScatter hg0, postSig_implies_postScatter hpg0⟩
  · exact ⟨postSig_implies_postScatter hpg1, postSig_implies_postScatter hg1⟩

private def occWrites : Occurrence → Set Addr
  | .segment _ _ w => w
  | _ => ∅

private theorem occ_atStore_implies_postStore {vals s₀ ph c i r g s} (hInv : InvAt vals s₀ ph c)
    (h : atStore c.history i r g s) : (ph.stP r g s).isPostStore = true := by
  unfold atStore at h
  generalize hx : Occurrence.segment (prod r g s) ∅ {gemmAddr r g s 0, gemmAddr r g s 1} = x at h
  have hk := hInv.hist_kind i x h
  cases hk with
  | idle _ =>
    have hw : ({gemmAddr r g s 0, gemmAddr r g s 1} : Set Addr) = ∅ := congrArg occWrites hx
    exact (hw ▸ (Or.inl rfl : gemmAddr r g s 0 ∈ _) : gemmAddr r g s 0 ∈ (∅ : Set Addr)).elim
  | prodStore r' g' s' hp =>
    have ha : prod r g s = prod r' g' s' := congrArg Occurrence.owner hx
    obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha; exact hp
  | prodReset r' g' _ _ =>
    have hw : ({gemmAddr r g s 0, gemmAddr r g s 1} : Set Addr) = {cntAddr r' g'} := congrArg occWrites hx
    have h0 : gemmAddr r g s 0 ∈ ({cntAddr r' g'} : Set Addr) := hw ▸ (Or.inl rfl : gemmAddr r g s 0 ∈ _)
    exact (gemmAddr_ne_cntAddr _ _ _ _ _ _ h0).elim
  | consScatter r' g' _ =>
    exact (prod_ne_cons _ _ _ _ _ (congrArg Occurrence.owner hx)).elim
  | redSum r' _ =>
    exact (prod_ne_red _ _ _ _ (congrArg Occurrence.owner hx)).elim
  | _ => cases hx

private theorem occ_atScatter_implies_postScatter {vals s₀ ph c i r g} (hInv : InvAt vals s₀ ph c)
    (h : atScatter c.history i r g) : (ph.stC r g).isPostScatter = true := by
  unfold atScatter at h
  generalize hx : Occurrence.segment (cons r g)
    {gemmAddr r g 0 0, gemmAddr r g 1 0, gemmAddr r g 0 1, gemmAddr r g 1 1}
    {symmAddr g r 0, symmAddr g r 1} = x at h
  have hk := hInv.hist_kind i x h
  cases hk with
  | idle _ =>
    have hw : ({symmAddr g r 0, symmAddr g r 1} : Set Addr) = ∅ := congrArg occWrites hx
    exact (hw ▸ (Or.inl rfl : symmAddr g r 0 ∈ _) : symmAddr g r 0 ∈ (∅ : Set Addr)).elim
  | prodStore r' g' s' _ =>
    exact (prod_ne_cons _ _ _ _ _ (congrArg Occurrence.owner hx).symm).elim
  | prodReset r' g' s' _ =>
    exact (prod_ne_cons _ _ _ _ _ (congrArg Occurrence.owner hx).symm).elim
  | consScatter r' g' hc =>
    have ha : cons r g = cons r' g' := congrArg Occurrence.owner hx
    obtain ⟨rfl, rfl⟩ := cons_inj ha; exact hc
  | redSum r' _ =>
    exact (cons_ne_red _ _ _ (congrArg Occurrence.owner hx)).elim
  | _ => cases hx

private theorem occ_atRmw_implies_postRmw {vals s₀ ph c i r g s} (hInv : InvAt vals s₀ ph c)
    (h : atRmw c.history i r g s) : (ph.stP r g s).isPostRmw = true := by
  unfold atRmw at h
  generalize hx : Occurrence.issued (prod r g s) (prodRmwEmit Bool.true r g s) = x at h
  have hk := hInv.hist_kind i x h
  cases hk with
  | prodRmw r' g' s' hp =>
    have ha : some (prod r g s) = some (prod r' g' s') := congrArg Occurrence.program? hx
    obtain ⟨rfl, rfl, rfl⟩ := prod_inj (Option.some.inj ha); exact hp
  | prodSet _ _ _ _ => simp [prodRmwEmit, prodSetEmit] at hx
  | consWait _ _ _ =>
    have ha := Option.some.inj (congrArg Occurrence.program? hx)
    exact (prod_ne_cons _ _ _ _ _ ha).elim
  | gridSig _ _ _ =>
    have ha := Option.some.inj (congrArg Occurrence.program? hx)
    exact (prod_ne_cons _ _ _ _ _ ha).elim
  | redWaitGrid _ _ _ =>
    have ha := Option.some.inj (congrArg Occurrence.program? hx)
    exact (prod_ne_red _ _ _ _ ha).elim
  | k11RelWait _ _ =>
    have ha := Option.some.inj (congrArg Occurrence.program? hx)
    exact (prod_ne_red _ _ _ _ ha).elim
  | k11RelSet _ _ =>
    have ha := Option.some.inj (congrArg Occurrence.program? hx)
    exact (prod_ne_red _ _ _ _ ha).elim
  | k11AcqWait _ _ =>
    have ha := Option.some.inj (congrArg Occurrence.program? hx)
    exact (prod_ne_red _ _ _ _ ha).elim
  | k11AcqReset _ _ =>
    have ha := Option.some.inj (congrArg Occurrence.program? hx)
    exact (prod_ne_red _ _ _ _ ha).elim
  | _ => cases hx

private theorem occ_atSet_implies_postSet {vals s₀ ph c i r g s} (hInv : InvAt vals s₀ ph c)
    (h : atSet c.history i r g s) : (ph.stP r g s).isPostSet = true := by
  unfold atSet at h
  generalize hx : Occurrence.issued (prod r g s) (prodSetEmit r g s) = x at h
  have hk := hInv.hist_kind i x h
  cases hk with
  | prodSet r' g' s' hp =>
    have ha := Option.some.inj (congrArg Occurrence.program? hx)
    obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha; exact hp
  | prodRmw _ _ _ _ => simp [prodRmwEmit, prodSetEmit] at hx
  | consWait _ _ _ =>
    exact (prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | gridSig _ _ _ =>
    exact (prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | redWaitGrid _ _ _ =>
    exact (prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | k11RelWait _ _ =>
    exact (prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | k11RelSet _ _ =>
    exact (prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | k11AcqWait _ _ =>
    exact (prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | k11AcqReset _ _ =>
    exact (prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | _ => cases hx

private theorem occ_atReset_implies_done {vals s₀ ph c i r g s} (hInv : InvAt vals s₀ ph c)
    (h : atReset c.history i r g s) : ph.stP r g s = .p7_winDone := by
  unfold atReset at h
  generalize hx : Occurrence.segment (prod r g s) ∅ {cntAddr r g} = x at h
  have hk := hInv.hist_kind i x h
  cases hk with
  | idle _ =>
    have hw : ({cntAddr r g} : Set Addr) = ∅ := congrArg occWrites hx
    exact (hw ▸ (rfl : cntAddr r g ∈ ({cntAddr r g} : Set Addr)) : cntAddr r g ∈ (∅ : Set Addr)).elim
  | prodStore r' g' s' _ =>
    have hw : ({cntAddr r g} : Set Addr) = {gemmAddr r' g' s' 0, gemmAddr r' g' s' 1} := congrArg occWrites hx
    have h0 : cntAddr r g ∈ ({gemmAddr r' g' s' 0, gemmAddr r' g' s' 1} : Set Addr) :=
      hw ▸ (rfl : cntAddr r g ∈ ({cntAddr r g} : Set Addr))
    rcases h0 with h1 | h2
    · exact (gemmAddr_ne_cntAddr _ _ _ _ _ _ h1.symm).elim
    · exact (gemmAddr_ne_cntAddr _ _ _ _ _ _ h2.symm).elim
  | prodReset r' g' s' hp =>
    obtain ⟨rfl, rfl, rfl⟩ := prod_inj (congrArg Occurrence.owner hx); exact hp
  | consScatter _ _ _ =>
    exact (prod_ne_cons _ _ _ _ _ (congrArg Occurrence.owner hx)).elim
  | redSum _ _ =>
    exact (prod_ne_red _ _ _ _ (congrArg Occurrence.owner hx)).elim
  | _ => cases hx

private theorem occ_atGridSig_implies_postSig {vals s₀ ph c i r g} (hInv : InvAt vals s₀ ph c)
    (h : atGridSig c.history i r g) : (ph.stC r g).isPostSig = true := by
  unfold atGridSig at h
  generalize hx : Occurrence.issued (cons r g) (gridSigEmit r g) = x at h
  have hk := hInv.hist_kind i x h
  cases hk with
  | gridSig r' g' hc =>
    obtain ⟨rfl, rfl⟩ := cons_inj (Option.some.inj (congrArg Occurrence.program? hx)); exact hc
  | consWait _ _ _ => simp [gridSigEmit, consWaitEmit] at hx
  | prodRmw _ _ _ _ =>
    exact (prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx)).symm).elim
  | prodSet _ _ _ _ =>
    exact (prod_ne_cons _ _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx)).symm).elim
  | redWaitGrid _ _ _ =>
    exact (cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | k11RelWait _ _ =>
    exact (cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | k11RelSet _ _ =>
    exact (cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | k11AcqWait _ _ =>
    exact (cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | k11AcqReset _ _ =>
    exact (cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? hx))).elim
  | _ => cases hx

private theorem occ_atK11RelSet_implies_postK11Rel {vals s₀ ph c i r} (hInv : InvAt vals s₀ ph c)
    (h : atK11RelSet c.history i r) : (ph.stR r).isPostK11Rel = true := by
  unfold atK11RelSet at h
  generalize hx : Occurrence.issued (reduce r) (k11RelSet r) = x at h
  have hk := hInv.hist_kind i x h
  cases hk with
  | k11RelSet r' hr =>
    obtain rfl := red_inj (Option.some.inj (congrArg Occurrence.program? hx)); exact hr
  | redWaitGrid _ _ _ => simp [k11RelSet, redWaitGridEmit] at hx
  | k11RelWait _ _ => simp [k11RelSet, k11RelWait] at hx
  | k11AcqWait _ _ => simp [k11RelSet, k11AcqWait] at hx
  | k11AcqReset _ _ => simp [k11RelSet, k11AcqReset] at hx
  | prodRmw _ _ _ _ =>
    exact (prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx)).symm).elim
  | prodSet _ _ _ _ =>
    exact (prod_ne_red _ _ _ _ (Option.some.inj (congrArg Occurrence.program? hx)).symm).elim
  | consWait _ _ _ =>
    exact (cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? hx)).symm).elim
  | gridSig _ _ _ =>
    exact (cons_ne_red _ _ _ (Option.some.inj (congrArg Occurrence.program? hx)).symm).elim
  | _ => cases hx

private theorem occ_atRedSum_implies_done {vals s₀ ph c i r} (hInv : InvAt vals s₀ ph c)
    (h : atRedSum c.history i r) : ph.stR r = .r9_done := by
  unfold atRedSum at h
  generalize hx : Occurrence.segment (reduce r)
    {symmAddr r 0 0, symmAddr r 1 0, symmAddr r 0 1, symmAddr r 1 1}
    {outAddr r 0, outAddr r 1} = x at h
  have hk := hInv.hist_kind i x h
  cases hk with
  | idle _ =>
    have hw : ({outAddr r 0, outAddr r 1} : Set Addr) = ∅ := congrArg occWrites hx
    exact (hw ▸ (Or.inl rfl : outAddr r 0 ∈ _) : outAddr r 0 ∈ (∅ : Set Addr)).elim
  | prodStore _ _ _ _ =>
    exact (prod_ne_red _ _ _ _ (congrArg Occurrence.owner hx).symm).elim
  | prodReset _ _ _ _ =>
    exact (prod_ne_red _ _ _ _ (congrArg Occurrence.owner hx).symm).elim
  | consScatter _ _ _ =>
    exact (cons_ne_red _ _ _ (congrArg Occurrence.owner hx).symm).elim
  | redSum r' hr =>
    obtain rfl := red_inj (congrArg Occurrence.owner hx); exact hr
  | _ => cases hx

/-! ## Helper: `Fire` inversion for our 7 emission shapes -/

private theorem fire_rmw_inv {reach w vals s r g s' mem pending v}
    (hF : Fire (launch Bool.true reach w vals) s (prodRmwEmit Bool.true r g s') mem pending v)
    (hPend : s.pending = []) :
    pending = [] ∧ v = some (s.mem.cell (cntAddr r g)) ∧
    mem = w.put s.mem (cntAddr r g) (addOne (s.mem.cell (cntAddr r g))) := by
  cases hF
  exact ⟨hPend, rfl, rfl⟩

private theorem fire_bump_set_inv {reach w vals s a addr n m mem pending v}
    (hF : Fire (launch Bool.true reach w vals) s
      ⟨a, .bump ⟨.word addr, .set, n, m⟩, .noValue⟩ mem pending v)
    (hPend : s.pending = []) :
    pending = [] ∧ v = none ∧ mem = w.put s.mem addr (.of .nat n) := by
  cases hF
  exact ⟨hPend, rfl, rfl⟩

private theorem fire_wait_eq_inv {reach w vals s a addr n m mem pending v}
    (hF : Fire (launch Bool.true reach w vals) s
      ⟨a, .wait (.word addr) .eq n m, .noValue⟩ mem pending v)
    (hPend : s.pending = []) :
    pending = [] ∧ mem = s.mem ∧ (s.mem.cell addr).readAs .nat = some n := by
  cases hF with
  | wait _ _ _ _ _ old hread hok =>
    simp only [Machine.count?] at hread
    simp only [Cmp.holds] at hok
    subst hok
    exact ⟨hPend, rfl, hread⟩

private theorem fireGroup_single_inv {reach w vals a m0 e mFinal vs}
    (hG : FireGroup (launch Bool.true reach w vals) a m0 [e] mFinal vs) :
    ∃ mem pending v,
      Fire (launch Bool.true reach w vals) m0 e mem pending v ∧
      mFinal = ⟨mem, m0.history ++ [.issued a e], pending⟩ ∧
      vs = [v] := by
  cases hG with
  | cons _ _ _ hF hRest =>
    cases hRest with
    | nil _ => exact ⟨_, _, _, hF, rfl, rfl⟩

private theorem fireGroup_pair_inv {reach w vals a m0 e1 e2 mFinal vs}
    (hG : FireGroup (launch Bool.true reach w vals) a m0 [e1, e2] mFinal vs) :
    ∃ mem1 p1 v1 mem2 p2 v2,
      Fire (launch Bool.true reach w vals) m0 e1 mem1 p1 v1 ∧
      Fire (launch Bool.true reach w vals) ⟨mem1, m0.history ++ [.issued a e1], p1⟩ e2 mem2 p2 v2 ∧
      mFinal = ⟨mem2, m0.history ++ [.issued a e1, .issued a e2], p2⟩ ∧
      vs = [v1, v2] := by
  cases hG with
  | cons _ _ _ hF1 hRest1 =>
    cases hRest1 with
    | cons _ _ _ hF2 hRest2 =>
      cases hRest2 with
      | nil _ =>
        refine ⟨_, _, _, _, _, _, hF1, hF2, ?_, rfl⟩
        simp [List.append_assoc]

private theorem or7_1 {P1 P2 P3 P4 P5 P6 P7 : Prop} (h : P1) : P1 ∨ P2 ∨ P3 ∨ P4 ∨ P5 ∨ P6 ∨ P7 := by tauto
private theorem or7_2 {P1 P2 P3 P4 P5 P6 P7 : Prop} (h : P2) : P1 ∨ P2 ∨ P3 ∨ P4 ∨ P5 ∨ P6 ∨ P7 := by tauto
private theorem or7_3 {P1 P2 P3 P4 P5 P6 P7 : Prop} (h : P3) : P1 ∨ P2 ∨ P3 ∨ P4 ∨ P5 ∨ P6 ∨ P7 := by tauto
private theorem or7_4 {P1 P2 P3 P4 P5 P6 P7 : Prop} (h : P4) : P1 ∨ P2 ∨ P3 ∨ P4 ∨ P5 ∨ P6 ∨ P7 := by tauto
private theorem or7_5 {P1 P2 P3 P4 P5 P6 P7 : Prop} (h : P5) : P1 ∨ P2 ∨ P3 ∨ P4 ∨ P5 ∨ P6 ∨ P7 := by tauto
private theorem or7_6 {P1 P2 P3 P4 P5 P6 P7 : Prop} (h : P6) : P1 ∨ P2 ∨ P3 ∨ P4 ∨ P5 ∨ P6 ∨ P7 := by tauto
private theorem or7_7 {P1 P2 P3 P4 P5 P6 P7 : Prop} (h : P7) : P1 ∨ P2 ∨ P3 ∨ P4 ∨ P5 ∨ P6 ∨ P7 := by tauto

private theorem isD4_gemm (r g s c : Fin 2) : IsD4Cell (gemmAddr r g s c) := or7_1 ⟨r, g, s, c, rfl⟩
private theorem isD4_cnt (r g : Fin 2) : IsD4Cell (cntAddr r g) := or7_2 ⟨r, g, rfl⟩
private theorem isD4_flag (r g : Fin 2) : IsD4Cell (flagAddr r g) := or7_3 ⟨r, g, rfl⟩
private theorem isD4_symm (d src c : Fin 2) : IsD4Cell (symmAddr d src c) := or7_4 ⟨d, src, c, rfl⟩
private theorem isD4_gridFlag (r g : Fin 2) : IsD4Cell (gridFlagAddr r g) := or7_5 ⟨r, g, rfl⟩
private theorem isD4_k11 (d src : Fin 2) : IsD4Cell (k11Addr d src) := or7_6 ⟨d, src, rfl⟩
private theorem isD4_out (r c : Fin 2) : IsD4Cell (outAddr r c) := or7_7 ⟨r, c, rfl⟩

private theorem otherFin_of_ne {a b : Fin 2} (h : a ≠ b) : otherFin b = a := by
  fin_cases a <;> fin_cases b <;> simp_all [otherFin]

private theorem otherRank_of_ne {a b : Fin 2} (h : a ≠ b) : otherRank b = a := by
  fin_cases a <;> fin_cases b <;> simp_all [otherRank]

/-! ## Non-idle segment transitions -/

private theorem step_prodStore {vals s₀ ph c} {r g s : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hp : ph.stP r g s = .p0_store) :
    let mem' := (c.mem.putCell (gemmAddr r g s 0) (.of .bf16 (some (vals r g s 0)))).putCell
      (gemmAddr r g s 1) (.of .bf16 (some (vals r g s 1)))
    let occ : Occurrence := .segment (prod r g s) ∅ {gemmAddr r g s 0, gemmAddr r g s 1}
    InvAt vals s₀ (ph.updP r g s .p1_rmw)
      ⟨⟨mem', c.history ++ [occ], c.pending⟩,
        Function.update c.pc (prod r g s) (ProdPhase.p1_rmw.cursor r g s)⟩ := by
  intro mem' occ
  have hP0 : (ph.stP r g s).isPostRmw = false := by simp [hp, ProdPhase.isPostRmw]
  have hNoWait : (ph.stC r g).isPostWait = false := p0_implies_not_consWait hInv hp
  have hNoScat : (ph.stC r g).isPostScatter = false := not_postWait_implies_not_postScatter hNoWait
  have hNeOcc : ∀ i y, (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y := fun i y h hne => by
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
    · exact h1
    · exact (hne rfl).elim
  have hCellNe : ∀ p, p ≠ gemmAddr r g s 0 → p ≠ gemmAddr r g s 1 → mem'.cell p = c.mem.cell p := fun p h0 h1 => by
    simp [mem', DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
  have hNotP0 : ∀ r' g' s', (ph.updP r g s .p1_rmw).stP r' g' s' ≠ ph.stP r' g' s' →
      r' = r ∧ g' = g ∧ s' = s := by
    intro r' g' s' hne; simp only [PhaseState.updP] at hne
    by_contra hc; simp [hc] at hne
  have hRmwEq : ∀ r' g' s', ((ph.updP r g s .p1_rmw).stP r' g' s').isPostRmw = (ph.stP r' g' s').isPostRmw := by
    intro r' g' s'; simp only [PhaseState.updP]
    split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostRmw]
    · rfl
  have hLoserEq : ∀ r' g' s', ((ph.updP r g s .p1_rmw).stP r' g' s').isLoser = (ph.stP r' g' s').isLoser := by
    intro r' g' s'; simp only [PhaseState.updP]
    split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isLoser]
    · rfl
  have hWinEq : ∀ r' g' s', ((ph.updP r g s .p1_rmw).stP r' g' s').isWinner = (ph.stP r' g' s').isWinner := by
    intro r' g' s'; simp only [PhaseState.updP]
    split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isWinner]
    · rfl
  have hSetEq : ∀ r' g' s', ((ph.updP r g s .p1_rmw).stP r' g' s').isPostSet = (ph.stP r' g' s').isPostSet := by
    intro r' g' s'; simp only [PhaseState.updP]
    split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostSet]
    · rfl
  have hDoneEq : ∀ r' g' s', ((ph.updP r g s .p1_rmw).stP r' g' s' == .p7_winDone) = (ph.stP r' g' s' == .p7_winDone) := by
    intro r' g' s'; simp only [PhaseState.updP]
    split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp]
    · rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' →
      (r' = r ∧ g' = g ∧ s' = s ∧ i = c.history.length) ∨ atStore c.history i r' g' s' := by
    intro i r' g' s' h
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨rfl, heq⟩
    · exact Or.inr h1
    · have ha : prod r' g' s' = prod r g s := congrArg (fun o => match o with | .segment a _ _ => a | _ => prod r g s) heq
      obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
      exact Or.inl ⟨rfl, rfl, rfl, rfl⟩
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      have hw : ({cntAddr r' g'} : Set Addr) = {gemmAddr r g s 0, gemmAddr r g s 1} := congrArg occWrites e
      have h0 : cntAddr r' g' ∈ ({gemmAddr r g s 0, gemmAddr r g s 1} : Set Addr) :=
        hw ▸ (rfl : cntAddr r' g' ∈ ({cntAddr r' g'} : Set Addr))
      rcases h0 with h1 | h2
      · exact gemmAddr_ne_cntAddr _ _ _ _ _ _ h1.symm
      · exact gemmAddr_ne_cntAddr _ _ _ _ _ _ h2.symm)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by
      have ha : cons r' g' = prod r g s := congrArg Occurrence.owner e
      exact prod_ne_cons _ _ _ _ _ ha.symm)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by
      have ha : reduce r' = prod r g s := congrArg Occurrence.owner e
      exact prod_ne_red _ _ _ _ ha.symm)
  refine
    { pending_nil := hInv.pending_nil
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
        · exact Or.inl (by rw [hSetEq]; exact h0)
        · exact Or.inr (by rw [hSetEq]; exact h1)
      red_grid0_requires_sig := hInv.red_grid0_requires_sig
      red_grid1_requires_sig := hInv.red_grid1_requires_sig
      red_k11Acq_requires_peerRel := hInv.red_k11Acq_requires_peerRel
      mem_cnt := fun r' g' => by
        rw [hCellNe _ (gemmAddr_ne_cntAddr _ _ _ _ _ _).symm (gemmAddr_ne_cntAddr _ _ _ _ _ _).symm]
        simp only [expectedCnt, hDoneEq, hRmwEq]; exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [hCellNe _ (gemmAddr_ne_flagAddr _ _ _ _ _ _).symm (gemmAddr_ne_flagAddr _ _ _ _ _ _).symm]
        simp only [hSetEq]; exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          fin_cases col
          · have hne : gemmAddr r' g' s' 0 ≠ gemmAddr r' g' s' 1 := fun h => by cases (gemmAddr_inj h).2.2.2
            simp [mem', DistState.putCell, Function.update_of_ne hne]
          · simp [mem', DistState.putCell]
        · have h0 : gemmAddr r' g' s' col ≠ gemmAddr r g s 0 := fun h => by
            have := gemmAddr_inj h; exact heq ⟨this.1, this.2.1, this.2.2.1⟩
          have h1 : gemmAddr r' g' s' col ≠ gemmAddr r g s 1 := fun h => by
            have := gemmAddr_inj h; exact heq ⟨this.1, this.2.1, this.2.2.1⟩
          rw [hCellNe _ h0 h1]
          simp only [PhaseState.updP, heq, ↓reduceIte] at hst
          exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hc => by
        rw [hCellNe _ (gemmAddr_ne_symmAddr _ _ _ _ _ _ _).symm (gemmAddr_ne_symmAddr _ _ _ _ _ _ _).symm]
        exact hInv.mem_symm r' g' col hc
      mem_gridFlag := fun r' g' => by
        rw [hCellNe _ (gemmAddr_ne_gridFlagAddr _ _ _ _ _ _).symm (gemmAddr_ne_gridFlagAddr _ _ _ _ _ _).symm]
        exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        rw [hCellNe _ (gemmAddr_ne_k11Addr _ _ _ _ _ _).symm (gemmAddr_ne_k11Addr _ _ _ _ _ _).symm]
        exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        rw [hCellNe _ (gemmAddr_ne_k11Addr _ _ _ _ _ _).symm (gemmAddr_ne_k11Addr _ _ _ _ _ _).symm]
        exact hInv.mem_k11_off r'
      mem_out := fun r' col hr => by
        rw [hCellNe _ (gemmAddr_ne_outAddr _ _ _ _ _ _).symm (gemmAddr_ne_outAddr _ _ _ _ _ _).symm]
        exact hInv.mem_out r' col hr
      mem_frame := fun p hnd => by
        have h0 : p ≠ gemmAddr r g s 0 := fun e => hnd (e ▸ isD4_gemm r g s 0)
        have h1 : p ≠ gemmAddr r g s 1 := fun e => hnd (e ▸ isD4_gemm r g s 1)
        rw [hCellNe p h0 h1]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun r' g' s' => ⟨fun h => by
              simp only [PhaseState.updP]; split; rfl; exact h,
              fun h => by rw [hRmwEq]; exact h,
              fun h => by rw [hSetEq]; exact h,
              fun h => by
                have := hDoneEq r' g' s'; simpa [beq_iff_eq, h] using this⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun _ => ⟨id, id, id, id, id⟩)
        · exact .prodStore r g s (by simp [PhaseState.updP, ProdPhase.isPostStore])
      hb_store_rmw := fun r' g' s' hrmw => by
        rw [hRmwEq] at hrmw
        obtain ⟨j, hj, hall⟩ := hInv.hb_store_rmw r' g' s' hrmw
        refine ⟨j, getElem?_at_append_left_of_some hj, fun i hi => ?_⟩
        rcases hOldStore i r' g' s' hi with ⟨rfl, rfl, rfl, _⟩ | hiOld
        · rw [hP0] at hrmw; cases hrmw
        · exact (hall i hiOld).mono_append _
      hb_rmw_win := fun r' g' s' hwin => by
        rw [hWinEq] at hwin
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_rmw_win r' g' s' hwin
        refine ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (h1 i (hOldRmw i r' g' (otherFin s') hi)).mono_append _,
          fun s'' i hi => ?_⟩
        rcases hOldStore i r' g' s'' hi with ⟨rfl, rfl, rfl, _⟩ | hiOld
        · by_cases hss : s'' = s'
          · subst hss; rw [hp] at hwin; cases hwin
          · have hoth : otherFin s' = s'' := otherFin_of_ne hss
            have hl := hInv.prod_win_other_loser r' g' s' hwin
            rw [hoth, hp] at hl; cases hl
        · exact (h2 s'' i hiOld).mono_append _
      hb_win_set := fun r' g' s' hset => by
        rw [hSetEq] at hset
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        refine ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (h1 s'' i (hOldRmw i r' g' s'' hi)).mono_append _,
          fun s'' i hi => ?_⟩
        rcases hOldStore i r' g' s'' hi with ⟨rfl, rfl, rfl, _⟩ | hiOld
        · have hns := p0_implies_neither_postSet hInv hp
          fin_cases s'
          · change (ph.stP r' g' 0).isPostSet = true at hset; rw [hns.1] at hset; cases hset
          · change (ph.stP r' g' 1).isPostSet = true at hset; rw [hns.2] at hset; cases hset
        · exact (h2 s'' i hiOld).mono_append _
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj =>
        (hInv.hb_rmw_reset r' g' s1 s2 i j (hOldRmw i r' g' s2 hi) (hOldReset j r' g' s1 hj)).mono_append _
      hb_set_consWait := fun r' g' hc => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_set_consWait r' g' hc
        refine ⟨j, getElem?_at_append_left_of_some hj, fun s'' i hi => ?_⟩
        rcases hOldStore i r' g' s'' hi with ⟨rfl, rfl, rfl, _⟩ | hiOld
        · change (ph.stC r' g').isPostWait = true at hc; rw [hNoWait] at hc; cases hc
        · exact (hall s'' i hiOld).mono_append _
      hb_store_scatter := fun r' g' s'' i j hi hj => by
        have hjOld := hOldScatter j r' g' hj
        rcases hOldStore i r' g' s'' hi with ⟨rfl, rfl, rfl, _⟩ | hiOld
        · have hsc := occ_atScatter_implies_postScatter hInv hjOld
          rw [hNoScat] at hsc; cases hsc
        · exact (hInv.hb_store_scatter r' g' s'' i j hiOld hjOld).mono_append _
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
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

private theorem step_prodReset {vals s₀ ph c} {r g s : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hp : ph.stP r g s = .p6_winReset) :
    let mem' := c.mem.putCell (cntAddr r g) (.of .nat 0)
    let occ : Occurrence := .segment (prod r g s) ∅ {cntAddr r g}
    InvAt vals s₀ (ph.updP r g s .p7_winDone)
      ⟨⟨mem', c.history ++ [occ], c.pending⟩,
        Function.update c.pc (prod r g s) none⟩ := by
  intro mem' occ
  have hNeOcc : ∀ i y, (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y := fun i y h hne => by
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
    · exact h1
    · exact (hne rfl).elim
  have hCellNe : ∀ p, p ≠ cntAddr r g → mem'.cell p = c.mem.cell p := fun p hne => by
    simp [mem', DistState.putCell, Function.update_of_ne hne]
  have hStoreEq : ∀ r' g' s', ((ph.updP r g s .p7_winDone).stP r' g' s').isPostStore = (ph.stP r' g' s').isPostStore := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostStore]
    · rfl
  have hRmwEq : ∀ r' g' s', ((ph.updP r g s .p7_winDone).stP r' g' s').isPostRmw = (ph.stP r' g' s').isPostRmw := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostRmw]
    · rfl
  have hLoserEq : ∀ r' g' s', ((ph.updP r g s .p7_winDone).stP r' g' s').isLoser = (ph.stP r' g' s').isLoser := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isLoser]
    · rfl
  have hWinEq : ∀ r' g' s', ((ph.updP r g s .p7_winDone).stP r' g' s').isWinner = (ph.stP r' g' s').isWinner := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isWinner]
    · rfl
  have hSetEq : ∀ r' g' s', ((ph.updP r g s .p7_winDone).stP r' g' s').isPostSet = (ph.stP r' g' s').isPostSet := by
    intro r' g' s'; simp only [PhaseState.updP]; split
    · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq; simp [hp, ProdPhase.isPostSet]
    · rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      have hw : ({gemmAddr r' g' s' 0, gemmAddr r' g' s' 1} : Set Addr) = {cntAddr r g} := congrArg occWrites e
      have h0 : gemmAddr r' g' s' 0 ∈ ({cntAddr r g} : Set Addr) :=
        hw ▸ (Or.inl rfl : gemmAddr r' g' s' 0 ∈ _)
      exact gemmAddr_ne_cntAddr _ _ _ _ _ _ h0)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by
      have ha : cons r' g' = prod r g s := congrArg Occurrence.owner e
      exact prod_ne_cons _ _ _ _ _ ha.symm)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by
      have ha : reduce r' = prod r g s := congrArg Occurrence.owner e
      exact prod_ne_red _ _ _ _ ha.symm)
  refine
    { pending_nil := hInv.pending_nil
      pc_prod := fun r' g' s' => by
        by_cases heq : r' = r ∧ g' = g ∧ s' = s
        · obtain ⟨rfl, rfl, rfl⟩ := heq; simp [PhaseState.updP, Function.update_self, ProdPhase.cursor]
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
        · exact Or.inl (by rw [hSetEq]; exact h0)
        · exact Or.inr (by rw [hSetEq]; exact h1)
      red_grid0_requires_sig := hInv.red_grid0_requires_sig
      red_grid1_requires_sig := hInv.red_grid1_requires_sig
      red_k11Acq_requires_peerRel := hInv.red_k11Acq_requires_peerRel
      mem_cnt := fun r' g' => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq
          fin_cases s <;> simp [mem', DistState.putCell, PhaseState.updP, expectedCnt]
        · have hne : cntAddr r' g' ≠ cntAddr r g := fun h => heq (cntAddr_inj h)
          rw [hCellNe _ hne]
          have h0 : (ph.updP r g s .p7_winDone).stP r' g' 0 = ph.stP r' g' 0 := by
            simp only [PhaseState.updP]; split
            · rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim
            · rfl
          have h1 : (ph.updP r g s .p7_winDone).stP r' g' 1 = ph.stP r' g' 1 := by
            simp only [PhaseState.updP]; split
            · rename_i h; exact (heq ⟨h.1, h.2.1⟩).elim
            · rfl
          rw [h0, h1]; exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [hCellNe _ (cntAddr_ne_flagAddr _ _ _ _).symm]
        simp only [hSetEq]; exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [hCellNe _ (gemmAddr_ne_cntAddr _ _ _ _ _ _)]
        rw [hStoreEq] at hst; exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hc => by
        rw [hCellNe _ (cntAddr_ne_symmAddr _ _ _ _ _).symm]
        exact hInv.mem_symm r' g' col hc
      mem_gridFlag := fun r' g' => by
        rw [hCellNe _ (cntAddr_ne_gridFlagAddr _ _ _ _).symm]
        exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        rw [hCellNe _ (cntAddr_ne_k11Addr _ _ _ _).symm]
        exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        rw [hCellNe _ (cntAddr_ne_k11Addr _ _ _ _).symm]
        exact hInv.mem_k11_off r'
      mem_out := fun r' col hr => by
        rw [hCellNe _ (cntAddr_ne_outAddr _ _ _ _).symm]
        exact hInv.mem_out r' col hr
      mem_frame := fun p hnd => by
        have hne : p ≠ cntAddr r g := fun e => hnd (e ▸ isD4_cnt r g)
        rw [hCellNe p hne]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun r' g' s' => ⟨fun h => by rw [hStoreEq]; exact h,
              fun h => by rw [hRmwEq]; exact h,
              fun h => by rw [hSetEq]; exact h,
              fun h => by simp only [PhaseState.updP]; split; rfl; exact h⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun _ => ⟨id, id, id, id, id⟩)
        · exact .prodReset r g s (by simp [PhaseState.updP])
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
        rw [hSetEq] at hset
        obtain ⟨j, hj, h1, h2⟩ := hInv.hb_win_set r' g' s' hset
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun s'' i hi => (h1 s'' i (hOldRmw i r' g' s'' hi)).mono_append _,
          fun s'' i hi => (h2 s'' i (hOldStore i r' g' s'' hi)).mono_append _⟩
      hb_rmw_reset := fun r' g' s1 s2 i j hi hj => by
        have hiOld := hOldRmw i r' g' s2 hi
        rcases (getElem?_append_single _ _ _ _).mp hj with ⟨_, hjOld⟩ | ⟨rfl, heq⟩
        · exact (hInv.hb_rmw_reset r' g' s1 s2 i j hiOld hjOld).mono_append _
        · have ha : prod r' g' s1 = prod r g s := congrArg Occurrence.owner heq
          obtain ⟨rfl, rfl, rfl⟩ := prod_inj ha
          obtain ⟨k, hk, hRmwSet, _⟩ := hInv.hb_win_set r' g' s1 (by simp [hp, ProdPhase.isPostSet])
          have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
          have h1 : D4HB (c.history ++ [occ]) i k := (hRmwSet s2 i hiOld).mono_append _
          have h2 : D4HB (c.history ++ [occ]) k c.history.length :=
            .po (a := prod r' g' s1) hkLt (getElem?_at_append_left_of_some hk) (getElem?_at_len c.history occ)
              rfl rfl
          exact .trans h1 h2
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
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

private theorem step_consScatter {vals s₀ ph c} {r g : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hc : ph.stC r g = .c2_scatter) :
    let mem' := (c.mem.putCell (symmAddr g r 0) (.of .bf16 (some (vals r g 0 0 + vals r g 1 0)))).putCell
      (symmAddr g r 1) (.of .bf16 (some (vals r g 0 1 + vals r g 1 1)))
    let occ : Occurrence := .segment (cons r g)
      {gemmAddr r g 0 0, gemmAddr r g 1 0, gemmAddr r g 0 1, gemmAddr r g 1 1}
      {symmAddr g r 0, symmAddr g r 1}
    InvAt vals s₀ (ph.updC r g .c3_sig)
      ⟨⟨mem', c.history ++ [occ], c.pending⟩,
        Function.update c.pc (cons r g) (ConsPhase.c3_sig.cursor r g)⟩ := by
  intro mem' occ
  have hNoSig : (ph.stC r g).isPostSig = false := by simp [hc, ConsPhase.isPostSig]
  have hNeOcc : ∀ i y, (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y := fun i y h hne => by
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
    · exact h1
    · exact (hne rfl).elim
  have hCellNe : ∀ p, p ≠ symmAddr g r 0 → p ≠ symmAddr g r 1 → mem'.cell p = c.mem.cell p := fun p h0 h1 => by
    simp [mem', DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
  have hWaitEq : ∀ r' g', ((ph.updC r g .c3_sig).stC r' g').isPostWait = (ph.stC r' g').isPostWait := by
    intro r' g'; simp only [PhaseState.updC]; split
    · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; simp [hc, ConsPhase.isPostWait]
    · rfl
  have hSigEq : ∀ r' g', ((ph.updC r g .c3_sig).stC r' g').isPostSig = (ph.stC r' g').isPostSig := by
    intro r' g'; simp only [PhaseState.updC]; split
    · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; simp [hc, ConsPhase.isPostSig]
    · rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      have ha : prod r' g' s' = cons r g := congrArg Occurrence.owner e
      exact prod_ne_cons _ _ _ _ _ ha)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      have ha : prod r' g' s' = cons r g := congrArg Occurrence.owner e
      exact prod_ne_cons _ _ _ _ _ ha)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' →
      (r' = r ∧ g' = g ∧ i = c.history.length) ∨ atScatter c.history i r' g' := by
    intro i r' g' h
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨rfl, heq⟩
    · exact Or.inr h1
    · have ha : cons r' g' = cons r g := congrArg Occurrence.owner heq
      obtain ⟨rfl, rfl⟩ := cons_inj ha
      exact Or.inl ⟨rfl, rfl, rfl⟩
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldRedSum : ∀ i r', atRedSum (c.history ++ [occ]) i r' → atRedSum c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by
      have ha : reduce r' = cons r g := congrArg Occurrence.owner e
      exact cons_ne_red _ _ _ ha.symm)
  refine
    { pending_nil := hInv.pending_nil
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
        rw [hWaitEq] at hw; exact hInv.cons_wait_requires_set r' g' hw
      red_grid0_requires_sig := fun r' hr => by rw [hSigEq]; exact hInv.red_grid0_requires_sig r' hr
      red_grid1_requires_sig := fun r' hr => by rw [hSigEq]; exact hInv.red_grid1_requires_sig r' hr
      red_k11Acq_requires_peerRel := hInv.red_k11Acq_requires_peerRel
      mem_cnt := fun r' g' => by
        rw [hCellNe _ (cntAddr_ne_symmAddr _ _ _ _ _) (cntAddr_ne_symmAddr _ _ _ _ _)]
        exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [hCellNe _ (flagAddr_ne_symmAddr _ _ _ _ _) (flagAddr_ne_symmAddr _ _ _ _ _)]
        exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [hCellNe _ (gemmAddr_ne_symmAddr _ _ _ _ _ _ _) (gemmAddr_ne_symmAddr _ _ _ _ _ _ _)]
        exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hsc => by
        by_cases heq : r' = r ∧ g' = g
        · obtain ⟨rfl, rfl⟩ := heq
          fin_cases col
          · have hne : symmAddr g' r' 0 ≠ symmAddr g' r' 1 := fun h => by cases (symmAddr_inj h).2.2
            simp [mem', DistState.putCell, Function.update_of_ne hne]
          · simp [mem', DistState.putCell]
        · have h0 : symmAddr g' r' col ≠ symmAddr g r 0 := fun h => by
            have := symmAddr_inj h; exact heq ⟨this.2.1, this.1⟩
          have h1 : symmAddr g' r' col ≠ symmAddr g r 1 := fun h => by
            have := symmAddr_inj h; exact heq ⟨this.2.1, this.1⟩
          rw [hCellNe _ h0 h1]
          simp only [PhaseState.updC, heq, ↓reduceIte] at hsc
          exact hInv.mem_symm r' g' col hsc
      mem_gridFlag := fun r' g' => by
        rw [hCellNe _ (symmAddr_ne_gridFlagAddr _ _ _ _ _).symm (symmAddr_ne_gridFlagAddr _ _ _ _ _).symm]
        rw [hSigEq]; exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        rw [hCellNe _ (symmAddr_ne_k11Addr _ _ _ _ _).symm (symmAddr_ne_k11Addr _ _ _ _ _).symm]
        exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        rw [hCellNe _ (symmAddr_ne_k11Addr _ _ _ _ _).symm (symmAddr_ne_k11Addr _ _ _ _ _).symm]
        exact hInv.mem_k11_off r'
      mem_out := fun r' col hr => by
        rw [hCellNe _ (symmAddr_ne_outAddr _ _ _ _ _).symm (symmAddr_ne_outAddr _ _ _ _ _).symm]
        exact hInv.mem_out r' col hr
      mem_frame := fun p hnd => by
        have h0 : p ≠ symmAddr g r 0 := fun e => hnd (e ▸ isD4_symm g r 0)
        have h1 : p ≠ symmAddr g r 1 := fun e => hnd (e ▸ isD4_symm g r 1)
        rw [hCellNe p h0 h1]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun _ _ _ => ⟨id, id, id, id⟩)
            (fun r' g' => ⟨fun h => by rw [hWaitEq]; exact h,
              fun h => by simp only [PhaseState.updC]; split; rfl; exact h,
              fun h => by rw [hSigEq]; exact h⟩)
            (fun _ => ⟨id, id, id, id, id⟩)
        · exact .consScatter r g (by simp [PhaseState.updC, ConsPhase.isPostScatter])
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
      hb_store_scatter := fun r' g' s'' i j hi hj => by
        have hiOld := hOldStore i r' g' s'' hi
        rcases hOldScatter j r' g' hj with ⟨rfl, rfl, rfl⟩ | hjOld
        · obtain ⟨k, hk, hStWait⟩ := hInv.hb_set_consWait r' g' (by simp [hc, ConsPhase.isPostWait])
          have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
          have h1 : D4HB (c.history ++ [occ]) i k := (hStWait s'' i hiOld).mono_append _
          have h2 : D4HB (c.history ++ [occ]) k c.history.length :=
            .po (a := cons r' g') hkLt (getElem?_at_append_left_of_some hk) (getElem?_at_len c.history occ)
              rfl rfl
          exact .trans h1 h2
        · exact (hInv.hb_store_scatter r' g' s'' i j hiOld hjOld).mono_append _
      hb_scatter_gridSig := fun r' g' hsig => by
        rw [hSigEq] at hsig
        obtain ⟨j, hj, hall⟩ := hInv.hb_scatter_gridSig r' g' hsig
        refine ⟨j, getElem?_at_append_left_of_some hj, fun i hi => ?_⟩
        rcases hOldScatter i r' g' hi with ⟨rfl, rfl, _⟩ | hiOld
        · rw [hNoSig] at hsig; cases hsig
        · exact (hall i hiOld).mono_append _
      hb_gridSig_redGrid0 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid0 r' hr
        refine ⟨j, getElem?_at_append_left_of_some hj, fun i hi => ?_⟩
        rcases hOldScatter i r' 0 hi with ⟨rfl, hg0, _⟩ | hiOld
        · have hs0 := hInv.red_grid0_requires_sig r' hr
          rw [hg0, hNoSig] at hs0; cases hs0
        · exact (hall i hiOld).mono_append _
      hb_gridSig_redGrid1 := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_gridSig_redGrid1 r' hr
        refine ⟨j, getElem?_at_append_left_of_some hj, fun i hi => ?_⟩
        rcases hOldScatter i r' 1 hi with ⟨rfl, hg1, _⟩ | hiOld
        · have hs1 := hInv.red_grid1_requires_sig r' hr
          rw [hg1, hNoSig] at hs1; cases hs1
        · exact (hall i hiOld).mono_append _
      hb_redGrid_k11Rel := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_redGrid_k11Rel r' hr
        refine ⟨j, getElem?_at_append_left_of_some hj, fun g' i hi => ?_⟩
        rcases hOldScatter i r' g' hi with ⟨rfl, rfl, _⟩ | hiOld
        · have hpg := postK11Rel_implies_postGrid hr
          fin_cases g'
          · have hs0 := hInv.red_grid0_requires_sig r' hpg.1
            have hns : (ph.stC r' 0).isPostSig = false := hNoSig; rw [hns] at hs0; cases hs0
          · have hs1 := hInv.red_grid1_requires_sig r' hpg.2
            have hns : (ph.stC r' 1).isPostSig = false := hNoSig; rw [hns] at hs1; cases hs1
        · exact (hall g' i hiOld).mono_append _
      hb_k11Rel_k11Acq := fun r' hr => by
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' hr
        refine ⟨j, getElem?_at_append_left_of_some hj, fun i hi => ?_⟩
        rcases hOldScatter i (otherRank r') r' hi with ⟨h1, h2, _⟩ | hiOld
        · have hpeer := hInv.red_k11Acq_requires_peerRel r' hr
          have hpg := postK11Rel_implies_postGrid hpeer
          rw [h1] at hpg; rw [← h2] at hNoSig
          fin_cases r'
          · have hs0 := hInv.red_grid0_requires_sig r hpg.1
            have hns : (ph.stC r 0).isPostSig = false := hNoSig; rw [hns] at hs0; cases hs0
          · have hs1 := hInv.red_grid1_requires_sig r hpg.2
            have hns : (ph.stC r 1).isPostSig = false := hNoSig; rw [hns] at hs1; cases hs1
        · exact (hall i hiOld).mono_append _
      hb_scatter_redSum := fun src r' i j hi hj => by
        have hjOld := hOldRedSum j r' hj
        rcases hOldScatter i src r' hi with ⟨rfl, rfl, _⟩ | hiOld
        · have hdone := occ_atRedSum_implies_done hInv hjOld
          by_cases heq : src = r'
          · subst heq
            fin_cases src
            · have hs := hInv.red_grid0_requires_sig 0 (by have h0 : ph.stR 0 = .r9_done := hdone; rw [h0]; rfl)
              have hns : (ph.stC 0 0).isPostSig = false := hNoSig; rw [hns] at hs; cases hs
            · have hs := hInv.red_grid1_requires_sig 1 (by have h1 : ph.stR 1 = .r9_done := hdone; rw [h1]; rfl)
              have hns : (ph.stC 1 1).isPostSig = false := hNoSig; rw [hns] at hs; cases hs
          · have hoth : src = otherRank r' := (otherRank_of_ne heq).symm
            have hpeer := hInv.red_k11Acq_requires_peerRel r' (by simp [hdone, RedPhase.isPostK11Acq])
            rw [← hoth] at hpeer
            have hpg := postK11Rel_implies_postGrid hpeer
            fin_cases r'
            · have hs := hInv.red_grid0_requires_sig src hpg.1
              have hns : (ph.stC src 0).isPostSig = false := hNoSig; rw [hns] at hs; cases hs
            · have hs := hInv.red_grid1_requires_sig src hpg.2
              have hns : (ph.stC src 1).isPostSig = false := hNoSig; rw [hns] at hs; cases hs
        · exact (hInv.hb_scatter_redSum src r' i j hiOld hjOld).mono_append _
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 =>
        hInv.uniq_rmw r' g' s' i1 i2 (hOldRmw i1 r' g' s' h1) (hOldRmw i2 r' g' s' h2)
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

private theorem step_redSum {vals s₀ ph c} {r : Fin 2}
    (hInv : InvAt vals s₀ ph c) (hr : ph.stR r = .r8_sum) :
    let v0 := (vals 0 r 0 0 + vals 0 r 1 0) + (vals 1 r 0 0 + vals 1 r 1 0)
    let v1 := (vals 0 r 0 1 + vals 0 r 1 1) + (vals 1 r 0 1 + vals 1 r 1 1)
    let mem' := (c.mem.putCell (outAddr r 0) (.of .bf16 (some v0))).putCell
      (outAddr r 1) (.of .bf16 (some v1))
    let occ : Occurrence := .segment (reduce r)
      {symmAddr r 0 0, symmAddr r 1 0, symmAddr r 0 1, symmAddr r 1 1}
      {outAddr r 0, outAddr r 1}
    InvAt vals s₀ (ph.updR r .r9_done)
      ⟨⟨mem', c.history ++ [occ], c.pending⟩,
        Function.update c.pc (reduce r) none⟩ := by
  intro v0 v1 mem' occ
  have hNeOcc : ∀ i y, (c.history ++ [occ])[i]? = some y → y ≠ occ → c.history[i]? = some y := fun i y h hne => by
    rcases (getElem?_append_single _ _ _ _).mp h with ⟨_, h1⟩ | ⟨_, rfl⟩
    · exact h1
    · exact (hne rfl).elim
  have hCellNe : ∀ p, p ≠ outAddr r 0 → p ≠ outAddr r 1 → mem'.cell p = c.mem.cell p := fun p h0 h1 => by
    simp [mem', DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
  have hG0Eq : ∀ r', ((ph.updR r .r9_done).stR r').isPostGrid0 = (ph.stR r').isPostGrid0 := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostGrid0]; rfl
  have hG1Eq : ∀ r', ((ph.updR r .r9_done).stR r').isPostGrid1 = (ph.stR r').isPostGrid1 := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostGrid1]; rfl
  have hRelEq : ∀ r', ((ph.updR r .r9_done).stR r').isPostK11Rel = (ph.stR r').isPostK11Rel := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostK11Rel]; rfl
  have hAcqEq : ∀ r', ((ph.updR r .r9_done).stR r').isPostK11Acq = (ph.stR r').isPostK11Acq := by
    intro r'; simp only [PhaseState.updR]; split; subst_vars; simp [hr, RedPhase.isPostK11Acq]; rfl
  have hOldStore : ∀ i r' g' s', atStore (c.history ++ [occ]) i r' g' s' → atStore c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      have ha : prod r' g' s' = reduce r := congrArg Occurrence.owner e
      exact prod_ne_red _ _ _ _ ha)
  have hOldRmw : ∀ i r' g' s', atRmw (c.history ++ [occ]) i r' g' s' → atRmw c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldSet : ∀ i r' g' s', atSet (c.history ++ [occ]) i r' g' s' → atSet c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldReset : ∀ i r' g' s', atReset (c.history ++ [occ]) i r' g' s' → atReset c.history i r' g' s' :=
    fun i r' g' s' h => hNeOcc i _ h (fun e => by
      have ha : prod r' g' s' = reduce r := congrArg Occurrence.owner e
      exact prod_ne_red _ _ _ _ ha)
  have hOldScatter : ∀ i r' g', atScatter (c.history ++ [occ]) i r' g' → atScatter c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by
      have ha : cons r' g' = reduce r := congrArg Occurrence.owner e
      exact cons_ne_red _ _ _ ha)
  have hOldGridSig : ∀ i r' g', atGridSig (c.history ++ [occ]) i r' g' → atGridSig c.history i r' g' :=
    fun i r' g' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  have hOldK11Rel : ∀ i r', atK11RelSet (c.history ++ [occ]) i r' → atK11RelSet c.history i r' :=
    fun i r' h => hNeOcc i _ h (fun e => by simp [occ] at e)
  refine
    { pending_nil := hInv.pending_nil
      pc_prod := fun r' g' s' => by
        simp [PhaseState.updR, Function.update_of_ne (prod_ne_red r' g' s' r), hInv.pc_prod]
      pc_cons := fun r' g' => by
        simp [PhaseState.updR, Function.update_of_ne (cons_ne_red r' g' r), hInv.pc_cons]
      pc_red := fun r' => by
        by_cases heq : r' = r
        · subst heq; simp [PhaseState.updR, Function.update_self, RedPhase.cursor]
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
        rw [hAcqEq] at h; rw [hRelEq]; exact hInv.red_k11Acq_requires_peerRel r' h
      mem_cnt := fun r' g' => by
        rw [hCellNe _ (cntAddr_ne_outAddr _ _ _ _) (cntAddr_ne_outAddr _ _ _ _)]
        exact hInv.mem_cnt r' g'
      mem_flag := fun r' g' => by
        rw [hCellNe _ (flagAddr_ne_outAddr _ _ _ _) (flagAddr_ne_outAddr _ _ _ _)]
        exact hInv.mem_flag r' g'
      mem_gemm := fun r' g' s' col hst => by
        rw [hCellNe _ (gemmAddr_ne_outAddr _ _ _ _ _ _) (gemmAddr_ne_outAddr _ _ _ _ _ _)]
        exact hInv.mem_gemm r' g' s' col hst
      mem_symm := fun r' g' col hsc => by
        rw [hCellNe _ (symmAddr_ne_outAddr _ _ _ _ _) (symmAddr_ne_outAddr _ _ _ _ _)]
        exact hInv.mem_symm r' g' col hsc
      mem_gridFlag := fun r' g' => by
        rw [hCellNe _ (gridFlagAddr_ne_outAddr _ _ _ _) (gridFlagAddr_ne_outAddr _ _ _ _)]
        exact hInv.mem_gridFlag r' g'
      mem_k11_diag := fun d => by
        rw [hCellNe _ (k11Addr_ne_outAddr _ _ _ _) (k11Addr_ne_outAddr _ _ _ _)]
        exact hInv.mem_k11_diag d
      mem_k11_off := fun r' => by
        rw [hCellNe _ (k11Addr_ne_outAddr _ _ _ _) (k11Addr_ne_outAddr _ _ _ _)]
        rw [hRelEq, hAcqEq]; exact hInv.mem_k11_off r'
      mem_out := fun r' col hdone => by
        by_cases heq : r' = r
        · subst heq
          fin_cases col
          · have hne : outAddr r' 0 ≠ outAddr r' 1 := fun h => by cases (outAddr_inj h).2
            simp [mem', DistState.putCell, Function.update_of_ne hne, v0]
          · simp [mem', DistState.putCell, v1]
        · have h0 : outAddr r' col ≠ outAddr r 0 := fun h => heq (outAddr_inj h).1
          have h1 : outAddr r' col ≠ outAddr r 1 := fun h => heq (outAddr_inj h).1
          rw [hCellNe _ h0 h1]
          simp only [PhaseState.updR, heq, ↓reduceIte] at hdone
          exact hInv.mem_out r' col hdone
      mem_frame := fun p hnd => by
        have h0 : p ≠ outAddr r 0 := fun e => hnd (e ▸ isD4_out r 0)
        have h1 : p ≠ outAddr r 1 := fun e => hnd (e ▸ isD4_out r 1)
        rw [hCellNe p h0 h1]; exact hInv.mem_frame p hnd
      hist_kind := fun i x hx => by
        rcases (getElem?_append_single _ _ _ _).mp hx with ⟨_, h1⟩ | ⟨_, rfl⟩
        · exact (hInv.hist_kind i x h1).mono
            (fun _ _ _ => ⟨id, id, id, id⟩)
            (fun _ _ => ⟨id, id, id⟩)
            (fun r' => ⟨fun h => by rw [hG0Eq]; exact h,
              fun h => by rw [hG1Eq]; exact h,
              fun h => by rw [hRelEq]; exact h,
              fun h => by rw [hAcqEq]; exact h,
              fun h => by simp only [PhaseState.updR]; split; rfl; exact h⟩)
        · exact .redSum r (by simp [PhaseState.updR])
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
        rw [hAcqEq] at h
        obtain ⟨j, hj, hall⟩ := hInv.hb_k11Rel_k11Acq r' h
        exact ⟨j, getElem?_at_append_left_of_some hj,
          fun i hi => (hall i (hOldScatter i (otherRank r') r' hi)).mono_append _⟩
      hb_scatter_redSum := fun src r' i j hi hj => by
        have hiOld := hOldScatter i src r' hi
        rcases (getElem?_append_single _ _ _ _).mp hj with ⟨_, hjOld⟩ | ⟨rfl, heq⟩
        · exact (hInv.hb_scatter_redSum src r' i j hiOld hjOld).mono_append _
        · have ha : reduce r' = reduce r := congrArg Occurrence.owner heq
          obtain rfl := red_inj ha
          by_cases hsr : src = r'
          · subst hsr
            fin_cases src
            · obtain ⟨k, hk, hSc⟩ := hInv.hb_gridSig_redGrid0 0 (by
                have h0 : ph.stR 0 = .r8_sum := hr; rw [h0]; rfl)
              have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
              exact .trans ((hSc i hiOld).mono_append _)
                (.po (a := reduce 0) hkLt (getElem?_at_append_left_of_some hk) (getElem?_at_len c.history occ)
                  rfl rfl)
            · obtain ⟨k, hk, hSc⟩ := hInv.hb_gridSig_redGrid1 1 (by
                have h1 : ph.stR 1 = .r8_sum := hr; rw [h1]; rfl)
              have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
              exact .trans ((hSc i hiOld).mono_append _)
                (.po (a := reduce 1) hkLt (getElem?_at_append_left_of_some hk) (getElem?_at_len c.history occ)
                  rfl rfl)
          · have hoth : src = otherRank r' := (otherRank_of_ne hsr).symm
            subst hoth
            obtain ⟨k, hk, hSc⟩ := hInv.hb_k11Rel_k11Acq r' (by simp [hr, RedPhase.isPostK11Acq])
            have hkLt : k < c.history.length := (List.getElem?_eq_some_iff.mp hk).1
            exact .trans ((hSc i hiOld).mono_append _)
              (.po (a := reduce r') hkLt (getElem?_at_append_left_of_some hk) (getElem?_at_len c.history occ)
                rfl rfl)
      uniq_rmw := fun r' g' s' i1 i2 h1 h2 =>
        hInv.uniq_rmw r' g' s' i1 i2 (hOldRmw i1 r' g' s' h1) (hOldRmw i2 r' g' s' h2)
      uniq_set := fun r' g' s1 s2 i1 i2 h1 h2 =>
        hInv.uniq_set r' g' s1 s2 i1 i2 (hOldSet i1 r' g' s1 h1) (hOldSet i2 r' g' s2 h2)
      uniq_gridSig := fun r' g' i1 i2 h1 h2 =>
        hInv.uniq_gridSig r' g' i1 i2 (hOldGridSig i1 r' g' h1) (hOldGridSig i2 r' g' h2)
      uniq_k11RelSet := fun r' i1 i2 h1 h2 =>
        hInv.uniq_k11RelSet r' i1 i2 (hOldK11Rel i1 r' h1) (hOldK11Rel i2 r' h2) }

private theorem pc_updP_eq {vals s₀ ph c} (hInv : InvAt vals s₀ ph c) (r g s : Fin 2) (p' : ProdPhase) :
    ∀ x, Function.update c.pc (prod r g s) (p'.cursor r g s) x =
      match prodLookup x with
      | some (r', g', s') => ((ph.updP r g s p').stP r' g' s').cursor r' g' s'
      | none => match consLookup x with
        | some (r', g') => (ph.stC r' g').cursor r' g'
        | none => match redLookup x with
          | some r' => (ph.stR r').cursor r'
          | none => none := by
  intro x
  by_cases hx : x = prod r g s
  · subst hx; simp [Function.update_self, prodLookup_prod, PhaseState.updP]
  · rw [Function.update_of_ne hx]
    cases hpx : prodLookup x with
    | some v =>
      have hxv := prodLookup_eq_some hpx; subst hxv
      have hne : ¬ (v.1 = r ∧ v.2.1 = g ∧ v.2.2 = s) :=
        fun ⟨e1, e2, e3⟩ => hx (by subst e1; subst e2; subst e3; rfl)
      simp [PhaseState.updP, hne, hInv.pc_prod]
    | none =>
      cases hcx : consLookup x with
      | some v => have hxv := consLookup_eq_some hcx; subst hxv; exact hInv.pc_cons _ _
      | none =>
        cases hrx : redLookup x with
        | some v => have hxv := redLookup_eq_some hrx; subst hxv; exact hInv.pc_red _
        | none =>
            exact hInv.pc_other x
              (fun r' g' s' e => by subst e; simp [prodLookup_prod] at hpx)
              (fun r' g' e => by subst e; simp [consLookup_cons] at hcx)
              (fun r' e => by subst e; simp [redLookup_red] at hrx)

private theorem pc_updC_eq {vals s₀ ph c} (hInv : InvAt vals s₀ ph c) (r g : Fin 2) (p' : ConsPhase) :
    ∀ x, Function.update c.pc (cons r g) (p'.cursor r g) x =
      match prodLookup x with
      | some (r', g', s') => (ph.stP r' g' s').cursor r' g' s'
      | none => match consLookup x with
        | some (r', g') => ((ph.updC r g p').stC r' g').cursor r' g'
        | none => match redLookup x with
          | some r' => (ph.stR r').cursor r'
          | none => none := by
  intro x
  by_cases hx : x = cons r g
  · subst hx; simp [Function.update_self, prodLookup_cons, consLookup_cons, PhaseState.updC]
  · rw [Function.update_of_ne hx]
    cases hpx : prodLookup x with
    | some v => have hxv := prodLookup_eq_some hpx; subst hxv; exact hInv.pc_prod _ _ _
    | none =>
      cases hcx : consLookup x with
      | some v =>
        have hxv := consLookup_eq_some hcx; subst hxv
        have hne : ¬ (v.1 = r ∧ v.2 = g) := fun ⟨e1, e2⟩ => hx (by subst e1; subst e2; rfl)
        simp [PhaseState.updC, hne, hInv.pc_cons]
      | none =>
        cases hrx : redLookup x with
        | some v => have hxv := redLookup_eq_some hrx; subst hxv; exact hInv.pc_red _
        | none =>
            exact hInv.pc_other x
              (fun r' g' s' e => by subst e; simp [prodLookup_prod] at hpx)
              (fun r' g' e => by subst e; simp [consLookup_cons] at hcx)
              (fun r' e => by subst e; simp [redLookup_red] at hrx)

private theorem pc_updR_eq {vals s₀ ph c} (hInv : InvAt vals s₀ ph c) (r : Fin 2) (p' : RedPhase) :
    ∀ x, Function.update c.pc (reduce r) (p'.cursor r) x =
      match prodLookup x with
      | some (r', g', s') => (ph.stP r' g' s').cursor r' g' s'
      | none => match consLookup x with
        | some (r', g') => (ph.stC r' g').cursor r' g'
        | none => match redLookup x with
          | some r' => ((ph.updR r p').stR r').cursor r'
          | none => none := by
  intro x
  by_cases hx : x = reduce r
  · subst hx; simp [Function.update_self, prodLookup_red, consLookup_red, redLookup_red, PhaseState.updR]
  · rw [Function.update_of_ne hx]
    cases hpx : prodLookup x with
    | some v => have hxv := prodLookup_eq_some hpx; subst hxv; exact hInv.pc_prod _ _ _
    | none =>
      cases hcx : consLookup x with
      | some v => have hxv := consLookup_eq_some hcx; subst hxv; exact hInv.pc_cons _ _
      | none =>
        cases hrx : redLookup x with
        | some v =>
          have hxv := redLookup_eq_some hrx; subst hxv
          have hne : v ≠ r := fun e => hx (by subst e; rfl)
          simp [PhaseState.updR, hne, hInv.pc_red]
        | none =>
            exact hInv.pc_other x
              (fun r' g' s' e => by subst e; simp [prodLookup_prod] at hpx)
              (fun r' g' e => by subst e; simp [consLookup_cons] at hcx)
              (fun r' e => by subst e; simp [redLookup_red] at hrx)

private theorem readBF16Real?_of (v : ℝ) : readBF16Real? (.of .bf16 (some v)) = some v := rfl

/-- Preservation of `InvAt` across any `Step.segment` of the repaired D4 launch. -/
theorem inv_step_segment {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} {a : Agent} {pc : PC} {seg : Segment}
    {mem : DistState}
    (hInv : InvAt vals s₀ ph c)
    (atPC : c.pc a = some (.ready pc))
    (code : ((launch Bool.true reach w vals).program a).segment pc = seg)
    (hRun : seg.run c.mem = some mem) :
    ∃ ph', InvAt vals s₀ ph'
      ⟨⟨mem, c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)], c.pending⟩,
        Function.update c.pc a (((launch Bool.true reach w vals).program a).next pc mem).cursor⟩ := by
  cases hp : prodLookup a with
  | some u =>
    rcases u with ⟨r, g, s⟩
    have ha := prodLookup_eq_some hp; subst ha
    have hpc := hInv.pc_prod r g s
    rw [atPC] at hpc
    cases hst : ph.stP r g s <;> rw [hst] at hpc <;> simp [ProdPhase.cursor] at hpc
    · -- p0_store
      subst hpc
      simp only [launch_prog_prod, prodProg] at code ⊢; subst code
      simp only [prodStoreSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
      exact ⟨ph.updP r g s .p1_rmw, step_prodStore hInv hst⟩
    · -- p2_loserFin
      subst hpc
      simp only [launch_prog_prod, prodProg] at code ⊢; subst code
      simp only [idleSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
      refine ⟨ph.updP r g s .p3_loserDone,
        inv_of_idle_segment hInv (pc_updP_eq hInv r g s .p3_loserDone) ?_
          (fun _ _ => ⟨rfl, rfl, rfl⟩) (fun _ => ⟨rfl, rfl, rfl, rfl, rfl⟩)⟩
      intro r' g' s'; simp only [PhaseState.updP]; split
      · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq
        simp [hst, ProdPhase.isPostStore, ProdPhase.isPostRmw, ProdPhase.isLoser, ProdPhase.isWinner, ProdPhase.isPostSet]
      · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    · -- p4_winSet
      subst hpc
      simp only [launch_prog_prod, prodProg] at code ⊢; subst code
      simp only [idleSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
      refine ⟨ph.updP r g s .p5_winWaitSet,
        inv_of_idle_segment hInv (pc_updP_eq hInv r g s .p5_winWaitSet) ?_
          (fun _ _ => ⟨rfl, rfl, rfl⟩) (fun _ => ⟨rfl, rfl, rfl, rfl, rfl⟩)⟩
      intro r' g' s'; simp only [PhaseState.updP]; split
      · rename_i heq; obtain ⟨rfl, rfl, rfl⟩ := heq
        simp [hst, ProdPhase.isPostStore, ProdPhase.isPostRmw, ProdPhase.isLoser, ProdPhase.isWinner, ProdPhase.isPostSet]
      · exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    · -- p6_winReset
      subst hpc
      simp only [launch_prog_prod, prodProg] at code ⊢; subst code
      simp only [prodResetSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
      exact ⟨ph.updP r g s .p7_winDone, step_prodReset hInv hst⟩
  | none =>
    cases hc : consLookup a with
    | some u =>
      rcases u with ⟨r, g⟩
      have ha := consLookup_eq_some hc; subst ha
      have hpc := hInv.pc_cons r g
      rw [atPC] at hpc
      cases hst : ph.stC r g <;> rw [hst] at hpc <;> simp [ConsPhase.cursor] at hpc
      · -- c0_wait
        subst hpc
        simp only [launch_prog_cons, consProg] at code ⊢; subst code
        simp only [idleSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
        refine ⟨ph.updC r g .c1_waitFlag,
          inv_of_idle_segment hInv (pc_updC_eq hInv r g .c1_waitFlag)
            (fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩) ?_ (fun _ => ⟨rfl, rfl, rfl, rfl, rfl⟩)⟩
        intro r' g'; simp only [PhaseState.updC]; split
        · rename_i heq; obtain ⟨rfl, rfl⟩ := heq
          simp [hst, ConsPhase.isPostWait, ConsPhase.isPostScatter, ConsPhase.isPostSig]
        · exact ⟨rfl, rfl, rfl⟩
      · -- c2_scatter
        subst hpc
        simp only [launch_prog_cons, consProg] at code ⊢; subst code
        have hSet := hInv.cons_wait_requires_set r g (by simp [hst, ConsPhase.isPostWait])
        have hBoth := postSet_both_postStore hInv hSet
        have hg00 := hInv.mem_gemm r g 0 0 hBoth.1
        have hg10 := hInv.mem_gemm r g 1 0 hBoth.2
        have hg01 := hInv.mem_gemm r g 0 1 hBoth.1
        have hg11 := hInv.mem_gemm r g 1 1 hBoth.2
        simp only [consScatterSeg, hg00, hg10, hg01, hg11, readBF16Real?_of,
          Option.some.injEq, Next.cursor] at hRun ⊢
        subst hRun
        exact ⟨ph.updC r g .c3_sig, step_consScatter hInv hst⟩
      · -- c4_fin
        subst hpc
        simp only [launch_prog_cons, consProg] at code ⊢; subst code
        simp only [idleSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
        refine ⟨ph.updC r g .c5_done,
          inv_of_idle_segment hInv (pc_updC_eq hInv r g .c5_done)
            (fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩) ?_ (fun _ => ⟨rfl, rfl, rfl, rfl, rfl⟩)⟩
        intro r' g'; simp only [PhaseState.updC]; split
        · rename_i heq; obtain ⟨rfl, rfl⟩ := heq
          simp [hst, ConsPhase.isPostWait, ConsPhase.isPostScatter, ConsPhase.isPostSig]
        · exact ⟨rfl, rfl, rfl⟩
    | none =>
      cases hr : redLookup a with
      | some r =>
        have ha := redLookup_eq_some hr; subst ha
        have hpc := hInv.pc_red r
        rw [atPC] at hpc
        cases hst : ph.stR r <;> rw [hst] at hpc <;> simp [RedPhase.cursor] at hpc
        · -- r0_wait0
          subst hpc
          simp only [launch_prog_red, redProg] at code ⊢; subst code
          simp only [idleSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
          refine ⟨ph.updR r .r1_wait0Emit,
            inv_of_idle_segment hInv (pc_updR_eq hInv r .r1_wait0Emit)
              (fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩) (fun _ _ => ⟨rfl, rfl, rfl⟩) ?_⟩
          intro r'; simp only [PhaseState.updR]; split
          · subst_vars; simp [hst, RedPhase.isPostGrid0, RedPhase.isPostGrid1, RedPhase.isPostK11Rel, RedPhase.isPostK11Acq]
          · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        · -- r2_wait1
          subst hpc
          simp only [launch_prog_red, redProg] at code ⊢; subst code
          simp only [idleSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
          refine ⟨ph.updR r .r3_wait1Emit,
            inv_of_idle_segment hInv (pc_updR_eq hInv r .r3_wait1Emit)
              (fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩) (fun _ _ => ⟨rfl, rfl, rfl⟩) ?_⟩
          intro r'; simp only [PhaseState.updR]; split
          · subst_vars; simp [hst, RedPhase.isPostGrid0, RedPhase.isPostGrid1, RedPhase.isPostK11Rel, RedPhase.isPostK11Acq]
          · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        · -- r4_k11Rel
          subst hpc
          simp only [launch_prog_red, redProg] at code ⊢; subst code
          simp only [idleSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
          refine ⟨ph.updR r .r5_k11RelEmit,
            inv_of_idle_segment hInv (pc_updR_eq hInv r .r5_k11RelEmit)
              (fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩) (fun _ _ => ⟨rfl, rfl, rfl⟩) ?_⟩
          intro r'; simp only [PhaseState.updR]; split
          · subst_vars; simp [hst, RedPhase.isPostGrid0, RedPhase.isPostGrid1, RedPhase.isPostK11Rel, RedPhase.isPostK11Acq]
          · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        · -- r6_k11Acq
          subst hpc
          simp only [launch_prog_red, redProg] at code ⊢; subst code
          simp only [idleSeg, Option.some.injEq, Next.cursor] at hRun ⊢; subst hRun
          refine ⟨ph.updR r .r7_k11AcqEmit,
            inv_of_idle_segment hInv (pc_updR_eq hInv r .r7_k11AcqEmit)
              (fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩) (fun _ _ => ⟨rfl, rfl, rfl⟩) ?_⟩
          intro r'; simp only [PhaseState.updR]; split
          · subst_vars; simp [hst, RedPhase.isPostGrid0, RedPhase.isPostGrid1, RedPhase.isPostK11Rel, RedPhase.isPostK11Acq]
          · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        · -- r8_sum
          subst hpc
          simp only [launch_prog_red, redProg] at code ⊢; subst code
          have hSc := r8_both_scatters hInv hst
          have hs00 := hInv.mem_symm 0 r 0 hSc.1
          have hs10 := hInv.mem_symm 1 r 0 hSc.2
          have hs01 := hInv.mem_symm 0 r 1 hSc.1
          have hs11 := hInv.mem_symm 1 r 1 hSc.2
          simp only [redSumSeg, hs00, hs10, hs01, hs11, readBF16Real?_of,
            Option.some.injEq, Next.cursor] at hRun ⊢
          subst hRun
          exact ⟨ph.updR r .r9_done, step_redSum hInv hst⟩
      | none =>
        have hnone := hInv.pc_other a
          (fun r' g' s' e => by subst e; simp [prodLookup_prod] at hp)
          (fun r' g' e => by subst e; simp [consLookup_cons] at hc)
          (fun r' e => by subst e; simp [redLookup_red] at hr)
        rw [hnone] at atPC; cases atPC

#axiomsClean inv_step_segment
#print_trust_assumptions inv_step_segment

end VeriTile.Bench.MoeReduceRS.Distributed
