import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingInv

/-!
# D3 Forwarding Protocol Parameterized HB, C8 Signal Reuse, P8 Agreement, and DRF (`wb : Bool`)

Shared zero-`CountingEdge`, zero-`intraBar` happens-before builders, C8 signal-reuse theorems,
P8 metadata agreement, and `DRF` proof parameterized over `wb : Bool` (`61`-step `fwdLaunch`
and `59`-step `fwdNoIntraBarLaunch`).
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Dist VeriTile.Triton
attribute [local instance] Classical.propDecidable

namespace Core

local macro "womega" x:term : tactic =>
  `(tactic| first | omega | (rcases Bool.eq_false_or_eq_true $x with hwb | hwb <;>
    simp only [hwb, metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at * <;> omega))

/-! ## 8. C8 Signal Reuse, P8 Agreement, HB Builders & Zero-`CountingEdge` DRF (`.ownRank` & arbitrary `reach`) -/

private theorem occ_access_segment {a R W p k m}
    (h : (Occurrence.segment a R W).access p k m) :
    (k = .load ∧ m = .plain ∧ p ∈ R) ∨ (k = .store ∧ m = .plain ∧ p ∈ W) := by
  cases k <;> cases m <;> simp [Occurrence.access] at h <;> simp [h]

private theorem hb_po {L : Launch Nat} {h : History} {q : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB L h q i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hx, hy⟩⟩

private theorem hb_init_deliv {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) {tag : TxTag} (hd : g.deliv tag = true) :
    HB L s.history q (tagInitIdxAt wb g tag) (g.delivIdx tag) := by
  obtain ⟨_, hti, _, hlt, hdel⟩ := inv.delivAt tag hd
  have hinitAt : s.history[tagInitIdxAt wb g tag]? =
      some (.issued tag.owner ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) := by
    cases hm : tag.isMeta with
    | true =>
      have hltM : (txInitStepAt wb tag) < g.mEmit tag.rank := by
        simpa [tagInitAt, hm] using hti
      obtain ⟨_, hat⟩ := inv.mEmitAt tag.rank (txInitStepAt wb tag) hltM
      have hdiv := (txInitStepAt_div_mod wb tag).1 hm
      have hst : (metaRepStepAt wb p tag.rank ((txInitStepAt wb tag) / metaSteps wb) ⟨(txInitStepAt wb tag) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
          ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩ := by
        rw [hdiv]; exact (txInitStepAt_step_emit wb p tag).1 hm
      simpa [tagInitIdxAt, hm, TxTag.owner, hst] using hat
    | false =>
      have hltP : (txInitStepAt wb tag) < g.pEmit tag.rank := by
        simpa [tagInitAt, hm] using hti
      obtain ⟨_, hat⟩ := inv.pEmitAt tag.rank (txInitStepAt wb tag) hltP
      have hdiv := (txInitStepAt_div_mod wb tag).2 hm
      have hst : (pushRepStep p tag.rank ((txInitStepAt wb tag) / 27) ⟨(txInitStepAt wb tag) % 27, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩ := by
        rw [hdiv]; exact (txInitStepAt_step_emit wb p tag).2 hm
      simpa [tagInitIdxAt, hm, TxTag.owner, hst] using hat
  exact .single ⟨_, _, hinitAt, hdel, hlt,
    Or.inr (Or.inr (Or.inl ⟨tag.owner, tag.transfer p, rfl, rfl⟩))⟩

private theorem mEmitIdx_lt_of_lt {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mEmit r) :
    g.mEmitIdx r k₁ < g.mEmitIdx r k₂ :=
  mEmitIdx_mono inv hlt hb

private theorem pEmitIdx_lt_of_lt {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pEmit r) :
    g.pEmitIdx r k₁ < g.pEmitIdx r k₂ :=
  pEmitIdx_mono inv hlt hb

private theorem hb_po_meta_emits {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mEmit r) :
    HB L s.history q (g.mEmitIdx r k₁) (g.mEmitIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.mEmitAt r k₁ (Nat.lt_trans hlt hb)
  obtain ⟨_, hat2⟩ := inv.mEmitAt r k₂ hb
  exact hb_po hat1 hat2 (mEmitIdx_lt_of_lt inv hlt hb) rfl rfl

private theorem hb_po_push_emits {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pEmit r) :
    HB L s.history q (g.pEmitIdx r k₁) (g.pEmitIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.pEmitAt r k₁ (Nat.lt_trans hlt hb)
  obtain ⟨_, hat2⟩ := inv.pEmitAt r k₂ hb
  exact hb_po hat1 hat2 (pEmitIdx_lt_of_lt inv hlt hb) rfl rfl

private theorem hb_po_meta_seg_emit {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hb : k₂ < g.mEmit r) :
    HB L s.history q (g.mSegIdx r k₁) (g.mEmitIdx r k₂) := by
  obtain ⟨_, _, _, hat1, _⟩ := inv.mSegAt r k₁ (by have := (inv.mBounds r).1; womega wb)
  obtain ⟨_, hat2⟩ := inv.mEmitAt r k₂ hb
  exact hb_po hat1 hat2 (mSegIdx_lt_mEmitIdx inv hle hb) rfl rfl

private theorem hb_po_meta_emit_seg {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mSeg r) :
    HB L s.history q (g.mEmitIdx r k₁) (g.mSegIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.mEmitAt r k₁ (by have := (inv.mBounds r).2.1; womega wb)
  obtain ⟨_, _, _, hat2, _⟩ := inv.mSegAt r k₂ hb
  exact hb_po hat1 hat2 (mEmitIdx_lt_mSegIdx inv hlt hb) rfl rfl

private theorem hb_po_push_seg_emit {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hb : k₂ < g.pEmit r) :
    HB L s.history q (g.pSegIdx r k₁) (g.pEmitIdx r k₂) := by
  obtain ⟨_, _, _, hat1, _⟩ := inv.pSegAt r k₁ (by have := (inv.pBounds r).1; womega wb)
  obtain ⟨_, hat2⟩ := inv.pEmitAt r k₂ hb
  exact hb_po hat1 hat2 (pSegIdx_lt_pEmitIdx inv hle hb) rfl rfl

private theorem hb_po_push_emit_seg {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pSeg r) :
    HB L s.history q (g.pEmitIdx r k₁) (g.pSegIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.pEmitAt r k₁ (by have := (inv.pBounds r).2.1; womega wb)
  obtain ⟨_, _, _, hat2, _⟩ := inv.pSegAt r k₂ hb
  exact hb_po hat1 hat2 (pEmitIdx_lt_pSegIdx inv hlt hb) rfl rfl

/-! ### Generic `countP` helpers for multi-launch `RoundEdge`s -/

private theorem countP_filterMap_take_eq (h : History) (n : Nat) (P : Agent × Event → Bool)
    (hn : n ≤ h.length) :
    ((h.take n).filterMap Occurrence.event?).countP P =
      (List.range n).countP (fun idx =>
        match h[idx]? >>= Occurrence.event? with
        | some ae => P ae
        | none => false) := by
  induction n with
  | zero => simp
  | succ k ih =>
    have hlt : k < h.length := by omega
    have htake : h.take (k + 1) = h.take k ++ [h[k]] := by
      rw [List.take_add_one, List.getElem?_eq_getElem hlt]; simp
    rw [htake, List.filterMap_append, List.countP_append, ih (by omega),
      List.range_succ, List.countP_append]
    congr 1
    simp only [List.countP_cons, List.countP_nil, List.getElem?_eq_getElem hlt, Option.bind_some]
    cases he : (h[k]).event? with
    | none => simp [List.filterMap_cons, he]
    | some ae => simp [List.filterMap_cons, he]

private theorem pairwise_lt_sublist_of_mem : ∀ {L₁ L₂ : List Nat},
    L₁.Pairwise (· < ·) → L₂.Pairwise (· < ·) → (∀ x ∈ L₁, x ∈ L₂) → L₁.Sublist L₂
  | [], _, _, _, _ => List.nil_sublist _
  | a :: as, [], _, _, hsub => absurd (hsub a (by simp)) (by simp)
  | a :: as, b :: bs, hp1, hp2, hsub => by
    rw [List.pairwise_cons] at hp1 hp2
    have haMem : a ∈ b :: bs := hsub a (by simp)
    rcases List.mem_cons.mp haMem with rfl | haBs
    · exact .cons₂ _ (pairwise_lt_sublist_of_mem hp1.2 hp2.2 fun x hx => by
        rcases List.mem_cons.mp (hsub x (by simp [hx])) with hxa | hxBs
        · subst hxa; exact absurd (hp1.1 x hx) (Nat.lt_irrefl _)
        · exact hxBs)
    · have hba : b < a := hp2.1 a haBs
      exact .cons _ (pairwise_lt_sublist_of_mem (List.pairwise_cons.mpr hp1) hp2.2 fun x hx => by
        rcases List.mem_cons.mp (hsub x hx) with hxb | hxBs
        · rcases List.mem_cons.mp hx with hxa | hxin
          · subst hxb; subst hxa; exact absurd hba (Nat.lt_irrefl _)
          · subst hxb; exact absurd (Nat.lt_trans hba (hp1.1 x hxin)) (Nat.lt_irrefl _)
        · exact hxBs)

private theorem pairwise_lt_eq_of_iff {L₁ L₂ : List Nat}
    (hp1 : L₁.Pairwise (· < ·)) (hp2 : L₂.Pairwise (· < ·))
    (hiff : ∀ x, x ∈ L₁ ↔ x ∈ L₂) : L₁ = L₂ := by
  have h12 := pairwise_lt_sublist_of_mem hp1 hp2 fun x hx => (hiff x).mp hx
  have h21 := pairwise_lt_sublist_of_mem hp2 hp1 fun x hx => (hiff x).mpr hx
  exact h12.eq_of_length (Nat.le_antisymm h12.length_le h21.length_le)

private theorem pairwise_range (n : Nat) : (List.range n).Pairwise (· < ·) := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.pairwise_append]
    exact ⟨ih, List.pairwise_singleton _ _, fun a ha b hb => by simp at ha hb; omega⟩

private theorem countP_range_ge_of_inc {n : Nat} {P : Nat → Bool} (L : List Nat)
    (hp : L.Pairwise (· < ·)) (hmem : ∀ x ∈ L, x < n ∧ P x = true) :
    L.length ≤ (List.range n).countP P := by
  rw [List.countP_eq_length_filter]
  have hsub : L.Sublist ((List.range n).filter P) :=
    pairwise_lt_sublist_of_mem hp ((pairwise_range n).filter P) fun x hx => by
      obtain ⟨hlt, hp'⟩ := hmem x hx
      simp [List.mem_filter, List.mem_range, hlt, hp']
  exact hsub.length_le

private theorem countP_range_eq_of_inc {n : Nat} {P : Nat → Bool} (L : List Nat)
    (hp : L.Pairwise (· < ·))
    (hiff : ∀ x, x ∈ L ↔ x < n ∧ P x = true) :
    (List.range n).countP P = L.length := by
  rw [List.countP_eq_length_filter]
  have heq : L = (List.range n).filter P :=
    pairwise_lt_eq_of_iff hp ((pairwise_range n).filter P) fun x => by
      simp [List.mem_filter, List.mem_range, hiff x]
  rw [← heq]

private theorem pairwise_map_lt {n : Nat} {f : Nat → Nat}
    (hmono : ∀ i j, i < j → j < n → f i < f j) :
    ((List.range n).map f).Pairwise (· < ·) := by
  rw [List.pairwise_map]
  exact (pairwise_range n).imp_of_mem fun {i j} _ hj hlt =>
    hmono i j hlt (List.mem_range.mp hj)

private theorem mem_iff_exists_getElem? {α : Type _} {xs : List α} {x : α} (hx : x ∈ xs) :
    ∃ idx < xs.length, xs[idx]? = some x := by
  obtain ⟨idx, hlt, rfl⟩ := List.mem_iff_getElem.mp hx
  exact ⟨idx, hlt, List.getElem?_eq_getElem hlt⟩

/-! ### `gridBar r` `RoundEdge` across all `K` launches and all 3 rounds (`.atomic .gpu`, same rank) -/

private def gridMetaStep (wb : Bool) (j : Nat) : Nat :=
  (j / 3) * metaSteps wb + match j % 3 with | 0 => 14 | 1 => (42 + intraShift wb) | _ => (55 + intraShift wb)

private def gridPushStep (j : Nat) : Nat :=
  (j / 3) * 27 + match j % 3 with | 0 => 0 | 1 => 12 | _ => 25

private theorem gridMetaStep_strictMono (wb : Bool) {i j : Nat} (h : i < j) :
    gridMetaStep wb i < gridMetaStep wb j := by
  unfold gridMetaStep
  have h1 : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by womega wb
  have h2 : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by womega wb
  rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (rcases h1 with hi | hi | hi <;> rcases h2 with hj | hj | hj <;> simp [hi, hj, metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] <;> omega)

private theorem gridPushStep_strictMono {i j : Nat} (h : i < j) :
    gridPushStep i < gridPushStep j := by
  unfold gridPushStep
  have h1 : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by omega
  have h2 : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases h1 with hi | hi | hi <;> rcases h2 with hj | hj | hj <;> simp [hi, hj] <;> omega

private theorem gridMetaStep_le_of_le (wb : Bool) {i j : Nat} (h : i ≤ j) : gridMetaStep wb i ≤ gridMetaStep wb j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (gridMetaStep_strictMono wb hlt)

private theorem gridPushStep_le_of_le {i j : Nat} (h : i ≤ j) : gridPushStep i ≤ gridPushStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (gridPushStep_strictMono hlt)

private theorem gridMetaStep_emit (wb : Bool) (p : Params) (r : Fin 4) (j : Nat) :
    (metaRepStepAt wb p r (gridMetaStep wb j / metaSteps wb) ⟨gridMetaStep wb j % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ := by
  unfold gridMetaStep
  have hm : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by womega wb
  rcases hm with h | h | h <;> simp only [h]
  · have hmod : ((j / 3) * metaSteps wb + 14) % metaSteps wb = 14 := by womega wb
    rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, hmod]
  · have hmod : ((j / 3) * metaSteps wb + (42 + intraShift wb)) % metaSteps wb = (42 + intraShift wb) := by womega wb
    rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, hmod]
  · have hmod : ((j / 3) * metaSteps wb + (55 + intraShift wb)) % metaSteps wb = (55 + intraShift wb) := by womega wb
    rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, hmod]

private theorem gridPushStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (pushRepStep p r (gridPushStep j / 27) ⟨gridPushStep j % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ := by
  unfold gridPushStep
  have hm : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases hm with h | h | h <;> simp only [h]
  · have hmod : ((j / 3) * 27 + 0) % 27 = 0 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 27 + 12) % 27 = 12 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 27 + 25) % 27 = 25 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]

private theorem gridBar_bumps_classify {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = gridBar r) :
    (ae = (metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ∃ j, gridMetaStep wb j < g.mEmit r ∧ i = g.mEmitIdx r (gridMetaStep wb j)) ∨
    (ae = (pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ∃ j, gridPushStep j < g.pEmit r ∧ i = g.pEmitIdx r (gridPushStep j)) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := metaStepAt_bar_bump wb false .repaired p r' (k / metaSteps wb) ⟨k % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
      (c := gridBar r) (by simp [gridBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨hne, _⟩ | ⟨_, hne, _⟩ | ⟨hrEq, rfl, h14 | h44 | h57⟩
    · exact absurd hne (peBar_ne_gridBar r).symm
    · exact absurd hne (intraBar_ne_gridBar (nodeOf r') r).symm
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm14 : k % metaSteps wb = 14 := h14
      have hj : gridMetaStep wb (3 * (k / metaSteps wb) + 0) = k := by unfold gridMetaStep; simp; womega wb
      have hev := gridMetaStep_emit wb p r' (3 * (k / metaSteps wb) + 0); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / metaSteps wb) + 0, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm44 : k % metaSteps wb = (42 + intraShift wb) := h44
      have hj : gridMetaStep wb (3 * (k / metaSteps wb) + 1) = k := by
        unfold gridMetaStep
        have h1 : (3 * (k / metaSteps wb) + 1) / 3 = k / metaSteps wb := by omega
        have h2 : (3 * (k / metaSteps wb) + 1) % 3 = 1 := by omega
        rw [h1, h2]; change (k / metaSteps wb) * metaSteps wb + (42 + intraShift wb) = k; rw [← hm44, Nat.mul_comm, Nat.div_add_mod]
      have hev := gridMetaStep_emit wb p r' (3 * (k / metaSteps wb) + 1); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / metaSteps wb) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm57 : k % metaSteps wb = (55 + intraShift wb) := h57
      have hj : gridMetaStep wb (3 * (k / metaSteps wb) + 2) = k := by
        unfold gridMetaStep
        have h1 : (3 * (k / metaSteps wb) + 2) / 3 = k / metaSteps wb := by omega
        have h2 : (3 * (k / metaSteps wb) + 2) % 3 = 2 := by omega
        rw [h1, h2]; change (k / metaSteps wb) * metaSteps wb + (55 + intraShift wb) = k; rw [← hm57, Nat.mul_comm, Nat.div_add_mod]
      have hev := gridMetaStep_emit wb p r' (3 * (k / metaSteps wb) + 2); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / metaSteps wb) + 2, by rw [hj]; exact hk, by rw [hj]⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := pushFlagStep_bar_bump .repaired p r' (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
      (c := gridBar r) (by simp [gridBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨hrEq, rfl, h0 | h12 | h25⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm0 : k % 27 = 0 := h0
      have hj : gridPushStep (3 * (k / 27) + 0) = k := by unfold gridPushStep; simp; womega wb
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 0); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 0, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm12 : k % 27 = 12 := h12
      have hj : gridPushStep (3 * (k / 27) + 1) = k := by
        unfold gridPushStep
        have h1 : (3 * (k / 27) + 1) / 3 = k / 27 := by womega wb
        have h2 : (3 * (k / 27) + 1) % 3 = 1 := by womega wb
        simp [h1, h2]; womega wb
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 1); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm25 : k % 27 = 25 := h25
      have hj : gridPushStep (3 * (k / 27) + 2) = k := by
        unfold gridPushStep
        have h1 : (3 * (k / 27) + 2) / 3 = k / 27 := by womega wb
        have h2 : (3 * (k / 27) + 2) % 3 = 2 := by womega wb
        simp [h1, h2]; womega wb
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 2); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 2, by rw [hj]; exact hk, by rw [hj]⟩
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut, Event.bump?] at hb <;>
      (subst hb; simp [gridBar] at hbc)

private theorem hb_gridBar_m2p {wb K reach p w L init g s} (hL : IsFwdLaunch wb false K .repaired reach p w L) (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) (r : Fin 4) (l : Nat) (rd : Fin 3)
    (hwLt : l * 27 + (match rd.val with | 0 => 1 | 1 => 13 | _ => 26) < g.pEmit r) :
    HB L s.history q
      (g.mEmitIdx r (gridMetaStep wb (3 * l + rd.val)))
      (g.pEmitIdx r (l * 27 + match rd.val with | 0 => 1 | 1 => 13 | _ => 26)) := by
  let k := 3 * l + rd.val + 1
  let mStep := gridMetaStep wb (3 * l + rd.val)
  let pStep := gridPushStep (3 * l + rd.val)
  let wStep := l * 27 + match rd.val with | 0 => 1 | 1 => 13 | _ => 26
  have hord : mStep < g.mEmit r ∧ g.mEmitIdx r mStep < g.pEmitIdx r wStep := by
    fin_cases rd
    · simpa [mStep, gridMetaStep, wStep] using inv.ordGr1P l r hwLt
    · have h1 : (3 * l + 1) / 3 = l := by womega wb
      have h2 : (3 * l + 1) % 3 = 1 := by womega wb
      simpa [mStep, gridMetaStep, h1, h2, wStep] using inv.ordGr2P l r hwLt
    · have h1 : (3 * l + 2) / 3 = l := by womega wb
      have h2 : (3 * l + 2) % 3 = 2 := by womega wb
      simpa [mStep, gridMetaStep, h1, h2, wStep] using inv.ordGr3P l r hwLt
  have hpStepLt : pStep < wStep := by
    fin_cases rd <;> (unfold pStep gridPushStep wStep; simp [show (3 * l + 1) / 3 = l by womega wb,
      show (3 * l + 1) % 3 = 1 by womega wb, show (3 * l + 2) / 3 = l by womega wb, show (3 * l + 2) % 3 = 2 by womega wb])
  obtain ⟨hlti, hati⟩ := inv.mEmitAt r mStep hord.1
  obtain ⟨hltj, hatj⟩ := inv.pEmitAt r wStep hwLt
  have hevI := gridMetaStep_emit wb p r (3 * l + rd.val)
  have hevJ : (pushRepStep p r (wStep / 27) ⟨wStep % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta r, .wait (gridBar r) .ge (k * 2) (.atomic .gpu .acquire), .noValue⟩ := by
    fin_cases rd
    · have h1 : (l * 27 + 1) / 27 = l := by womega wb
      have h2 : (l * 27 + 1) % 27 = 1 := by womega wb
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
    · have h1 : (l * 27 + 13) / 27 = l := by womega wb
      have h2 : (l * 27 + 13) % 27 = 13 := by womega wb
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
    · have h1 : (l * 27 + 26) / 27 = l := by womega wb
      have h2 : (l * 27 + 26) % 27 = 26 := by womega wb
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
  have hpwM : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep wb j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono wb hij)
        (Nat.lt_of_le_of_lt (gridMetaStep_le_of_le wb (Nat.lt_succ_iff.mp hj)) hord.1)
  have hpwP : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      pEmitIdx_lt_of_lt inv (gridPushStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridPushStep_le_of_le (Nat.lt_succ_iff.mp hj)) (Nat.lt_trans hpStepLt hwLt))
  refine .single ⟨_, _, hati, hatj, hord.2, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, metaCta r, pushCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster r, k, trivial, (by rw [hL.roster_eq]; exact fwdRosterAt_gridBar wb r), gridRoster_nodup r, by simp [gridRoster], by simp [gridRoster],
    (by simp [Launch.initialCount, hL.abstractInitial_eq, gridBar]), by womega wb, hord.2, by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.pEmitIdx r wStep := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep wb j))).length = k := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ hpwM
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep wb j ≤ mStep := gridMetaStep_le_of_le wb (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (gridMetaStep wb j) ≤ g.mEmitIdx r mStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep wb j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', gridMetaStep_emit wb]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            rcases gridBar_bumps_classify inv r hget hev hP.2 rfl with ⟨_, j, hjLt, rfl⟩ | ⟨heq, _⟩
            · have hjLe : j ≤ 3 * l + rd.val := by
                by_contra hgt
                have := mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono wb (show 3 * l + rd.val < j by womega wb)) hjLt
                change g.mEmitIdx r mStep < g.mEmitIdx r (gridMetaStep wb j) at this
                womega wb
              exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
            · rw [heq] at hP; exact absurd hP.1 (Ne.symm (metaCta_ne_pushCta r r))
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      simp only [gridRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep wb j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwM
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep wb j ≤ mStep := gridMetaStep_le_of_le wb (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (gridMetaStep wb j) ≤ g.mEmitIdx r mStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep wb j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_of_le_of_lt hidxLe hord.2, ?_⟩
        rw [hatj', gridMetaStep_emit wb]; simp [Occurrence.event?, Event.bump?]
      · have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwP
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hstepLt : gridPushStep j < wStep := Nat.lt_of_le_of_lt hstepLe hpStepLt
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_trans hstepLt hwLt)
        refine ⟨pEmitIdx_lt_of_lt inv hstepLt hwLt, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]

private theorem hb_gridBar_p2m {wb K reach p w L init g s} (hL : IsFwdLaunch wb false K .repaired reach p w L) (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) (r : Fin 4) (l : Nat) (rd : Fin 3)
    (hwLt : l * metaSteps wb + (match rd.val with | 0 => 15 | 1 => (43 + intraShift wb) | _ => (56 + intraShift wb)) < g.mEmit r) :
    HB L s.history q
      (g.pEmitIdx r (gridPushStep (3 * l + rd.val)))
      (g.mEmitIdx r (l * metaSteps wb + match rd.val with | 0 => 15 | 1 => (43 + intraShift wb) | _ => (56 + intraShift wb))) := by
  let k := 3 * l + rd.val + 1
  let mStep := gridMetaStep wb (3 * l + rd.val)
  let pStep := gridPushStep (3 * l + rd.val)
  let wStep := l * metaSteps wb + match rd.val with | 0 => 15 | 1 => (43 + intraShift wb) | _ => (56 + intraShift wb)
  have hord : pStep < g.pEmit r ∧ g.pEmitIdx r pStep < g.mEmitIdx r wStep := by
    fin_cases rd
    · simpa [pStep, gridPushStep, wStep] using inv.ordGr1M l r hwLt
    · have h1 : (3 * l + 1) / 3 = l := by womega wb
      have h2 : (3 * l + 1) % 3 = 1 := by womega wb
      simpa [pStep, gridPushStep, h1, h2, wStep] using inv.ordGr2M l r hwLt
    · have h1 : (3 * l + 2) / 3 = l := by womega wb
      have h2 : (3 * l + 2) % 3 = 2 := by womega wb
      simpa [pStep, gridPushStep, h1, h2, wStep] using inv.ordGr3M l r hwLt
  have hmStepLt : mStep < wStep := by
    fin_cases rd <;> (unfold mStep gridMetaStep wStep; simp [show (3 * l + 1) / 3 = l by womega wb,
      show (3 * l + 1) % 3 = 1 by womega wb, show (3 * l + 2) / 3 = l by womega wb, show (3 * l + 2) % 3 = 2 by womega wb])
  obtain ⟨hlti, hati⟩ := inv.pEmitAt r pStep hord.1
  obtain ⟨hltj, hatj⟩ := inv.mEmitAt r wStep hwLt
  have hevI := gridPushStep_emit p r (3 * l + rd.val)
  have hevJ : (metaRepStepAt wb p r (wStep / metaSteps wb) ⟨wStep % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta r, .wait (gridBar r) .ge (k * 2) (.atomic .gpu .acquire), .noValue⟩ := by
    fin_cases rd
    · have h1 : (l * metaSteps wb + 15) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 15) % metaSteps wb = 15 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [wStep, k, h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep])
    · have h1 : (l * metaSteps wb + (43 + intraShift wb)) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + (43 + intraShift wb)) % metaSteps wb = (43 + intraShift wb) := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [wStep, k, h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep])
    · have h1 : (l * metaSteps wb + (56 + intraShift wb)) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + (56 + intraShift wb)) % metaSteps wb = (56 + intraShift wb) := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [wStep, k, h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep])
  have hpwM : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep wb j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono wb hij)
        (Nat.lt_of_le_of_lt (gridMetaStep_le_of_le wb (Nat.lt_succ_iff.mp hj)) (Nat.lt_trans hmStepLt hwLt))
  have hpwP : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      pEmitIdx_lt_of_lt inv (gridPushStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridPushStep_le_of_le (Nat.lt_succ_iff.mp hj)) hord.1)
  refine .single ⟨_, _, hati, hatj, hord.2, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, pushCta r, metaCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster r, k, trivial, (by rw [hL.roster_eq]; exact fwdRosterAt_gridBar wb r), gridRoster_nodup r, by simp [gridRoster], by simp [gridRoster],
    (by simp [Launch.initialCount, hL.abstractInitial_eq, gridBar]), by womega wb, hord.2, by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx r wStep := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ hpwP
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.pEmitIdx r (gridPushStep j) ≤ g.pEmitIdx r pStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (pEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            rcases gridBar_bumps_classify inv r hget hev hP.2 rfl with ⟨heq, _⟩ | ⟨_, j, hjLt, rfl⟩
            · rw [heq] at hP; exact absurd hP.1 (metaCta_ne_pushCta r r)
            · have hjLe : j ≤ 3 * l + rd.val := by
                by_contra hgt
                have := pEmitIdx_lt_of_lt inv (gridPushStep_strictMono (show 3 * l + rd.val < j by womega wb)) hjLt
                change g.pEmitIdx r pStep < g.pEmitIdx r (gridPushStep j) at this
                womega wb
              exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      simp only [gridRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep wb j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwM
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep wb j ≤ mStep := gridMetaStep_le_of_le wb (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hstepLt : gridMetaStep wb j < wStep := Nat.lt_of_le_of_lt hstepLe hmStepLt
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep wb j) (Nat.lt_trans hstepLt hwLt)
        refine ⟨mEmitIdx_lt_of_lt inv hstepLt hwLt, ?_⟩
        rw [hatj', gridMetaStep_emit wb]; simp [Occurrence.event?, Event.bump?]
      · have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwP
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.pEmitIdx r (gridPushStep j) ≤ g.pEmitIdx r pStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (pEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_of_le_of_lt hidxLe hord.2, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]

/-! ### `peBar` `RoundEdge` & M6 `BarrierCompletionEdge` (strictly `.ownRank` for `inOffCell`) -/

private def peStep (wb : Bool) (j : Nat) : Nat :=
  (j / 2) * metaSteps wb + if j % 2 = 0 then 12 else (57 + intraShift wb)

private theorem peStep_strictMono (wb : Bool) {i j : Nat} (h : i < j) : peStep wb i < peStep wb j := by
  unfold peStep; split_ifs <;> womega wb

private theorem peStep_le_of_le (wb : Bool) {i j : Nat} (h : i ≤ j) : peStep wb i ≤ peStep wb j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (peStep_strictMono wb hlt)

private theorem peStep_emit (wb : Bool) (p : Params) (r : Fin 4) (j : Nat) :
    (metaRepStepAt wb p r (peStep wb j / metaSteps wb) ⟨peStep wb j % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
  unfold peStep
  by_cases hm : j % 2 = 0
  · simp only [hm, ↓reduceIte]
    have hmod : ((j / 2) * metaSteps wb + 12) % metaSteps wb = 12 := by womega wb
    rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, hmod, FwdFlags.repaired]
  · simp only [hm, ↓reduceIte]
    have hmod : ((j / 2) * metaSteps wb + (57 + intraShift wb)) % metaSteps wb = (57 + intraShift wb) := by womega wb
    rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, hmod, FwdFlags.repaired]

private theorem peBar_bumps_classify {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = peBar) :
    ∃ r : Fin 4, ae = (metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩) ∧
      ∃ j, peStep wb j < g.mEmit r ∧ i = g.mEmitIdx r (peStep wb j) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := metaStepAt_bar_bump wb false .repaired p r' (k / metaSteps wb) ⟨k % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
      (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨_, rfl, ⟨_, h12⟩ | h59⟩ | ⟨_, hne, _⟩ | ⟨hne, _⟩
    · have hm12 : k % metaSteps wb = 12 := h12
      have hj : peStep wb (2 * (k / metaSteps wb)) = k := by unfold peStep; simp; womega wb
      have hev := peStep_emit wb p r' (2 * (k / metaSteps wb)); rw [hj] at hev
      exact ⟨r', by rw [hev], 2 * (k / metaSteps wb), by rw [hj]; exact hk, by rw [hj]⟩
    · have hm59 : k % metaSteps wb = (57 + intraShift wb) := h59
      have hj : peStep wb (2 * (k / metaSteps wb) + 1) = k := by
        unfold peStep
        have h1 : (2 * (k / metaSteps wb) + 1) / 2 = k / metaSteps wb := by womega wb
        have h2 : (2 * (k / metaSteps wb) + 1) % 2 = 1 := by womega wb
        simp [h1, h2]; womega wb
      have hev := peStep_emit wb p r' (2 * (k / metaSteps wb) + 1); rw [hj] at hev
      exact ⟨r', by rw [hev], 2 * (k / metaSteps wb) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · exact absurd hne (peBar_ne_intraBar _)
    · exact absurd hne (peBar_ne_gridBar _)
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := pushFlagStep_bar_bump .repaired p r' (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
      (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
    exact absurd hbar.1 (peBar_ne_gridBar r')
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut, Event.bump?] at hb <;>
      (subst hb; simp [peBar] at hbc)

private theorem roundEdge_peBar_close_self {wb K reach p w L init g s} (hL : IsFwdLaunch wb false K .repaired reach p w L) (inv : FwdInvAt wb K reach p w L init g s)
    (q : Addr) (r : Fin 4) (hq : q.space = .global r.val) (l : Nat)
    (hwLt : l * metaSteps wb + (58 + intraShift wb) < g.mEmit r) :
    RoundEdge L s.history q
      (g.mEmitIdx r (l * metaSteps wb + (57 + intraShift wb))) (g.mEmitIdx r (l * metaSteps wb + (58 + intraShift wb))) := by
  have hlt : g.mEmitIdx r (l * metaSteps wb + (57 + intraShift wb)) < g.mEmitIdx r (l * metaSteps wb + (58 + intraShift wb)) :=
    mEmitIdx_lt_of_lt inv (by womega wb) hwLt
  have h59Eq : peStep wb (2 * l + 1) = l * metaSteps wb + (57 + intraShift wb) := by
    unfold peStep; simp [show (2 * l + 1) / 2 = l by womega wb, show (2 * l + 1) % 2 = 1 by womega wb]
  obtain ⟨hlti, hati⟩ := inv.mEmitAt r (l * metaSteps wb + (57 + intraShift wb)) (by womega wb)
  obtain ⟨hltj, hatj⟩ := inv.mEmitAt r (l * metaSteps wb + (58 + intraShift wb)) hwLt
  have hevI : (metaRepStepAt wb p r ((l * metaSteps wb + (57 + intraShift wb)) / metaSteps wb) ⟨(l * metaSteps wb + (57 + intraShift wb)) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
    have := peStep_emit wb p r (2 * l + 1); rwa [h59Eq] at this
  have hevJ : (metaRepStepAt wb p r ((l * metaSteps wb + (58 + intraShift wb)) / metaSteps wb) ⟨(l * metaSteps wb + (58 + intraShift wb)) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta r, .wait peBar .ge ((2 * l + 2) * 4) (.shmem .acquire), .noValue⟩ := by
    have h1 : (l * metaSteps wb + (58 + intraShift wb)) / metaSteps wb = l := by womega wb
    have h2 : (l * metaSteps wb + (58 + intraShift wb)) % metaSteps wb = (58 + intraShift wb) := by womega wb
    rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, peCloseThresh, FwdFlags.repaired])
  have hpwPe : ∀ r' : Fin 4, l * metaSteps wb + (57 + intraShift wb) < g.mEmit r' →
      ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r' (peStep wb j))).Pairwise (· < ·) :=
    fun r' hr59 => pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (peStep_strictMono wb hij)
        (Nat.lt_of_le_of_lt (h59Eq ▸ peStep_le_of_le wb (Nat.lt_succ_iff.mp hj)) hr59)
  refine ⟨peBar, metaCta r, metaCta r, .shmem .release, .shmem .acquire, peRoster, 2 * l + 2,
    trivial, (by rw [hL.roster_eq]; exact fwdRosterAt_peBar wb), peRoster_nodup, by fin_cases r <;> simp [peRoster],
    by fin_cases r <;> simp [peRoster], (by simp [Launch.initialCount, hL.abstractInitial_eq, peBar]), by womega wb, hlt,
    by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, Or.inr hq⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx r (l * metaSteps wb + (58 + intraShift wb)) := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    obtain ⟨r', heq, _⟩ := peBar_bumps_classify inv hgetH hae hb hbc
    rw [heq]; exact ⟨by fin_cases r' <;> simp [peRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r (peStep wb j))).length = 2 * l + 2 := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ (hpwPe r (by womega wb))
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : peStep wb j ≤ l * metaSteps wb + (57 + intraShift wb) := h59Eq ▸ peStep_le_of_le wb (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (peStep wb j) ≤ g.mEmitIdx r (l * metaSteps wb + (57 + intraShift wb)) := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' (by womega wb))
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (peStep wb j) (by womega wb)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', peStep_emit wb]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            obtain ⟨r', heq, j, hjLt, rfl⟩ := peBar_bumps_classify inv hget hev hP.2 rfl
            rw [heq] at hP
            have hr' : r' = r := metaCta_inj hP.1
            subst hr'
            have hjLe : j ≤ 2 * l + 1 := by
              by_contra hgt
              have := mEmitIdx_lt_of_lt inv (h59Eq ▸ peStep_strictMono wb (show 2 * l + 1 < j by womega wb)) hjLt
              womega wb
            exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      have hex : ∃ r' : Fin 4, who = metaCta r' := by
        simp only [peRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
        rcases hwho with rfl | rfl | rfl | rfl
        · exact ⟨0, rfl⟩
        · exact ⟨1, rfl⟩
        · exact ⟨2, rfl⟩
        · exact ⟨3, rfl⟩
      obtain ⟨r', rfl⟩ := hex
      obtain ⟨hr59, hordR'⟩ := inv.ordPeClose l r r' hwLt
      have hlen : ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r' (peStep wb j))).length = 2 * l + 2 := by simp
      rw [← hlen]
      apply countP_range_ge_of_inc _ (hpwPe r' hr59)
      intro x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
      have hstepLe : peStep wb j ≤ l * metaSteps wb + (57 + intraShift wb) := h59Eq ▸ peStep_le_of_le wb (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
      have hidxLe : g.mEmitIdx r' (peStep wb j) ≤ g.mEmitIdx r' (l * metaSteps wb + (57 + intraShift wb)) := by
        rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
        · rw [heq]
        · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hr59)
      obtain ⟨_, hatj'⟩ := inv.mEmitAt r' (peStep wb j) (by womega wb)
      refine ⟨Nat.lt_of_le_of_lt hidxLe hordR', ?_⟩
      rw [hatj', peStep_emit wb]; simp [Occurrence.event?, Event.bump?]

/-- Signed M6 `BarrierCompletionEdge` (strictly `.ownRank`!): delivery of `offsetPut l s0 d`
(owned by `metaCta s0`) happens-before `metaCta s0`'s closing PE barrier return `l * metaSteps wb + (58 + intraShift wb)`
at `inOffCell s0 d` (`space = .global (metaCta s0).rankOf`). -/
private theorem hb_peBar_completion_offset {wb K reach p w L init g s} (hL : IsFwdLaunch wb false K .repaired reach p w L) (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (s0 d : Fin 4) (hwLt : l * metaSteps wb + (58 + intraShift wb) < g.mEmit s0) :
    g.deliv (.offset l s0 d) = true ∧
    HB L s.history (perNodeOffCell s0 d)
      (g.delivIdx (.offset l s0 d)) (g.mEmitIdx s0 (l * metaSteps wb + (58 + intraShift wb))) := by
  have hdClose : l * metaSteps wb + (57 + intraShift wb) < g.mEmit d := (inv.ordPeClose l s0 d hwLt).1
  have hmw : l * metaSteps wb + 24 + 2 * s0.val + (1 : Fin 2).val < g.mEmit d := by have := s0.isLt; womega wb
  have hdel : g.deliv (.offset l s0 d) = true := by
    have h0 := (inv.ordMetaWait l d s0 1 hmw).1
    simpa [metaTag, show (1 : Fin 2) ≠ 0 by decide] using h0
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.offset l s0 d) hdel
  obtain ⟨_, hat59⟩ := inv.mEmitAt s0 (l * metaSteps wb + (57 + intraShift wb)) (by womega wb)
  obtain ⟨_, hat60⟩ := inv.mEmitAt s0 (l * metaSteps wb + (58 + intraShift wb)) hwLt
  have hinitLt : tagInitIdxAt wb g (.offset l s0 d) < g.mEmitIdx s0 (l * metaSteps wb + (57 + intraShift wb)) := by
    simp only [tagInitIdxAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte]
    exact mEmitIdx_lt_of_lt inv (by have := d.isLt; womega wb) (by womega wb)
  have hdelLt60 : g.delivIdx (.offset l s0 d) < g.mEmitIdx s0 (l * metaSteps wb + (58 + intraShift wb)) := by
    have hmwIdx := (inv.ordMetaWait l d s0 1 hmw).2
    simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, Fin.val_one] at hmwIdx
    have hmw59 : g.mEmitIdx d (l * metaSteps wb + 24 + 2 * s0.val + 1) < g.mEmitIdx d (l * metaSteps wb + (57 + intraShift wb)) :=
      mEmitIdx_lt_of_lt inv (by have := s0.isLt; womega wb) hdClose
    have h5960 := (inv.ordPeClose l s0 d hwLt).2
    womega wb
  have hev59 : (metaRepStepAt wb p s0 ((l * metaSteps wb + (57 + intraShift wb)) / metaSteps wb) ⟨(l * metaSteps wb + (57 + intraShift wb)) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta s0, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
    have h59Eq : peStep wb (2 * l + 1) = l * metaSteps wb + (57 + intraShift wb) := by
      unfold peStep; simp [show (2 * l + 1) / 2 = l by womega wb, show (2 * l + 1) % 2 = 1 by womega wb]
    have := peStep_emit wb p s0 (2 * l + 1); rwa [h59Eq] at this
  refine ⟨hdel, .single ⟨_, _, hdelAt, hat60, hdelLt60, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_)))))⟩⟩
  exact ⟨metaCta s0, offsetPut l s0 d, tagInitIdxAt wb g (.offset l s0 d), g.mEmitIdx s0 (l * metaSteps wb + (57 + intraShift wb)), 1, .release,
    hdelAt, hinitLt, by rw [hat59, hev59]; simp [peBar, Occurrence.event?],
    roundEdge_peBar_close_self hL inv (perNodeOffCell s0 d) s0 rfl l hwLt⟩

/-! ### Signal-word write classification, `ReadsFrom`, and `QuietCompletionEdge` (strictly `.ownRank`) -/

theorem addr_ne_sig {q : Addr} {r : Fin 4} {idx : Fin 12}
    (h : q = sigCellOf r idx)
    (hns : q.region ≠ ("meta_signal" : RegionName) ∧
           q.region ≠ ("relay_signal" : RegionName) ∧
           q.region ≠ ("fwd_signal" : RegionName)) : False := by
  have hreg : (sigCellOf r idx).region = ("meta_signal" : RegionName) ∨
      (sigCellOf r idx).region = ("relay_signal" : RegionName) ∨
      (sigCellOf r idx).region = ("fwd_signal" : RegionName) := by
    unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]
  have hqr := congrArg Addr.region h
  rcases hreg with hr | hr | hr
  · exact hns.1 (hqr.trans hr)
  · exact hns.2.1 (hqr.trans hr)
  · exact hns.2.2 (hqr.trans hr)

private theorem no_plain_access_sig {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    (r : Fin 4) (idx : Fin 12) {k : AccessKind} {m : Mode}
    (hacc : x.access (sigCellOf r idx) k m) :
    ∃ o, m = .shmem o := by
  rcases inv.histExhaust i x hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · exfalso
    obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStepAt_seg_eq wb] at hseg
      split_ifs at hseg
      · simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h⟩⟩ | ⟨_, _, ⟨_, h | h⟩⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
      · simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h⟩⟩ | ⟨_, _, ⟨_, h | h⟩⟩
        · exact addr_ne_sig h.symm (by simp [recvSplitsCell])
        · exact addr_ne_sig h.symm (by simp [recvOffsetsCell])
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
      · simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h | ⟨_, _, h⟩⟩⟩ | ⟨_, _, ⟨_, _, _, h⟩⟩
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
        · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
        · exact addr_ne_sig h.symm (by simp [Params.outputDataCell, outputCell])
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaRepStepAt metaStepAt metaFlagStep at hacc
    simp only [Bool.false_eq_true, ↓reduceIte] at hacc
    generalize metaStepKind (metaEmbed wb ⟨k' % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    all_goals rcases hacc with ⟨_, _, rfl⟩; exact ⟨_, rfl⟩
  · exfalso
    obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h | ⟨_, _, h⟩⟩⟩ | ⟨_, _, ⟨_, _, _, h⟩⟩
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
        · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
        · exact addr_ne_sig h.symm (by simp [Params.outputDataCell, outputCell])
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc
    generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    all_goals rcases hacc with ⟨_, _, rfl⟩; exact ⟨_, rfl⟩
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, rfl⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
      · exact ⟨_, rfl⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, rfl⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
      · exact ⟨_, rfl⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- Classify every history write to `sigCellOf r idx`: it is either
- `metaCta r`'s L139 C8 `SET 0` at `l * metaSteps wb + idx`,
- (`idx < 8`) `metaTag l (idx/2) r (idx%2)` delivery,
- (`8 ≤ idx < 10`) `pushCta (rankOf (idx-8) (localRankOf r))`'s `relaySig` at `l * 27 + (6 or 11)`, or
- (`10 ≤ idx < 12`) `metaCta (rankOf (nodeOf r) (idx-10))`'s `fwdSig` at `l * metaSteps wb + (37 or 41)`. -/
private theorem classify_sig_write {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    (r : Fin 4) (idx : Fin 12) {k : AccessKind} {m : Mode}
    (hacc : x.access (sigCellOf r idx) k m) (hwr : k.writes = true) :
    (∃ l, l * metaSteps wb + idx.val < g.mEmit r ∧ i = g.mEmitIdx r (l * metaSteps wb + idx.val)) ∨
    (∃ (h8 : idx.val < 8) (l : Nat),
      let s0 : Fin 4 := ⟨idx.val / 2, by womega wb⟩
      let kk : Fin 2 := ⟨idx.val % 2, by womega wb⟩
      g.deliv (metaTag l s0 r kk) = true ∧ i = g.delivIdx (metaTag l s0 r kk)) ∨
    (∃ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10) (l : Nat),
      let sn : Fin 2 := ⟨idx.val - 8, by womega wb⟩
      let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l * 27 + stOff < g.pEmit s0 ∧ i = g.pEmitIdx s0 (l * 27 + stOff)) ∨
    (∃ (h10 : 10 ≤ idx.val) (l : Nat),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; womega wb⟩
      let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l * metaSteps wb + stOff < g.mEmit rl ∧ i = g.mEmitIdx rl (l * metaSteps wb + stOff)) := by
  rcases inv.histExhaust i x hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx hacc
    obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
    rcases occ_access_segment hacc with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    have hval := metaStepKindAt_stepValAt wb ⟨k' % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
    unfold metaRepStepAt metaStepAt metaFlagStep at hacc
    simp only [Bool.false_eq_true, ↓reduceIte] at hacc
    unfold metaStepKindAt at hval
    cases hkind : metaStepKind (metaEmbed wb ⟨k' % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) <;>
      rw [hkind] at hval hacc <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc
    case metaPut => split_ifs at hacc <;> simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc
    all_goals simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    case c8Zero idx' =>
      rcases hacc with ⟨_, hcell, _⟩
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      have hkEq : (k' / metaSteps wb) * metaSteps wb + idx.val = k' := by simp [stepValAt] at hval; womega wb
      exact Or.inl ⟨k' / metaSteps wb, by rw [hkEq]; exact hk', by rw [hkEq]⟩
    case fwdSig dLr =>
      rcases hacc with ⟨_, hcell, _⟩
      let d := rankOf (nodeOf r') dLr
      let idx12 : Fin 12 := ⟨10 + (localRankOf r').val, by womega wb⟩
      have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r') := sigCellOf_fwd d (localRankOf r')
      rw [← hsc] at hcell
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      right; right; right
      have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; womega wb
      have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; womega wb⟩ : Fin 2) = localRankOf r' := Fin.ext (by dsimp only [idx12]; womega wb)
      have hrlEq : rankOf (nodeOf d) ⟨idx12.val - 10, by dsimp only [idx12]; womega wb⟩ = r' := by rw [hlr]; simp [d]
      have hdlr : localRankOf d = dLr := by simp [d]
      have hkEq : (k' / metaSteps wb) * metaSteps wb + (if localRankOf d = 0 then 37 else 41) = k' := by
        rw [hdlr]; simp only [stepValAt] at hval
        rcases fin2_cases dLr with rfl | rfl <;> simp at hval ⊢ <;> womega wb
      exact ⟨h10, k' / metaSteps wb, by rw [hrlEq, hkEq]; exact hk', by rw [hrlEq, hkEq]⟩
    all_goals (rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr)
  · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx hacc
    obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
    rcases occ_access_segment hacc with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    have hval := pushStepKind_stepVal ⟨k' % 27, Nat.mod_lt _ (by decide)⟩
    unfold pushRepStep pushFlagStep at hacc
    cases hkind : pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ <;>
      rw [hkind] at hval hacc <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    case relaySig tn =>
      rcases hacc with ⟨_, hcell, _⟩
      let rl := relayOf r' tn
      let idx12 : Fin 12 := ⟨8 + (nodeOf r').val, by womega wb⟩
      have hsc : sigCellOf rl idx12 = relaySigCell rl (nodeOf r') := sigCellOf_relay rl (nodeOf r')
      rw [← hsc] at hcell
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      right; right; left
      have h8 : 8 ≤ idx12.val := by dsimp only [idx12]; womega wb
      have h10 : idx12.val < 10 := by dsimp only [idx12]; womega wb
      have hsn : (⟨idx12.val - 8, by dsimp only [idx12]; womega wb⟩ : Fin 2) = nodeOf r' := Fin.ext (by dsimp only [idx12]; womega wb)
      have hs0Eq : rankOf ⟨idx12.val - 8, by dsimp only [idx12]; womega wb⟩ (localRankOf rl) = r' := by
        rw [hsn]; simp [rl, relayOf]
      have htn : nodeOf rl = tn := by simp [rl, relayOf]
      have hkEq : (k' / 27) * 27 + (if nodeOf rl = 0 then 6 else 11) = k' := by
        rw [htn]; simp only [PushStepKind.stepVal] at hval
        rcases fin2_cases tn with rfl | rfl <;> simp at hval ⊢ <;> womega wb
      exact ⟨h8, h10, k' / 27, by rw [hs0Eq, hkEq]; exact hk', by rw [hs0Eq, hkEq]⟩
    all_goals (rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr)
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, hcell, _⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
      · let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by have := s0.isLt; womega wb⟩
        have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
        right; left
        have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; womega wb
        have hs0 : (⟨idx12.val / 2, by womega wb⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; womega wb)
        have hkk : (⟨idx12.val % 2, by womega wb⟩ : Fin 2) = 0 := Fin.ext (by dsimp only [idx12]; womega wb)
        exact ⟨h8, l, by rw [hs0, hkk]; exact hd, by rw [hs0, hkk]; rfl⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, hcell, _⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
      · let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by have := s0.isLt; womega wb⟩
        have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
        right; left
        have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; womega wb
        have hs0 : (⟨idx12.val / 2, by womega wb⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; womega wb)
        have hkk : (⟨idx12.val % 2, by womega wb⟩ : Fin 2) = 1 := Fin.ext (by dsimp only [idx12]; womega wb)
        exact ⟨h8, l, by rw [hs0, hkk]; exact hd, by rw [hs0, hkk]; rfl⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- History-order separation (an earlier history index, not `HB`) of launch `l`'s L139 C8 `SET 0`
and launch `l`'s peer signal write, obtained through the L142 opening PE barrier field `ordPeOpen`. -/
private theorem sig_zero_lt_write {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (r : Fin 4) (idx : Fin 12) (l : Nat) :
    (∀ (h8 : idx.val < 8),
      let s0 : Fin 4 := ⟨idx.val / 2, by womega wb⟩
      let kk : Fin 2 := ⟨idx.val % 2, by womega wb⟩
      g.deliv (metaTag l s0 r kk) = true →
      l * metaSteps wb + 12 < g.mEmit r ∧ g.mEmitIdx r (l * metaSteps wb + idx.val) < g.mEmitIdx r (l * metaSteps wb + 12) ∧
      g.mEmitIdx r (l * metaSteps wb + 12) < g.delivIdx (metaTag l s0 r kk)) ∧
    (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10),
      let sn : Fin 2 := ⟨idx.val - 8, by womega wb⟩
      let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l * 27 + stOff < g.pEmit s0 →
      l * metaSteps wb + 12 < g.mEmit r ∧ g.mEmitIdx r (l * metaSteps wb + idx.val) < g.mEmitIdx r (l * metaSteps wb + 12) ∧
      g.mEmitIdx r (l * metaSteps wb + 12) < g.pEmitIdx s0 (l * 27 + stOff)) ∧
    (∀ (h10 : 10 ≤ idx.val),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; womega wb⟩
      let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l * metaSteps wb + stOff < g.mEmit rl →
      l * metaSteps wb + 12 < g.mEmit r ∧ g.mEmitIdx r (l * metaSteps wb + idx.val) < g.mEmitIdx r (l * metaSteps wb + 12) ∧
      g.mEmitIdx r (l * metaSteps wb + 12) < g.mEmitIdx rl (l * metaSteps wb + stOff)) := by
  refine ⟨fun h8 hd => ?_, fun h8 h10 hp => ?_, fun h10 hm => ?_⟩
  · let s0 : Fin 4 := ⟨idx.val / 2, by womega wb⟩
    let kk : Fin 2 := ⟨idx.val % 2, by womega wb⟩
    obtain ⟨_, hti, _, hltD, _⟩ := inv.delivAt (metaTag l s0 r kk) hd
    have hinitLt : l * metaSteps wb + 16 + 2 * r.val + kk.val < g.mEmit s0 := by
      unfold metaTag at hti; split_ifs at hti with hk0
      · have h0 : kk.val = 0 := by rw [hk0]; rfl
        have : l * metaSteps wb + 16 + 2 * r.val < g.mEmit s0 := by simpa [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt] using hti
        womega wb
      · have h1 : kk.val = 1 := by rcases fin2_cases kk with h | h <;> [exact absurd h hk0; (rw [h]; rfl)]
        have : l * metaSteps wb + 17 + 2 * r.val < g.mEmit s0 := by simpa [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt] using hti
        womega wb
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l s0 r (by womega wb)
    have h13Init : g.mEmitIdx s0 (l * metaSteps wb + 13) < tagInitIdxAt wb g (metaTag l s0 r kk) := by
      unfold metaTag; split_ifs <;> simp only [tagInitIdxAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte] <;>
        exact mEmitIdx_lt_of_lt inv (by womega wb) (by womega wb)
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by womega wb) hr12, Nat.lt_trans h1213 (Nat.lt_trans h13Init hltD)⟩
  · let sn : Fin 2 := ⟨idx.val - 8, by womega wb⟩
    let s0 := rankOf sn (localRankOf r)
    have hp' : l * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit s0 := hp
    have hp1 : l * 27 + 1 < g.pEmit s0 := by split_ifs at hp' <;> womega wb
    obtain ⟨hm14, h141⟩ := inv.ordGr1P l s0 hp1
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l s0 r (by womega wb)
    have h1314 := mEmitIdx_lt_of_lt inv (by womega wb : l * metaSteps wb + 13 < l * metaSteps wb + 14) hm14
    have h1st := pEmitIdx_lt_of_lt inv (show l * 27 + 1 < l * 27 + (if nodeOf r = 0 then 6 else 11) by split_ifs <;> womega wb) hp'
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by womega wb) hr12, Nat.lt_trans h1213 (Nat.lt_trans h1314 (Nat.lt_trans h141 h1st))⟩
  · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; womega wb⟩
    let rl := rankOf (nodeOf r) srcLr
    have hm' : l * metaSteps wb + (if localRankOf r = 0 then 37 else 41) < g.mEmit rl := hm
    have hm13 : l * metaSteps wb + 13 < g.mEmit rl := by split_ifs at hm' <;> womega wb
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l rl r hm13
    have h13st := mEmitIdx_lt_of_lt inv (show l * metaSteps wb + 13 < l * metaSteps wb + (if localRankOf r = 0 then 37 else 41) by split_ifs <;> womega wb) hm'
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by have := idx.isLt; womega wb) hr12, Nat.lt_trans h1213 h13st⟩

/-- Helper: launch `l' < l`'s signal write strictly precedes `metaCta r`'s `l * metaSteps wb + 12`. -/
private theorem prev_sig_write_lt_open {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (r : Fin 4) (idx : Fin 12) {l' l : Nat} (hlt : l' < l) (h12 : l * metaSteps wb + 12 < g.mEmit r) :
    (∀ (h8 : idx.val < 8),
      let s0 : Fin 4 := ⟨idx.val / 2, by womega wb⟩; let kk : Fin 2 := ⟨idx.val % 2, by womega wb⟩
      g.deliv (metaTag l' s0 r kk) = true → g.delivIdx (metaTag l' s0 r kk) < g.mEmitIdx r (l * metaSteps wb + 12)) ∧
    (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10),
      let sn : Fin 2 := ⟨idx.val - 8, by womega wb⟩; let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l' * 27 + stOff < g.pEmit s0 → g.pEmitIdx s0 (l' * 27 + stOff) < g.mEmitIdx r (l * metaSteps wb + 12)) ∧
    (∀ (h10 : 10 ≤ idx.val),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; womega wb⟩; let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l' * metaSteps wb + stOff < g.mEmit rl → g.mEmitIdx rl (l' * metaSteps wb + stOff) < g.mEmitIdx r (l * metaSteps wb + 12)) := by
  refine ⟨fun h8 _ => ?_, fun h8 h10 _ => ?_, fun h10 _ => ?_⟩
  · let s0 : Fin 4 := ⟨idx.val / 2, by womega wb⟩; let kk : Fin 2 := ⟨idx.val % 2, by womega wb⟩
    have hmw : l' * metaSteps wb + 24 + 2 * s0.val + kk.val < g.mEmit r := by have := s0.isLt; have := kk.isLt; womega wb
    have h1 := (inv.ordMetaWait l' r s0 kk hmw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * metaSteps wb + 24 + 2 * s0.val + kk.val < l * metaSteps wb + 12 by have := s0.isLt; have := kk.isLt; womega wb) h12
    exact Nat.lt_trans h1 h2
  · let sn : Fin 2 := ⟨idx.val - 8, by womega wb⟩
    have hrw : l' * metaSteps wb + 32 + sn.val < g.mEmit r := by have := sn.isLt; womega wb
    have h1 := (inv.ordRelayWait l' r sn hrw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * metaSteps wb + 32 + sn.val < l * metaSteps wb + 12 by have := sn.isLt; womega wb) h12
    exact Nat.lt_trans h1 h2
  · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; womega wb⟩
    have hfw : l' * metaSteps wb + (44 + intraShift wb) + srcLr.val < g.mEmit r := by have := srcLr.isLt; womega wb
    have h1 := (inv.ordFwdWait l' r srcLr hfw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * metaSteps wb + (44 + intraShift wb) + srcLr.val < l * metaSteps wb + 12 by have := srcLr.isLt; womega wb) h12
    exact Nat.lt_trans h1 h2

/-- No occurrence strictly between launch `l`'s signal write and any launch-`l` wait on
`sigCellOf r idx` (by `metaCta r` or `pushCta r`) writes `sigCellOf r idx`, establishing
`ReadsFrom` for C3, C4, C12 (`metaCta` and `pushCta`), and C14 (`pushCta`) across all `K` launches! -/
private theorem no_sig_write_between {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (r : Fin 4) (idx : Fin 12) (l : Nat) {i j : Nat}
    (hwrAfterOpen : l * metaSteps wb + 12 < g.mEmit r ∧ g.mEmitIdx r (l * metaSteps wb + 12) < i)
    (hwtBeforeClose : l * metaSteps wb + (57 + intraShift wb) < g.mEmit r → j < g.mEmitIdx r (l * metaSteps wb + (57 + intraShift wb)))
    (hsameLaunch :
      (∀ (h8 : idx.val < 8), let s0 : Fin 4 := ⟨idx.val / 2, by womega wb⟩; let kk : Fin 2 := ⟨idx.val % 2, by womega wb⟩
        g.deliv (metaTag l s0 r kk) = true → g.delivIdx (metaTag l s0 r kk) = i) ∧
      (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10), let sn : Fin 2 := ⟨idx.val - 8, by womega wb⟩; let s0 := rankOf sn (localRankOf r)
        let stOff := if nodeOf r = 0 then 6 else 11
        l * 27 + stOff < g.pEmit s0 → g.pEmitIdx s0 (l * 27 + stOff) = i) ∧
      (∀ (h10 : 10 ≤ idx.val), let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; womega wb⟩; let rl := rankOf (nodeOf r) srcLr
        let stOff := if localRankOf r = 0 then 37 else 41
        l * metaSteps wb + stOff < g.mEmit rl → g.mEmitIdx rl (l * metaSteps wb + stOff) = i))
    {mid : Nat} {x : Occurrence} (h1 : i < mid) (h2 : mid < j) (hmid : s.history[mid]? = some x) :
    x.extendsRelease (.word (sigCellOf r idx)) := by
  intro k m hacc hwr
  exfalso
  rcases classify_sig_write inv hmid r idx hacc hwr with
    ⟨l', hlt', rfl⟩ | ⟨h8, l', hd', rfl⟩ | ⟨h8, h10, l', hp', rfl⟩ | ⟨h10, l', hm', rfl⟩
  · by_cases hle : l' ≤ l
    · have := mEmitIdx_lt_of_lt inv (show l' * metaSteps wb + idx.val < l * metaSteps wb + 12 by have := idx.isLt; womega wb) hwrAfterOpen.1
      womega wb
    · have h59 : l * metaSteps wb + (57 + intraShift wb) < g.mEmit r := by womega wb
      have h59lt := mEmitIdx_lt_of_lt inv (show l * metaSteps wb + (57 + intraShift wb) < l' * metaSteps wb + idx.val by womega wb) hlt'
      have := hwtBeforeClose h59; womega wb
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).1 h8 hd'; womega wb
    · have := hsameLaunch.1 h8 hd'; womega wb
    · have hopen := (sig_zero_lt_write inv r idx l').1 h8 hd'
      have h59 : l * metaSteps wb + (57 + intraShift wb) < g.mEmit r := by womega wb
      have h5912 := mEmitIdx_lt_of_lt inv (show l * metaSteps wb + (57 + intraShift wb) < l' * metaSteps wb + 12 by womega wb) hopen.1
      have := hwtBeforeClose h59; womega wb
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).2.1 h8 h10 hp'; womega wb
    · have := hsameLaunch.2.1 h8 h10 hp'; womega wb
    · have hopen := (sig_zero_lt_write inv r idx l').2.1 h8 h10 hp'
      have h59 : l * metaSteps wb + (57 + intraShift wb) < g.mEmit r := by womega wb
      have h5912 := mEmitIdx_lt_of_lt inv (show l * metaSteps wb + (57 + intraShift wb) < l' * metaSteps wb + 12 by womega wb) hopen.1
      have := hwtBeforeClose h59; womega wb
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).2.2 h10 hm'; womega wb
    · have := hsameLaunch.2.2 h10 hm'; womega wb
    · have hopen := (sig_zero_lt_write inv r idx l').2.2 h10 hm'
      have h59 : l * metaSteps wb + (57 + intraShift wb) < g.mEmit r := by womega wb
      have h5912 := mEmitIdx_lt_of_lt inv (show l * metaSteps wb + (57 + intraShift wb) < l' * metaSteps wb + 12 by womega wb) hopen.1
      have := hwtBeforeClose h59; womega wb

/-- Helper: `pushCta r`'s launch `l` step `< 25` strictly precedes `metaCta r`'s `l * metaSteps wb + (57 + intraShift wb)` whenever `l * metaSteps wb + (57 + intraShift wb) < g.mEmit r`. -/
private theorem push_lt25_lt_meta59 {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (r : Fin 4) (l st : Nat) (hst : st < 25) (h59 : l * metaSteps wb + (57 + intraShift wb) < g.mEmit r) :
    g.pEmitIdx r (l * 27 + st) < g.mEmitIdx r (l * metaSteps wb + (57 + intraShift wb)) := by
  obtain ⟨hp25, h2558⟩ := inv.ordGr3M l r (by womega wb)
  have h1 := pEmitIdx_lt_of_lt inv (show l * 27 + st < l * 27 + 25 by womega wb) hp25
  have h2 := mEmitIdx_lt_of_lt inv (show l * metaSteps wb + (56 + intraShift wb) < l * metaSteps wb + (57 + intraShift wb) by womega wb) h59
  womega wb

/-- C3 own-rank metadata signal HB (`metaCta d` waits on own `metaSigCell d s0 k`). -/
private theorem hb_metaSig_meta {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (d s0 : Fin 4) (k : Fin 2) (q : Addr) (hq : q.space = .global d.val)
    (hwLt : l * metaSteps wb + 24 + 2 * s0.val + k.val < g.mEmit d) :
    g.deliv (metaTag l s0 d k) = true ∧
    HB L s.history q
      (g.delivIdx (metaTag l s0 d k)) (g.mEmitIdx d (l * metaSteps wb + 24 + 2 * s0.val + k.val)) := by
  obtain ⟨hd, hlt⟩ := inv.ordMetaWait l d s0 k hwLt
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (metaTag l s0 d k) hd
  obtain ⟨_, hatW⟩ := inv.mEmitAt d (l * metaSteps wb + 24 + 2 * s0.val + k.val) hwLt
  let idx12 : Fin 12 := ⟨s0.val * 2 + k.val, by have := s0.isLt; have := k.isLt; womega wb⟩
  have hsc : sigCellOf d idx12 = metaSigCell d s0 k := sigCellOf_meta d s0 k
  have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; have := k.isLt; womega wb
  have hs0Eq : (⟨idx12.val / 2, by womega wb⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; have := k.isLt; womega wb)
  have hkEq : (⟨idx12.val % 2, by womega wb⟩ : Fin 2) = k := Fin.ext (by dsimp only [idx12]; have := k.isLt; womega wb)
  have hopen := (sig_zero_lt_write inv d idx12 l).1 h8
  have hopen' : l * metaSteps wb + 12 < g.mEmit d ∧ g.mEmitIdx d (l * metaSteps wb + 12) < g.delivIdx (metaTag l s0 d k) := by
    dsimp only at hopen; rw [hs0Eq, hkEq] at hopen; exact ⟨(hopen hd).1, (hopen hd).2.2⟩
  have hrf : ReadsFrom s.history (g.delivIdx (metaTag l s0 d k))
      (g.mEmitIdx d (l * metaSteps wb + 24 + 2 * s0.val + k.val)) (.word (metaSigCell d s0 k)) := by
    rw [← hsc]
    refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
      (fun h59 => mEmitIdx_lt_of_lt inv (by have := s0.isLt; have := k.isLt; womega wb) h59)
      ⟨fun _ _ => by simp [hs0Eq, hkEq], fun hge _ _ => by womega wb, fun hge _ => by womega wb⟩ h1 h2 hmid, fun h => h⟩
  have hevW : (metaRepStepAt wb p d ((l * metaSteps wb + 24 + 2 * s0.val + k.val) / metaSteps wb)
      ⟨(l * metaSteps wb + 24 + 2 * s0.val + k.val) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta d, .wait (.word (metaSigCell d s0 k)) .ge 1 (.shmem .acquire), .noValue⟩ := by
    have hmod : (l * metaSteps wb + 24 + 2 * s0.val + k.val) % metaSteps wb = 24 + 2 * s0.val + k.val := by have := s0.isLt; have := k.isLt; womega wb
    simp only [hmod]
    fin_cases s0 <;> fin_cases k <;> (rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
  have hrel : (Event.complete ((metaTag l s0 d k).transfer p)).releaseOf? =
      some (.word (metaSigCell d s0 k), .shmem .release) := by
    rcases fin2_cases k with rfl | rfl <;> simp [metaTag, TxTag.transfer, splitPut, offsetPut, Event.releaseOf?]
  refine ⟨hd, ?_⟩
  apply SyncEdge.hb_of_readsFrom (c := .word (metaSigCell d s0 k)) (m := .shmem .release) _
    (by rw [hdelAt]; rfl) (by rw [hatW, hevW]; rfl) hrel hrf
  exact ⟨.word (metaSigCell d s0 k), .shmem .release, .shmem .acquire, hrel, rfl, ⟨rfl, rfl, Or.inr hq⟩⟩

/-- **C14 (`#1451` `db071a9c8`, pinned L278 / repaired L322)**: direct own-rank `.shmem` HB from
`metaTag l s0 d k` delivery directly to `pushCta d`'s OWN C14 wait (`l * 27 + 16 + 2 * s0 + k`) —
strictly `.ownRank`, zero CUDA barrier used for `recv_offsets`! -/
private theorem hb_metaSig_push {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (d s0 : Fin 4) (k : Fin 2) (q : Addr) (hq : q.space = .global d.val)
    (hwLt : l * 27 + 16 + 2 * s0.val + k.val < g.pEmit d) :
    g.deliv (metaTag l s0 d k) = true ∧
    HB L s.history q
      (g.delivIdx (metaTag l s0 d k)) (g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)) := by
  obtain ⟨hd, hlt⟩ := inv.ordPushMetaWait l d s0 k hwLt
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (metaTag l s0 d k) hd
  obtain ⟨_, hatW⟩ := inv.pEmitAt d (l * 27 + 16 + 2 * s0.val + k.val) hwLt
  let idx12 : Fin 12 := ⟨s0.val * 2 + k.val, by have := s0.isLt; have := k.isLt; womega wb⟩
  have hsc : sigCellOf d idx12 = metaSigCell d s0 k := sigCellOf_meta d s0 k
  have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; have := k.isLt; womega wb
  have hs0Eq : (⟨idx12.val / 2, by womega wb⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; have := k.isLt; womega wb)
  have hkEq : (⟨idx12.val % 2, by womega wb⟩ : Fin 2) = k := Fin.ext (by dsimp only [idx12]; have := k.isLt; womega wb)
  have hopen := (sig_zero_lt_write inv d idx12 l).1 h8
  have hopen' : l * metaSteps wb + 12 < g.mEmit d ∧ g.mEmitIdx d (l * metaSteps wb + 12) < g.delivIdx (metaTag l s0 d k) := by
    dsimp only at hopen; rw [hs0Eq, hkEq] at hopen; exact ⟨(hopen hd).1, (hopen hd).2.2⟩
  have hrf : ReadsFrom s.history (g.delivIdx (metaTag l s0 d k))
      (g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)) (.word (metaSigCell d s0 k)) := by
    rw [← hsc]
    refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
      (fun h59 => by
        have := push_lt25_lt_meta59 inv d l (16 + 2 * s0.val + k.val) (by have := s0.isLt; have := k.isLt; womega wb) h59
        simpa [Nat.add_assoc] using this)
      ⟨fun _ _ => by simp [hs0Eq, hkEq], fun hge _ _ => by womega wb, fun hge _ => by womega wb⟩ h1 h2 hmid, fun h => h⟩
  have hevW : (pushRepStep p d ((l * 27 + 16 + 2 * s0.val + k.val) / 27)
      ⟨(l * 27 + 16 + 2 * s0.val + k.val) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta d, .wait (.word (metaSigCell d s0 k)) .ge 1 (.shmem .acquire), .noValue⟩ := by
    have hmod : (l * 27 + 16 + 2 * s0.val + k.val) % 27 = 16 + 2 * s0.val + k.val := by have := s0.isLt; have := k.isLt; womega wb
    simp only [hmod]
    fin_cases s0 <;> fin_cases k <;> simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
  have hrel : (Event.complete ((metaTag l s0 d k).transfer p)).releaseOf? =
      some (.word (metaSigCell d s0 k), .shmem .release) := by
    rcases fin2_cases k with rfl | rfl <;> simp [metaTag, TxTag.transfer, splitPut, offsetPut, Event.releaseOf?]
  refine ⟨hd, ?_⟩
  apply SyncEdge.hb_of_readsFrom (c := .word (metaSigCell d s0 k)) (m := .shmem .release) _
    (by rw [hdelAt]; rfl) (by rw [hatW, hevW]; rfl) hrel hrf
  exact ⟨.word (metaSigCell d s0 k), .shmem .release, .shmem .acquire, hrel, rfl, ⟨rfl, rfl, Or.inr hq⟩⟩

/-- Own-rank `relaySig` → `relayWait` `ReadsFrom` (used both for C8 reuse and `hb_quiet_hop1`). -/
private theorem readsFrom_relaySig {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (rl : Fin 4) (sn : Fin 2) (hwLt : l * metaSteps wb + 32 + sn.val < g.mEmit rl) :
    let s0 := rankOf sn (localRankOf rl)
    let st := l * 27 + (if nodeOf rl = 0 then 6 else 11)
    st < g.pEmit s0 ∧
    ReadsFrom s.history (g.pEmitIdx s0 st) (g.mEmitIdx rl (l * metaSteps wb + 32 + sn.val))
      (.word (relaySigCell rl sn)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordRelayWait l rl sn hwLt
  let idx12 : Fin 12 := ⟨8 + sn.val, by have := sn.isLt; womega wb⟩
  have hsc : sigCellOf rl idx12 = relaySigCell rl sn := sigCellOf_relay rl sn
  have h8 : 8 ≤ idx12.val := by dsimp only [idx12]; womega wb
  have h10 : idx12.val < 10 := by dsimp only [idx12]; have := sn.isLt; womega wb
  have hsnEq : (⟨idx12.val - 8, by womega wb⟩ : Fin 2) = sn := Fin.ext (by dsimp only [idx12]; womega wb)
  have hopen := (sig_zero_lt_write inv rl idx12 l).2.1 h8 h10
  dsimp only at hopen; rw [hsnEq] at hopen
  have hopen' : l * metaSteps wb + 12 < g.mEmit rl ∧
      g.mEmitIdx rl (l * metaSteps wb + 12) < g.pEmitIdx (rankOf sn (localRankOf rl)) (l * 27 + if nodeOf rl = 0 then 6 else 11) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv rl idx12 l hopen'
    (fun h59 => mEmitIdx_lt_of_lt inv (by have := sn.isLt; womega wb) h59)
    ⟨fun hlt8 _ => by womega wb, fun _ _ _ => by simp [hsnEq], fun hge10 _ => by womega wb⟩ h1 h2 hmid, fun h => h⟩

/-- Own-rank `fwdSig` → `metaCta d` `fwdWait` `ReadsFrom`. -/
private theorem readsFrom_fwdSig_meta {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (d : Fin 4) (srcLr : Fin 2) (hwLt : l * metaSteps wb + (44 + intraShift wb) + srcLr.val < g.mEmit d) :
    let rl := rankOf (nodeOf d) srcLr
    let st := l * metaSteps wb + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧
    ReadsFrom s.history (g.mEmitIdx rl st) (g.mEmitIdx d (l * metaSteps wb + (44 + intraShift wb) + srcLr.val))
      (.word (fwdSigCell d srcLr)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordFwdWait l d srcLr hwLt
  let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; womega wb⟩
  have hsc : sigCellOf d idx12 = fwdSigCell d srcLr := sigCellOf_fwd d srcLr
  have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; womega wb
  have hlrEq : (⟨idx12.val - 10, by dsimp only [idx12]; have := srcLr.isLt; womega wb⟩ : Fin 2) = srcLr :=
    Fin.ext (by dsimp only [idx12]; womega wb)
  have hopen := (sig_zero_lt_write inv d idx12 l).2.2 h10
  dsimp only at hopen; rw [hlrEq] at hopen
  have hopen' : l * metaSteps wb + 12 < g.mEmit d ∧
      g.mEmitIdx d (l * metaSteps wb + 12) < g.mEmitIdx (rankOf (nodeOf d) srcLr) (l * metaSteps wb + if localRankOf d = 0 then 37 else 41) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
    (fun h59 => mEmitIdx_lt_of_lt inv (by have := srcLr.isLt; womega wb) h59)
    ⟨fun hlt8 _ => by womega wb, fun _ hlt10 _ => by womega wb, fun _ _ => by simp [hlrEq]⟩ h1 h2 hmid, fun h => h⟩

/-- Own-rank `fwdSig` → `pushCta d` C12 `fwdWait` `ReadsFrom`. -/
private theorem readsFrom_fwdSig_push {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (d : Fin 4) (srcLr : Fin 2) (hwLt : l * 27 + 14 + srcLr.val < g.pEmit d) :
    let rl := rankOf (nodeOf d) srcLr
    let st := l * metaSteps wb + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧
    ReadsFrom s.history (g.mEmitIdx rl st) (g.pEmitIdx d (l * 27 + 14 + srcLr.val))
      (.word (fwdSigCell d srcLr)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordPushFwdWait l d srcLr hwLt
  let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; womega wb⟩
  have hsc : sigCellOf d idx12 = fwdSigCell d srcLr := sigCellOf_fwd d srcLr
  have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; womega wb
  have hlrEq : (⟨idx12.val - 10, by dsimp only [idx12]; have := srcLr.isLt; womega wb⟩ : Fin 2) = srcLr :=
    Fin.ext (by dsimp only [idx12]; womega wb)
  have hopen := (sig_zero_lt_write inv d idx12 l).2.2 h10
  dsimp only at hopen; rw [hlrEq] at hopen
  have hopen' : l * metaSteps wb + 12 < g.mEmit d ∧
      g.mEmitIdx d (l * metaSteps wb + 12) < g.mEmitIdx (rankOf (nodeOf d) srcLr) (l * metaSteps wb + if localRankOf d = 0 then 37 else 41) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
    (fun h59 => by
      have := push_lt25_lt_meta59 inv d l (14 + srcLr.val) (by have := srcLr.isLt; womega wb) h59
      simpa [Nat.add_assoc] using this)
    ⟨fun hlt8 _ => by womega wb, fun _ hlt10 _ => by womega wb, fun _ _ => by simp [hlrEq]⟩ h1 h2 hmid, fun h => h⟩

private theorem all_onlyAddsTo_delivered {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (a : Agent) {idx : Nat} {x : Occurrence} (hidx : s.history[idx]? = some x) :
    x.onlyAddsTo (.delivered a) := by
  rcases inv.histExhaust idx x hidx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hidx; cases hidx
    intro q h; cases h
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo]
    unfold metaRepStepAt metaStepAt metaFlagStep; simp only [Bool.false_eq_true, ↓reduceIte]; generalize metaStepKind (metaEmbed wb ⟨k % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) = kind
    cases kind <;> dsimp only [FwdFlags.repaired] <;> (try split_ifs) <;>
      simp [mkStep, Event.onlyAddsTo, peBar, intraBar, gridBar]
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hidx; cases hidx
    intro q h; cases h
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo]
    unfold pushRepStep pushFlagStep; generalize pushStepKind ⟨k % 27, Nat.mod_lt _ (by decide)⟩ = kind
    cases kind <;> dsimp only [FwdFlags.repaired] <;> (try split_ifs) <;>
      simp [mkStep, Event.onlyAddsTo, peBar, intraBar, gridBar]
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo]
    refine ⟨?_, fun q _ h => by cases h⟩
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut]

/-- Signed Hop-1 `QuietCompletionEdge` (`Or.inr rfl`, strictly `.ownRank`!):
delivery of `dataPut l p s0 d` into `rl := relayOf s0 (nodeOf d)` happens-before `metaCta rl`'s
C4 own-rank wait `l * metaSteps wb + 32 + (nodeOf s0).val` at `p.relayDataCell l s0 d k`. -/
private theorem hb_quiet_hop1 {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * metaSteps wb + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d))) :
    g.deliv (.data l s0 d) = true ∧
    HB L s.history (p.relayDataCell l s0 d k)
      (g.delivIdx (.data l s0 d)) (g.mEmitIdx (relayOf s0 (nodeOf d)) (l * metaSteps wb + 32 + (nodeOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hndRl : nodeOf rl = nodeOf d := by simp [rl, relayOf]
  have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
  obtain ⟨hsigLt, hrf⟩ := readsFrom_relaySig inv l rl (nodeOf s0) hwLt
  rw [hsEq, hndRl] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.mEmitAt rl (l * metaSteps wb + 32 + (nodeOf s0).val) hwLt
  have hevW : (metaRepStepAt wb p rl ((l * metaSteps wb + 32 + (nodeOf s0).val) / metaSteps wb)
      ⟨(l * metaSteps wb + 32 + (nodeOf s0).val) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta rl, .wait (.word (relaySigCell rl (nodeOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf s0) with hns | hns
    · simp only [hns, Fin.val_zero, Nat.add_zero]
      have h1 : (l * metaSteps wb + 32) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 32) % metaSteps wb = 32 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
    · simp only [hns, Fin.val_one]
      have h1 : (l * metaSteps wb + 32 + 1) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 32 + 1) % metaSteps wb = 33 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
  let qStep := l * 27 + (if nodeOf d = 0 then 5 else 10)
  let qN := 4 * l + (if nodeOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.pEmit s0 ∧ g.deliv (.data l s0 d) = true ∧
      g.delivIdx (.data l s0 d) < g.pEmitIdx s0 qStep ∧
      g.pEmitIdx s0 qStep < g.pEmitIdx s0 (l * 27 + if nodeOf d = 0 then 6 else 11) := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [qStep, hnd, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet0 l s0 d hnd (by womega wb)
      exact ⟨by womega wb, hd, hlt, pEmitIdx_lt_of_lt inv (by womega wb) hsigLt⟩
    · simp only [qStep, hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet1 l s0 d hnd (by womega wb)
      exact ⟨by womega wb, hd, hlt, pEmitIdx_lt_of_lt inv (by womega wb) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.data l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.pEmitAt s0 qStep hqLt
  obtain ⟨_, hatR⟩ := inv.pEmitAt s0 (l * 27 + if nodeOf d = 0 then 6 else 11) hsigLt
  have hevQ : (pushRepStep p s0 (qStep / 27) ⟨qStep % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta s0, .wait (.delivered (pushCta s0)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [qStep, qN, hnd, ↓reduceIte]
      have h1 : (l * 27 + 5) / 27 = l := by womega wb
      have h2 : (l * 27 + 5) % 27 = 5 := by womega wb
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired]
    · simp only [qStep, qN, hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 27 + 10) / 27 = l := by womega wb
      have h2 : (l * 27 + 10) % 27 = 10 := by womega wb
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired]
  have hevR : (pushRepStep p s0 ((l * 27 + if nodeOf d = 0 then 6 else 11) / 27)
      ⟨(l * 27 + if nodeOf d = 0 then 6 else 11) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta s0, .bump ⟨.word (relaySigCell rl (nodeOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [hnd, ↓reduceIte]
      have h1 : (l * 27 + 6) / 27 = l := by womega wb
      have h2 : (l * 27 + 6) % 27 = 6 := by womega wb
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, rl, hnd]
    · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 27 + 11) / 27 = l := by womega wb
      have h2 : (l * 27 + 11) % 27 = 11 := by womega wb
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, rl, hnd]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨pushCta s0, dataPut l p s0 d, tagInitIdxAt wb g (.data l s0 d), g.pEmitIdx s0 qStep,
    g.pEmitIdx s0 (l * 27 + if nodeOf d = 0 then 6 else 11), pushCta s0, metaCta rl,
    .wait (.word (relaySigCell rl (nodeOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [dataPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨pushCta s0, .complete (dataPut l p s0 d), pushCta s0, .delivered (pushCta s0), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (pushCta s0) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(pushCta s0, .bump ⟨.word (relaySigCell rl (nodeOf s0)), .add, 1, .shmem .release⟩),
      .word (relaySigCell rl (nodeOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (relaySigCell rl (nodeOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-- Signed Hop-2 `QuietCompletionEdge` for `metaCta d` (C11 + C12, `Or.inr rfl`, strictly `.ownRank`!). -/
private theorem hb_quiet_hop2_meta {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * metaSteps wb + (44 + intraShift wb) + (localRankOf s0).val < g.mEmit d) :
    g.deliv (.fwd l s0 d) = true ∧
    HB L s.history (p.recvDataCell l s0 d k)
      (g.delivIdx (.fwd l s0 d)) (g.mEmitIdx d (l * metaSteps wb + (44 + intraShift wb) + (localRankOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hrlEq : rankOf (nodeOf d) (localRankOf s0) = rl := rfl
  obtain ⟨hsigLt, hrf⟩ := readsFrom_fwdSig_meta inv l d (localRankOf s0) hwLt
  rw [hrlEq] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.mEmitAt d (l * metaSteps wb + (44 + intraShift wb) + (localRankOf s0).val) hwLt
  have hevW : (metaRepStepAt wb p d ((l * metaSteps wb + (44 + intraShift wb) + (localRankOf s0).val) / metaSteps wb)
      ⟨(l * metaSteps wb + (44 + intraShift wb) + (localRankOf s0).val) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta d, .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · simp only [hlr, Fin.val_zero, Nat.add_zero]
      have h1 : (l * metaSteps wb + (44 + intraShift wb)) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + (44 + intraShift wb)) % metaSteps wb = (44 + intraShift wb) := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
    · simp only [hlr, Fin.val_one]
      have h1 : (l * metaSteps wb + (44 + intraShift wb) + 1) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + (44 + intraShift wb) + 1) % metaSteps wb = (45 + intraShift wb) := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
  let qStep := l * metaSteps wb + (if localRankOf d = 0 then 36 else 40)
  let qN := 4 * l + (if localRankOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.mEmit rl ∧ g.deliv (.fwd l s0 d) = true ∧
      g.delivIdx (.fwd l s0 d) < g.mEmitIdx rl qStep ∧
      g.mEmitIdx rl qStep < g.mEmitIdx rl (l * metaSteps wb + if localRankOf d = 0 then 37 else 41) := by
    have hs0Eq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, hld, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 0 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet0 l rl (nodeOf s0) (by womega wb)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by womega wb, hd, hlt, mEmitIdx_lt_of_lt inv (by womega wb) hsigLt⟩
    · simp only [qStep, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 1 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet1 l rl (nodeOf s0) (by womega wb)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by womega wb, hd, hlt, mEmitIdx_lt_of_lt inv (by womega wb) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.fwd l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.mEmitAt rl qStep hqLt
  obtain ⟨_, hatR⟩ := inv.mEmitAt rl (l * metaSteps wb + if localRankOf d = 0 then 37 else 41) hsigLt
  have hevQ : (metaRepStepAt wb p rl (qStep / metaSteps wb) ⟨qStep % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta rl, .wait (.delivered (metaCta rl)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, qN, hld, ↓reduceIte]
      have h1 : (l * metaSteps wb + 36) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 36) % metaSteps wb = 36 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired])
    · simp only [qStep, qN, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * metaSteps wb + 40) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 40) % metaSteps wb = 40 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired])
  have hevR : (metaRepStepAt wb p rl ((l * metaSteps wb + if localRankOf d = 0 then 37 else 41) / metaSteps wb)
      ⟨(l * metaSteps wb + if localRankOf d = 0 then 37 else 41) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [hld, ↓reduceIte]
      have h1 : (l * metaSteps wb + 37) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 37) % metaSteps wb = 37 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, rl, relayOf, ← hld])
    · simp only [hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * metaSteps wb + 41) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 41) % metaSteps wb = 41 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, rl, relayOf, ← hld])
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨metaCta rl, fwdPut l p s0 d, tagInitIdxAt wb g (.fwd l s0 d), g.mEmitIdx rl qStep,
    g.mEmitIdx rl (l * metaSteps wb + if localRankOf d = 0 then 37 else 41), metaCta rl, metaCta d,
    .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [fwdPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨metaCta rl, .complete (fwdPut l p s0 d), metaCta rl, .delivered (metaCta rl), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (metaCta rl) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩),
      .word (fwdSigCell d (localRankOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (fwdSigCell d (localRankOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-- Signed Hop-2 `QuietCompletionEdge` for `pushCta d` (C11 + C12, `Or.inr rfl`, strictly `.ownRank`!). -/
private theorem hb_quiet_hop2_push {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 27 + 14 + (localRankOf s0).val < g.pEmit d) :
    g.deliv (.fwd l s0 d) = true ∧
    HB L s.history (p.recvDataCell l s0 d k)
      (g.delivIdx (.fwd l s0 d)) (g.pEmitIdx d (l * 27 + 14 + (localRankOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hrlEq : rankOf (nodeOf d) (localRankOf s0) = rl := rfl
  obtain ⟨hsigLt, hrf⟩ := readsFrom_fwdSig_push inv l d (localRankOf s0) hwLt
  rw [hrlEq] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.pEmitAt d (l * 27 + 14 + (localRankOf s0).val) hwLt
  have hevW : (pushRepStep p d ((l * 27 + 14 + (localRankOf s0).val) / 27)
      ⟨(l * 27 + 14 + (localRankOf s0).val) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta d, .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · simp only [hlr, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 27 + 14) / 27 = l := by womega wb
      have h2 : (l * 27 + 14) % 27 = 14 := by womega wb
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
    · simp only [hlr, Fin.val_one]
      have h1 : (l * 27 + 14 + 1) / 27 = l := by womega wb
      have h2 : (l * 27 + 14 + 1) % 27 = 15 := by womega wb
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
  let qStep := l * metaSteps wb + (if localRankOf d = 0 then 36 else 40)
  let qN := 4 * l + (if localRankOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.mEmit rl ∧ g.deliv (.fwd l s0 d) = true ∧
      g.delivIdx (.fwd l s0 d) < g.mEmitIdx rl qStep ∧
      g.mEmitIdx rl qStep < g.mEmitIdx rl (l * metaSteps wb + if localRankOf d = 0 then 37 else 41) := by
    have hs0Eq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, hld, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 0 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet0 l rl (nodeOf s0) (by womega wb)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by womega wb, hd, hlt, mEmitIdx_lt_of_lt inv (by womega wb) hsigLt⟩
    · simp only [qStep, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 1 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet1 l rl (nodeOf s0) (by womega wb)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by womega wb, hd, hlt, mEmitIdx_lt_of_lt inv (by womega wb) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.fwd l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.mEmitAt rl qStep hqLt
  obtain ⟨_, hatR⟩ := inv.mEmitAt rl (l * metaSteps wb + if localRankOf d = 0 then 37 else 41) hsigLt
  have hevQ : (metaRepStepAt wb p rl (qStep / metaSteps wb) ⟨qStep % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta rl, .wait (.delivered (metaCta rl)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, qN, hld, ↓reduceIte]
      have h1 : (l * metaSteps wb + 36) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 36) % metaSteps wb = 36 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired])
    · simp only [qStep, qN, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * metaSteps wb + 40) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 40) % metaSteps wb = 40 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired])
  have hevR : (metaRepStepAt wb p rl ((l * metaSteps wb + if localRankOf d = 0 then 37 else 41) / metaSteps wb)
      ⟨(l * metaSteps wb + if localRankOf d = 0 then 37 else 41) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
      ⟨metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [hld, ↓reduceIte]
      have h1 : (l * metaSteps wb + 37) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 37) % metaSteps wb = 37 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, rl, relayOf, ← hld])
    · simp only [hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * metaSteps wb + 41) / metaSteps wb = l := by womega wb
      have h2 : (l * metaSteps wb + 41) % metaSteps wb = 41 := by womega wb
      rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, rl, relayOf, ← hld])
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨metaCta rl, fwdPut l p s0 d, tagInitIdxAt wb g (.fwd l s0 d), g.mEmitIdx rl qStep,
    g.mEmitIdx rl (l * metaSteps wb + if localRankOf d = 0 then 37 else 41), metaCta rl, pushCta d,
    .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [fwdPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨metaCta rl, .complete (fwdPut l p s0 d), metaCta rl, .delivered (metaCta rl), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (metaCta rl) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩),
      .word (fwdSigCell d (localRankOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (fwdSigCell d (localRankOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-! ### Public C8 Signal Reuse Theorems (Owner 9.7 Q4 (b) & 9.8 Q2 (c), strictly `.ownRank`) -/

/-- **C8 Zeroing Mode Discipline (Owner 9.7 Q4 (b)):**
1. Every L139 zeroing step emits `.bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩`, and
2. In every reachable run of `multiForwardingLaunch K reach p w`, every occurrence accessing any
   signal word `sigCellOf r idx` uses a `.shmem` mode (zero plain stores or loads on signal words). -/
theorem fwdAt_c8_zeroing_shmem_only (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    (∀ (r : Fin 4) (l : Nat) (idx : Fin 12),
      (metaRepStepAt wb p r l ⟨idx.val, by have := idx.isLt; womega wb⟩).emit.event =
        .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩) ∧
    (∀ sched final, Run L
        (L.initial init) sched final →
      ∀ (i : Nat) (x : Occurrence), final.history[i]? = some x → ∀ r idx k m,
        x.access (sigCellOf r idx) k m → ∃ o, m = .shmem o) := by
  refine ⟨fun r l idx => ?_, fun sched final run i x hi r idx k m hacc => ?_⟩
  · have h42 : idx.val < 42 := by have := idx.isLt; omega
    rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, idx.isLt, h42, mkStep, FwdFlags.repaired]
  · obtain ⟨g, inv⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run
    exact no_plain_access_sig inv hi r idx hacc

/-- **C8 Cross-Launch Signal Reuse Ordering (`HB` at `reach = .ownRank` and arbitrary `reach`,
Owner 9.7 Q4 (b) + 9.8 Q2 (c)):**
In every reachable run of `multiForwardingLaunch K reach p w`, for ANY two history occurrences
`i < j` touching `sigCellOf r idx` where `j` is `metaCta r`'s L139 C8 `SET 0` on `sigCellOf r idx`,
EVERY prior occurrence `i` touching `sigCellOf r idx` — whether a prior launch's L139 `SET 0`,
a prior launch's peer signal write (`splitPut`/`offsetPut` delivery, `relaySig`, or `fwdSig`),
or a prior launch's signal wait (by `metaCta r` C3/C4/C12/C14 OR `pushCta r` C12/C14!) —
strictly happens-before `j` at `reach` (including `.ownRank`), using ZERO `CountingEdge`s and
ZERO `intraBar` edges! -/
theorem fwdAt_c8_prior_access_hb_next_zero (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run L
      (L.initial init) sched final)
    {r : Fin 4} {idx : Fin 12} {i j : Nat} {xi xj : Occurrence} {k : AccessKind} {m : Mode}
    (hlt : i < j)
    (hi : final.history[i]? = some xi)
    (hj : final.history[j]? = some xj)
    (haccI : xi.access (sigCellOf r idx) k m)
    (hzeroJ : xj = .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    HB L final.history (sigCellOf r idx) i j := by
  obtain ⟨g, inv⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run
  have hjId : ∃ lJ, lJ * metaSteps wb + idx.val < g.mEmit r ∧ j = g.mEmitIdx r (lJ * metaSteps wb + idx.val) := by
    have haccJ : xj.access (sigCellOf r idx) .store (.shmem .release) := by
      rw [hzeroJ]; simp [Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind]
    rcases classify_sig_write inv hj r idx haccJ rfl with
      ⟨lJ, hltJ, rfl⟩ | ⟨_, l', hd', rfl⟩ | ⟨_, _, l', hp', rfl⟩ | ⟨_, l', hm', rfl⟩
    · exact ⟨lJ, hltJ, rfl⟩
    · exfalso; obtain ⟨_, _, _, _, hdel⟩ := inv.delivAt _ hd'; rw [hdel] at hj; cases hj; cases hzeroJ
    · exfalso; obtain ⟨_, hat⟩ := inv.pEmitAt _ _ hp'; rw [hat] at hj; cases hj
      simp only [Occurrence.issued.injEq] at hzeroJ
      exact absurd hzeroJ.1 (Ne.symm (metaCta_ne_pushCta _ _))
    · exfalso; obtain ⟨_, hat⟩ := inv.mEmitAt _ _ hm'; rw [hat] at hj; cases hj
      simp only [Occurrence.issued.injEq, Emission.mk.injEq] at hzeroJ
      rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hzeroJ <;>
        (have hmod : (l' * metaSteps wb + 37) % metaSteps wb = 37 := by womega wb
         have hmod2 : (l' * metaSteps wb + 41) % metaSteps wb = 41 := by womega wb
         rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, hmod, hmod2] at hzeroJ)
  obtain ⟨lJ, hltJ, rfl⟩ := hjId
  have hsp : (sigCellOf r idx).space = .global r.val := sigCellOf_space r idx
  by_cases hwr : k.writes = true
  · rcases classify_sig_write inv hi r idx haccI hwr with
      ⟨lI, hltI, rfl⟩ | ⟨h8, lI, hdI, rfl⟩ | ⟨h8, h10, lI, hpI, rfl⟩ | ⟨h10, lI, hmI, rfl⟩
    · have hstLt : lI * metaSteps wb + idx.val < lJ * metaSteps wb + idx.val := by
        by_contra hge
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hge) with heq | hgt
        · rw [heq] at hlt; womega wb
        · have := mEmitIdx_lt_of_lt inv hgt hltI; womega wb
      exact hb_po_meta_emits inv _ hstLt hltJ
    · let s0 : Fin 4 := ⟨idx.val / 2, by womega wb⟩
      let kk : Fin 2 := ⟨idx.val % 2, by womega wb⟩
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).1 h8 hdI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * metaSteps wb + idx.val < lI * metaSteps wb + 12 by have := idx.isLt; womega wb) hopen.1
        womega wb
      have hmwLt : lI * metaSteps wb + 24 + 2 * s0.val + kk.val < lJ * metaSteps wb + idx.val := by
        have := s0.isLt; have := kk.isLt; womega wb
      have h1 := (hb_metaSig_meta inv lI r s0 kk (sigCellOf r idx) hsp (Nat.lt_trans hmwLt hltJ)).2
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hmwLt hltJ)
    · let sn : Fin 2 := ⟨idx.val - 8, by womega wb⟩
      let s0 := rankOf sn (localRankOf r)
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).2.1 h8 h10 hpI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * metaSteps wb + idx.val < lI * metaSteps wb + 12 by have := idx.isLt; womega wb) hopen.1
        womega wb
      have hrwLt : lI * metaSteps wb + 32 + sn.val < lJ * metaSteps wb + idx.val := by have := sn.isLt; womega wb
      obtain ⟨_, hrf⟩ := readsFrom_relaySig inv lI r sn (Nat.lt_trans hrwLt hltJ)
      obtain ⟨_, hatR⟩ := inv.pEmitAt s0 (lI * 27 + if nodeOf r = 0 then 6 else 11) hpI
      obtain ⟨_, hatW⟩ := inv.mEmitAt r (lI * metaSteps wb + 32 + sn.val) (Nat.lt_trans hrwLt hltJ)
      have hevR : (pushRepStep p s0 ((lI * 27 + if nodeOf r = 0 then 6 else 11) / 27)
          ⟨(lI * 27 + if nodeOf r = 0 then 6 else 11) % 27, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨pushCta s0, .bump ⟨.word (relaySigCell r sn), .add, 1, .shmem .release⟩, .noValue⟩ := by
        rcases fin2_cases (nodeOf r) with hnr | hnr
        · simp only [hnr, ↓reduceIte]
          have h1 : (lI * 27 + 6) / 27 = lI := by womega wb
          have h2 : (lI * 27 + 6) % 27 = 6 := by womega wb
          simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, s0, relayOf, ← hnr]
        · simp only [hnr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
          have h1 : (lI * 27 + 11) / 27 = lI := by womega wb
          have h2 : (lI * 27 + 11) % 27 = 11 := by womega wb
          simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, s0, relayOf, ← hnr]
      have hevW : (metaRepStepAt wb p r ((lI * metaSteps wb + 32 + sn.val) / metaSteps wb)
          ⟨(lI * metaSteps wb + 32 + sn.val) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
          ⟨metaCta r, .wait (.word (relaySigCell r sn)) .ge 1 (.shmem .acquire), .noValue⟩ := by
        rcases fin2_cases sn with hsn | hsn
        · simp only [hsn, Fin.val_zero, Nat.add_zero]
          have h1 : (lI * metaSteps wb + 32) / metaSteps wb = lI := by womega wb
          have h2 : (lI * metaSteps wb + 32) % metaSteps wb = 32 := by womega wb
          rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
        · simp only [hsn, Fin.val_one]
          have h1 : (lI * metaSteps wb + 32 + 1) / metaSteps wb = lI := by womega wb
          have h2 : (lI * metaSteps wb + 32 + 1) % metaSteps wb = 33 := by womega wb
          rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
      have h1 : HB L final.history (sigCellOf r idx)
          (g.pEmitIdx s0 (lI * 27 + if nodeOf r = 0 then 6 else 11)) (g.mEmitIdx r (lI * metaSteps wb + 32 + sn.val)) := by
        apply SyncEdge.hb_of_readsFrom (c := .word (relaySigCell r sn)) (m := .shmem .release) _
          (by rw [hatR, hevR]; rfl) (by rw [hatW, hevW]; rfl) rfl hrf
        exact ⟨.word (relaySigCell r sn), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hsp⟩⟩
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hrwLt hltJ)
    · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; womega wb⟩
      let rl := rankOf (nodeOf r) srcLr
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).2.2 h10 hmI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * metaSteps wb + idx.val < lI * metaSteps wb + 12 by have := idx.isLt; womega wb) hopen.1
        womega wb
      have hfwLt : lI * metaSteps wb + (44 + intraShift wb) + srcLr.val < lJ * metaSteps wb + idx.val := by have := srcLr.isLt; womega wb
      obtain ⟨_, hrf⟩ := readsFrom_fwdSig_meta inv lI r srcLr (Nat.lt_trans hfwLt hltJ)
      obtain ⟨_, hatR⟩ := inv.mEmitAt rl (lI * metaSteps wb + if localRankOf r = 0 then 37 else 41) hmI
      obtain ⟨_, hatW⟩ := inv.mEmitAt r (lI * metaSteps wb + (44 + intraShift wb) + srcLr.val) (Nat.lt_trans hfwLt hltJ)
      have hevR : (metaRepStepAt wb p rl ((lI * metaSteps wb + if localRankOf r = 0 then 37 else 41) / metaSteps wb)
          ⟨(lI * metaSteps wb + if localRankOf r = 0 then 37 else 41) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
          ⟨metaCta rl, .bump ⟨.word (fwdSigCell r srcLr), .add, 1, .shmem .release⟩, .noValue⟩ := by
        rcases fin2_cases (localRankOf r) with hlr | hlr
        · simp only [hlr, ↓reduceIte]
          have h1 : (lI * metaSteps wb + 37) / metaSteps wb = lI := by womega wb
          have h2 : (lI * metaSteps wb + 37) % metaSteps wb = 37 := by womega wb
          rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, rl, ← hlr])
        · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
          have h1 : (lI * metaSteps wb + 41) / metaSteps wb = lI := by womega wb
          have h2 : (lI * metaSteps wb + 41) % metaSteps wb = 41 := by womega wb
          rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, rl, ← hlr])
      have hevW : (metaRepStepAt wb p r ((lI * metaSteps wb + (44 + intraShift wb) + srcLr.val) / metaSteps wb)
          ⟨(lI * metaSteps wb + (44 + intraShift wb) + srcLr.val) % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
          ⟨metaCta r, .wait (.word (fwdSigCell r srcLr)) .ge 1 (.shmem .acquire), .noValue⟩ := by
        rcases fin2_cases srcLr with hlr | hlr
        · simp only [hlr, Fin.val_zero, Nat.add_zero]
          have h1 : (lI * metaSteps wb + (44 + intraShift wb)) / metaSteps wb = lI := by womega wb
          have h2 : (lI * metaSteps wb + (44 + intraShift wb)) % metaSteps wb = (44 + intraShift wb) := by womega wb
          rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
        · simp only [hlr, Fin.val_one]
          have h1 : (lI * metaSteps wb + (44 + intraShift wb) + 1) / metaSteps wb = lI := by womega wb
          have h2 : (lI * metaSteps wb + (44 + intraShift wb) + 1) % metaSteps wb = (45 + intraShift wb) := by womega wb
          rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at h1 h2 ⊢; simp [h1, h2, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, waitMode, FwdFlags.repaired])
      have h1 : HB L final.history (sigCellOf r idx)
          (g.mEmitIdx rl (lI * metaSteps wb + if localRankOf r = 0 then 37 else 41)) (g.mEmitIdx r (lI * metaSteps wb + (44 + intraShift wb) + srcLr.val)) := by
        apply SyncEdge.hb_of_readsFrom (c := .word (fwdSigCell r srcLr)) (m := .shmem .release) _
          (by rw [hatR, hevR]; rfl) (by rw [hatW, hevW]; rfl) rfl hrf
        exact ⟨.word (fwdSigCell r srcLr), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hsp⟩⟩
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hfwLt hltJ)
  · rcases inv.histExhaust i xi hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
    · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx haccI
      obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
      rcases occ_access_segment haccI with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
    · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
      have hrEq : r' = r := by
        simp only [Occurrence.access] at haccI
        unfold metaRepStepAt metaStepAt metaFlagStep at haccI
        simp only [Bool.false_eq_true, ↓reduceIte] at haccI
        generalize metaStepKind (metaEmbed wb ⟨k' % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) = kind at haccI
        cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at haccI <;> (try split_ifs at haccI) <;>
          simp [mkStep, Event.accesses, Bump.accesses, SignalOp.kind, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at haccI
        all_goals
          first
          | (rcases haccI with ⟨rfl, _, _⟩; exact absurd rfl hwr)
          | (rcases haccI with ⟨_, hcell, _⟩
             have hsp' := congrArg Addr.space hcell
             simp [sigCellOf_space, metaSigCell, relaySigCell, fwdSigCell] at hsp'
             exact Fin.ext hsp'.symm)
      subst hrEq
      have hstLt : k' < lJ * metaSteps wb + idx.val := by
        by_contra hge
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hge) with heq | hgt
        · rw [heq] at hlt; womega wb
        · have := mEmitIdx_lt_of_lt inv hgt hk'; womega wb
      exact hb_po_meta_emits inv _ hstLt hltJ
    · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx haccI
      obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
      rcases occ_access_segment haccI with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
    · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
      have hval := pushStepKind_stepVal ⟨k' % 27, Nat.mod_lt _ (by decide)⟩
      simp only [Occurrence.access] at haccI
      unfold pushRepStep pushFlagStep at haccI
      have hPushInfo : r' = r ∧ 14 ≤ k' % 27 ∧ k' % 27 < 24 := by
        cases hkind : pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ <;>
          rw [hkind] at hval haccI <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at haccI <;>
          simp [mkStep, Event.accesses, Bump.accesses, SignalOp.kind, gridBar, dataPut] at haccI
        · rcases haccI with ⟨rfl, _, _⟩; exact absurd rfl hwr
        · rename_i srcLr
          rcases haccI with ⟨_, hcell, _⟩
          have hsp' := congrArg Addr.space hcell
          simp [sigCellOf_space, fwdSigCell] at hsp'
          simp [PushStepKind.stepVal] at hval; have := srcLr.isLt
          exact ⟨Fin.ext hsp'.symm, by womega wb, by womega wb⟩
        · rename_i src kk
          rcases haccI with ⟨_, hcell, _⟩
          have hsp' := congrArg Addr.space hcell
          simp [sigCellOf_space, metaSigCell] at hsp'
          simp [PushStepKind.stepVal] at hval; have := src.isLt; have := kk.isLt
          exact ⟨Fin.ext hsp'.symm, by womega wb, by womega wb⟩
      obtain ⟨rfl, h14, h24⟩ := hPushInfo
      have hlLt : k' / 27 < lJ := by
        by_contra hge
        have hm44 := (inv.ordGr2P (k' / 27) r' (by womega wb)).1
        have h4413 := (inv.ordGr2P (k' / 27) r' (by womega wb)).2
        have h13k' := pEmitIdx_lt_of_lt inv (show (k' / 27) * 27 + 13 < k' by womega wb) hk'
        have hj44 := mEmitIdx_lt_of_lt inv (show lJ * metaSteps wb + idx.val < (k' / 27) * metaSteps wb + (42 + intraShift wb) by have := idx.isLt; womega wb) hm44
        womega wb
      have h58Lt : (k' / 27) * metaSteps wb + (56 + intraShift wb) < lJ * metaSteps wb + idx.val := by womega wb
      have hgr3 := hb_gridBar_p2m hL inv (sigCellOf r' idx) r' (k' / 27) 2 (Nat.lt_trans h58Lt hltJ)
      have h25Eq : gridPushStep (3 * (k' / 27) + (2 : Fin 3).val) = (k' / 27) * 27 + 25 := by
        unfold gridPushStep; simp [show (3 * (k' / 27) + 2) / 3 = k' / 27 by womega wb, show (3 * (k' / 27) + 2) % 3 = 2 by womega wb]
      rw [h25Eq] at hgr3
      have hp25 : (k' / 27) * 27 + 25 < g.pEmit r' := (inv.ordGr3M (k' / 27) r' (Nat.lt_trans h58Lt hltJ)).1
      have hpo1 := hb_po_push_emits inv (sigCellOf r' idx) (show k' < (k' / 27) * 27 + 25 by womega wb) hp25
      have hpo2 := hb_po_meta_emits inv (sigCellOf r' idx) h58Lt hltJ
      exact Relation.TransGen.trans (Relation.TransGen.trans hpo1 hgr3) hpo2
    · exfalso; obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
      simp only [Occurrence.access] at haccI
      cases tag with
      | split _ _ _ =>
        simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
          List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
          List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨rfl, _, _⟩
        · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
        · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
        · simp [AccessKind.writes, SignalOp.kind] at hwr
      | offset _ _ _ =>
        simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
          List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
          List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨rfl, _, _⟩
        · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
        · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
        · simp [AccessKind.writes, SignalOp.kind] at hwr
      | data _ _ _ =>
        simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
          Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
        · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
        · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
      | fwd _ _ _ =>
        simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
          Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
        · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
        · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- **C8 Same-Launch Opening-Barrier Ordering (Owner 9.7 Q4 (b)):**
In every reachable run of `multiForwardingLaunch K reach p w`, for every launch `l` and every
peer signal write `j` on `sigCellOf r idx`, `metaCta r`'s L139 C8 `SET 0` on `sigCellOf r idx`
occurs at an earlier history index `i < j`. This is history order, not happens-before; the proof
gets it through the L142 opening PE barrier. Signal words therefore start at `0` in every launch
even from arbitrary dirty initial values. -/
theorem fwdAt_c8_zero_before_peer_write (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run L
      (L.initial init) sched final)
    {r : Fin 4} {idx : Fin 12} {j : Nat} {xj : Occurrence} {k : AccessKind} {m : Mode}
    (hj : final.history[j]? = some xj)
    (haccJ : xj.access (sigCellOf r idx) k m) (hwr : k.writes = true)
    (hnotZero : xj ≠ .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    ∃ i < j, final.history[i]? = some (.issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) := by
  obtain ⟨g, inv⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run
  have hzeroAt : ∀ l, l * metaSteps wb + 12 < g.mEmit r →
      final.history[g.mEmitIdx r (l * metaSteps wb + idx.val)]? = some (.issued (metaCta r)
        ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) := by
    intro l h12
    obtain ⟨_, hat⟩ := inv.mEmitAt r (l * metaSteps wb + idx.val) (by have := idx.isLt; womega wb)
    have hmod : (l * metaSteps wb + idx.val) % metaSteps wb = idx.val := by have := idx.isLt; womega wb
    have h42 : idx.val < 42 := by have := idx.isLt; omega
    rw [hat]; (rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at hmod ⊢; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, hmod, idx.isLt, h42]))
  rcases classify_sig_write inv hj r idx haccJ hwr with
    ⟨l, hlt, rfl⟩ | ⟨h8, l, hd, rfl⟩ | ⟨h8, h10, l, hp, rfl⟩ | ⟨h10, l, hm, rfl⟩
  · exfalso; apply hnotZero
    obtain ⟨_, hat⟩ := inv.mEmitAt r (l * metaSteps wb + idx.val) hlt
    rw [hat] at hj; cases hj
    have hmod : (l * metaSteps wb + idx.val) % metaSteps wb = idx.val := by have := idx.isLt; womega wb
    have h42 : idx.val < 42 := by have := idx.isLt; omega
    rcases Bool.eq_false_or_eq_true wb with rfl | rfl <;> (simp only [metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at hmod ⊢; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, intraShift, metaSteps, mkStep, FwdFlags.repaired, hmod, idx.isLt, h42])
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).1 h8 hd
    exact ⟨g.mEmitIdx r (l * metaSteps wb + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).2.1 h8 h10 hp
    exact ⟨g.mEmitIdx r (l * metaSteps wb + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).2.2 h10 hm
    exact ⟨g.mEmitIdx r (l * metaSteps wb + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩

/-! ### Public Event-Level P8 Metadata Agreement Theorems -/

/-- P8 metadata agreement at completion of `multiForwardingLaunch K reach` (`0 < K`):
both `CountsAgree (K - 1) p final.mem` and `OffsetsAgree (K - 1) p final.mem` hold. -/
theorem fwdAt_p8_complete (wb : Bool) (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run L
      (L.initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree (K - 1) p final.mem ∧ OffsetsAgree (K - 1) p final.mem := by
  obtain ⟨g, inv⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run
  have hmDone : ∀ d : Fin 4, g.mSeg d = K * metaSteps wb + 1 ∧ g.mEmit d = K * metaSteps wb := fun d => by
    rcases inv.pcMeta d with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hseg, _⟩
    · rw [hcomp.1 (metaCta d)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta d)] at hpc; cases hpc
    · exact ⟨hseg, he⟩
  refine ⟨fun d s0 => ?_, fun d s0 => ?_⟩
  · have hd : g.deliv (.split (K - 1) s0 d) = true :=
      (inv.ordMetaWait (K - 1) d s0 0 (by have := (hmDone d).2; have := s0.isLt; womega wb)).1
    have h32 : 32 < g.mSeg d := by have := (hmDone d).1; womega wb
    exact ⟨inv.memRecvSplits (K - 1) d s0 hd, inv.memOutSplits d s0 h32⟩
  · have hd : g.deliv (.offset (K - 1) s0 d) = true :=
      (inv.ordMetaWait (K - 1) d s0 1 (by have := (hmDone d).2; have := s0.isLt; womega wb)).1
    have h32 : 32 < g.mSeg d := by have := (hmDone d).1; womega wb
    exact ⟨inv.memRecvOffsets (K - 1) d s0 hd, inv.memOutOff d s0 h32⟩


/-! ### Zero-`CountingEdge`, Zero-`intraBar` DRF (`multiForwarding_drf` & `forwarding_drf`) -/

private inductive PlainWriteKind (wb : Bool) (p : Params) (g : Ghost) (i : Nat) (q : Addr) : Prop
  | buildMeta (l : Nat) (r d : Fin 4) (hm : l * metaSteps wb + 14 < g.mSeg r) (hi : i = g.mSegIdx r (l * metaSteps wb + 14))
      (hq : q = perNodeOffCell r d ∨ q = inOffCell r d)
  | computeOut (l : Nat) (d s0 : Fin 4) (hm : l * metaSteps wb + 32 < g.mSeg d) (hi : i = g.mSegIdx d (l * metaSteps wb + 32))
      (hq : q = outSplitsCell d s0 ∨ q = outOffCell d s0)
  | localCopy0 (l : Nat) (d s0 : Fin 4) (kk : Nat) (hlr : localRankOf s0 = 0) (hkk : kk < p.count s0 d * p.H)
      (hm : l * metaSteps wb + (54 + intraShift wb) < g.mSeg d) (hi : i = g.mSegIdx d (l * metaSteps wb + (54 + intraShift wb))) (hq : q = p.outputDataCell s0 d kk)
  | localCopy1 (l : Nat) (d s0 : Fin 4) (kk : Nat) (hlr : localRankOf s0 = 1) (hkk : kk < p.count s0 d * p.H)
      (hp : l * 27 + 24 < g.pSeg d) (hi : i = g.pSegIdx d (l * 27 + 24)) (hq : q = p.outputDataCell s0 d kk)
  | splitDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.split l s0 d) = true)
      (hi : i = g.delivIdx (.split l s0 d)) (hq : q = recvSplitsCell l d s0)
  | offsetDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.offset l s0 d) = true)
      (hi : i = g.delivIdx (.offset l s0 d)) (hq : q = recvOffsetsCell l d s0)
  | dataDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data l s0 d) = true) (hi : i = g.delivIdx (.data l s0 d)) (hq : q = p.relayDataCell l s0 d kk)
  | fwdDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.fwd l s0 d) = true) (hi : i = g.delivIdx (.fwd l s0 d)) (hq : q = p.recvDataCell l s0 d kk)

private inductive PlainAccessKind (wb : Bool) (p : Params) (g : Ghost) (i : Nat) (q : Addr) : Prop
  | buildMeta (l : Nat) (r : Fin 4) (hm : l * metaSteps wb + 14 < g.mSeg r) (hi : i = g.mSegIdx r (l * metaSteps wb + 14))
      (hq : (∃ d, q = inSplitsCell r d) ∨ (∃ d, q = perNodeOffCell r d) ∨ (∃ d, q = inOffCell r d))
  | computeOut (l : Nat) (d : Fin 4) (hm : l * metaSteps wb + 32 < g.mSeg d) (hi : i = g.mSegIdx d (l * metaSteps wb + 32))
      (hq : (∃ s0, q = recvSplitsCell l d s0) ∨ (∃ s0, q = recvOffsetsCell l d s0) ∨
            (∃ s0, q = outSplitsCell d s0) ∨ (∃ s0, q = outOffCell d s0))
  | localCopy0 (l : Nat) (d : Fin 4) (hm : l * metaSteps wb + (54 + intraShift wb) < g.mSeg d) (hi : i = g.mSegIdx d (l * metaSteps wb + (54 + intraShift wb)))
      (hq : (∃ sn : Fin 2, q = outSplitsCell d (rankOf sn 0)) ∨
            (∃ sn : Fin 2, q = outOffCell d (rankOf sn 0)) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 0) d * p.H ∧ q = p.recvDataCell l (rankOf sn 0) d kk) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 0) d * p.H ∧ q = p.outputDataCell (rankOf sn 0) d kk))
  | readMetaPush (l : Nat) (r d : Fin 4) (stOff : Nat) (hst : 2 ≤ stOff ∧ stOff ≤ 8)
      (hp : l * 27 + stOff < g.pSeg r) (hi : i = g.pSegIdx r (l * 27 + stOff))
      (hq : q = inSplitsCell r d ∨ q = inOffCell r d ∨ q = perNodeOffCell r d)
  | localCopy1 (l : Nat) (d : Fin 4) (hp : l * 27 + 24 < g.pSeg d) (hi : i = g.pSegIdx d (l * 27 + 24))
      (hq : (∃ sn : Fin 2, q = outSplitsCell d (rankOf sn 1)) ∨
            (∃ sn : Fin 2, q = outOffCell d (rankOf sn 1)) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 1) d * p.H ∧ q = p.recvDataCell l (rankOf sn 1) d kk) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 1) d * p.H ∧ q = p.outputDataCell (rankOf sn 1) d kk))
  | splitDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.split l s0 d) = true)
      (hi : i = g.delivIdx (.split l s0 d)) (hq : q = inSplitsCell s0 d ∨ q = recvSplitsCell l d s0)
  | offsetDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.offset l s0 d) = true)
      (hi : i = g.delivIdx (.offset l s0 d)) (hq : q = perNodeOffCell s0 d ∨ q = recvOffsetsCell l d s0)
  | dataDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data l s0 d) = true) (hi : i = g.delivIdx (.data l s0 d))
      (hq : q = p.sendDataCell s0 d kk ∨ q = p.relayDataCell l s0 d kk)
  | fwdDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.fwd l s0 d) = true) (hi : i = g.delivIdx (.fwd l s0 d))
      (hq : q = p.relayDataCell l s0 d kk ∨ q = p.recvDataCell l s0 d kk)

private theorem classify_plain_write {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : s.history[i]? = some x) (hacc : x.access q k m) (hwr : k.writes = true) :
    PlainWriteKind wb p g i q ∨ (∃ r idx, q = sigCellOf r idx) := by
  rcases inv.histExhaust i x hi with ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStepAt_seg_eq wb] at hseg
      split_ifs at hseg with h14 h32 h56
      · dsimp only at h14
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / metaSteps wb; have hkEq : l * metaSteps wb + 14 = k' := by dsimp only [l]; womega wb
          simp only [buildMetaSeg, buildMetaWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨d, rfl | rfl⟩
          · exact Or.inl (.buildMeta l r d (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inl rfl))
          · exact Or.inl (.buildMeta l r d (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inr rfl))
      · dsimp only at h32
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / metaSteps wb; have hkEq : l * metaSteps wb + 32 = k' := by dsimp only [l]; womega wb
          simp only [computeOutMetaSeg, computeOutMetaWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨s0, rfl | rfl⟩
          · exact Or.inl (.computeOut l r s0 (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inl rfl))
          · exact Or.inl (.computeOut l r s0 (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inr rfl))
      · dsimp only at h56
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / metaSteps wb; have hkEq : l * metaSteps wb + (54 + intraShift wb) = k' := by dsimp only [l]; womega wb
          simp only [localCopySeg, localCopyWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨sn, kk, hkk, rfl⟩
          exact Or.inl (.localCopy0 l r (rankOf sn 0) kk (by simp) hkk (by rw [hkEq]; exact hk') (by rw [hkEq]) rfl)
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.mEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaRepStepAt metaStepAt metaFlagStep at hacc
    simp only [Bool.false_eq_true, ↓reduceIte] at hacc
    generalize metaStepKind (metaEmbed wb ⟨k' % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    · rcases hacc with ⟨_, rfl, _⟩; exact Or.inr ⟨r, _, rfl⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨_, rfl, _⟩
      exact Or.inr ⟨_, ⟨10 + (localRankOf r).val, by womega wb⟩, (sigCellOf_fwd _ _).symm⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg with h2 h3 h7 h8 h24
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · dsimp only at h24
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 27; have hkEq : l * 27 + 24 = k' := by womega wb
          simp only [localCopySeg, localCopyWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨sn, kk, hkk, rfl⟩
          exact Or.inl (.localCopy1 l r (rankOf sn 1) kk (by simp) hkk (by rw [hkEq]; exact hk') (by rw [hkEq]) rfl)
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.pEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc
    generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    · rcases hacc with ⟨_, rfl, _⟩
      exact Or.inr ⟨_, ⟨8 + (nodeOf r).val, by womega wb⟩, (sigCellOf_relay _ _).symm⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨_, rfl, _⟩
      · exact Or.inl (.splitDeliv l s0 d hd rfl rfl)
      · simp [AccessKind.writes] at hwr
      · exact Or.inr ⟨d, ⟨s0.val * 2 + 0, by have := s0.isLt; womega wb⟩, (sigCellOf_meta d s0 0).symm⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨_, rfl, _⟩
      · exact Or.inl (.offsetDeliv l s0 d hd rfl rfl)
      · simp [AccessKind.writes] at hwr
      · exact Or.inr ⟨d, ⟨s0.val * 2 + 1, by have := s0.isLt; womega wb⟩, (sigCellOf_meta d s0 1).symm⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, _, rfl, _, _⟩
      · exact Or.inl (.dataDeliv l s0 d kk hkk hd rfl rfl)
      · simp [AccessKind.writes] at hwr
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, _, rfl, _, _⟩
      · exact Or.inl (.fwdDeliv l s0 d kk hkk hd rfl rfl)
      · simp [AccessKind.writes] at hwr

private theorem classify_access_nonSig {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : s.history[i]? = some x) (hacc : x.access q k m)
    (hns : q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
           q.region ≠ ("fwd_signal" : RegionName)) :
    PlainAccessKind wb p g i q := by
  rcases inv.histExhaust i x hi with ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStepAt_seg_eq wb] at hseg
      split_ifs at hseg with h14 h32 h56
      · dsimp only at h14
        let l := k' / metaSteps wb; have hkEq : l * metaSteps wb + 14 = k' := by dsimp only [l]; womega wb
        refine .buildMeta l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨d, rfl⟩⟩ | ⟨_, _, ⟨d, rfl | rfl⟩⟩
        · exact Or.inl ⟨d, rfl⟩
        · exact Or.inr (Or.inl ⟨d, rfl⟩)
        · exact Or.inr (Or.inr ⟨d, rfl⟩)
      · dsimp only at h32
        let l := k' / metaSteps wb; have hkEq : l * metaSteps wb + 32 = k' := by dsimp only [l]; womega wb
        refine .computeOut l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨s0, rfl | rfl⟩⟩ | ⟨_, _, ⟨s0, rfl | rfl⟩⟩
        · exact Or.inl ⟨s0, rfl⟩
        · exact Or.inr (Or.inl ⟨s0, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨s0, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨s0, rfl⟩))
      · dsimp only at h56
        let l := k' / metaSteps wb; have hkEq : l * metaSteps wb + (54 + intraShift wb) = k' := by dsimp only [l]; womega wb
        refine .localCopy0 l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩⟩ | ⟨_, _, ⟨sn, kk, hkk, rfl⟩⟩
        · exact Or.inl ⟨sn, rfl⟩
        · exact Or.inr (Or.inl ⟨sn, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨sn, kk, hkk, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨sn, kk, hkk, rfl⟩))
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · exfalso; obtain ⟨_, hat⟩ := inv.mEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaRepStepAt metaStepAt metaFlagStep at hacc; simp only [Bool.false_eq_true, ↓reduceIte] at hacc; generalize metaStepKind (metaEmbed wb ⟨k' % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    all_goals rcases hacc with ⟨_, rfl, _⟩
    all_goals (try unfold sigCellOf at hns; split_ifs at hns) <;>
      simp [metaSigCell, relaySigCell, fwdSigCell] at hns
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg with h2 h3 h7 h8 h24
      · dsimp only at h2; let l := k' / 27; have hkEq : l * 27 + 2 = k' := by womega wb
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 0 0) 2 (by womega wb) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h3; let l := k' / 27; have hkEq : l * 27 + 3 = k' := by womega wb
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 0 1) 3 (by womega wb) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h7; let l := k' / 27; have hkEq : l * 27 + 7 = k' := by womega wb
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 1 0) 7 (by womega wb) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h8; let l := k' / 27; have hkEq : l * 27 + 8 = k' := by womega wb
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 1 1) 8 (by womega wb) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h24; let l := k' / 27; have hkEq : l * 27 + 24 = k' := by womega wb
        refine .localCopy1 l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩⟩ | ⟨_, _, ⟨sn, kk, hkk, rfl⟩⟩
        · exact Or.inl ⟨sn, rfl⟩
        · exact Or.inr (Or.inl ⟨sn, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨sn, kk, hkk, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨sn, kk, hkk, rfl⟩))
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · exfalso; obtain ⟨_, hat⟩ := inv.pEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc; generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    all_goals rcases hacc with ⟨_, rfl, _⟩; simp [metaSigCell, relaySigCell, fwdSigCell] at hns
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact .splitDeliv l s0 d hd rfl (Or.inr rfl)
      · exact .splitDeliv l s0 d hd rfl (Or.inl rfl)
      · exfalso; simp [metaSigCell] at hns
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact .offsetDeliv l s0 d hd rfl (Or.inr rfl)
      · exact .offsetDeliv l s0 d hd rfl (Or.inl rfl)
      · exfalso; simp [metaSigCell] at hns
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩
      · exact .dataDeliv l s0 d kk hkk hd rfl (Or.inr rfl)
      · exact .dataDeliv l s0 d kk hkk hd rfl (Or.inl rfl)
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩
      · exact .fwdDeliv l s0 d kk hkk hd rfl (Or.inr rfl)
      · exact .fwdDeliv l s0 d kk hkk hd rfl (Or.inl rfl)

theorem addr_region_ne {q₁ q₂ : Addr} (h : q₁ = q₂) (hne : q₁.region ≠ q₂.region) : False :=
  hne (congrArg Addr.region h)

private theorem ordered_plain_write_access {wb K reach p w L init g s}
    (hL : IsFwdLaunch wb false K .repaired reach p w L) (hfits : p.FitsRelay)
    (inv : FwdInvAt wb K reach p w L init g s)
    {i j : Nat} {x y : Occurrence} {q : Addr} {k₁ k₂ : AccessKind} {m₁ m₂ : Mode}
    (hne : i ≠ j) (hi : s.history[i]? = some x) (hj : s.history[j]? = some y)
    (hacc1 : x.access q k₁ m₁) (hacc2 : y.access q k₂ m₂)
    (hwr1 : PlainWriteKind wb p g i q) :
    HB L s.history q i j ∨
    HB L s.history q j i := by
  have hb_mseg : ∀ {r a b}, a < b → b < g.mSeg r →
      HB L s.history q (g.mSegIdx r a) (g.mSegIdx r b) := by
    intro r a b hab hb
    have hlt := mEmitIdx_lt_mSegIdx inv hab hb
    have h1 := mSegIdx_lt_mEmitIdx (r := r) inv (Nat.le_refl a) (by have := (inv.mBounds r).2.1; womega wb)
    obtain ⟨_, _, _, ha, _⟩ := inv.mSegAt r a (by womega wb)
    obtain ⟨_, _, _, hb', _⟩ := inv.mSegAt r b hb
    exact hb_po ha hb' (Nat.lt_trans h1 hlt) rfl rfl
  have hb_pseg : ∀ {r a b}, a < b → b < g.pSeg r →
      HB L s.history q (g.pSegIdx r a) (g.pSegIdx r b) := by
    intro r a b hab hb
    have hlt := pEmitIdx_lt_pSegIdx inv hab hb
    have h1 := pSegIdx_lt_pEmitIdx (r := r) inv (Nat.le_refl a) (by have := (inv.pBounds r).2.1; womega wb)
    obtain ⟨_, _, _, ha, _⟩ := inv.pSegAt r a (by womega wb)
    obtain ⟨_, _, _, hb', _⟩ := inv.pSegAt r b hb
    exact hb_po ha hb' (Nat.lt_trans h1 hlt) rfl rfl
  have hgm0 : ∀ l', gridMetaStep wb (3 * l' + (0 : Fin 3).val) = l' * metaSteps wb + 14 := fun l' => by
    unfold gridMetaStep; simp
  have hgm1 : ∀ l', gridMetaStep wb (3 * l' + (1 : Fin 3).val) = l' * metaSteps wb + (42 + intraShift wb) := fun l' => by
    unfold gridMetaStep; simp [show (3 * l' + 1) / 3 = l' by womega wb, show (3 * l' + 1) % 3 = 1 by womega wb]
  have hgp2 : ∀ l', gridPushStep (3 * l' + (2 : Fin 3).val) = l' * 27 + 25 := fun l' => by
    unfold gridPushStep; simp [show (3 * l' + 2) / 3 = l' by womega wb, show (3 * l' + 2) % 3 = 2 by womega wb]
  have hb_buildMeta_readPush : ∀ (l l' : Nat) (r : Fin 4) (stOff : Nat),
      2 ≤ stOff → stOff ≤ 8 → l * metaSteps wb + 14 < g.mSeg r → l' * 27 + stOff < g.pSeg r →
      HB L s.history q (g.mSegIdx r (l * metaSteps wb + 14)) (g.pSegIdx r (l' * 27 + stOff)) ∨
      HB L s.history q (g.pSegIdx r (l' * 27 + stOff)) (g.mSegIdx r (l * metaSteps wb + 14)) := by
    intro l l' r stOff hst1 hst2 hm14 hp'
    by_cases hle : l ≤ l'
    · have hw1 : l' * 27 + 1 < g.pEmit r := by have := (inv.pBounds r).2.1; womega wb
      have hgr1 := hb_gridBar_m2p hL inv q r l' 0 hw1
      rw [hgm0 l'] at hgr1
      have hpo1 := hb_po_meta_seg_emit inv q (show l * metaSteps wb + 14 ≤ l' * metaSteps wb + 14 by womega wb) (inv.ordGr1P l' r hw1).1
      have hpo2 := hb_po_push_emit_seg inv q (show l' * 27 + 1 < l' * 27 + stOff by womega wb) hp'
      exact Or.inl (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr1 hpo2))
    · have hw58 : l' * metaSteps wb + (56 + intraShift wb) < g.mEmit r := by have := (inv.mBounds r).2.1; womega wb
      have hgr3 := hb_gridBar_p2m hL inv q r l' 2 hw58
      rw [hgp2 l'] at hgr3
      have hpo1 := hb_po_push_seg_emit inv q (show l' * 27 + stOff ≤ l' * 27 + 25 by womega wb) (inv.ordGr3M l' r hw58).1
      have hpo2 := hb_po_meta_emit_seg inv q (show l' * metaSteps wb + (56 + intraShift wb) < l * metaSteps wb + 14 by womega wb) hm14
      exact Or.inr (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr3 hpo2))
  cases hwr1 with
  | buildMeta l r d hm14 hiEq hq =>
    subst hiEq
    rcases hq with rfl | rfl
    · cases classify_access_nonSig inv hj hacc2 (by simp [perNodeOffCell]) with
      | buildMeta l' r' hm' heq hq' =>
        subst heq
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inSplitsCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
          · exact Or.inl (hb_mseg (by womega wb) hm')
          · exact absurd rfl hne
          · exact Or.inr (hb_mseg (by womega wb) hm14)
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inOffCell]))
      | readMetaPush l' r' d' stOff hst hp' heq hq' =>
        subst heq
        rcases hq' with h | h | h
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inSplitsCell]))
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inOffCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          exact hb_buildMeta_readPush l l' r' stOff hst.1 hst.2 hm14 hp'
      | offsetDeliv l' s0 d' hd' heq hq' =>
        subst heq
        rcases hq' with h | h
        · have hs : s0 = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hs
          have hdd : d' = d := Fin.ext (by have := congrArg Addr.offset h; simp [perNodeOffCell] at this; exact this.symm); subst hdd
          by_cases hle : l ≤ l'
          · obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.offset l' s0 d') hd'
            simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq] at hti
            have hpo := hb_po_meta_seg_emit inv (perNodeOffCell s0 d') (show l * metaSteps wb + 14 ≤ l' * metaSteps wb + 17 + 2 * d'.val by womega wb) hti
            have hdel := hb_init_deliv inv (perNodeOffCell s0 d') hd'
            simp only [tagInitIdxAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte] at hdel
            exact Or.inl (Relation.TransGen.trans hpo hdel)
          · have h60 : l' * metaSteps wb + (58 + intraShift wb) < g.mEmit s0 := by have := (inv.mBounds s0).2.1; womega wb
            have hbar := (hb_peBar_completion_offset hL inv l' s0 d' h60).2
            have hpo := hb_po_meta_emit_seg inv (perNodeOffCell s0 d') (show l' * metaSteps wb + (58 + intraShift wb) < l * metaSteps wb + 14 by womega wb) hm14
            exact Or.inr (Relation.TransGen.trans hbar hpo)
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, recvOffsetsCell]))
      | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
      | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, inSplitsCell, recvSplitsCell])
      | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
      | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
    · cases classify_access_nonSig inv hj hacc2 (by simp [inOffCell]) with
      | buildMeta l' r' hm' heq hq' =>
        subst heq
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
        · exact False.elim (addr_region_ne h (by simp [inOffCell, inSplitsCell]))
        · exact False.elim (addr_region_ne h (by simp [inOffCell, perNodeOffCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
          · exact Or.inl (hb_mseg (by womega wb) hm')
          · exact absurd rfl hne
          · exact Or.inr (hb_mseg (by womega wb) hm14)
      | readMetaPush l' r' d' stOff hst hp' heq hq' =>
        subst heq
        rcases hq' with h | h | h
        · exact False.elim (addr_region_ne h (by simp [inOffCell, inSplitsCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          exact hb_buildMeta_readPush l l' r' stOff hst.1 hst.2 hm14 hp'
        · exact False.elim (addr_region_ne h (by simp [inOffCell, perNodeOffCell]))
      | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
      | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, inSplitsCell, recvSplitsCell])
      | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, perNodeOffCell, recvOffsetsCell])
      | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
      | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | computeOut l d s0 hm32 hiEq hq =>
    subst hiEq
    have hns : q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
        q.region ≠ ("fwd_signal" : RegionName) := by
      rcases hq with rfl | rfl <;> simp [outSplitsCell, outOffCell]
    cases classify_access_nonSig inv hj hacc2 hns with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, recvSplitsCell, recvOffsetsCell]))
      subst hd
      rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
      · exact Or.inl (hb_mseg (by womega wb) hm')
      · exact absurd rfl hne
      · exact Or.inr (hb_mseg (by womega wb) hm32)
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
      subst hd
      by_cases hle : l ≤ l'
      · exact Or.inl (hb_mseg (by womega wb) hm')
      · exact Or.inr (hb_mseg (by womega wb) hm32)
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
      subst hd
      by_cases hle : l ≤ l'
      · have hw13 : l' * 27 + 13 < g.pEmit d' := by have := (inv.pBounds d').2.1; womega wb
        have hgr2 := hb_gridBar_m2p hL inv q d' l' 1 hw13
        rw [hgm1 l'] at hgr2
        have hpo1 := hb_po_meta_seg_emit inv q (show l * metaSteps wb + 32 ≤ l' * metaSteps wb + (42 + intraShift wb) by womega wb) (inv.ordGr2P l' d' hw13).1
        have hpo2 := hb_po_push_emit_seg inv q (show l' * 27 + 13 < l' * 27 + 24 by womega wb) hp'
        exact Or.inl (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr2 hpo2))
      · have hw58 : l' * metaSteps wb + (56 + intraShift wb) < g.mEmit d' := by have := (inv.mBounds d').2.1; womega wb
        have hgr3 := hb_gridBar_p2m hL inv q d' l' 2 hw58
        rw [hgp2 l'] at hgr3
        have hpo1 := hb_po_push_seg_emit inv q (show l' * 27 + 24 ≤ l' * 27 + 25 by womega wb) (inv.ordGr3M l' d' hw58).1
        have hpo2 := hb_po_meta_emit_seg inv q (show l' * metaSteps wb + (56 + intraShift wb) < l * metaSteps wb + 32 by womega wb) hm32
        exact Or.inr (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr3 hpo2))
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, perNodeOffCell, inOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | localCopy0 l d s0 kk hlr hkk hm56 hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.outputDataCell, outputCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell]))
      · have hd : d' = d := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hd
        rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
        · exact Or.inl (hb_mseg (by womega wb) hm')
        · exact absurd rfl hne
        · exact Or.inr (hb_mseg (by womega wb) hm56)
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      exfalso
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨sn, kk', hkk', h⟩
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell])
      · obtain ⟨hsEq, _, _⟩ := p.outputDataCell_inj hH hkk' hkk h.symm
        have := congrArg localRankOf hsEq; simp [hlr] at this
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | localCopy1 l d s0 kk hlr hkk hp24 hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.outputDataCell, outputCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      exfalso
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨sn, kk', hkk', h⟩
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell])
      · obtain ⟨hsEq, _, _⟩ := p.outputDataCell_inj hH hkk' hkk h.symm
        have := congrArg localRankOf hsEq; simp [hlr] at this
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell]))
      · have hd : d' = d := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hd
        rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
        · exact Or.inl (hb_pseg (by womega wb) hp')
        · exact absurd rfl hne
        · exact Or.inr (hb_pseg (by womega wb) hp24)
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | splitDeliv l s0 d hd hiEq hq =>
    subst hiEq; subst hq
    cases classify_access_nonSig inv hj hacc2 (by simp [recvSplitsCell]) with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨s', h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h
        have hwLt : l * metaSteps wb + 24 + 2 * s0.val + 0 < g.mEmit d := by have := (inv.mBounds d).2.1; have := s0.isLt; womega wb
        have h1 := (hb_metaSig_meta inv l d s0 0 (recvSplitsCell l d s0) rfl hwLt).2
        have hpo := hb_po_meta_emit_seg inv (recvSplitsCell l d s0) (show l * metaSteps wb + 24 + 2 * s0.val + 0 < l * metaSteps wb + 32 by have := s0.isLt; womega wb) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, recvOffsetsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, outOffCell]))
    | splitDeliv l' s' d' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, inSplitsCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, inSplitsCell, perNodeOffCell, inOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | offsetDeliv l s0 d hd hiEq hq =>
    subst hiEq; subst hq
    cases classify_access_nonSig inv hj hacc2 (by simp [recvOffsetsCell]) with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨s', h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, recvSplitsCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h
        have hwLt : l * metaSteps wb + 24 + 2 * s0.val + 1 < g.mEmit d := by have := (inv.mBounds d).2.1; have := s0.isLt; womega wb
        have h1 := (hb_metaSig_meta inv l d s0 1 (recvOffsetsCell l d s0) rfl hwLt).2
        have hpo := hb_po_meta_emit_seg inv (recvOffsetsCell l d s0) (show l * metaSteps wb + 24 + 2 * s0.val + 1 < l * metaSteps wb + 32 by have := s0.isLt; womega wb) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, outOffCell]))
    | offsetDeliv l' s' d' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, perNodeOffCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, perNodeOffCell, inOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, recvSplitsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | dataDeliv l s0 d kk hkk hd hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.relayDataCell, relayCell]) with
    | dataDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hkk' h; exact absurd rfl hne
    | fwdDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hkk' h
        obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.fwd l s0 d) hd'
        simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte, decide_eq_true_eq] at hti
        have hwLt : l * metaSteps wb + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d)) := by
          have := (nodeOf s0).isLt
          rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] at hti <;> womega wb
        have h1 := (hb_quiet_hop1 inv l s0 d hkk hwLt).2
        have hpo := hb_po_meta_emits inv (p.relayDataCell l s0 d kk)
          (show l * metaSteps wb + 32 + (nodeOf s0).val < l * metaSteps wb + (if localRankOf d = 0 then 34 else 38) + (nodeOf s0).val by
            rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] <;> womega wb) hti
        have h2 := hb_init_deliv inv (p.relayDataCell l s0 d kk) hd'
        simp only [tagInitIdxAt, TxTag.isMeta, TxTag.rank, txInitStepAt, ↓reduceIte] at h2
        exact Or.inl (Relation.TransGen.trans h1 (Relation.TransGen.trans hpo h2))
      · exact False.elim (addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]))
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, perNodeOffCell, recvOffsetsCell])
  | fwdDeliv l s0 d kk hkk hd hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => womega wb
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.recvDataCell, recvCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨sn, kk', hkk', h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outOffCell]))
      · obtain ⟨rfl, hsEq, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; subst hsEq
        have hwLt : l * metaSteps wb + (44 + intraShift wb) + (localRankOf (rankOf sn 0)).val < g.mEmit d := by have := (inv.mBounds d).2.1; simp; womega wb
        have h1 := (hb_quiet_hop2_meta inv l (rankOf sn 0) d hkk hwLt).2
        have hpo := hb_po_meta_emit_seg inv (p.recvDataCell l (rankOf sn 0) d kk) (show l * metaSteps wb + (44 + intraShift wb) + (localRankOf (rankOf sn 0)).val < l * metaSteps wb + (54 + intraShift wb) by simp) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨sn, kk', hkk', h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outOffCell]))
      · obtain ⟨rfl, hsEq, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; subst hsEq
        have hwLt : l * 27 + 14 + (localRankOf (rankOf sn 1)).val < g.pEmit d := by have := (inv.pBounds d).2.1; simp; womega wb
        have h1 := (hb_quiet_hop2_push inv l (rankOf sn 1) d hkk hwLt).2
        have hpo := hb_po_push_emit_seg inv (p.recvDataCell l (rankOf sn 1) d kk) (show l * 27 + 14 + (localRankOf (rankOf sn 1)).val < l * 27 + 24 by simp) hp'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
    | fwdDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])

/-- **Zero-`CountingEdge`, Zero-`intraBar` Data-Race Freedom** for `multiForwardingLaunch K reach`
at EVERY `reach : ShmemReach` (including headline `reach = .ownRank`). -/
theorem fwdAt_drf (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF L init := by
  intro sched final run hrace
  obtain ⟨g, inv⟩ := fwdInvAt_run wb K reach p w hL hfits hinit run
  obtain ⟨i, j, x, y, q, k₁, k₂, m₁, m₂, hij, hi, hj, hacc1, hacc2, hwr, hna, hnhb⟩ := hrace
  have hne : i ≠ j := Nat.ne_of_lt hij
  have hord : HB L final.history q i j ∨
      HB L final.history q j i := by
    rcases hwr with hwr1 | hwr2
    · rcases classify_plain_write inv hi hacc1 hwr1 with hpw | ⟨r, idx, rfl⟩
      · exact ordered_plain_write_access hL hfits inv hne hi hj hacc1 hacc2 hpw
      · exfalso
        obtain ⟨o₁, rfl⟩ := no_plain_access_sig inv hi r idx hacc1
        obtain ⟨o₂, rfl⟩ := no_plain_access_sig inv hj r idx hacc2
        exact hna trivial
    · rcases classify_plain_write inv hj hacc2 hwr2 with hpw | ⟨r, idx, rfl⟩
      · exact (ordered_plain_write_access hL hfits inv hne.symm hj hi hacc2 hacc1 hpw).symm
      · exfalso
        obtain ⟨o₁, rfl⟩ := no_plain_access_sig inv hi r idx hacc1
        obtain ⟨o₂, rfl⟩ := no_plain_access_sig inv hj r idx hacc2
        exact hna trivial
  rcases hord with h1 | h2
  · exact hnhb h1
  · exact Nat.lt_asymm hij h2.lt

end Core
end VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
