-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: HB builders, single reviewed CountingEdge helper for exchange_meta_signal (ADD 1 x 8 / EQ 8), ReadsFrom+SyncEdge QuietCompletionEdge for SET 1 / EQ 1 fwd_signal, C8 reuse, P8 agreement, and DRF for sourceExactRepLaunch (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactInv

/-! # Source-Exact D3 HB Builders, C8 Signal Reuse, P8 Agreement, and DRF (`#1534`)

Proves for `sourceExactRepLaunch K reach p w` (arbitrary `K`, arbitrary `reach : ShmemReach`
including `.ownRank` and `.global`, unified `"signal_pad"` & `"recv_splits_offsets"`,
`SET 1` / `EQ 1` forward signal, single `exchange_meta_signal` counter `ADD 1 × 8` / `EQ 8`,
zero `intraBar`):
- **Single `CountingEdge` site (`hb_meta_counting`):** all multi-producer `exchange_meta_signal`
  (`signal_pad[0]`, `ADD 1 × 8` → `EQ 8`) ordering (C3 on `metaCta d`, C14 on `metaCta d` and
  `pushCta d`) goes through ONE private helper lemma `hb_meta_counting` (strictly `.ownRank`).
- **Zero `CountingEdge` for `fwd_signal` (`SET 1` / `EQ 1`):** Hop-2 C11 `quiet` + `SET 1` →
  C12 `EQ 1` uses `QuietCompletionEdge` with `ReadsFrom` + `SyncEdge` (strictly `.ownRank`).
- **C8 signal reuse:** `sourceExact_c8_zeroing_shmem_only`, `sourceExact_c8_prior_access_hb_next_zero`,
  `sourceExact_c8_zero_before_peer_write`.
- **P8 metadata agreement:** `sourceExact_p8_complete`.
- **All-schedules `DRF`:** `sourceExact_drf` and `sourceExact_single_drf`. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceExactHB
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactInv
attribute [local instance] Classical.propDecidable

/-! ## 1. Basic PO, Delivery, and `countP` Helpers -/

private theorem exact_occ_access_segment {a R W p k m}
    (h : (Occurrence.segment a R W).access p k m) :
    (k = .load ∧ m = .plain ∧ p ∈ R) ∨ (k = .store ∧ m = .plain ∧ p ∈ W) := by
  cases k <;> cases m <;> simp [Occurrence.access] at h <;> simp [h]

private theorem exact_hb_po {L : Launch Nat} {h : History} {q : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB L h q i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hx, hy⟩⟩

private theorem exact_hb_init_deliv {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) {tag : TxTag} (hd : g.deliv tag = true) :
    HB (sourceExactRepLaunch K reach p w) s.history q (exactTagInitIdx g tag) (g.delivIdx tag) := by
  obtain ⟨_, hti, _, hlt, hdel⟩ := inv.delivAt tag hd
  have hinitAt : s.history[exactTagInitIdx g tag]? =
      some (.issued tag.owner ⟨tag.owner, .initiate (exactTxTransfer p tag), .noValue⟩) := by
    cases hm : tag.isMeta with
    | true =>
      have hltM : exactTxInitStep tag < g.mEmit tag.rank := by simpa [exactTagInit, hm] using hti
      obtain ⟨_, hat⟩ := inv.mEmitAt tag.rank (exactTxInitStep tag) hltM
      have hdiv := (exactTxInitStep_div_mod tag).1 hm
      have hst : (exactMetaRepStep p tag.rank (exactTxInitStep tag / 42)
          ⟨exactTxInitStep tag % 42, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨tag.owner, .initiate (exactTxTransfer p tag), .noValue⟩ := by
        rw [hdiv]; exact (exactTxInitStep_step_emit p tag).1 hm
      simpa [exactTagInitIdx, hm, TxTag.owner, hst] using hat
    | false =>
      have hltP : exactTxInitStep tag < g.pEmit tag.rank := by simpa [exactTagInit, hm] using hti
      obtain ⟨_, hat⟩ := inv.pEmitAt tag.rank (exactTxInitStep tag) hltP
      have hdiv := (exactTxInitStep_div_mod tag).2 hm
      have hst : (exactPushRepStep p tag.rank (exactTxInitStep tag / 26)
          ⟨exactTxInitStep tag % 26, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨tag.owner, .initiate (exactTxTransfer p tag), .noValue⟩ := by
        rw [hdiv]; exact (exactTxInitStep_step_emit p tag).2 hm
      simpa [exactTagInitIdx, hm, TxTag.owner, hst] using hat
  exact .single ⟨_, _, hinitAt, hdel, hlt,
    Or.inr (Or.inr (Or.inl ⟨tag.owner, exactTxTransfer p tag, rfl, rfl⟩))⟩

private theorem exact_hb_po_meta_emits {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mEmit r) :
    HB (sourceExactRepLaunch K reach p w) s.history q (g.mEmitIdx r k₁) (g.mEmitIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.mEmitAt r k₁ (Nat.lt_trans hlt hb)
  obtain ⟨_, hat2⟩ := inv.mEmitAt r k₂ hb
  exact exact_hb_po hat1 hat2 (exact_mEmitIdx_mono inv hlt hb) rfl rfl

private theorem exact_hb_po_push_emits {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pEmit r) :
    HB (sourceExactRepLaunch K reach p w) s.history q (g.pEmitIdx r k₁) (g.pEmitIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.pEmitAt r k₁ (Nat.lt_trans hlt hb)
  obtain ⟨_, hat2⟩ := inv.pEmitAt r k₂ hb
  exact exact_hb_po hat1 hat2 (exact_pEmitIdx_mono inv hlt hb) rfl rfl

private theorem exact_hb_po_meta_seg_emit {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hb : k₂ < g.mEmit r) :
    HB (sourceExactRepLaunch K reach p w) s.history q (g.mSegIdx r k₁) (g.mEmitIdx r k₂) := by
  obtain ⟨_, _, _, hat1, _⟩ := inv.mSegAt r k₁ (by have := (inv.mBounds r).1; omega)
  obtain ⟨_, hat2⟩ := inv.mEmitAt r k₂ hb
  exact exact_hb_po hat1 hat2 (exact_mSegIdx_lt_mEmitIdx inv hle hb) rfl rfl

private theorem exact_hb_po_meta_emit_seg {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mSeg r) :
    HB (sourceExactRepLaunch K reach p w) s.history q (g.mEmitIdx r k₁) (g.mSegIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.mEmitAt r k₁ (by have := (inv.mBounds r).2.1; omega)
  obtain ⟨_, _, _, hat2, _⟩ := inv.mSegAt r k₂ hb
  exact exact_hb_po hat1 hat2 (exact_mEmitIdx_lt_mSegIdx inv hlt hb) rfl rfl

private theorem exact_hb_po_push_seg_emit {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hb : k₂ < g.pEmit r) :
    HB (sourceExactRepLaunch K reach p w) s.history q (g.pSegIdx r k₁) (g.pEmitIdx r k₂) := by
  obtain ⟨_, _, _, hat1, _⟩ := inv.pSegAt r k₁ (by have := (inv.pBounds r).1; omega)
  obtain ⟨_, hat2⟩ := inv.pEmitAt r k₂ hb
  exact exact_hb_po hat1 hat2 (exact_pSegIdx_lt_pEmitIdx inv hle hb) rfl rfl

private theorem exact_hb_po_push_emit_seg {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pSeg r) :
    HB (sourceExactRepLaunch K reach p w) s.history q (g.pEmitIdx r k₁) (g.pSegIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.pEmitAt r k₁ (by have := (inv.pBounds r).2.1; omega)
  obtain ⟨_, _, _, hat2, _⟩ := inv.pSegAt r k₂ hb
  exact exact_hb_po hat1 hat2 (exact_pEmitIdx_lt_pSegIdx inv hlt hb) rfl rfl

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
    simp only [List.countP_cons, List.countP_nil, List.getElem?_eq_getElem hlt]
    cases he : (h[k]).event? <;> simp [he]

private theorem pairwise_lt_sublist_of_mem : ∀ {L₁ L₂ : List Nat},
    L₁.Pairwise (· < ·) → L₂.Pairwise (· < ·) → (∀ x ∈ L₁, x ∈ L₂) → L₁.Sublist L₂
  | [], _, _, _, _ => List.nil_sublist _
  | a :: as, [], _, _, hsub => absurd (hsub a (by simp)) (by simp)
  | a :: as, b :: bs, hp1, hp2, hsub => by
    rw [List.pairwise_cons] at hp1 hp2
    rcases List.mem_cons.mp (hsub a (by simp)) with rfl | haBs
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
    (hp : L.Pairwise (· < ·)) (hiff : ∀ x, x ∈ L ↔ x < n ∧ P x = true) :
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

private theorem exact_peBar_ne_gridBar (r : Fin 4) : peBar ≠ gridBar r := by
  fin_cases r <;> decide

private theorem exact_gridBar_inj {r₁ r₂ : Fin 4} (h : gridBar r₁ = gridBar r₂) : r₁ = r₂ := by
  fin_cases r₁ <;> fin_cases r₂ <;> simp_all [gridBar]

/-! ## 2. `gridBar r` and `peBar` `RoundEdge` + M6 `BarrierCompletionEdge` -/

private def exactGridMetaStep (j : Nat) : Nat :=
  (j / 3) * 42 + match j % 3 with | 0 => 9 | 1 => 31 | _ => 38

private def exactGridPushStep (j : Nat) : Nat :=
  (j / 3) * 26 + match j % 3 with | 0 => 1 | 1 => 17 | _ => 24

private theorem exactGridMetaStep_strictMono {i j : Nat} (h : i < j) :
    exactGridMetaStep i < exactGridMetaStep j := by
  unfold exactGridMetaStep
  have h1 : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by omega
  have h2 : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases h1 with hi | hi | hi <;> rcases h2 with hj | hj | hj <;> simp [hi, hj] <;> omega

private theorem exactGridPushStep_strictMono {i j : Nat} (h : i < j) :
    exactGridPushStep i < exactGridPushStep j := by
  unfold exactGridPushStep
  have h1 : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by omega
  have h2 : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases h1 with hi | hi | hi <;> rcases h2 with hj | hj | hj <;> simp [hi, hj] <;> omega

private theorem exactGridMetaStep_le_of_le {i j : Nat} (h : i ≤ j) :
    exactGridMetaStep i ≤ exactGridMetaStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (exactGridMetaStep_strictMono hlt)

private theorem exactGridPushStep_le_of_le {i j : Nat} (h : i ≤ j) :
    exactGridPushStep i ≤ exactGridPushStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (exactGridPushStep_strictMono hlt)

private theorem exactGridMetaStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (exactMetaRepStep p r (exactGridMetaStep j / 42) ⟨exactGridMetaStep j % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ := by
  unfold exactGridMetaStep
  have hm : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases hm with h | h | h <;> simp only [h]
  · have hmod : ((j / 3) * 42 + 9) % 42 = 9 := by omega
    simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 42 + 31) % 42 = 31 := by omega
    simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 42 + 38) % 42 = 38 := by omega
    simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, hmod]

private theorem exactGridPushStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (exactPushRepStep p r (exactGridPushStep j / 26) ⟨exactGridPushStep j % 26, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ := by
  unfold exactGridPushStep
  have hm : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases hm with h | h | h <;> simp only [h]
  · have hmod : ((j / 3) * 26 + 1) % 26 = 1 := by omega
    simp [exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 26 + 17) % 26 = 17 := by omega
    simp [exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 26 + 24) % 26 = 24 := by omega
    simp [exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, hmod]

private theorem exact_gridBar_bumps_classify {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (r : Fin 4) {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = gridBar r) :
    (ae = (metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ∃ j, exactGridMetaStep j < g.mEmit r ∧ i = g.mEmitIdx r (exactGridMetaStep j)) ∨
    (ae = (pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ∃ j, exactGridPushStep j < g.pEmit r ∧ i = g.pEmitIdx r (exactGridPushStep j)) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := exactMetaStep_bar_bump .repaired p r' (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩
      (c := gridBar r) (by simp [gridBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨hne, _⟩ | ⟨hrEq, rfl, h9 | h31 | h38⟩
    · exact absurd hne (exact_peBar_ne_gridBar r).symm
    · have hr' : r' = r := (exact_gridBar_inj hrEq).symm; subst hr'
      have hm9 : k % 42 = 9 := h9
      have hj : exactGridMetaStep (3 * (k / 42) + 0) = k := by unfold exactGridMetaStep; simp; omega
      have hev := exactGridMetaStep_emit p r' (3 * (k / 42) + 0); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 42) + 0, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (exact_gridBar_inj hrEq).symm; subst hr'
      have hm31 : k % 42 = 31 := h31
      have hj : exactGridMetaStep (3 * (k / 42) + 1) = k := by
        unfold exactGridMetaStep
        have h1 : (3 * (k / 42) + 1) / 3 = k / 42 := by omega
        have h2 : (3 * (k / 42) + 1) % 3 = 1 := by omega
        simp [h1, h2]; omega
      have hev := exactGridMetaStep_emit p r' (3 * (k / 42) + 1); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 42) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (exact_gridBar_inj hrEq).symm; subst hr'
      have hm38 : k % 42 = 38 := h38
      have hj : exactGridMetaStep (3 * (k / 42) + 2) = k := by
        unfold exactGridMetaStep
        have h1 : (3 * (k / 42) + 2) / 3 = k / 42 := by omega
        have h2 : (3 * (k / 42) + 2) % 3 = 2 := by omega
        simp [h1, h2]; omega
      have hev := exactGridMetaStep_emit p r' (3 * (k / 42) + 2); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 42) + 2, by rw [hj]; exact hk, by rw [hj]⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := exactPushStep_bar_bump .repaired p r' (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩
      (c := gridBar r) (by simp [gridBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨hrEq, rfl, h1 | h17 | h24⟩
    · have hr' : r' = r := (exact_gridBar_inj hrEq).symm; subst hr'
      have hm1 : k % 26 = 1 := h1
      have hj : exactGridPushStep (3 * (k / 26) + 0) = k := by unfold exactGridPushStep; simp; omega
      have hev := exactGridPushStep_emit p r' (3 * (k / 26) + 0); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 26) + 0, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (exact_gridBar_inj hrEq).symm; subst hr'
      have hm17 : k % 26 = 17 := h17
      have hj : exactGridPushStep (3 * (k / 26) + 1) = k := by
        unfold exactGridPushStep
        have h1 : (3 * (k / 26) + 1) / 3 = k / 26 := by omega
        have h2 : (3 * (k / 26) + 1) % 3 = 1 := by omega
        simp [h1, h2]; omega
      have hev := exactGridPushStep_emit p r' (3 * (k / 26) + 1); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 26) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (exact_gridBar_inj hrEq).symm; subst hr'
      have hm24 : k % 26 = 24 := h24
      have hj : exactGridPushStep (3 * (k / 26) + 2) = k := by
        unfold exactGridPushStep
        have h1 : (3 * (k / 26) + 2) / 3 = k / 26 := by omega
        have h2 : (3 * (k / 26) + 2) % 3 = 2 := by omega
        simp [h1, h2]; omega
      have hev := exactGridPushStep_emit p r' (3 * (k / 26) + 2); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 26) + 2, by rw [hj]; exact hk, by rw [hj]⟩
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut, Event.bump?] at hb <;>
      (subst hb; simp [gridBar] at hbc)

private theorem exact_hb_gridBar_m2p {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (l : Nat) (rd : Fin 3)
    (hwLt : l * 26 + (match rd.val with | 0 => 2 | 1 => 18 | _ => 25) < g.pEmit r) :
    HB (sourceExactRepLaunch K reach p w) s.history q
      (g.mEmitIdx r (exactGridMetaStep (3 * l + rd.val)))
      (g.pEmitIdx r (l * 26 + match rd.val with | 0 => 2 | 1 => 18 | _ => 25)) := by
  let k := 3 * l + rd.val + 1
  let mStep := exactGridMetaStep (3 * l + rd.val)
  let pStep := exactGridPushStep (3 * l + rd.val)
  let wStep := l * 26 + match rd.val with | 0 => 2 | 1 => 18 | _ => 25
  have hord : mStep < g.mEmit r ∧ g.mEmitIdx r mStep < g.pEmitIdx r wStep := by
    fin_cases rd
    · simpa [mStep, exactGridMetaStep, wStep] using inv.ordGr1P l r hwLt
    · have h1 : (3 * l + 1) / 3 = l := by omega
      have h2 : (3 * l + 1) % 3 = 1 := by omega
      simpa [mStep, exactGridMetaStep, h1, h2, wStep] using inv.ordGr2P l r hwLt
    · have h1 : (3 * l + 2) / 3 = l := by omega
      have h2 : (3 * l + 2) % 3 = 2 := by omega
      simpa [mStep, exactGridMetaStep, h1, h2, wStep] using inv.ordGr3P l r hwLt
  have hpStepLt : pStep < wStep := by
    fin_cases rd <;> (unfold pStep exactGridPushStep wStep; simp [show (3 * l + 1) / 3 = l by omega,
      show (3 * l + 1) % 3 = 1 by omega, show (3 * l + 2) / 3 = l by omega, show (3 * l + 2) % 3 = 2 by omega])
  obtain ⟨hlti, hati⟩ := inv.mEmitAt r mStep hord.1
  obtain ⟨hltj, hatj⟩ := inv.pEmitAt r wStep hwLt
  have hevI := exactGridMetaStep_emit p r (3 * l + rd.val)
  have hevJ : (exactPushRepStep p r (wStep / 26) ⟨wStep % 26, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta r, .wait (gridBar r) .ge (k * 2) (.atomic .gpu .acquire), .noValue⟩ := by
    fin_cases rd
    · have h1 : (l * 26 + 2) / 26 = l := by omega
      have h2 : (l * 26 + 2) % 26 = 2 := by omega
      simp [wStep, k, h1, h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep]
    · have h1 : (l * 26 + 18) / 26 = l := by omega
      have h2 : (l * 26 + 18) % 26 = 18 := by omega
      simp [wStep, k, h1, h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep]
    · have h1 : (l * 26 + 25) / 26 = l := by omega
      have h2 : (l * 26 + 25) % 26 = 25 := by omega
      simp [wStep, k, h1, h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep]
  have hpwM : ((List.range k).map (fun j => g.mEmitIdx r (exactGridMetaStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      exact_mEmitIdx_mono inv (exactGridMetaStep_strictMono hij)
        (Nat.lt_of_le_of_lt (exactGridMetaStep_le_of_le (Nat.lt_succ_iff.mp hj)) hord.1)
  have hpwP : ((List.range k).map (fun j => g.pEmitIdx r (exactGridPushStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      exact_pEmitIdx_mono inv (exactGridPushStep_strictMono hij)
        (Nat.lt_of_le_of_lt (exactGridPushStep_le_of_le (Nat.lt_succ_iff.mp hj)) (Nat.lt_trans hpStepLt hwLt))
  refine .single ⟨_, _, hati, hatj, hord.2, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, metaCta r, pushCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster r, k, trivial, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, by simp [gridRoster], by simp [gridRoster],
    (by simp [Launch.initialCount, sourceExactRepLaunch, sourceExactLaunch, gridBar]), by omega, hord.2,
    by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.pEmitIdx r wStep := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases exact_gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩ <;>
      (rw [heq]; exact ⟨by simp [gridRoster], rfl⟩)
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range k).map (fun j => g.mEmitIdx r (exactGridMetaStep j))).length = k := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ hpwM
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : exactGridMetaStep j ≤ mStep := exactGridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (exactGridMetaStep j) ≤ g.mEmitIdx r mStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (exact_mEmitIdx_mono inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (exactGridMetaStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', exactGridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP; simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            rcases exact_gridBar_bumps_classify inv r hget hev hP.2 rfl with ⟨_, j, hjLt, rfl⟩ | ⟨heq, _⟩
            · have hjLe : j ≤ 3 * l + rd.val := by
                by_contra hgt
                have := exact_mEmitIdx_mono inv (exactGridMetaStep_strictMono (show 3 * l + rd.val < j by omega)) hjLt
                change g.mEmitIdx r mStep < g.mEmitIdx r (exactGridMetaStep j) at this
                omega
              exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
            · rw [heq] at hP; exact absurd hP.1 (Ne.symm (metaCta_ne_pushCta r r))
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      simp only [gridRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · have hlen : ((List.range k).map (fun j => g.mEmitIdx r (exactGridMetaStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwM
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : exactGridMetaStep j ≤ mStep := exactGridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (exactGridMetaStep j) ≤ g.mEmitIdx r mStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (exact_mEmitIdx_mono inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (exactGridMetaStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_of_le_of_lt hidxLe hord.2, ?_⟩
        rw [hatj', exactGridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · have hlen : ((List.range k).map (fun j => g.pEmitIdx r (exactGridPushStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwP
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : exactGridPushStep j ≤ pStep := exactGridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hstepLt : exactGridPushStep j < wStep := Nat.lt_of_le_of_lt hstepLe hpStepLt
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (exactGridPushStep j) (Nat.lt_trans hstepLt hwLt)
        refine ⟨exact_pEmitIdx_mono inv hstepLt hwLt, ?_⟩
        rw [hatj', exactGridPushStep_emit]; simp [Occurrence.event?, Event.bump?]

private theorem exact_hb_gridBar_p2m {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (l : Nat) (rd : Fin 3)
    (hwLt : l * 42 + (match rd.val with | 0 => 10 | 1 => 32 | _ => 39) < g.mEmit r) :
    HB (sourceExactRepLaunch K reach p w) s.history q
      (g.pEmitIdx r (exactGridPushStep (3 * l + rd.val)))
      (g.mEmitIdx r (l * 42 + match rd.val with | 0 => 10 | 1 => 32 | _ => 39)) := by
  let k := 3 * l + rd.val + 1
  let mStep := exactGridMetaStep (3 * l + rd.val)
  let pStep := exactGridPushStep (3 * l + rd.val)
  let wStep := l * 42 + match rd.val with | 0 => 10 | 1 => 32 | _ => 39
  have hord : pStep < g.pEmit r ∧ g.pEmitIdx r pStep < g.mEmitIdx r wStep := by
    fin_cases rd
    · simpa [pStep, exactGridPushStep, wStep] using inv.ordGr1M l r hwLt
    · have h1 : (3 * l + 1) / 3 = l := by omega
      have h2 : (3 * l + 1) % 3 = 1 := by omega
      simpa [pStep, exactGridPushStep, h1, h2, wStep] using inv.ordGr2M l r hwLt
    · have h1 : (3 * l + 2) / 3 = l := by omega
      have h2 : (3 * l + 2) % 3 = 2 := by omega
      simpa [pStep, exactGridPushStep, h1, h2, wStep] using inv.ordGr3M l r hwLt
  have hmStepLt : mStep < wStep := by
    fin_cases rd <;> (unfold mStep exactGridMetaStep wStep; simp [show (3 * l + 1) / 3 = l by omega,
      show (3 * l + 1) % 3 = 1 by omega, show (3 * l + 2) / 3 = l by omega, show (3 * l + 2) % 3 = 2 by omega])
  obtain ⟨hlti, hati⟩ := inv.pEmitAt r pStep hord.1
  obtain ⟨hltj, hatj⟩ := inv.mEmitAt r wStep hwLt
  have hevI := exactGridPushStep_emit p r (3 * l + rd.val)
  have hevJ : (exactMetaRepStep p r (wStep / 42) ⟨wStep % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .wait (gridBar r) .ge (k * 2) (.atomic .gpu .acquire), .noValue⟩ := by
    fin_cases rd
    · have h1 : (l * 42 + 10) / 42 = l := by omega
      have h2 : (l * 42 + 10) % 42 = 10 := by omega
      simp [wStep, k, h1, h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep]
    · have h1 : (l * 42 + 32) / 42 = l := by omega
      have h2 : (l * 42 + 32) % 42 = 32 := by omega
      simp [wStep, k, h1, h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep]
    · have h1 : (l * 42 + 39) / 42 = l := by omega
      have h2 : (l * 42 + 39) % 42 = 39 := by omega
      simp [wStep, k, h1, h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep]
  have hpwM : ((List.range k).map (fun j => g.mEmitIdx r (exactGridMetaStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      exact_mEmitIdx_mono inv (exactGridMetaStep_strictMono hij)
        (Nat.lt_of_le_of_lt (exactGridMetaStep_le_of_le (Nat.lt_succ_iff.mp hj)) (Nat.lt_trans hmStepLt hwLt))
  have hpwP : ((List.range k).map (fun j => g.pEmitIdx r (exactGridPushStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      exact_pEmitIdx_mono inv (exactGridPushStep_strictMono hij)
        (Nat.lt_of_le_of_lt (exactGridPushStep_le_of_le (Nat.lt_succ_iff.mp hj)) hord.1)
  refine .single ⟨_, _, hati, hatj, hord.2, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, pushCta r, metaCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster r, k, trivial, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, by simp [gridRoster], by simp [gridRoster],
    (by simp [Launch.initialCount, sourceExactRepLaunch, sourceExactLaunch, gridBar]), by omega, hord.2,
    by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx r wStep := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases exact_gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩ <;>
      (rw [heq]; exact ⟨by simp [gridRoster], rfl⟩)
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range k).map (fun j => g.pEmitIdx r (exactGridPushStep j))).length = k := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ hpwP
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : exactGridPushStep j ≤ pStep := exactGridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.pEmitIdx r (exactGridPushStep j) ≤ g.pEmitIdx r pStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (exact_pEmitIdx_mono inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (exactGridPushStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', exactGridPushStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP; simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            rcases exact_gridBar_bumps_classify inv r hget hev hP.2 rfl with ⟨heq, _⟩ | ⟨_, j, hjLt, rfl⟩
            · rw [heq] at hP; exact absurd hP.1 (metaCta_ne_pushCta r r)
            · have hjLe : j ≤ 3 * l + rd.val := by
                by_contra hgt
                have := exact_pEmitIdx_mono inv (exactGridPushStep_strictMono (show 3 * l + rd.val < j by omega)) hjLt
                change g.pEmitIdx r pStep < g.pEmitIdx r (exactGridPushStep j) at this
                omega
              exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      simp only [gridRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · have hlen : ((List.range k).map (fun j => g.mEmitIdx r (exactGridMetaStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwM
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : exactGridMetaStep j ≤ mStep := exactGridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hstepLt : exactGridMetaStep j < wStep := Nat.lt_of_le_of_lt hstepLe hmStepLt
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (exactGridMetaStep j) (Nat.lt_trans hstepLt hwLt)
        refine ⟨exact_mEmitIdx_mono inv hstepLt hwLt, ?_⟩
        rw [hatj', exactGridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · have hlen : ((List.range k).map (fun j => g.pEmitIdx r (exactGridPushStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwP
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : exactGridPushStep j ≤ pStep := exactGridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.pEmitIdx r (exactGridPushStep j) ≤ g.pEmitIdx r pStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (exact_pEmitIdx_mono inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (exactGridPushStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_of_le_of_lt hidxLe hord.2, ?_⟩
        rw [hatj', exactGridPushStep_emit]; simp [Occurrence.event?, Event.bump?]

private def exactPeStep (j : Nat) : Nat :=
  (j / 2) * 42 + if j % 2 = 0 then 6 else 40

private theorem exactPeStep_strictMono {i j : Nat} (h : i < j) : exactPeStep i < exactPeStep j := by
  unfold exactPeStep; split_ifs <;> omega

private theorem exactPeStep_le_of_le {i j : Nat} (h : i ≤ j) : exactPeStep i ≤ exactPeStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (exactPeStep_strictMono hlt)

private theorem exactPeStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (exactMetaRepStep p r (exactPeStep j / 42) ⟨exactPeStep j % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
  unfold exactPeStep
  by_cases hm : j % 2 = 0
  · simp only [hm, ↓reduceIte]
    have hmod : ((j / 2) * 42 + 6) % 42 = 6 := by omega
    simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, hmod]
  · simp only [hm, ↓reduceIte]
    have hmod : ((j / 2) * 42 + 40) % 42 = 40 := by omega
    simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, hmod]

private theorem exact_peBar_bumps_classify {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = peBar) :
    ∃ r : Fin 4, ae = (metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩) ∧
      ∃ j, exactPeStep j < g.mEmit r ∧ i = g.mEmitIdx r (exactPeStep j) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := exactMetaStep_bar_bump .repaired p r' (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩
      (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨_, rfl, h6 | h40⟩ | ⟨hne, _⟩
    · have hm6 : k % 42 = 6 := h6
      have hj : exactPeStep (2 * (k / 42)) = k := by unfold exactPeStep; simp; omega
      have hev := exactPeStep_emit p r' (2 * (k / 42)); rw [hj] at hev
      exact ⟨r', by rw [hev], 2 * (k / 42), by rw [hj]; exact hk, by rw [hj]⟩
    · have hm40 : k % 42 = 40 := h40
      have hj : exactPeStep (2 * (k / 42) + 1) = k := by
        unfold exactPeStep
        have h1 : (2 * (k / 42) + 1) / 2 = k / 42 := by omega
        have h2 : (2 * (k / 42) + 1) % 2 = 1 := by omega
        simp [h1, h2]; omega
      have hev := exactPeStep_emit p r' (2 * (k / 42) + 1); rw [hj] at hev
      exact ⟨r', by rw [hev], 2 * (k / 42) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · exact absurd hne (exact_peBar_ne_gridBar _)
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := exactPushStep_bar_bump .repaired p r' (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩
      (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
    exact absurd hbar.1 (exact_peBar_ne_gridBar r')
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut, Event.bump?] at hb <;>
      (subst hb; simp [peBar] at hbc)

private theorem exact_roundEdge_peBar_close_self {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (hq : q.space = .global r.val) (l : Nat)
    (hwLt : l * 42 + 41 < g.mEmit r) :
    RoundEdge (sourceExactRepLaunch K reach p w) s.history q
      (g.mEmitIdx r (l * 42 + 40)) (g.mEmitIdx r (l * 42 + 41)) := by
  have hlt : g.mEmitIdx r (l * 42 + 40) < g.mEmitIdx r (l * 42 + 41) :=
    exact_mEmitIdx_mono inv (by omega) hwLt
  have h40Eq : exactPeStep (2 * l + 1) = l * 42 + 40 := by
    unfold exactPeStep; simp [show (2 * l + 1) / 2 = l by omega, show (2 * l + 1) % 2 = 1 by omega]
  obtain ⟨hlti, hati⟩ := inv.mEmitAt r (l * 42 + 40) (by omega)
  obtain ⟨hltj, hatj⟩ := inv.mEmitAt r (l * 42 + 41) hwLt
  have hevI : (exactMetaRepStep p r ((l * 42 + 40) / 42) ⟨(l * 42 + 40) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
    have := exactPeStep_emit p r (2 * l + 1); rwa [h40Eq] at this
  have hevJ : (exactMetaRepStep p r ((l * 42 + 41) / 42) ⟨(l * 42 + 41) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .wait peBar .ge ((2 * l + 2) * 4) (.shmem .acquire), .noValue⟩ := by
    have h1 : (l * 42 + 41) / 42 = l := by omega
    have h2 : (l * 42 + 41) % 42 = 41 := by omega
    simp [h1, h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep]
  have hpwPe : ∀ r' : Fin 4, l * 42 + 40 < g.mEmit r' →
      ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r' (exactPeStep j))).Pairwise (· < ·) :=
    fun r' hr40 => pairwise_map_lt fun i j hij hj =>
      exact_mEmitIdx_mono inv (exactPeStep_strictMono hij)
        (Nat.lt_of_le_of_lt (h40Eq ▸ exactPeStep_le_of_le (Nat.lt_succ_iff.mp hj)) hr40)
  refine ⟨peBar, metaCta r, metaCta r, .shmem .release, .shmem .acquire, peRoster, 2 * l + 2,
    trivial, fwdNoIntraBarRoster_peBar, peRoster_nodup, by fin_cases r <;> simp [peRoster],
    by fin_cases r <;> simp [peRoster],
    (by simp [Launch.initialCount, sourceExactRepLaunch, sourceExactLaunch, peBar]), by omega, hlt,
    by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, Or.inr hq⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx r (l * 42 + 41) := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    obtain ⟨r', heq, _⟩ := exact_peBar_bumps_classify inv hgetH hae hb hbc
    rw [heq]; exact ⟨by fin_cases r' <;> simp [peRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r (exactPeStep j))).length = 2 * l + 2 := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ (hpwPe r (by omega))
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : exactPeStep j ≤ l * 42 + 40 := h40Eq ▸ exactPeStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (exactPeStep j) ≤ g.mEmitIdx r (l * 42 + 40) := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (exact_mEmitIdx_mono inv hlt' (by omega))
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (exactPeStep j) (by omega)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', exactPeStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP; simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            obtain ⟨r', heq, j, hjLt, rfl⟩ := exact_peBar_bumps_classify inv hget hev hP.2 rfl
            rw [heq] at hP
            have hr' : r' = r := metaCta_inj hP.1; subst hr'
            have hjLe : j ≤ 2 * l + 1 := by
              by_contra hgt
              have := exact_mEmitIdx_mono inv (h40Eq ▸ exactPeStep_strictMono (show 2 * l + 1 < j by omega)) hjLt
              omega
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
      obtain ⟨hr40, hordR'⟩ := inv.ordPeClose l r r' hwLt
      have hlen : ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r' (exactPeStep j))).length = 2 * l + 2 := by simp
      rw [← hlen]
      apply countP_range_ge_of_inc _ (hpwPe r' hr40)
      intro x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
      have hstepLe : exactPeStep j ≤ l * 42 + 40 := h40Eq ▸ exactPeStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
      have hidxLe : g.mEmitIdx r' (exactPeStep j) ≤ g.mEmitIdx r' (l * 42 + 40) := by
        rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
        · rw [heq]
        · exact Nat.le_of_lt (exact_mEmitIdx_mono inv hlt' hr40)
      obtain ⟨_, hatj'⟩ := inv.mEmitAt r' (exactPeStep j) (by omega)
      refine ⟨Nat.lt_of_le_of_lt hidxLe hordR', ?_⟩
      rw [hatj', exactPeStep_emit]; simp [Occurrence.event?, Event.bump?]

private theorem exact_hb_peBar_completion_offset {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) (hwLt : l * 42 + 41 < g.mEmit s0) :
    g.deliv (.offset l s0 d) = true ∧
    HB (sourceExactRepLaunch K reach p w) s.history (perNodeOffCell s0 d)
      (g.delivIdx (.offset l s0 d)) (g.mEmitIdx s0 (l * 42 + 41)) := by
  have hdClose : l * 42 + 40 < g.mEmit d := (inv.ordPeClose l s0 d hwLt).1
  have hmw : l * 42 + 20 < g.mEmit d := by omega
  have hdel : g.deliv (.offset l s0 d) = true := by
    have h0 := (inv.ordC3MetaWait l d s0 1 hmw).1
    simpa [metaTag, show (1 : Fin 2) ≠ 0 by decide] using h0
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.offset l s0 d) hdel
  obtain ⟨_, hat40⟩ := inv.mEmitAt s0 (l * 42 + 40) (by omega)
  obtain ⟨_, hat41⟩ := inv.mEmitAt s0 (l * 42 + 41) hwLt
  have hinitLt : exactTagInitIdx g (.offset l s0 d) < g.mEmitIdx s0 (l * 42 + 40) := by
    simp only [exactTagInitIdx, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte]
    exact exact_mEmitIdx_mono inv (by have := d.isLt; omega) (by omega)
  have hdelLt41 : g.delivIdx (.offset l s0 d) < g.mEmitIdx s0 (l * 42 + 41) := by
    have hmwIdx := (inv.ordC3MetaWait l d s0 1 hmw).2
    simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hmwIdx
    have hmw40 : g.mEmitIdx d (l * 42 + 20) < g.mEmitIdx d (l * 42 + 40) :=
      exact_mEmitIdx_mono inv (by omega) hdClose
    have h4041 := (inv.ordPeClose l s0 d hwLt).2
    omega
  have hev40 : (exactMetaRepStep p s0 ((l * 42 + 40) / 42) ⟨(l * 42 + 40) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta s0, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
    have h40Eq : exactPeStep (2 * l + 1) = l * 42 + 40 := by
      unfold exactPeStep; simp [show (2 * l + 1) / 2 = l by omega, show (2 * l + 1) % 2 = 1 by omega]
    have := exactPeStep_emit p s0 (2 * l + 1); rwa [h40Eq] at this
  refine ⟨hdel, .single ⟨_, _, hdelAt, hat41, hdelLt41, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_)))))⟩⟩
  exact ⟨metaCta s0, exactOffsetPut l s0 d, exactTagInitIdx g (.offset l s0 d), g.mEmitIdx s0 (l * 42 + 40), 1, .release,
    hdelAt, hinitLt, by rw [hat40, hev40]; simp [peBar, Occurrence.event?],
    exact_roundEdge_peBar_close_self inv (perNodeOffCell s0 d) s0 rfl l hwLt⟩

/-! ## 3. Unified `"signal_pad"` Classification, Single `CountingEdge`, and `ReadsFrom`/`QuietCompletionEdge` -/

theorem addr_ne_exactSig {q : Addr} {r : Fin 4} {idx : Fin 5}
    (h : q = exactSigCellOf r idx) (hns : q.region ≠ ("signal_pad" : RegionName)) : False :=
  hns ((congrArg Addr.region h).trans (exactSigCellOf_region r idx))

private theorem no_plain_access_exactSig {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    (r : Fin 4) (idx : Fin 5) {k : AccessKind} {m : Mode}
    (hacc : x.access (exactSigCellOf r idx) k m) :
    ∃ o, m = .shmem o := by
  rcases inv.histExhaust i x hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · exfalso
    obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
    have hseg := exact_occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [exactMetaStep_seg_eq] at hseg
      split_ifs at hseg
      · simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h⟩⟩ | ⟨_, _, ⟨_, h | h⟩⟩
        · exact addr_ne_exactSig h.symm (by simp [inSplitsCell])
        · exact addr_ne_exactSig h.symm (by simp [perNodeOffCell])
        · exact addr_ne_exactSig h.symm (by simp [inOffCell])
      · simp only [exactComputeOutMetaSeg, exactComputeOutMetaReads, computeOutMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h⟩⟩ | ⟨_, _, ⟨_, h | h⟩⟩
        · exact addr_ne_exactSig h.symm (by simp [exactRecvSplitsCell])
        · exact addr_ne_exactSig h.symm (by simp [exactRecvOffsetsCell])
        · exact addr_ne_exactSig h.symm (by simp [outSplitsCell])
        · exact addr_ne_exactSig h.symm (by simp [outOffCell])
      · simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h | ⟨_, _, h⟩⟩⟩ | ⟨_, _, ⟨_, _, _, h⟩⟩
        · exact addr_ne_exactSig h.symm (by simp [outSplitsCell])
        · exact addr_ne_exactSig h.symm (by simp [outOffCell])
        · exact addr_ne_exactSig h.symm (by simp [Params.recvDataCell, recvCell])
        · exact addr_ne_exactSig h.symm (by simp [Params.outputDataCell, outputCell])
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold exactMetaRepStep exactMetaStep at hacc
    generalize exactMetaStepKind ⟨k' % 42, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hacc <;>
      (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, gridBar, exactSplitPut, exactOffsetPut, fwdPut] at hacc
    all_goals rcases hacc with ⟨_, _, rfl⟩; exact ⟨_, rfl⟩
  · exfalso
    obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
    have hseg := exact_occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [exactPushStep_seg_eq] at hseg
      split_ifs at hseg
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩ <;> exact addr_ne_exactSig h.symm (by simp [inSplitsCell, inOffCell, perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩ <;> exact addr_ne_exactSig h.symm (by simp [inSplitsCell, inOffCell, perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩ <;> exact addr_ne_exactSig h.symm (by simp [inSplitsCell, inOffCell, perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩ <;> exact addr_ne_exactSig h.symm (by simp [inSplitsCell, inOffCell, perNodeOffCell])
      · simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h | ⟨_, _, h⟩⟩⟩ | ⟨_, _, ⟨_, _, _, h⟩⟩
        · exact addr_ne_exactSig h.symm (by simp [outSplitsCell])
        · exact addr_ne_exactSig h.symm (by simp [outOffCell])
        · exact addr_ne_exactSig h.symm (by simp [Params.recvDataCell, recvCell])
        · exact addr_ne_exactSig h.symm (by simp [Params.outputDataCell, outputCell])
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold exactPushRepStep exactPushStep at hacc
    generalize exactPushStepKind ⟨k' % 26, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hacc <;>
      (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    all_goals rcases hacc with ⟨_, _, rfl⟩; exact ⟨_, rfl⟩
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [exactTxTransfer, exactSplitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, rfl⟩
      · exact False.elim (addr_ne_exactSig h.symm (by simp [exactRecvSplitsCell]))
      · exact False.elim (addr_ne_exactSig h.symm (by simp [inSplitsCell]))
      · exact ⟨_, rfl⟩
    | offset l s0 d =>
      simp only [exactTxTransfer, exactOffsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, rfl⟩
      · exact False.elim (addr_ne_exactSig h.symm (by simp [exactRecvOffsetsCell]))
      · exact False.elim (addr_ne_exactSig h.symm (by simp [perNodeOffCell]))
      · exact ⟨_, rfl⟩
    | data l s0 d =>
      simp only [exactTxTransfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_exactSig h (by simp [Params.relayDataCell, relayCell]))
      · exact False.elim (addr_ne_exactSig h (by simp [Params.sendDataCell, inputCell]))
    | fwd l s0 d =>
      simp only [exactTxTransfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_exactSig h (by simp [Params.recvDataCell, recvCell]))
      · exact False.elim (addr_ne_exactSig h (by simp [Params.relayDataCell, relayCell]))

private theorem exactMetaStepKind_val (s : Fin 42) :
    (∀ idx, exactMetaStepKind s = .c8Zero idx → s.val = idx.val) ∧
    (∀ dLr, exactMetaStepKind s = .fwdSig dLr → s.val = 28 + dLr.val) := by
  fin_cases s <;> refine ⟨fun idx h => ?_, fun dLr h => ?_⟩ <;> simp [exactMetaStepKind] at h <;> subst h <;> rfl

private theorem exactPushStepKind_val (s : Fin 26) :
    (∀ tn, exactPushStepKind s = .relaySig tn → s.val = if tn = 0 then 9 else 15) ∧
    (∀ srcLr, exactPushStepKind s = .c12FwdWait srcLr → s.val = 20 + srcLr.val) ∧
    (exactPushStepKind s = .c14MetaWait → s.val = 22) := by
  fin_cases s <;> refine ⟨fun tn h => ?_, fun srcLr h => ?_, fun h => ?_⟩ <;>
    simp [exactPushStepKind] at h <;> (try subst h) <;> rfl

/-- Classify every history write to `exactSigCellOf r idx`:
- `metaCta r`'s C8 `SET 0` at `l * 42 + idx`,
- (`idx = 0`) any of the 8 `metaTag l s0 r kk` deliveries (`ADD 1` on `metaSigPad r`),
- (`idx ∈ {1, 2}`) `pushCta (rankOf (idx-1) (localRankOf r))`'s `relaySig` at `l * 26 + (9 or 15)`,
- (`idx ∈ {3, 4}`) `metaCta (rankOf (nodeOf r) (idx-3))`'s `fwdSig` (`SET 1`) at `l * 42 + (28 + localRankOf r)`. -/
private theorem classify_exactSig_write {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    (r : Fin 4) (idx : Fin 5) {k : AccessKind} {m : Mode}
    (hacc : x.access (exactSigCellOf r idx) k m) (hwr : k.writes = true) :
    (∃ l, l * 42 + idx.val < g.mEmit r ∧ i = g.mEmitIdx r (l * 42 + idx.val)) ∨
    (idx = 0 ∧ ∃ (l : Nat) (s0 : Fin 4) (kk : Fin 2),
      g.deliv (metaTag l s0 r kk) = true ∧ i = g.delivIdx (metaTag l s0 r kk)) ∨
    (∃ (h1 : 1 ≤ idx.val) (h3 : idx.val < 3) (l : Nat),
      let sn : Fin 2 := ⟨idx.val - 1, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 9 else 15
      l * 26 + stOff < g.pEmit s0 ∧ i = g.pEmitIdx s0 (l * 26 + stOff)) ∨
    (∃ (h3 : 3 ≤ idx.val) (l : Nat),
      let srcLr : Fin 2 := ⟨idx.val - 3, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      let stOff := 28 + (localRankOf r).val
      l * 42 + stOff < g.mEmit rl ∧ i = g.mEmitIdx rl (l * 42 + stOff)) := by
  rcases inv.histExhaust i x hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · exfalso; obtain ⟨o, ho⟩ := no_plain_access_exactSig inv hi r idx hacc
    obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
    rcases exact_occ_access_segment hacc with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    have hval := exactMetaStepKind_val ⟨k' % 42, Nat.mod_lt _ (by decide)⟩
    unfold exactMetaRepStep exactMetaStep at hacc
    cases hkind : exactMetaStepKind ⟨k' % 42, Nat.mod_lt _ (by decide)⟩ <;>
      rw [hkind] at hacc <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hacc
    case metaPut => split_ifs at hacc <;> simp [mkStep, Event.accesses, exactSplitPut, exactOffsetPut] at hacc
    all_goals simp [mkStep, Event.accesses, Bump.accesses, peBar, gridBar, fwdPut] at hacc
    case c8Zero idx' =>
      rcases hacc with ⟨_, hcell, _⟩
      obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj hcell
      have hm : k' % 42 = idx.val := hval.1 idx hkind
      have hkEq : (k' / 42) * 42 + idx.val = k' := by omega
      exact Or.inl ⟨k' / 42, by rw [hkEq]; exact hk', by rw [hkEq]⟩
    case fwdSig dLr =>
      rcases hacc with ⟨_, hcell, _⟩
      let d := rankOf (nodeOf r') dLr
      let idx5 : Fin 5 := ⟨3 + (localRankOf r').val, by omega⟩
      have hsc : exactSigCellOf d idx5 = fwdSigPad d (localRankOf r') := exactSigCellOf_fwd d (localRankOf r')
      rw [← hsc] at hcell
      obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj hcell
      right; right; right
      have h3 : 3 ≤ idx5.val := by dsimp only [idx5]; omega
      have hlr : (⟨idx5.val - 3, by dsimp only [idx5]; omega⟩ : Fin 2) = localRankOf r' := Fin.ext (by dsimp only [idx5]; omega)
      have hrlEq : rankOf (nodeOf d) ⟨idx5.val - 3, by dsimp only [idx5]; omega⟩ = r' := by rw [hlr]; simp [d]
      have hdlr : localRankOf d = dLr := by simp [d]
      have hm : k' % 42 = 28 + dLr.val := hval.2 dLr hkind
      have hkEq : (k' / 42) * 42 + (28 + (localRankOf d).val) = k' := by rw [hdlr]; omega
      exact ⟨h3, k' / 42, by rw [hrlEq, hkEq]; exact hk', by rw [hrlEq, hkEq]⟩
    all_goals (rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr)
  · exfalso; obtain ⟨o, ho⟩ := no_plain_access_exactSig inv hi r idx hacc
    obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
    rcases exact_occ_access_segment hacc with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    have hval := exactPushStepKind_val ⟨k' % 26, Nat.mod_lt _ (by decide)⟩
    unfold exactPushRepStep exactPushStep at hacc
    cases hkind : exactPushStepKind ⟨k' % 26, Nat.mod_lt _ (by decide)⟩ <;>
      rw [hkind] at hacc <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hacc <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    case relaySig tn =>
      rcases hacc with ⟨_, hcell, _⟩
      let rl := relayOf r' tn
      let idx5 : Fin 5 := ⟨1 + (nodeOf r').val, by omega⟩
      have hsc : exactSigCellOf rl idx5 = relaySigPad rl (nodeOf r') := exactSigCellOf_relay rl (nodeOf r')
      rw [← hsc] at hcell
      obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj hcell
      right; right; left
      have h1 : 1 ≤ idx5.val := by dsimp only [idx5]; omega
      have h3 : idx5.val < 3 := by dsimp only [idx5]; omega
      have hsn : (⟨idx5.val - 1, by omega⟩ : Fin 2) = nodeOf r' := Fin.ext (by dsimp only [idx5]; omega)
      have hs0Eq : rankOf ⟨idx5.val - 1, by omega⟩ (localRankOf rl) = r' := by rw [hsn]; simp [rl, relayOf]
      have htn : nodeOf rl = tn := by simp [rl, relayOf]
      have hm : k' % 26 = if tn = 0 then 9 else 15 := hval.1 tn hkind
      have hkEq : (k' / 26) * 26 + (if nodeOf rl = 0 then 9 else 15) = k' := by rw [htn]; omega
      exact ⟨h1, h3, k' / 26, by rw [hs0Eq, hkEq]; exact hk', by rw [hs0Eq, hkEq]⟩
    all_goals (rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr)
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [exactTxTransfer, exactSplitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, hcell, _⟩
      · exact False.elim (addr_ne_exactSig h.symm (by simp [exactRecvSplitsCell]))
      · exact False.elim (addr_ne_exactSig h.symm (by simp [inSplitsCell]))
      · have hsc : exactSigCellOf d 0 = metaSigPad d := rfl
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj hcell
        exact Or.inr (Or.inl ⟨rfl, l, s0, 0, hd, rfl⟩)
    | offset l s0 d =>
      simp only [exactTxTransfer, exactOffsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, hcell, _⟩
      · exact False.elim (addr_ne_exactSig h.symm (by simp [exactRecvOffsetsCell]))
      · exact False.elim (addr_ne_exactSig h.symm (by simp [perNodeOffCell]))
      · have hsc : exactSigCellOf d 0 = metaSigPad d := rfl
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj hcell
        exact Or.inr (Or.inl ⟨rfl, l, s0, 1, hd, rfl⟩)
    | data l s0 d =>
      simp only [exactTxTransfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_exactSig h (by simp [Params.relayDataCell, relayCell]))
      · exact False.elim (addr_ne_exactSig h (by simp [Params.sendDataCell, inputCell]))
    | fwd l s0 d =>
      simp only [exactTxTransfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_exactSig h (by simp [Params.recvDataCell, recvCell]))
      · exact False.elim (addr_ne_exactSig h (by simp [Params.relayDataCell, relayCell]))

private theorem exactSig_zero_lt_write {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 5) (l : Nat) :
    (idx = 0 → ∀ (s0 : Fin 4) (kk : Fin 2), g.deliv (metaTag l s0 r kk) = true →
      l * 42 + 6 < g.mEmit r ∧ g.mEmitIdx r (l * 42 + 0) < g.mEmitIdx r (l * 42 + 6) ∧
      g.mEmitIdx r (l * 42 + 6) < g.delivIdx (metaTag l s0 r kk)) ∧
    (∀ (h1 : 1 ≤ idx.val) (h3 : idx.val < 3),
      let sn : Fin 2 := ⟨idx.val - 1, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 9 else 15
      l * 26 + stOff < g.pEmit s0 →
      l * 42 + 6 < g.mEmit r ∧ g.mEmitIdx r (l * 42 + idx.val) < g.mEmitIdx r (l * 42 + 6) ∧
      g.mEmitIdx r (l * 42 + 6) < g.pEmitIdx s0 (l * 26 + stOff)) ∧
    (∀ (h3 : 3 ≤ idx.val),
      let srcLr : Fin 2 := ⟨idx.val - 3, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      let stOff := 28 + (localRankOf r).val
      l * 42 + stOff < g.mEmit rl →
      l * 42 + 6 < g.mEmit r ∧ g.mEmitIdx r (l * 42 + idx.val) < g.mEmitIdx r (l * 42 + 6) ∧
      g.mEmitIdx r (l * 42 + 6) < g.mEmitIdx rl (l * 42 + stOff)) := by
  refine ⟨fun _ s0 kk hd => ?_, fun h1 h3 hp => ?_, fun h3 hm => ?_⟩
  · obtain ⟨_, hti, _, hltD, _⟩ := inv.delivAt (metaTag l s0 r kk) hd
    have hinitLt : l * 42 + 12 + 2 * r.val + kk.val < g.mEmit s0 := by
      unfold metaTag at hti; split_ifs at hti with hk0
      · have h0 : kk.val = 0 := by rw [hk0]; rfl
        have : l * 42 + 12 + 2 * r.val < g.mEmit s0 := by simpa [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep] using hti
        omega
      · have h1 : kk.val = 1 := by rcases fin2_cases kk with h | h <;> [exact absurd h hk0; (rw [h]; rfl)]
        have : l * 42 + 13 + 2 * r.val < g.mEmit s0 := by simpa [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep] using hti
        omega
    obtain ⟨hr6, h67⟩ := inv.ordPeOpen l s0 r (by omega)
    have h7Init : g.mEmitIdx s0 (l * 42 + 7) < exactTagInitIdx g (metaTag l s0 r kk) := by
      unfold metaTag; split_ifs <;> simp only [exactTagInitIdx, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte] <;>
        exact exact_mEmitIdx_mono inv (by omega) (by omega)
    exact ⟨hr6, exact_mEmitIdx_mono inv (by omega) hr6, Nat.lt_trans h67 (Nat.lt_trans h7Init hltD)⟩
  · let sn : Fin 2 := ⟨idx.val - 1, by omega⟩
    let s0 := rankOf sn (localRankOf r)
    have hp' : l * 26 + (if nodeOf r = 0 then 9 else 15) < g.pEmit s0 := hp
    have hp2 : l * 26 + 2 < g.pEmit s0 := by split_ifs at hp' <;> omega
    obtain ⟨hm9, h92⟩ := inv.ordGr1P l s0 hp2
    obtain ⟨hr6, h67⟩ := inv.ordPeOpen l s0 r (by omega)
    have h79 := exact_mEmitIdx_mono inv (by omega : l * 42 + 7 < l * 42 + 9) hm9
    have h2st := exact_pEmitIdx_mono inv (show l * 26 + 2 < l * 26 + (if nodeOf r = 0 then 9 else 15) by split_ifs <;> omega) hp'
    exact ⟨hr6, exact_mEmitIdx_mono inv (by omega) hr6, Nat.lt_trans h67 (Nat.lt_trans h79 (Nat.lt_trans h92 h2st))⟩
  · let srcLr : Fin 2 := ⟨idx.val - 3, by have := idx.isLt; omega⟩
    let rl := rankOf (nodeOf r) srcLr
    have hlrLt := (localRankOf r).isLt
    have hm7 : l * 42 + 7 < g.mEmit rl := by dsimp only [rl, srcLr] at hm ⊢; omega
    obtain ⟨hr6, h67⟩ := inv.ordPeOpen l rl r hm7
    have h7st := exact_mEmitIdx_mono inv (show l * 42 + 7 < l * 42 + (28 + (localRankOf r).val) by omega) hm
    exact ⟨hr6, exact_mEmitIdx_mono inv (by have := idx.isLt; omega) hr6, Nat.lt_trans h67 h7st⟩

private theorem exactPrev_sig_write_lt_open {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 5) {l' l : Nat} (hlt : l' < l) (h6 : l * 42 + 6 < g.mEmit r) :
    (idx = 0 → ∀ (s0 : Fin 4) (kk : Fin 2),
      g.deliv (metaTag l' s0 r kk) = true → g.delivIdx (metaTag l' s0 r kk) < g.mEmitIdx r (l * 42 + 6)) ∧
    (∀ (h1 : 1 ≤ idx.val) (h3 : idx.val < 3),
      let sn : Fin 2 := ⟨idx.val - 1, by omega⟩; let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 9 else 15
      l' * 26 + stOff < g.pEmit s0 → g.pEmitIdx s0 (l' * 26 + stOff) < g.mEmitIdx r (l * 42 + 6)) ∧
    (∀ (h3 : 3 ≤ idx.val),
      let srcLr : Fin 2 := ⟨idx.val - 3, by have := idx.isLt; omega⟩; let rl := rankOf (nodeOf r) srcLr
      let stOff := 28 + (localRankOf r).val
      l' * 42 + stOff < g.mEmit rl → g.mEmitIdx rl (l' * 42 + stOff) < g.mEmitIdx r (l * 42 + 6)) := by
  refine ⟨fun _ s0 kk _ => ?_, fun h1 h3 _ => ?_, fun h3 _ => ?_⟩
  · have hmw : l' * 42 + 20 < g.mEmit r := by omega
    have h1 := (inv.ordC3MetaWait l' r s0 kk hmw).2
    have h2 := exact_mEmitIdx_mono inv (show l' * 42 + 20 < l * 42 + 6 by omega) h6
    exact Nat.lt_trans h1 h2
  · let sn : Fin 2 := ⟨idx.val - 1, by omega⟩
    have hrw : l' * 42 + 21 + sn.val < g.mEmit r := by have := sn.isLt; omega
    have h1 := (inv.ordRelayWait l' r sn hrw).2
    have h2 := exact_mEmitIdx_mono inv (show l' * 42 + 21 + sn.val < l * 42 + 6 by have := sn.isLt; omega) h6
    exact Nat.lt_trans h1 h2
  · let srcLr : Fin 2 := ⟨idx.val - 3, by have := idx.isLt; omega⟩
    have hfw : l' * 42 + 34 + srcLr.val < g.mEmit r := by have := srcLr.isLt; omega
    have h1 := (inv.ordFwdWaitM l' r srcLr hfw).2
    rw [Nat.add_assoc] at h1
    have h2 := exact_mEmitIdx_mono inv (show l' * 42 + 34 + srcLr.val < l * 42 + 6 by have := srcLr.isLt; omega) h6
    exact Nat.lt_trans h1 h2

private theorem exact_push_lt24_lt_meta40 {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (r : Fin 4) (l st : Nat) (hst : st < 24) (h40 : l * 42 + 40 < g.mEmit r) :
    g.pEmitIdx r (l * 26 + st) < g.mEmitIdx r (l * 42 + 40) := by
  obtain ⟨hp24, h2439⟩ := inv.ordGr3M l r (by omega)
  have h1 := exact_pEmitIdx_mono inv (show l * 26 + st < l * 26 + 24 by omega) hp24
  have h2 := exact_mEmitIdx_mono inv (show l * 42 + 39 < l * 42 + 40 by omega) h40
  omega

/-- **SOLE `CountingEdge` construction for `sourceExactRepLaunch` (`#1534` Divergence 2,
pending §5.9 Q4 (b) review):** orders ANY of the 8 launch-`l` `exchange_meta_signal`
(`metaSigPad d = signal_pad[0]`, `ADD 1`) transfer deliveries before ANY launch-`l`
`EQ 8` wait on `metaSigPad d` (C3 at `metaCta d` step 20, C14 at `metaCta d` step 36, or
C14 at `pushCta d` step 22), strictly at arbitrary `reach` (including `.ownRank` via `hq`).
Every occurrence strictly between delivery `i` and wait `j` is add-only on `metaSigPad d`
because C8 `SET 0` for launch `l' ≤ l` precedes opening `peBar` (`< i`) and C8 `SET 0` for
launch `l' > l` follows closing `peBar` (`> j`). -/
private theorem hb_meta_counting {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (d s0 : Fin 4) (kk : Fin 2) (q : Addr) (hq : q.space = .global d.val)
    {waiter : Agent} (hwrank : waiter.rankOf = d.val)
    {j : Nat} (hd : g.deliv (metaTag l s0 d kk) = true)
    (hlt : g.delivIdx (metaTag l s0 d kk) < j)
    (hbeforeClose : l * 42 + 40 < g.mEmit d → j < g.mEmitIdx d (l * 42 + 40))
    (hatW : (s.history[j]? >>= Occurrence.event?) =
      some (waiter, .wait (.word (metaSigPad d)) .eq 8 (.shmem .acquire))) :
    HB (sourceExactRepLaunch K reach p w) s.history q (g.delivIdx (metaTag l s0 d kk)) j := by
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (metaTag l s0 d kk) hd
  have hopen := (exactSig_zero_lt_write inv d 0 l).1 rfl s0 kk hd
  have hbump : (Event.complete (exactTxTransfer p (metaTag l s0 d kk))).bump? =
      some ⟨.word (metaSigPad d), .add, 1, .shmem .release⟩ := by
    rcases fin2_cases kk with rfl | rfl <;>
      simp [metaTag, exactTxTransfer, exactSplitPut, exactOffsetPut, Event.bump?]
  have hce : CountingEdge (sourceExactRepLaunch K reach p w) s.history q
      (g.delivIdx (metaTag l s0 d kk)) j := by
    refine ⟨metaCta s0, .complete (exactTxTransfer p (metaTag l s0 d kk)), waiter,
      .word (metaSigPad d), 1, .shmem .release, .eq, 8, .shmem .acquire, hlt,
      by rcases fin2_cases kk with rfl | rfl <;> (rw [hdelAt]; simp [Occurrence.event?, metaTag, TxTag.owner, TxTag.isMeta, TxTag.rank]), hbump, hatW, Or.inr (Or.inl rfl), fun h => h, ?_,
      ⟨rfl, rfl, Or.inr (by rw [hwrank]; exact hq)⟩⟩
    intro mid x h1 h2 hmid
    rcases inv.histExhaust mid x hmid with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd', rfl⟩
    · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'; rw [hat] at hmid; cases hmid
      intro q' hq' hmem; cases hq'
      have hacc : (Occurrence.segment (metaCta r') R W).access (exactSigCellOf d 0) .store .plain := hmem
      obtain ⟨o, ho⟩ := no_plain_access_exactSig inv hat d 0 hacc; cases ho
    · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hmid; cases hmid
      simp only [Occurrence.onlyAddsTo]
      have hval := exactMetaStepKind_val ⟨k' % 42, Nat.mod_lt _ (by decide)⟩
      unfold exactMetaRepStep exactMetaStep
      cases hkind : exactMetaStepKind ⟨k' % 42, Nat.mod_lt _ (by decide)⟩ <;>
        simp only [SourceExactFlags.repaired, ↓reduceIte]
      case metaPut => split_ifs <;> simp [mkStep, Event.onlyAddsTo]
      case c8Zero idx' =>
        simp only [mkStep, Event.onlyAddsTo, Counter.word.injEq]
        intro hcell; exfalso
        have hsc : exactSigCellOf d 0 = metaSigPad d := rfl
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj hcell
        have hm0 : k' % 42 = 0 := hval.1 0 hkind
        let l' := k' / 42
        have hkEq : l' * 42 + 0 = k' := by dsimp only [l']; omega
        by_cases hle : l' ≤ l
        · have := exact_mEmitIdx_mono inv (show k' < l * 42 + 6 by omega) hopen.1
          have hopen2 := hopen.2.2; omega
        · have h40 : l * 42 + 40 < g.mEmit r' := by omega
          have h40lt := exact_mEmitIdx_mono inv (show l * 42 + 40 < k' by omega) hk'
          have := hbeforeClose h40; omega
      case fwdSig dLr =>
        simp only [mkStep, Event.onlyAddsTo, Counter.word.injEq]
        intro hcell; exact absurd hcell.symm (metaSigPad_ne_fwdSigPad d _ _)
      all_goals simp [mkStep, Event.onlyAddsTo, peBar, gridBar]
    · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'; rw [hat] at hmid; cases hmid
      intro q' hq' hmem; cases hq'
      have hacc : (Occurrence.segment (pushCta r') R W).access (exactSigCellOf d 0) .store .plain := hmem
      obtain ⟨o, ho⟩ := no_plain_access_exactSig inv hat d 0 hacc; cases ho
    · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hmid; cases hmid
      simp only [Occurrence.onlyAddsTo]
      unfold exactPushRepStep exactPushStep
      cases exactPushStepKind ⟨k' % 26, Nat.mod_lt _ (by decide)⟩ <;>
        simp [SourceExactFlags.repaired, mkStep, Event.onlyAddsTo, gridBar]
    · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd'; rw [hat] at hmid; cases hmid
      simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo]
      cases tag with
      | split l' s' d' =>
        refine ⟨fun b hb _ => by simp [exactTxTransfer, exactSplitPut] at hb; subst hb; exact ⟨rfl, by simp⟩,
          fun q' hq' heq => by
            simp [exactTxTransfer, exactSplitPut] at hq'; subst hq'
            simp only [Counter.word.injEq] at heq
            exact addr_ne_exactSig (r := d) (idx := 0) heq.symm (by simp [exactRecvSplitsCell])⟩
      | offset l' s' d' =>
        refine ⟨fun b hb _ => by simp [exactTxTransfer, exactOffsetPut] at hb; subst hb; exact ⟨rfl, by simp⟩,
          fun q' hq' heq => by
            simp [exactTxTransfer, exactOffsetPut] at hq'; subst hq'
            simp only [Counter.word.injEq] at heq
            exact addr_ne_exactSig (r := d) (idx := 0) heq.symm (by simp [exactRecvOffsetsCell])⟩
      | data l' s' d' =>
        refine ⟨fun b hb hbc => by simp [exactTxTransfer, dataPut] at hb; subst hb; simp at hbc,
          fun q' hq' heq => by
            simp only [exactTxTransfer, dataPut, List.mem_map, List.mem_range] at hq'
            obtain ⟨_, _, rfl⟩ := hq'; simp only [Counter.word.injEq] at heq
            exact addr_ne_exactSig (r := d) (idx := 0) heq.symm (by simp [Params.relayDataCell, relayCell])⟩
      | fwd l' s' d' =>
        refine ⟨fun b hb hbc => by simp [exactTxTransfer, fwdPut] at hb; subst hb; simp at hbc,
          fun q' hq' heq => by
            simp only [exactTxTransfer, fwdPut, List.mem_map, List.mem_range] at hq'
            obtain ⟨_, _, rfl⟩ := hq'; simp only [Counter.word.injEq] at heq
            exact addr_ne_exactSig (r := d) (idx := 0) heq.symm (by simp [Params.recvDataCell, recvCell])⟩
  exact hce.hb

private theorem exact_hb_metaSig_c3 {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (d s0 : Fin 4) (kk : Fin 2) (q : Addr) (hq : q.space = .global d.val)
    (hwLt : l * 42 + 20 < g.mEmit d) :
    g.deliv (metaTag l s0 d kk) = true ∧
    HB (sourceExactRepLaunch K reach p w) s.history q
      (g.delivIdx (metaTag l s0 d kk)) (g.mEmitIdx d (l * 42 + 20)) := by
  obtain ⟨hd, hlt⟩ := inv.ordC3MetaWait l d s0 kk hwLt
  obtain ⟨_, hatW⟩ := inv.mEmitAt d (l * 42 + 20) hwLt
  have hevW : (exactMetaRepStep p d ((l * 42 + 20) / 42) ⟨(l * 42 + 20) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta d, .wait (.word (metaSigPad d)) .eq 8 (.shmem .acquire), .noValue⟩ := by
    have h1 : (l * 42 + 20) / 42 = l := by omega
    have h2 : (l * 42 + 20) % 42 = 20 := by omega
    simp [h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep]
  exact ⟨hd, hb_meta_counting inv l d s0 kk q hq rfl hd hlt
    (fun h40 => exact_mEmitIdx_mono inv (by omega) h40)
    (by rw [hatW, hevW]; rfl)⟩

/-- No occurrence strictly between a launch-`l` `relaySig` (`idx ∈ {1, 2}`) or `fwdSig` (`idx ∈ {3, 4}`)
write and any launch-`l` wait on that same word writes that word — giving `ReadsFrom` (zero `CountingEdge`!). -/
private theorem no_relay_fwd_write_between {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 5) (hpos : 1 ≤ idx.val) (l : Nat) {i j : Nat}
    (hwrAfterOpen : l * 42 + 6 < g.mEmit r ∧ g.mEmitIdx r (l * 42 + 6) < i)
    (hwtBeforeClose : l * 42 + 40 < g.mEmit r → j < g.mEmitIdx r (l * 42 + 40))
    (hsameLaunch :
      (∀ (h1 : 1 ≤ idx.val) (h3 : idx.val < 3), let sn : Fin 2 := ⟨idx.val - 1, by omega⟩; let s0 := rankOf sn (localRankOf r)
        let stOff := if nodeOf r = 0 then 9 else 15
        l * 26 + stOff < g.pEmit s0 → g.pEmitIdx s0 (l * 26 + stOff) = i) ∧
      (∀ (h3 : 3 ≤ idx.val), let srcLr : Fin 2 := ⟨idx.val - 3, by have := idx.isLt; omega⟩; let rl := rankOf (nodeOf r) srcLr
        let stOff := 28 + (localRankOf r).val
        l * 42 + stOff < g.mEmit rl → g.mEmitIdx rl (l * 42 + stOff) = i))
    {mid : Nat} {x : Occurrence} (h1 : i < mid) (h2 : mid < j) (hmid : s.history[mid]? = some x) :
    x.extendsRelease (.word (exactSigCellOf r idx)) := by
  intro k m hacc hwr; exfalso
  rcases classify_exactSig_write inv hmid r idx hacc hwr with
    ⟨l', hlt', rfl⟩ | ⟨h0, _⟩ | ⟨h1', h3', l', hp', rfl⟩ | ⟨h3', l', hm', rfl⟩
  · by_cases hle : l' ≤ l
    · have := exact_mEmitIdx_mono inv (show l' * 42 + idx.val < l * 42 + 6 by have := idx.isLt; omega) hwrAfterOpen.1
      omega
    · have h40 : l * 42 + 40 < g.mEmit r := by omega
      have h40lt := exact_mEmitIdx_mono inv (show l * 42 + 40 < l' * 42 + idx.val by omega) hlt'
      have := hwtBeforeClose h40; omega
  · subst h0; omega
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (exactPrev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).2.1 h1' h3' hp'; omega
    · have := hsameLaunch.1 h1' h3' hp'; omega
    · have hopen := (exactSig_zero_lt_write inv r idx l').2.1 h1' h3' hp'
      have h40 : l * 42 + 40 < g.mEmit r := by omega
      have h406 := exact_mEmitIdx_mono inv (show l * 42 + 40 < l' * 42 + 6 by omega) hopen.1
      have := hwtBeforeClose h40; omega
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (exactPrev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).2.2 h3' hm'; omega
    · have := hsameLaunch.2 h3' hm'; omega
    · have hopen := (exactSig_zero_lt_write inv r idx l').2.2 h3' hm'
      have h40 : l * 42 + 40 < g.mEmit r := by omega
      have h406 := exact_mEmitIdx_mono inv (show l * 42 + 40 < l' * 42 + 6 by omega) hopen.1
      have := hwtBeforeClose h40; omega

private theorem exact_readsFrom_relaySig {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (rl : Fin 4) (sn : Fin 2) (hwLt : l * 42 + 21 + sn.val < g.mEmit rl) :
    let s0 := rankOf sn (localRankOf rl)
    let st := l * 26 + (if nodeOf rl = 0 then 9 else 15)
    st < g.pEmit s0 ∧
    ReadsFrom s.history (g.pEmitIdx s0 st) (g.mEmitIdx rl (l * 42 + 21 + sn.val))
      (.word (relaySigPad rl sn)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordRelayWait l rl sn hwLt
  let idx5 : Fin 5 := ⟨1 + sn.val, by omega⟩
  have hsc : exactSigCellOf rl idx5 = relaySigPad rl sn := exactSigCellOf_relay rl sn
  have h1 : 1 ≤ idx5.val := by dsimp only [idx5]; omega
  have h3 : idx5.val < 3 := by dsimp only [idx5]; have := sn.isLt; omega
  have hsnEq : (⟨idx5.val - 1, by omega⟩ : Fin 2) = sn := Fin.ext (by dsimp only [idx5]; omega)
  have hopen := (exactSig_zero_lt_write inv rl idx5 l).2.1 h1 h3
  dsimp only at hopen; rw [hsnEq] at hopen
  have hopen' : l * 42 + 6 < g.mEmit rl ∧
      g.mEmitIdx rl (l * 42 + 6) < g.pEmitIdx (rankOf sn (localRankOf rl)) (l * 26 + if nodeOf rl = 0 then 9 else 15) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1m h2m hmid => no_relay_fwd_write_between inv rl idx5 h1 l hopen'
    (fun h40 => exact_mEmitIdx_mono inv (by have := sn.isLt; omega) h40)
    ⟨fun _ _ _ => by simp [hsnEq], fun hge _ => by omega⟩ h1m h2m hmid, fun h => h⟩

private theorem exact_readsFrom_fwdSig_meta {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (d : Fin 4) (srcLr : Fin 2) (hwLt : l * 42 + 34 + srcLr.val < g.mEmit d) :
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 42 + 28 + (localRankOf d).val
    st < g.mEmit rl ∧
    ReadsFrom s.history (g.mEmitIdx rl st) (g.mEmitIdx d (l * 42 + 34 + srcLr.val))
      (.word (fwdSigPad d srcLr)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordFwdWaitM l d srcLr hwLt
  let idx5 : Fin 5 := ⟨3 + srcLr.val, by omega⟩
  have hsc : exactSigCellOf d idx5 = fwdSigPad d srcLr := exactSigCellOf_fwd d srcLr
  have h3 : 3 ≤ idx5.val := by dsimp only [idx5]; omega
  have hlrEq : (⟨idx5.val - 3, by dsimp only [idx5]; have := srcLr.isLt; omega⟩ : Fin 2) = srcLr :=
    Fin.ext (by dsimp only [idx5]; omega)
  have hopen := (exactSig_zero_lt_write inv d idx5 l).2.2 h3
  dsimp only at hopen; rw [hlrEq] at hopen
  have hopen' : l * 42 + 6 < g.mEmit d ∧
      g.mEmitIdx d (l * 42 + 6) < g.mEmitIdx (rankOf (nodeOf d) srcLr) (l * 42 + 28 + (localRankOf d).val) :=
    ⟨(hopen (by simpa [Nat.add_assoc] using hstLt)).1, by simpa [Nat.add_assoc] using (hopen (by simpa [Nat.add_assoc] using hstLt)).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1m h2m hmid => no_relay_fwd_write_between inv d idx5 (by omega) l hopen'
    (fun h40 => exact_mEmitIdx_mono inv (by have := srcLr.isLt; omega) h40)
    ⟨fun _ hlt3 _ => by omega, fun _ _ => by simp [hlrEq, Nat.add_assoc]⟩ h1m h2m hmid, fun h => h⟩

private theorem exact_readsFrom_fwdSig_push {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (d : Fin 4) (srcLr : Fin 2) (hwLt : l * 26 + 20 + srcLr.val < g.pEmit d) :
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 42 + 28 + (localRankOf d).val
    st < g.mEmit rl ∧
    ReadsFrom s.history (g.mEmitIdx rl st) (g.pEmitIdx d (l * 26 + 20 + srcLr.val))
      (.word (fwdSigPad d srcLr)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordFwdWaitP l d srcLr hwLt
  let idx5 : Fin 5 := ⟨3 + srcLr.val, by omega⟩
  have hsc : exactSigCellOf d idx5 = fwdSigPad d srcLr := exactSigCellOf_fwd d srcLr
  have h3 : 3 ≤ idx5.val := by dsimp only [idx5]; omega
  have hlrEq : (⟨idx5.val - 3, by dsimp only [idx5]; have := srcLr.isLt; omega⟩ : Fin 2) = srcLr :=
    Fin.ext (by dsimp only [idx5]; omega)
  have hopen := (exactSig_zero_lt_write inv d idx5 l).2.2 h3
  dsimp only at hopen; rw [hlrEq] at hopen
  have hopen' : l * 42 + 6 < g.mEmit d ∧
      g.mEmitIdx d (l * 42 + 6) < g.mEmitIdx (rankOf (nodeOf d) srcLr) (l * 42 + 28 + (localRankOf d).val) :=
    ⟨(hopen (by simpa [Nat.add_assoc] using hstLt)).1, by simpa [Nat.add_assoc] using (hopen (by simpa [Nat.add_assoc] using hstLt)).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1m h2m hmid => no_relay_fwd_write_between inv d idx5 (by omega) l hopen'
    (fun h40 => by
      have := exact_push_lt24_lt_meta40 inv d l (20 + srcLr.val) (by have := srcLr.isLt; omega) h40
      simpa [Nat.add_assoc] using this)
    ⟨fun _ hlt3 _ => by omega, fun _ _ => by simp [hlrEq, Nat.add_assoc]⟩ h1m h2m hmid, fun h => h⟩

private theorem exact_all_onlyAddsTo_delivered {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (a : Agent) {idx : Nat} {x : Occurrence} (hidx : s.history[idx]? = some x) :
    x.onlyAddsTo (.delivered a) := by
  rcases inv.histExhaust idx x hidx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hidx; cases hidx
    intro q h; cases h
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo]
    unfold exactMetaRepStep exactMetaStep
    cases exactMetaStepKind ⟨k % 42, Nat.mod_lt _ (by decide)⟩ <;>
      dsimp only [SourceExactFlags.repaired] <;> (try split_ifs) <;>
      simp [mkStep, Event.onlyAddsTo, peBar, gridBar]
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hidx; cases hidx
    intro q h; cases h
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo]
    unfold exactPushRepStep exactPushStep
    cases exactPushStepKind ⟨k % 26, Nat.mod_lt _ (by decide)⟩ <;>
      dsimp only [SourceExactFlags.repaired] <;> (try split_ifs) <;>
      simp [mkStep, Event.onlyAddsTo, gridBar]
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo]
    refine ⟨?_, fun q _ h => by cases h⟩
    cases tag <;> simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut]

/-- Hop-1 `QuietCompletionEdge` (C2 + C4, `ADD 1` → `GE 1` on `relaySigPad`, strictly `.ownRank`). -/
private theorem exact_hb_quiet_hop1 {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 42 + 21 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d))) :
    g.deliv (.data l s0 d) = true ∧
    HB (sourceExactRepLaunch K reach p w) s.history (p.relayDataCell l s0 d k)
      (g.delivIdx (.data l s0 d)) (g.mEmitIdx (relayOf s0 (nodeOf d)) (l * 42 + 21 + (nodeOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hndRl : nodeOf rl = nodeOf d := by simp [rl, relayOf]
  have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
  obtain ⟨hsigLt, hrf⟩ := exact_readsFrom_relaySig inv l rl (nodeOf s0) hwLt
  rw [hsEq, hndRl] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.mEmitAt rl (l * 42 + 21 + (nodeOf s0).val) hwLt
  have hevW : (exactMetaRepStep p rl ((l * 42 + 21 + (nodeOf s0).val) / 42)
      ⟨(l * 42 + 21 + (nodeOf s0).val) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.word (relaySigPad rl (nodeOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf s0) with hns | hns
    · simp only [hns, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 42 + 21) / 42 = l := by omega
      have h2 : (l * 42 + 21) % 42 = 21 := by omega
      simp [h1, h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired]
    · simp only [hns, Fin.val_one]
      have h1 : (l * 42 + 21 + 1) / 42 = l := by omega
      have h2 : (l * 42 + 21 + 1) % 42 = 22 := by omega
      simp [h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, SourceExactFlags.repaired]
  let qStep := l * 26 + (if nodeOf d = 0 then 7 else 13)
  let qN := 4 * l + (if nodeOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.pEmit s0 ∧ g.deliv (.data l s0 d) = true ∧
      g.delivIdx (.data l s0 d) < g.pEmitIdx s0 qStep ∧
      g.pEmitIdx s0 qStep < g.pEmitIdx s0 (l * 26 + if nodeOf d = 0 then 9 else 15) := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [qStep, hnd, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet0 l s0 d hnd (by omega)
      exact ⟨by omega, hd, hlt, exact_pEmitIdx_mono inv (by omega) hsigLt⟩
    · simp only [qStep, hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet1 l s0 d hnd (by omega)
      exact ⟨by omega, hd, hlt, exact_pEmitIdx_mono inv (by omega) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.data l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.pEmitAt s0 qStep hqLt
  obtain ⟨_, hatR⟩ := inv.pEmitAt s0 (l * 26 + if nodeOf d = 0 then 9 else 15) hsigLt
  have hevQ : (exactPushRepStep p s0 (qStep / 26) ⟨qStep % 26, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta s0, .wait (.delivered (pushCta s0)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [qStep, qN, hnd, ↓reduceIte]
      have h1 : (l * 26 + 7) / 26 = l := by omega
      have h2 : (l * 26 + 7) % 26 = 7 := by omega
      simp [h1, h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, SourceExactFlags.repaired]
    · simp only [qStep, qN, hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 26 + 13) / 26 = l := by omega
      have h2 : (l * 26 + 13) % 26 = 13 := by omega
      simp [h1, h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, SourceExactFlags.repaired]
  have hevR : (exactPushRepStep p s0 ((l * 26 + if nodeOf d = 0 then 9 else 15) / 26)
      ⟨(l * 26 + if nodeOf d = 0 then 9 else 15) % 26, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta s0, .bump ⟨.word (relaySigPad rl (nodeOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [hnd, ↓reduceIte]
      have h1 : (l * 26 + 9) / 26 = l := by omega
      have h2 : (l * 26 + 9) % 26 = 9 := by omega
      simp [h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, rl, hnd]
    · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 26 + 15) / 26 = l := by omega
      have h2 : (l * 26 + 15) % 26 = 15 := by omega
      simp [h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, rl, hnd]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨pushCta s0, dataPut l p s0 d, exactTagInitIdx g (.data l s0 d), g.pEmitIdx s0 qStep,
    g.pEmitIdx s0 (l * 26 + if nodeOf d = 0 then 9 else 15), pushCta s0, metaCta rl,
    .wait (.word (relaySigPad rl (nodeOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [dataPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨pushCta s0, .complete (dataPut l p s0 d), pushCta s0, .delivered (pushCta s0), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => exact_all_onlyAddsTo_delivered inv (pushCta s0) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(pushCta s0, .bump ⟨.word (relaySigPad rl (nodeOf s0)), .add, 1, .shmem .release⟩),
      .word (relaySigPad rl (nodeOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (relaySigPad rl (nodeOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-- Hop-2 `QuietCompletionEdge` for `metaCta d` (C11 `quiet` + **`SET 1`** → C12 **`EQ 1`** on `fwdSigPad`,
strictly `.ownRank`, zero `CountingEdge`!). -/
private theorem exact_hb_quiet_hop2_meta {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 42 + 34 + (localRankOf s0).val < g.mEmit d) :
    g.deliv (.fwd l s0 d) = true ∧
    HB (sourceExactRepLaunch K reach p w) s.history (p.recvDataCell l s0 d k)
      (g.delivIdx (.fwd l s0 d)) (g.mEmitIdx d (l * 42 + 34 + (localRankOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hrlEq : rankOf (nodeOf d) (localRankOf s0) = rl := rfl
  obtain ⟨hsigLt, hrf⟩ := exact_readsFrom_fwdSig_meta inv l d (localRankOf s0) hwLt
  rw [hrlEq] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.mEmitAt d (l * 42 + 34 + (localRankOf s0).val) hwLt
  have hevW : (exactMetaRepStep p d ((l * 42 + 34 + (localRankOf s0).val) / 42)
      ⟨(l * 42 + 34 + (localRankOf s0).val) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta d, .wait (.word (fwdSigPad d (localRankOf s0))) .eq 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · simp only [hlr, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 42 + 34) / 42 = l := by omega
      have h2 : (l * 42 + 34) % 42 = 34 := by omega
      simp [h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, SourceExactFlags.repaired]
    · simp only [hlr, Fin.val_one]
      have h1 : (l * 42 + 34 + 1) / 42 = l := by omega
      have h2 : (l * 42 + 34 + 1) % 42 = 35 := by omega
      simp [h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, SourceExactFlags.repaired]
  have hqLt : l * 42 + 27 < g.mEmit rl := by omega
  have hs0Eq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
  have hdEq : rankOf (nodeOf rl) (localRankOf d) = d := by simp [rl, relayOf]
  obtain ⟨hd, hdq⟩ := inv.ordFwdQuiet l rl (nodeOf s0) (localRankOf d) hqLt
  rw [hs0Eq, hdEq] at hd hdq
  have hqr : g.mEmitIdx rl (l * 42 + 27) < g.mEmitIdx rl (l * 42 + 28 + (localRankOf d).val) :=
    exact_mEmitIdx_mono inv (by omega) hsigLt
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.fwd l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.mEmitAt rl (l * 42 + 27) hqLt
  obtain ⟨_, hatR⟩ := inv.mEmitAt rl (l * 42 + 28 + (localRankOf d).val) hsigLt
  have hevQ : (exactMetaRepStep p rl ((l * 42 + 27) / 42) ⟨(l * 42 + 27) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.delivered (metaCta rl)) .ge (4 * l + 4) (.shmem .acquire), .noValue⟩ := by
    have h1 : (l * 42 + 27) / 42 = l := by omega
    have h2 : (l * 42 + 27) % 42 = 27 := by omega
    simp [h1, h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, SourceExactFlags.repaired]
  have hevR : (exactMetaRepStep p rl ((l * 42 + 28 + (localRankOf d).val) / 42)
      ⟨(l * 42 + 28 + (localRankOf d).val) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .bump ⟨.word (fwdSigPad d (localRankOf s0)), .set, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [hld, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 42 + 28) / 42 = l := by omega
      have h2 : (l * 42 + 28) % 42 = 28 := by omega
      simp [h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, rl, relayOf, ← hld]
    · simp only [hld, Fin.val_one]
      have h1 : (l * 42 + 28 + 1) / 42 = l := by omega
      have h2 : (l * 42 + 28 + 1) % 42 = 29 := by omega
      simp [h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, rl, relayOf, ← hld]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨metaCta rl, fwdPut l p s0 d, exactTagInitIdx g (.fwd l s0 d), g.mEmitIdx rl (l * 42 + 27),
    g.mEmitIdx rl (l * 42 + 28 + (localRankOf d).val), metaCta rl, metaCta d,
    .wait (.word (fwdSigPad d (localRankOf s0))) .eq 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [fwdPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨metaCta rl, .complete (fwdPut l p s0 d), metaCta rl, .delivered (metaCta rl), 1,
      .shmem .release, .ge, 4 * l + 4, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => exact_all_onlyAddsTo_delivered inv (metaCta rl) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(metaCta rl, .bump ⟨.word (fwdSigPad d (localRankOf s0)), .set, 1, .shmem .release⟩),
      .word (fwdSigPad d (localRankOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (fwdSigPad d (localRankOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-- Hop-2 `QuietCompletionEdge` for `pushCta d` (C11 `quiet` + **`SET 1`** → C12 **`EQ 1`** on `fwdSigPad`,
strictly `.ownRank`, zero `CountingEdge`!). -/
private theorem exact_hb_quiet_hop2_push {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 26 + 20 + (localRankOf s0).val < g.pEmit d) :
    g.deliv (.fwd l s0 d) = true ∧
    HB (sourceExactRepLaunch K reach p w) s.history (p.recvDataCell l s0 d k)
      (g.delivIdx (.fwd l s0 d)) (g.pEmitIdx d (l * 26 + 20 + (localRankOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hrlEq : rankOf (nodeOf d) (localRankOf s0) = rl := rfl
  obtain ⟨hsigLt, hrf⟩ := exact_readsFrom_fwdSig_push inv l d (localRankOf s0) hwLt
  rw [hrlEq] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.pEmitAt d (l * 26 + 20 + (localRankOf s0).val) hwLt
  have hevW : (exactPushRepStep p d ((l * 26 + 20 + (localRankOf s0).val) / 26)
      ⟨(l * 26 + 20 + (localRankOf s0).val) % 26, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta d, .wait (.word (fwdSigPad d (localRankOf s0))) .eq 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · simp only [hlr, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 26 + 20) / 26 = l := by omega
      have h2 : (l * 26 + 20) % 26 = 20 := by omega
      simp [h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, SourceExactFlags.repaired]
    · simp only [hlr, Fin.val_one]
      have h1 : (l * 26 + 20 + 1) / 26 = l := by omega
      have h2 : (l * 26 + 20 + 1) % 26 = 21 := by omega
      simp [h2, exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, SourceExactFlags.repaired]
  have hqLt : l * 42 + 27 < g.mEmit rl := by omega
  have hs0Eq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
  have hdEq : rankOf (nodeOf rl) (localRankOf d) = d := by simp [rl, relayOf]
  obtain ⟨hd, hdq⟩ := inv.ordFwdQuiet l rl (nodeOf s0) (localRankOf d) hqLt
  rw [hs0Eq, hdEq] at hd hdq
  have hqr : g.mEmitIdx rl (l * 42 + 27) < g.mEmitIdx rl (l * 42 + 28 + (localRankOf d).val) :=
    exact_mEmitIdx_mono inv (by omega) hsigLt
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.fwd l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.mEmitAt rl (l * 42 + 27) hqLt
  obtain ⟨_, hatR⟩ := inv.mEmitAt rl (l * 42 + 28 + (localRankOf d).val) hsigLt
  have hevQ : (exactMetaRepStep p rl ((l * 42 + 27) / 42) ⟨(l * 42 + 27) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.delivered (metaCta rl)) .ge (4 * l + 4) (.shmem .acquire), .noValue⟩ := by
    have h1 : (l * 42 + 27) / 42 = l := by omega
    have h2 : (l * 42 + 27) % 42 = 27 := by omega
    simp [h1, h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, SourceExactFlags.repaired]
  have hevR : (exactMetaRepStep p rl ((l * 42 + 28 + (localRankOf d).val) / 42)
      ⟨(l * 42 + 28 + (localRankOf d).val) % 42, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .bump ⟨.word (fwdSigPad d (localRankOf s0)), .set, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [hld, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 42 + 28) / 42 = l := by omega
      have h2 : (l * 42 + 28) % 42 = 28 := by omega
      simp [h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, rl, relayOf, ← hld]
    · simp only [hld, Fin.val_one]
      have h1 : (l * 42 + 28 + 1) / 42 = l := by omega
      have h2 : (l * 42 + 28 + 1) % 42 = 29 := by omega
      simp [h2, exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, rl, relayOf, ← hld]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨metaCta rl, fwdPut l p s0 d, exactTagInitIdx g (.fwd l s0 d), g.mEmitIdx rl (l * 42 + 27),
    g.mEmitIdx rl (l * 42 + 28 + (localRankOf d).val), metaCta rl, pushCta d,
    .wait (.word (fwdSigPad d (localRankOf s0))) .eq 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [fwdPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨metaCta rl, .complete (fwdPut l p s0 d), metaCta rl, .delivered (metaCta rl), 1,
      .shmem .release, .ge, 4 * l + 4, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => exact_all_onlyAddsTo_delivered inv (metaCta rl) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(metaCta rl, .bump ⟨.word (fwdSigPad d (localRankOf s0)), .set, 1, .shmem .release⟩),
      .word (fwdSigPad d (localRankOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (fwdSigPad d (localRankOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-! ## 4. Public C8 Signal Reuse & P8 Metadata Agreement Theorems -/

/-- **C8 Zeroing Mode Discipline (`sourceExactRepLaunch`):**
1. Every C8 zeroing step (`0..4`) emits `.bump ⟨.word (exactSigCellOf r idx), .set, 0, .shmem .release⟩`, and
2. Every access to any active `"signal_pad"` word uses `.shmem` mode (zero plain stores/loads). -/
theorem sourceExact_c8_zeroing_shmem_only (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init) :
    (∀ (r : Fin 4) (l : Nat) (idx : Fin 5),
      (exactMetaRepStep p r l ⟨idx.val, by have := idx.isLt; omega⟩).emit.event =
        .bump ⟨.word (exactSigCellOf r idx), .set, 0, .shmem .release⟩) ∧
    (∀ sched final, Run (sourceExactRepLaunch K reach p w)
        ((sourceExactRepLaunch K reach p w).initial init) sched final →
      ∀ (i : Nat) (x : Occurrence), final.history[i]? = some x → ∀ r idx k m,
        x.access (exactSigCellOf r idx) k m → ∃ o, m = .shmem o) := by
  refine ⟨fun r l idx => ?_, fun sched final run i x hi r idx k m hacc => ?_⟩
  · fin_cases idx <;> rfl
  · obtain ⟨g, inv⟩ := exactInv_run K reach p w hfits hH hinit run
    exact no_plain_access_exactSig inv hi r idx hacc

/-- **C8 Cross-Launch Signal Reuse Ordering (`HB` at `.ownRank` and arbitrary `reach`):**
Every prior access `i < j` to `exactSigCellOf r idx` (`signal_pad[0, 1, 2, 5, 6]`) strictly
happens-before launch `lJ`'s C8 `SET 0` at `j`. -/
theorem sourceExact_c8_prior_access_hb_next_zero (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched final)
    {r : Fin 4} {idx : Fin 5} {i j : Nat} {xi xj : Occurrence} {k : AccessKind} {m : Mode}
    (hlt : i < j)
    (hi : final.history[i]? = some xi)
    (hj : final.history[j]? = some xj)
    (haccI : xi.access (exactSigCellOf r idx) k m)
    (hzeroJ : xj = .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (exactSigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    HB (sourceExactRepLaunch K reach p w) final.history (exactSigCellOf r idx) i j := by
  obtain ⟨g, inv⟩ := exactInv_run K reach p w hfits hH hinit run
  have hjId : ∃ lJ, lJ * 42 + idx.val < g.mEmit r ∧ j = g.mEmitIdx r (lJ * 42 + idx.val) := by
    have haccJ : xj.access (exactSigCellOf r idx) .store (.shmem .release) := by
      rw [hzeroJ]; simp [Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind]
    rcases classify_exactSig_write inv hj r idx haccJ rfl with
      ⟨lJ, hltJ, rfl⟩ | ⟨_, _, _, _, hd', rfl⟩ | ⟨_, _, _, hp', rfl⟩ | ⟨_, l', hm', rfl⟩
    · exact ⟨lJ, hltJ, rfl⟩
    · exfalso; obtain ⟨_, _, _, _, hdel⟩ := inv.delivAt _ hd'; rw [hdel] at hj; cases hj; cases hzeroJ
    · exfalso; obtain ⟨_, hat⟩ := inv.pEmitAt _ _ hp'; rw [hat] at hj; cases hj
      simp only [Occurrence.issued.injEq] at hzeroJ
      exact absurd hzeroJ.1 (Ne.symm (metaCta_ne_pushCta _ _))
    · exfalso; obtain ⟨_, hat⟩ := inv.mEmitAt _ _ hm'; rw [hat] at hj; cases hj
      simp only [Occurrence.issued.injEq] at hzeroJ
      rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hzeroJ <;>
        (have hmod1 : (l' * 42 + 28) % 42 = 28 := by omega
         have hmod2 : (l' * 42 + 29) % 42 = 29 := by omega
         simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep] at hzeroJ)
  obtain ⟨lJ, hltJ, rfl⟩ := hjId
  have hsp : (exactSigCellOf r idx).space = .global r.val := exactSigCellOf_space r idx
  by_cases hwr : k.writes = true
  · rcases classify_exactSig_write inv hi r idx haccI hwr with
      ⟨lI, hltI, rfl⟩ | ⟨rfl, lI, s0, kk, hdI, rfl⟩ | ⟨h1, h3, lI, hpI, rfl⟩ | ⟨h3, lI, hmI, rfl⟩
    · have hstLt : lI * 42 + idx.val < lJ * 42 + idx.val := by
        by_contra hge
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hge) with heq | hgt
        · rw [heq] at hlt; omega
        · have := exact_mEmitIdx_mono inv hgt hltI; omega
      exact exact_hb_po_meta_emits inv _ hstLt hltJ
    · have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (exactSig_zero_lt_write inv r 0 lI).1 rfl s0 kk hdI
        have hle := exact_mEmitIdx_mono inv (show lJ * 42 + 0 < lI * 42 + 6 by omega) hopen.1
        have hopen2 := hopen.2.2
        simp only [Fin.val_zero] at hlt
        omega
      have hmwLt : lI * 42 + 20 < lJ * 42 + 0 := by omega
      have h1 := (exact_hb_metaSig_c3 inv lI r s0 kk (exactSigCellOf r 0) hsp (Nat.lt_trans hmwLt hltJ)).2
      exact Relation.TransGen.trans h1 (exact_hb_po_meta_emits inv _ hmwLt hltJ)
    · let sn : Fin 2 := ⟨idx.val - 1, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (exactSig_zero_lt_write inv r idx lI).2.1 h1 h3 hpI
        have hle := exact_mEmitIdx_mono inv (show lJ * 42 + idx.val < lI * 42 + 6 by have := idx.isLt; omega) hopen.1
        omega
      have hrwLt : lI * 42 + 21 + sn.val < lJ * 42 + idx.val := by have := sn.isLt; omega
      obtain ⟨_, hrf⟩ := exact_readsFrom_relaySig inv lI r sn (Nat.lt_trans hrwLt hltJ)
      obtain ⟨_, hatR⟩ := inv.pEmitAt s0 (lI * 26 + if nodeOf r = 0 then 9 else 15) hpI
      obtain ⟨_, hatW⟩ := inv.mEmitAt r (lI * 42 + 21 + sn.val) (Nat.lt_trans hrwLt hltJ)
      have hevR : (exactPushRepStep p s0 ((lI * 26 + if nodeOf r = 0 then 9 else 15) / 26)
          ⟨(lI * 26 + if nodeOf r = 0 then 9 else 15) % 26, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨pushCta s0, .bump ⟨.word (relaySigPad r sn), .add, 1, .shmem .release⟩, .noValue⟩ := by
        rcases fin2_cases (nodeOf r) with hnr | hnr
        · simp only [hnr, ↓reduceIte]
          have h1' : (lI * 26 + 9) / 26 = lI := by omega
          have h2' : (lI * 26 + 9) % 26 = 9 := by omega
          simp [h2', exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, s0, relayOf, ← hnr]
        · simp only [hnr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
          have h1' : (lI * 26 + 15) / 26 = lI := by omega
          have h2' : (lI * 26 + 15) % 26 = 15 := by omega
          simp [h2', exactPushRepStep, exactPushStep, exactPushStepKind, mkStep, s0, relayOf, ← hnr]
      have hevW : (exactMetaRepStep p r ((lI * 42 + 21 + sn.val) / 42)
          ⟨(lI * 42 + 21 + sn.val) % 42, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta r, .wait (.word (relaySigPad r sn)) .ge 1 (.shmem .acquire), .noValue⟩ := by
        rcases fin2_cases sn with hsn | hsn
        · simp only [hsn, Fin.val_zero, Nat.add_zero]
          have h1' : (lI * 42 + 21) / 42 = lI := by omega
          have h2' : (lI * 42 + 21) % 42 = 21 := by omega
          simp [h1', h2', exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired]
        · simp only [hsn, Fin.val_one]
          have h1' : (lI * 42 + 21 + 1) / 42 = lI := by omega
          have h2' : (lI * 42 + 21 + 1) % 42 = 22 := by omega
          simp [h2', exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, SourceExactFlags.repaired]
      have h1e : HB (sourceExactRepLaunch K reach p w) final.history (exactSigCellOf r idx)
          (g.pEmitIdx s0 (lI * 26 + if nodeOf r = 0 then 9 else 15)) (g.mEmitIdx r (lI * 42 + 21 + sn.val)) := by
        apply SyncEdge.hb_of_readsFrom (c := .word (relaySigPad r sn)) (m := .shmem .release) _
          (by rw [hatR, hevR]; rfl) (by rw [hatW, hevW]; rfl) rfl hrf
        exact ⟨.word (relaySigPad r sn), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hsp⟩⟩
      exact Relation.TransGen.trans h1e (exact_hb_po_meta_emits inv _ hrwLt hltJ)
    · let srcLr : Fin 2 := ⟨idx.val - 3, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (exactSig_zero_lt_write inv r idx lI).2.2 h3 hmI
        have hle := exact_mEmitIdx_mono inv (show lJ * 42 + idx.val < lI * 42 + 6 by have := idx.isLt; omega) hopen.1
        omega
      have hfwLt : lI * 42 + 34 + srcLr.val < lJ * 42 + idx.val := by have := srcLr.isLt; omega
      obtain ⟨_, hrf⟩ := exact_readsFrom_fwdSig_meta inv lI r srcLr (Nat.lt_trans hfwLt hltJ)
      obtain ⟨_, hatR⟩ := inv.mEmitAt rl (lI * 42 + 28 + (localRankOf r).val) (by simpa [Nat.add_assoc] using hmI)
      obtain ⟨_, hatW⟩ := inv.mEmitAt r (lI * 42 + 34 + srcLr.val) (Nat.lt_trans hfwLt hltJ)
      have hevR : (exactMetaRepStep p rl ((lI * 42 + 28 + (localRankOf r).val) / 42)
          ⟨(lI * 42 + 28 + (localRankOf r).val) % 42, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta rl, .bump ⟨.word (fwdSigPad r srcLr), .set, 1, .shmem .release⟩, .noValue⟩ := by
        rcases fin2_cases (localRankOf r) with hlr | hlr
        · simp only [hlr, Fin.val_zero, Nat.add_zero]
          have h1' : (lI * 42 + 28) / 42 = lI := by omega
          have h2' : (lI * 42 + 28) % 42 = 28 := by omega
          simp [h2', exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, rl, ← hlr]
        · simp only [hlr, Fin.val_one]
          have h1' : (lI * 42 + 28 + 1) / 42 = lI := by omega
          have h2' : (lI * 42 + 28 + 1) % 42 = 29 := by omega
          simp [h2', exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, rl, ← hlr]
      have hevW : (exactMetaRepStep p r ((lI * 42 + 34 + srcLr.val) / 42)
          ⟨(lI * 42 + 34 + srcLr.val) % 42, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta r, .wait (.word (fwdSigPad r srcLr)) .eq 1 (.shmem .acquire), .noValue⟩ := by
        rcases fin2_cases srcLr with hlr | hlr
        · simp only [hlr, Fin.val_zero, Nat.add_zero]
          have h1' : (lI * 42 + 34) / 42 = lI := by omega
          have h2' : (lI * 42 + 34) % 42 = 34 := by omega
          simp [h2', exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, SourceExactFlags.repaired]
        · simp only [hlr, Fin.val_one]
          have h1' : (lI * 42 + 34 + 1) / 42 = lI := by omega
          have h2' : (lI * 42 + 34 + 1) % 42 = 35 := by omega
          simp [h2', exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, SourceExactFlags.repaired]
      have h1e : HB (sourceExactRepLaunch K reach p w) final.history (exactSigCellOf r idx)
          (g.mEmitIdx rl (lI * 42 + 28 + (localRankOf r).val)) (g.mEmitIdx r (lI * 42 + 34 + srcLr.val)) := by
        apply SyncEdge.hb_of_readsFrom (c := .word (fwdSigPad r srcLr)) (m := .shmem .release) _
          (by rw [hatR, hevR]; rfl) (by rw [hatW, hevW]; rfl) rfl hrf
        exact ⟨.word (fwdSigPad r srcLr), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hsp⟩⟩
      simpa [Nat.add_assoc] using Relation.TransGen.trans h1e (exact_hb_po_meta_emits inv _ hfwLt hltJ)
  · rcases inv.histExhaust i xi hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
    · exfalso; obtain ⟨o, ho⟩ := no_plain_access_exactSig inv hi r idx haccI
      obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
      rcases exact_occ_access_segment haccI with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
    · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
      have hrEq : r' = r := by
        simp only [Occurrence.access] at haccI
        unfold exactMetaRepStep exactMetaStep at haccI
        generalize exactMetaStepKind ⟨k' % 42, Nat.mod_lt _ (by decide)⟩ = kind at haccI
        cases kind <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at haccI <;> (try split_ifs at haccI) <;>
          simp [mkStep, Event.accesses, Bump.accesses, SignalOp.kind, peBar, gridBar, exactSplitPut, exactOffsetPut, fwdPut] at haccI
        all_goals
          first
          | (rcases haccI with ⟨rfl, _, _⟩; exact absurd rfl hwr)
          | (rcases haccI with ⟨_, hcell, _⟩
             have hsp' := congrArg Addr.space hcell
             simp [exactSigCellOf_space, metaSigPad, relaySigPad, fwdSigPad] at hsp'
             exact Fin.ext hsp'.symm)
      subst hrEq
      have hstLt : k' < lJ * 42 + idx.val := by
        by_contra hge
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hge) with heq | hgt
        · rw [heq] at hlt; omega
        · have := exact_mEmitIdx_mono inv hgt hk'; omega
      exact exact_hb_po_meta_emits inv _ hstLt hltJ
    · exfalso; obtain ⟨o, ho⟩ := no_plain_access_exactSig inv hi r idx haccI
      obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
      rcases exact_occ_access_segment haccI with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
    · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
      have hval := exactPushStepKind_val ⟨k' % 26, Nat.mod_lt _ (by decide)⟩
      simp only [Occurrence.access] at haccI
      unfold exactPushRepStep exactPushStep at haccI
      have hPushInfo : r' = r ∧ 20 ≤ k' % 26 ∧ k' % 26 < 23 := by
        cases hkind : exactPushStepKind ⟨k' % 26, Nat.mod_lt _ (by decide)⟩ <;>
          rw [hkind] at haccI <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at haccI <;>
          simp [mkStep, Event.accesses, Bump.accesses, SignalOp.kind, gridBar, dataPut] at haccI
        · rcases haccI with ⟨rfl, _, _⟩; exact absurd rfl hwr
        · rename_i srcLr
          rcases haccI with ⟨_, hcell, _⟩
          have hsp' := congrArg Addr.space hcell
          simp [exactSigCellOf_space, fwdSigPad] at hsp'
          have hm := hval.2.1 srcLr hkind; dsimp only at hm; have := srcLr.isLt
          exact ⟨Fin.ext hsp'.symm, by omega, by omega⟩
        · rcases haccI with ⟨_, hcell, _⟩
          have hsp' := congrArg Addr.space hcell
          simp [exactSigCellOf_space, metaSigPad] at hsp'
          have hm := hval.2.2 hkind; dsimp only at hm
          exact ⟨Fin.ext hsp'.symm, by omega, by omega⟩
      obtain ⟨rfl, h20, h23⟩ := hPushInfo
      have hlLt : k' / 26 < lJ := by
        by_contra hge
        have hm31 := (inv.ordGr2P (k' / 26) r' (by omega)).1
        have h3118 := (inv.ordGr2P (k' / 26) r' (by omega)).2
        have h18k' := exact_pEmitIdx_mono inv (show (k' / 26) * 26 + 18 < k' by omega) hk'
        have hj31 := exact_mEmitIdx_mono inv (show lJ * 42 + idx.val < (k' / 26) * 42 + 31 by have := idx.isLt; omega) hm31
        omega
      have h39Lt : (k' / 26) * 42 + 39 < lJ * 42 + idx.val := by omega
      have hgr3 := exact_hb_gridBar_p2m inv (exactSigCellOf r' idx) r' (k' / 26) 2 (Nat.lt_trans h39Lt hltJ)
      have h24Eq : exactGridPushStep (3 * (k' / 26) + (2 : Fin 3).val) = (k' / 26) * 26 + 24 := by
        unfold exactGridPushStep; simp [show (3 * (k' / 26) + 2) / 3 = k' / 26 by omega, show (3 * (k' / 26) + 2) % 3 = 2 by omega]
      rw [h24Eq] at hgr3
      have hp24 : (k' / 26) * 26 + 24 < g.pEmit r' := (inv.ordGr3M (k' / 26) r' (Nat.lt_trans h39Lt hltJ)).1
      have hpo1 := exact_hb_po_push_emits inv (exactSigCellOf r' idx) (show k' < (k' / 26) * 26 + 24 by omega) hp24
      have hpo2 := exact_hb_po_meta_emits inv (exactSigCellOf r' idx) h39Lt hltJ
      exact Relation.TransGen.trans (Relation.TransGen.trans hpo1 hgr3) hpo2
    · exfalso; obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
      simp only [Occurrence.access] at haccI
      cases tag with
      | split _ _ _ =>
        simp only [exactTxTransfer, exactSplitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
          List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
          List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨rfl, _, _⟩
        · exact False.elim (addr_ne_exactSig h.symm (by simp [exactRecvSplitsCell]))
        · exact False.elim (addr_ne_exactSig h.symm (by simp [inSplitsCell]))
        · simp [AccessKind.writes, SignalOp.kind] at hwr
      | offset _ _ _ =>
        simp only [exactTxTransfer, exactOffsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
          List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
          List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨rfl, _, _⟩
        · exact False.elim (addr_ne_exactSig h.symm (by simp [exactRecvOffsetsCell]))
        · exact False.elim (addr_ne_exactSig h.symm (by simp [perNodeOffCell]))
        · simp [AccessKind.writes, SignalOp.kind] at hwr
      | data _ _ _ =>
        simp only [exactTxTransfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
          Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
        · exact False.elim (addr_ne_exactSig h (by simp [Params.relayDataCell, relayCell]))
        · exact False.elim (addr_ne_exactSig h (by simp [Params.sendDataCell, inputCell]))
      | fwd _ _ _ =>
        simp only [exactTxTransfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
          Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
        · exact False.elim (addr_ne_exactSig h (by simp [Params.recvDataCell, recvCell]))
        · exact False.elim (addr_ne_exactSig h (by simp [Params.relayDataCell, relayCell]))

/-- **C8 Same-Launch Opening-Barrier History Order:** every peer signal write to `exactSigCellOf r idx`
is preceded in history by `metaCta r`'s C8 `SET 0`. -/
theorem sourceExact_c8_zero_before_peer_write (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched final)
    {r : Fin 4} {idx : Fin 5} {j : Nat} {xj : Occurrence} {k : AccessKind} {m : Mode}
    (hj : final.history[j]? = some xj)
    (haccJ : xj.access (exactSigCellOf r idx) k m) (hwr : k.writes = true)
    (hnotZero : xj ≠ .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (exactSigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    ∃ i < j, final.history[i]? = some (.issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (exactSigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) := by
  obtain ⟨g, inv⟩ := exactInv_run K reach p w hfits hH hinit run
  have hzeroAt : ∀ l, l * 42 + 6 < g.mEmit r →
      final.history[g.mEmitIdx r (l * 42 + idx.val)]? = some (.issued (metaCta r)
        ⟨metaCta r, .bump ⟨.word (exactSigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) := by
    intro l h6
    obtain ⟨_, hat⟩ := inv.mEmitAt r (l * 42 + idx.val) (by have := idx.isLt; omega)
    have hmod : (l * 42 + idx.val) % 42 = idx.val := by have := idx.isLt; omega
    rw [hat]; fin_cases idx <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, hmod]
  rcases classify_exactSig_write inv hj r idx haccJ hwr with
    ⟨l, hlt, rfl⟩ | ⟨rfl, l, s0, kk, hd, rfl⟩ | ⟨h1, h3, l, hp, rfl⟩ | ⟨h3, l, hm, rfl⟩
  · exfalso; apply hnotZero
    obtain ⟨_, hat⟩ := inv.mEmitAt r (l * 42 + idx.val) hlt
    rw [hat] at hj; cases hj
    have hmod : (l * 42 + idx.val) % 42 = idx.val := by have := idx.isLt; omega
    fin_cases idx <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep, hmod]
  · obtain ⟨h6, hlt1, hlt2⟩ := (exactSig_zero_lt_write inv r 0 l).1 rfl s0 kk hd
    exact ⟨g.mEmitIdx r (l * 42 + 0), Nat.lt_trans hlt1 hlt2, hzeroAt l h6⟩
  · obtain ⟨h6, hlt1, hlt2⟩ := (exactSig_zero_lt_write inv r idx l).2.1 h1 h3 hp
    exact ⟨g.mEmitIdx r (l * 42 + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h6⟩
  · obtain ⟨h6, hlt1, hlt2⟩ := (exactSig_zero_lt_write inv r idx l).2.2 h3 hm
    exact ⟨g.mEmitIdx r (l * 42 + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h6⟩

/-- **P8 Metadata Agreement at Completion (`sourceExactRepLaunch`, unified `"recv_splits_offsets"`):** -/
theorem sourceExact_p8_complete (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    ExactCountsAgree (K - 1) p final.mem ∧ ExactOffsetsAgree (K - 1) p final.mem := by
  obtain ⟨g, inv⟩ := exactInv_run K reach p w hfits hH hinit run
  have hmDone : ∀ d : Fin 4, g.mSeg d = K * 42 + 1 ∧ g.mEmit d = K * 42 := fun d => by
    rcases inv.pcMeta d with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hseg, _⟩
    · rw [hcomp.1 (metaCta d)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta d)] at hpc; cases hpc
    · exact ⟨hseg, he⟩
  refine ⟨fun d s0 => ?_, fun d s0 => ?_⟩
  · have hd : g.deliv (.split (K - 1) s0 d) = true :=
      (inv.ordC3MetaWait (K - 1) d s0 0 (by have := (hmDone d).2; omega)).1
    have h21 : 21 < g.mSeg d := by have := (hmDone d).1; omega
    exact ⟨inv.memRecvSplits (K - 1) d s0 hd, inv.memOutSplits d s0 h21⟩
  · have hd : g.deliv (.offset (K - 1) s0 d) = true :=
      (inv.ordC3MetaWait (K - 1) d s0 1 (by have := (hmDone d).2; omega)).1
    have h21 : 21 < g.mSeg d := by have := (hmDone d).1; omega
    exact ⟨inv.memRecvOffsets (K - 1) d s0 hd, inv.memOutOff d s0 h21⟩

/-! ## 5. All-Schedules `DRF` (`sourceExact_drf`, arbitrary `reach` including `.ownRank`) -/

private inductive ExactPlainWriteKind (p : Params) (g : ExactGhost) (i : Nat) (q : Addr) : Prop
  | buildMeta (l : Nat) (r d : Fin 4) (hm : l * 42 + 8 < g.mSeg r) (hi : i = g.mSegIdx r (l * 42 + 8))
      (hq : q = perNodeOffCell r d ∨ q = inOffCell r d)
  | computeOut (l : Nat) (d s0 : Fin 4) (hm : l * 42 + 21 < g.mSeg d) (hi : i = g.mSegIdx d (l * 42 + 21))
      (hq : q = outSplitsCell d s0 ∨ q = outOffCell d s0)
  | localCopy0 (l : Nat) (d s0 : Fin 4) (kk : Nat) (hlr : localRankOf s0 = 0) (hkk : kk < p.count s0 d * p.H)
      (hm : l * 42 + 37 < g.mSeg d) (hi : i = g.mSegIdx d (l * 42 + 37)) (hq : q = p.outputDataCell s0 d kk)
  | localCopy1 (l : Nat) (d s0 : Fin 4) (kk : Nat) (hlr : localRankOf s0 = 1) (hkk : kk < p.count s0 d * p.H)
      (hp : l * 26 + 23 < g.pSeg d) (hi : i = g.pSegIdx d (l * 26 + 23)) (hq : q = p.outputDataCell s0 d kk)
  | splitDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.split l s0 d) = true)
      (hi : i = g.delivIdx (.split l s0 d)) (hq : q = exactRecvSplitsCell l d s0)
  | offsetDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.offset l s0 d) = true)
      (hi : i = g.delivIdx (.offset l s0 d)) (hq : q = exactRecvOffsetsCell l d s0)
  | dataDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data l s0 d) = true) (hi : i = g.delivIdx (.data l s0 d)) (hq : q = p.relayDataCell l s0 d kk)
  | fwdDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.fwd l s0 d) = true) (hi : i = g.delivIdx (.fwd l s0 d)) (hq : q = p.recvDataCell l s0 d kk)

private inductive ExactPlainAccessKind (p : Params) (g : ExactGhost) (i : Nat) (q : Addr) : Prop
  | buildMeta (l : Nat) (r : Fin 4) (hm : l * 42 + 8 < g.mSeg r) (hi : i = g.mSegIdx r (l * 42 + 8))
      (hq : (∃ d, q = inSplitsCell r d) ∨ (∃ d, q = perNodeOffCell r d) ∨ (∃ d, q = inOffCell r d))
  | computeOut (l : Nat) (d : Fin 4) (hm : l * 42 + 21 < g.mSeg d) (hi : i = g.mSegIdx d (l * 42 + 21))
      (hq : (∃ s0, q = exactRecvSplitsCell l d s0) ∨ (∃ s0, q = exactRecvOffsetsCell l d s0) ∨
            (∃ s0, q = outSplitsCell d s0) ∨ (∃ s0, q = outOffCell d s0))
  | localCopy0 (l : Nat) (d : Fin 4) (hm : l * 42 + 37 < g.mSeg d) (hi : i = g.mSegIdx d (l * 42 + 37))
      (hq : (∃ sn : Fin 2, q = outSplitsCell d (rankOf sn 0)) ∨
            (∃ sn : Fin 2, q = outOffCell d (rankOf sn 0)) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 0) d * p.H ∧ q = p.recvDataCell l (rankOf sn 0) d kk) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 0) d * p.H ∧ q = p.outputDataCell (rankOf sn 0) d kk))
  | readMetaPush (l : Nat) (r d : Fin 4) (stOff : Nat) (hst : 4 ≤ stOff ∧ stOff ≤ 11)
      (hp : l * 26 + stOff < g.pSeg r) (hi : i = g.pSegIdx r (l * 26 + stOff))
      (hq : q = inSplitsCell r d ∨ q = inOffCell r d ∨ q = perNodeOffCell r d)
  | localCopy1 (l : Nat) (d : Fin 4) (hp : l * 26 + 23 < g.pSeg d) (hi : i = g.pSegIdx d (l * 26 + 23))
      (hq : (∃ sn : Fin 2, q = outSplitsCell d (rankOf sn 1)) ∨
            (∃ sn : Fin 2, q = outOffCell d (rankOf sn 1)) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 1) d * p.H ∧ q = p.recvDataCell l (rankOf sn 1) d kk) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 1) d * p.H ∧ q = p.outputDataCell (rankOf sn 1) d kk))
  | splitDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.split l s0 d) = true)
      (hi : i = g.delivIdx (.split l s0 d)) (hq : q = inSplitsCell s0 d ∨ q = exactRecvSplitsCell l d s0)
  | offsetDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.offset l s0 d) = true)
      (hi : i = g.delivIdx (.offset l s0 d)) (hq : q = perNodeOffCell s0 d ∨ q = exactRecvOffsetsCell l d s0)
  | dataDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data l s0 d) = true) (hi : i = g.delivIdx (.data l s0 d))
      (hq : q = p.sendDataCell s0 d kk ∨ q = p.relayDataCell l s0 d kk)
  | fwdDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.fwd l s0 d) = true) (hi : i = g.delivIdx (.fwd l s0 d))
      (hq : q = p.relayDataCell l s0 d kk ∨ q = p.recvDataCell l s0 d kk)

private theorem classify_exact_plain_write {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : s.history[i]? = some x) (hacc : x.access q k m) (hwr : k.writes = true) :
    ExactPlainWriteKind p g i q ∨ (∃ r idx, q = exactSigCellOf r idx) := by
  rcases inv.histExhaust i x hi with ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := exact_occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [exactMetaStep_seg_eq] at hseg
      split_ifs at hseg with h8 h21 h37
      · dsimp only at h8
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 42; have hkEq : l * 42 + 8 = k' := by dsimp only [l]; omega
          simp only [buildMetaSeg, buildMetaWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨d, rfl | rfl⟩
          · exact Or.inl (.buildMeta l r d (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inl rfl))
          · exact Or.inl (.buildMeta l r d (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inr rfl))
      · dsimp only at h21
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 42; have hkEq : l * 42 + 21 = k' := by dsimp only [l]; omega
          simp only [exactComputeOutMetaSeg, computeOutMetaWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨s0, rfl | rfl⟩
          · exact Or.inl (.computeOut l r s0 (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inl rfl))
          · exact Or.inl (.computeOut l r s0 (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inr rfl))
      · dsimp only at h37
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 42; have hkEq : l * 42 + 37 = k' := by dsimp only [l]; omega
          simp only [localCopySeg, localCopyWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨sn, kk, hkk, rfl⟩
          exact Or.inl (.localCopy0 l r (rankOf sn 0) kk (by simp) hkk (by rw [hkEq]; exact hk') (by rw [hkEq]) rfl)
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.mEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold exactMetaRepStep exactMetaStep at hacc
    generalize exactMetaStepKind ⟨k' % 42, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, gridBar, exactSplitPut, exactOffsetPut, fwdPut] at hacc
    · rcases hacc with ⟨_, rfl, _⟩; exact Or.inr ⟨r, _, rfl⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨_, rfl, _⟩
      exact Or.inr ⟨_, ⟨3 + (localRankOf r).val, by omega⟩, (exactSigCellOf_fwd _ _).symm⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := exact_occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [exactPushStep_seg_eq] at hseg
      split_ifs at hseg with h4 h5 h10 h11 h23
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
      · dsimp only at h23
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 26; have hkEq : l * 26 + 23 = k' := by dsimp only [l]; omega
          simp only [localCopySeg, localCopyWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨sn, kk, hkk, rfl⟩
          exact Or.inl (.localCopy1 l r (rankOf sn 1) kk (by simp) hkk (by rw [hkEq]; exact hk') (by rw [hkEq]) rfl)
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.pEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold exactPushRepStep exactPushStep at hacc
    generalize exactPushStepKind ⟨k' % 26, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    · rcases hacc with ⟨_, rfl, _⟩
      exact Or.inr ⟨_, ⟨1 + (nodeOf r).val, by omega⟩, (exactSigCellOf_relay _ _).symm⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [exactTxTransfer, exactSplitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨_, rfl, _⟩
      · exact Or.inl (.splitDeliv l s0 d hd rfl rfl)
      · simp [AccessKind.writes] at hwr
      · exact Or.inr ⟨d, 0, rfl⟩
    | offset l s0 d =>
      simp only [exactTxTransfer, exactOffsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨_, rfl, _⟩
      · exact Or.inl (.offsetDeliv l s0 d hd rfl rfl)
      · simp [AccessKind.writes] at hwr
      · exact Or.inr ⟨d, 0, rfl⟩
    | data l s0 d =>
      simp only [exactTxTransfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, _, rfl, _, _⟩
      · exact Or.inl (.dataDeliv l s0 d kk hkk hd rfl rfl)
      · simp [AccessKind.writes] at hwr
    | fwd l s0 d =>
      simp only [exactTxTransfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, _, rfl, _, _⟩
      · exact Or.inl (.fwdDeliv l s0 d kk hkk hd rfl rfl)
      · simp [AccessKind.writes] at hwr

private theorem classify_exact_access_nonSig {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : s.history[i]? = some x) (hacc : x.access q k m)
    (hns : q.region ≠ ("signal_pad" : RegionName)) :
    ExactPlainAccessKind p g i q := by
  rcases inv.histExhaust i x hi with ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := exact_occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [exactMetaStep_seg_eq] at hseg
      split_ifs at hseg with h8 h21 h37
      · dsimp only at h8
        let l := k' / 42; have hkEq : l * 42 + 8 = k' := by dsimp only [l]; omega
        refine .buildMeta l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨d, rfl⟩⟩ | ⟨_, _, ⟨d, rfl | rfl⟩⟩
        · exact Or.inl ⟨d, rfl⟩
        · exact Or.inr (Or.inl ⟨d, rfl⟩)
        · exact Or.inr (Or.inr ⟨d, rfl⟩)
      · dsimp only at h21
        let l := k' / 42; have hkEq : l * 42 + 21 = k' := by dsimp only [l]; omega
        refine .computeOut l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [exactComputeOutMetaSeg, exactComputeOutMetaReads, computeOutMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨s0, rfl | rfl⟩⟩ | ⟨_, _, ⟨s0, rfl | rfl⟩⟩
        · exact Or.inl ⟨s0, rfl⟩
        · exact Or.inr (Or.inl ⟨s0, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨s0, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨s0, rfl⟩))
      · dsimp only at h37
        let l := k' / 42; have hkEq : l * 42 + 37 = k' := by dsimp only [l]; omega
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
    unfold exactMetaRepStep exactMetaStep at hacc
    generalize exactMetaStepKind ⟨k' % 42, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, gridBar, exactSplitPut, exactOffsetPut, fwdPut] at hacc
    all_goals rcases hacc with ⟨_, rfl, _⟩
    all_goals simp [exactSigCellOf_region, metaSigPad, relaySigPad, fwdSigPad] at hns
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := exact_occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [exactPushStep_seg_eq] at hseg
      split_ifs at hseg with h4 h5 h10 h11 h23
      · dsimp only at h4; let l := k' / 26; have hkEq : l * 26 + 4 = k' := by dsimp only [l]; omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 0 0) 4 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h5; let l := k' / 26; have hkEq : l * 26 + 5 = k' := by dsimp only [l]; omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 0 1) 5 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h10; let l := k' / 26; have hkEq : l * 26 + 10 = k' := by dsimp only [l]; omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 1 0) 10 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h11; let l := k' / 26; have hkEq : l * 26 + 11 = k' := by dsimp only [l]; omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 1 1) 11 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h23; let l := k' / 26; have hkEq : l * 26 + 23 = k' := by dsimp only [l]; omega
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
    unfold exactPushRepStep exactPushStep at hacc
    generalize exactPushStepKind ⟨k' % 26, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [SourceExactFlags.repaired, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    all_goals rcases hacc with ⟨_, rfl, _⟩; simp [metaSigPad, relaySigPad, fwdSigPad] at hns
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [exactTxTransfer, exactSplitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact .splitDeliv l s0 d hd rfl (Or.inr rfl)
      · exact .splitDeliv l s0 d hd rfl (Or.inl rfl)
      · exfalso; simp [metaSigPad] at hns
    | offset l s0 d =>
      simp only [exactTxTransfer, exactOffsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact .offsetDeliv l s0 d hd rfl (Or.inr rfl)
      · exact .offsetDeliv l s0 d hd rfl (Or.inl rfl)
      · exfalso; simp [metaSigPad] at hns
    | data l s0 d =>
      simp only [exactTxTransfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩
      · exact .dataDeliv l s0 d kk hkk hd rfl (Or.inr rfl)
      · exact .dataDeliv l s0 d kk hkk hd rfl (Or.inl rfl)
    | fwd l s0 d =>
      simp only [exactTxTransfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩
      · exact .fwdDeliv l s0 d kk hkk hd rfl (Or.inr rfl)
      · exact .fwdDeliv l s0 d kk hkk hd rfl (Or.inl rfl)

private theorem exact_addr_region_ne {q₁ q₂ : Addr} (h : q₁ = q₂) (hne : q₁.region ≠ q₂.region) : False :=
  hne (congrArg Addr.region h)

private theorem ordered_exact_plain_write_access {K reach p w init g s}
    (hfits : p.FitsRelay) (inv : ExactInv K reach p w init g s)
    {i j : Nat} {x y : Occurrence} {q : Addr} {k₁ k₂ : AccessKind} {m₁ m₂ : Mode}
    (hne : i ≠ j) (hi : s.history[i]? = some x) (hj : s.history[j]? = some y)
    (hacc1 : x.access q k₁ m₁) (hacc2 : y.access q k₂ m₂)
    (hwr1 : ExactPlainWriteKind p g i q) :
    HB (sourceExactRepLaunch K reach p w) s.history q i j ∨
    HB (sourceExactRepLaunch K reach p w) s.history q j i := by
  have hb_mseg : ∀ {r a b}, a < b → b < g.mSeg r →
      HB (sourceExactRepLaunch K reach p w) s.history q (g.mSegIdx r a) (g.mSegIdx r b) := by
    intro r a b hab hb
    have hlt := exact_mEmitIdx_lt_mSegIdx inv hab hb
    have h1 := exact_mSegIdx_lt_mEmitIdx (r := r) inv (Nat.le_refl a) (by have := (inv.mBounds r).2.1; omega)
    obtain ⟨_, _, _, ha, _⟩ := inv.mSegAt r a (by omega)
    obtain ⟨_, _, _, hb', _⟩ := inv.mSegAt r b hb
    exact exact_hb_po ha hb' (Nat.lt_trans h1 hlt) rfl rfl
  have hb_pseg : ∀ {r a b}, a < b → b < g.pSeg r →
      HB (sourceExactRepLaunch K reach p w) s.history q (g.pSegIdx r a) (g.pSegIdx r b) := by
    intro r a b hab hb
    have hlt := exact_pEmitIdx_lt_pSegIdx inv hab hb
    have h1 := exact_pSegIdx_lt_pEmitIdx (r := r) inv (Nat.le_refl a) (by have := (inv.pBounds r).2.1; omega)
    obtain ⟨_, _, _, ha, _⟩ := inv.pSegAt r a (by omega)
    obtain ⟨_, _, _, hb', _⟩ := inv.pSegAt r b hb
    exact exact_hb_po ha hb' (Nat.lt_trans h1 hlt) rfl rfl
  have hgm0 : ∀ l', exactGridMetaStep (3 * l' + (0 : Fin 3).val) = l' * 42 + 9 := fun l' => by
    unfold exactGridMetaStep; simp
  have hgm1 : ∀ l', exactGridMetaStep (3 * l' + (1 : Fin 3).val) = l' * 42 + 31 := fun l' => by
    unfold exactGridMetaStep; simp [show (3 * l' + 1) / 3 = l' by omega, show (3 * l' + 1) % 3 = 1 by omega]
  have hgp2 : ∀ l', exactGridPushStep (3 * l' + (2 : Fin 3).val) = l' * 26 + 24 := fun l' => by
    unfold exactGridPushStep; simp [show (3 * l' + 2) / 3 = l' by omega, show (3 * l' + 2) % 3 = 2 by omega]
  have hb_buildMeta_readPush : ∀ (l l' : Nat) (r : Fin 4) (stOff : Nat),
      4 ≤ stOff → stOff ≤ 11 → l * 42 + 8 < g.mSeg r → l' * 26 + stOff < g.pSeg r →
      HB (sourceExactRepLaunch K reach p w) s.history q (g.mSegIdx r (l * 42 + 8)) (g.pSegIdx r (l' * 26 + stOff)) ∨
      HB (sourceExactRepLaunch K reach p w) s.history q (g.pSegIdx r (l' * 26 + stOff)) (g.mSegIdx r (l * 42 + 8)) := by
    intro l l' r stOff hst1 hst2 hm8 hp'
    by_cases hle : l ≤ l'
    · have hw2 : l' * 26 + 2 < g.pEmit r := by have := (inv.pBounds r).2.1; omega
      have hgr1 := exact_hb_gridBar_m2p inv q r l' 0 hw2
      rw [hgm0 l'] at hgr1
      have hpo1 := exact_hb_po_meta_seg_emit inv q (show l * 42 + 8 ≤ l' * 42 + 9 by omega) (inv.ordGr1P l' r hw2).1
      have hpo2 := exact_hb_po_push_emit_seg inv q (show l' * 26 + 2 < l' * 26 + stOff by omega) hp'
      exact Or.inl (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr1 hpo2))
    · have hw39 : l' * 42 + 39 < g.mEmit r := by have := (inv.mBounds r).2.1; omega
      have hgr3 := exact_hb_gridBar_p2m inv q r l' 2 hw39
      rw [hgp2 l'] at hgr3
      have hpo1 := exact_hb_po_push_seg_emit inv q (show l' * 26 + stOff ≤ l' * 26 + 24 by omega) (inv.ordGr3M l' r hw39).1
      have hpo2 := exact_hb_po_meta_emit_seg inv q (show l' * 42 + 39 < l * 42 + 8 by omega) hm8
      exact Or.inr (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr3 hpo2))
  cases hwr1 with
  | buildMeta l r d hm8 hiEq hq =>
    subst hiEq
    rcases hq with rfl | rfl
    · cases classify_exact_access_nonSig inv hj hacc2 (by simp [perNodeOffCell]) with
      | buildMeta l' r' hm' heq hq' =>
        subst heq
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
        · exact False.elim (exact_addr_region_ne h (by simp [perNodeOffCell, inSplitsCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
          · exact Or.inl (hb_mseg (by omega) hm')
          · exact absurd rfl hne
          · exact Or.inr (hb_mseg (by omega) hm8)
        · exact False.elim (exact_addr_region_ne h (by simp [perNodeOffCell, inOffCell]))
      | readMetaPush l' r' d' stOff hst hp' heq hq' =>
        subst heq
        rcases hq' with h | h | h
        · exact False.elim (exact_addr_region_ne h (by simp [perNodeOffCell, inSplitsCell]))
        · exact False.elim (exact_addr_region_ne h (by simp [perNodeOffCell, inOffCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          exact hb_buildMeta_readPush l l' r' stOff hst.1 hst.2 hm8 hp'
      | offsetDeliv l' s0 d' hd' heq hq' =>
        subst heq
        rcases hq' with h | h
        · have hs : s0 = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hs
          have hdd : d' = d := Fin.ext (by have := congrArg Addr.offset h; simp [perNodeOffCell] at this; exact this.symm); subst hdd
          by_cases hle : l ≤ l'
          · obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.offset l' s0 d') hd'
            simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq] at hti
            have hpo := exact_hb_po_meta_seg_emit inv (perNodeOffCell s0 d') (show l * 42 + 8 ≤ l' * 42 + 13 + 2 * d'.val by omega) hti
            have hdel := exact_hb_init_deliv inv (perNodeOffCell s0 d') hd'
            simp only [exactTagInitIdx, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte] at hdel
            exact Or.inl (Relation.TransGen.trans hpo hdel)
          · have h41 : l' * 42 + 41 < g.mEmit s0 := by have := (inv.mBounds s0).2.1; omega
            have hbar := (exact_hb_peBar_completion_offset inv l' s0 d' h41).2
            have hpo := exact_hb_po_meta_emit_seg inv (perNodeOffCell s0 d') (show l' * 42 + 41 < l * 42 + 8 by omega) hm8
            exact Or.inr (Relation.TransGen.trans hbar hpo)
        · exact False.elim (exact_addr_region_ne h (by simp [perNodeOffCell, exactRecvOffsetsCell]))
      | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [perNodeOffCell, exactRecvSplitsCell, exactRecvOffsetsCell, outSplitsCell, outOffCell])
      | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [perNodeOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [perNodeOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [perNodeOffCell, inSplitsCell, exactRecvSplitsCell])
      | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [perNodeOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
      | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [perNodeOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
    · cases classify_exact_access_nonSig inv hj hacc2 (by simp [inOffCell]) with
      | buildMeta l' r' hm' heq hq' =>
        subst heq
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
        · exact False.elim (exact_addr_region_ne h (by simp [inOffCell, inSplitsCell]))
        · exact False.elim (exact_addr_region_ne h (by simp [inOffCell, perNodeOffCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
          · exact Or.inl (hb_mseg (by omega) hm')
          · exact absurd rfl hne
          · exact Or.inr (hb_mseg (by omega) hm8)
      | readMetaPush l' r' d' stOff hst hp' heq hq' =>
        subst heq
        rcases hq' with h | h | h
        · exact False.elim (exact_addr_region_ne h (by simp [inOffCell, inSplitsCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          exact hb_buildMeta_readPush l l' r' stOff hst.1 hst.2 hm8 hp'
        · exact False.elim (exact_addr_region_ne h (by simp [inOffCell, perNodeOffCell]))
      | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [inOffCell, exactRecvSplitsCell, exactRecvOffsetsCell, outSplitsCell, outOffCell])
      | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [inOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [inOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [inOffCell, inSplitsCell, exactRecvSplitsCell])
      | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [inOffCell, perNodeOffCell, exactRecvOffsetsCell])
      | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [inOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
      | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [inOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | computeOut l d s0 hm21 hiEq hq =>
    subst hiEq
    have hns : q.region ≠ ("signal_pad" : RegionName) := by rcases hq with rfl | rfl <;> simp [outSplitsCell, outOffCell]
    cases classify_exact_access_nonSig inv hj hacc2 hns with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rcases hq with rfl | rfl <;>
          exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
      subst hd
      rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
      · exact Or.inl (hb_mseg (by omega) hm')
      · exact absurd rfl hne
      · exact Or.inr (hb_mseg (by omega) hm21)
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> rcases hq with rfl | rfl <;>
          exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
      subst hd
      by_cases hle : l ≤ l'
      · exact Or.inl (hb_mseg (by omega) hm')
      · exact Or.inr (hb_mseg (by omega) hm21)
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> rcases hq with rfl | rfl <;>
          exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
      subst hd
      by_cases hle : l ≤ l'
      · have hw18 : l' * 26 + 18 < g.pEmit d' := by have := (inv.pBounds d').2.1; omega
        have hgr2 := exact_hb_gridBar_m2p inv q d' l' 1 hw18
        rw [hgm1 l'] at hgr2
        have hpo1 := exact_hb_po_meta_seg_emit inv q (show l * 42 + 21 ≤ l' * 42 + 31 by omega) (inv.ordGr2P l' d' hw18).1
        have hpo2 := exact_hb_po_push_emit_seg inv q (show l' * 26 + 18 < l' * 26 + 23 by omega) hp'
        exact Or.inl (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr2 hpo2))
      · have hw39 : l' * 42 + 39 < g.mEmit d' := by have := (inv.mBounds d').2.1; omega
        have hgr3 := exact_hb_gridBar_p2m inv q d' l' 2 hw39
        rw [hgp2 l'] at hgr3
        have hpo1 := exact_hb_po_push_seg_emit inv q (show l' * 26 + 23 ≤ l' * 26 + 24 by omega) (inv.ordGr3M l' d' hw39).1
        have hpo2 := exact_hb_po_meta_emit_seg inv q (show l' * 42 + 39 < l * 42 + 21 by omega) hm21
        exact Or.inr (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr3 hpo2))
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rcases hq with rfl | rfl <;> exact exact_addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, perNodeOffCell, inOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> rcases hq with rfl | rfl <;> exact exact_addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact exact_addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, exactRecvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact exact_addr_region_ne h (by simp [outSplitsCell, outOffCell, perNodeOffCell, exactRecvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact exact_addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact exact_addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | localCopy0 l d s0 kk hlr hkk hm37 hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_exact_access_nonSig inv hj hacc2 (by simp [Params.outputDataCell, outputCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell]))
      · exact False.elim (exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell]))
      · exact False.elim (exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell]))
      · have hd : d' = d := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hd
        rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
        · exact Or.inl (hb_mseg (by omega) hm')
        · exact absurd rfl hne
        · exact Or.inr (hb_mseg (by omega) hm37)
    | localCopy1 l' d' hp' heq hq' =>
      subst heq; exfalso
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨sn, kk', hkk', h⟩
      · exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell])
      · exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell])
      · exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell])
      · obtain ⟨hsEq, _, _⟩ := p.outputDataCell_inj hH hkk' hkk h.symm
        have := congrArg localRankOf hsEq; simp [hlr] at this
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, exactRecvSplitsCell, exactRecvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, exactRecvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, perNodeOffCell, exactRecvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | localCopy1 l d s0 kk hlr hkk hp23 hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_exact_access_nonSig inv hj hacc2 (by simp [Params.outputDataCell, outputCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq; exfalso
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨sn, kk', hkk', h⟩
      · exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell])
      · exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell])
      · exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell])
      · obtain ⟨hsEq, _, _⟩ := p.outputDataCell_inj hH hkk' hkk h.symm
        have := congrArg localRankOf hsEq; simp [hlr] at this
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell]))
      · exact False.elim (exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell]))
      · exact False.elim (exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell]))
      · have hd : d' = d := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hd
        rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
        · exact Or.inl (hb_pseg (by omega) hp')
        · exact absurd rfl hne
        · exact Or.inr (hb_pseg (by omega) hp23)
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, exactRecvSplitsCell, exactRecvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, exactRecvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, perNodeOffCell, exactRecvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | splitDeliv l s0 d hd hiEq hq =>
    subst hiEq; subst hq
    cases classify_exact_access_nonSig inv hj hacc2 (by simp [exactRecvSplitsCell]) with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨s', h⟩ | ⟨s', h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      · obtain ⟨rfl, rfl, rfl⟩ := exactRecvSplitsCell_inj h
        have hwLt : l * 42 + 20 < g.mEmit d := by have := (inv.mBounds d).2.1; omega
        have h1 := (exact_hb_metaSig_c3 inv l d s0 0 (exactRecvSplitsCell l d s0) rfl hwLt).2
        have hpo := exact_hb_po_meta_emit_seg inv (exactRecvSplitsCell l d s0) (show l * 42 + 20 < l * 42 + 21 by omega) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (exactRecvSplitsCell_ne_exactRecvOffsetsCell l l' d s0 d' s' h)
      · exact False.elim (exact_addr_region_ne h (by simp [exactRecvSplitsCell, outSplitsCell]))
      · exact False.elim (exact_addr_region_ne h (by simp [exactRecvSplitsCell, outOffCell]))
    | splitDeliv l' s' d' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (exact_addr_region_ne h (by simp [exactRecvSplitsCell, inSplitsCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := exactRecvSplitsCell_inj h; exact absurd rfl hne
    | offsetDeliv l' s' d' hd' heq hq' =>
      subst heq; exfalso
      rcases hq' with h | h
      · exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, perNodeOffCell])
      · exact exactRecvSplitsCell_ne_exactRecvOffsetsCell l l' d s0 d' s' h
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, inSplitsCell, perNodeOffCell, inOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [exactRecvSplitsCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | offsetDeliv l s0 d hd hiEq hq =>
    subst hiEq; subst hq
    cases classify_exact_access_nonSig inv hj hacc2 (by simp [exactRecvOffsetsCell]) with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨s', h⟩ | ⟨s', h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      · exact False.elim (exactRecvSplitsCell_ne_exactRecvOffsetsCell l' l d' s' d s0 h.symm)
      · obtain ⟨rfl, rfl, rfl⟩ := exactRecvOffsetsCell_inj h
        have hwLt : l * 42 + 20 < g.mEmit d := by have := (inv.mBounds d).2.1; omega
        have h1 := (exact_hb_metaSig_c3 inv l d s0 1 (exactRecvOffsetsCell l d s0) rfl hwLt).2
        have hpo := exact_hb_po_meta_emit_seg inv (exactRecvOffsetsCell l d s0) (show l * 42 + 20 < l * 42 + 21 by omega) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (exact_addr_region_ne h (by simp [exactRecvOffsetsCell, outSplitsCell]))
      · exact False.elim (exact_addr_region_ne h (by simp [exactRecvOffsetsCell, outOffCell]))
    | offsetDeliv l' s' d' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (exact_addr_region_ne h (by simp [exactRecvOffsetsCell, perNodeOffCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := exactRecvOffsetsCell_inj h; exact absurd rfl hne
    | splitDeliv l' s' d' hd' heq hq' =>
      subst heq; exfalso
      rcases hq' with h | h
      · exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, inSplitsCell])
      · exact exactRecvSplitsCell_ne_exactRecvOffsetsCell l' l d' s' d s0 h.symm
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, inSplitsCell, perNodeOffCell, inOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [exactRecvOffsetsCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | dataDeliv l s0 d kk hkk hd hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_exact_access_nonSig inv hj hacc2 (by simp [Params.relayDataCell, relayCell]) with
    | dataDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hkk' h; exact absurd rfl hne
    | fwdDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hkk' h
        obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.fwd l s0 d) hd'
        simp only [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte, decide_eq_true_eq] at hti
        have hwLt : l * 42 + 21 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d)) := by
          have := (nodeOf s0).isLt; have := (localRankOf d).isLt; omega
        have h1 := (exact_hb_quiet_hop1 inv l s0 d hkk hwLt).2
        have hpo := exact_hb_po_meta_emits inv (p.relayDataCell l s0 d kk)
          (show l * 42 + 21 + (nodeOf s0).val < l * 42 + 23 + 2 * (nodeOf s0).val + (localRankOf d).val by
            have := (nodeOf s0).isLt; omega) hti
        have h2 := exact_hb_init_deliv inv (p.relayDataCell l s0 d kk) hd'
        simp only [exactTagInitIdx, TxTag.isMeta, TxTag.rank, exactTxInitStep, ↓reduceIte] at h2
        exact Or.inl (Relation.TransGen.trans h1 (Relation.TransGen.trans hpo h2))
      · exact False.elim (exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]))
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, exactRecvSplitsCell, exactRecvOffsetsCell, outSplitsCell, outOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, exactRecvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.relayDataCell, relayCell, perNodeOffCell, exactRecvOffsetsCell])
  | fwdDeliv l s0 d kk hkk hd hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_exact_access_nonSig inv hj hacc2 (by simp [Params.recvDataCell, recvCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨sn, kk', hkk', h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, outSplitsCell]))
      · exact False.elim (exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, outOffCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
        have hwLt : l * 42 + 34 + (localRankOf (rankOf sn 0)).val < g.mEmit d := by
          have := (inv.mBounds d).2.1; simp; omega
        have h1 := (exact_hb_quiet_hop2_meta inv l (rankOf sn 0) d hkk hwLt).2
        have hpo := exact_hb_po_meta_emit_seg inv (p.recvDataCell l (rankOf sn 0) d kk) (show l * 42 + 34 + (localRankOf (rankOf sn 0)).val < l * 42 + 37 by simp) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨sn, kk', hkk', h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, outSplitsCell]))
      · exact False.elim (exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, outOffCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
        have hwLt : l * 26 + 20 + (localRankOf (rankOf sn 1)).val < g.pEmit d := by
          have := (inv.pBounds d).2.1; simp; omega
        have h1 := (exact_hb_quiet_hop2_push inv l (rankOf sn 1) d hkk hwLt).2
        have hpo := exact_hb_po_push_emit_seg inv (p.recvDataCell l (rankOf sn 1) d kk) (show l * 26 + 20 + (localRankOf (rankOf sn 1)).val < l * 26 + 23 by simp) hp'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
    | fwdDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, exactRecvSplitsCell, exactRecvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, exactRecvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, perNodeOffCell, exactRecvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact exact_addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])

/-- **All-schedules `DRF`** for `sourceExactRepLaunch K reach p w` (arbitrary `K`, arbitrary `reach`
including `.ownRank` and `.global`, unified `"signal_pad"` & `"recv_splits_offsets"`, `SET 1`/`EQ 1`
forward signal, single `exchange_meta_signal` counter `ADD 1 × 8` / `EQ 8`, zero `intraBar`). -/
theorem sourceExact_drf (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init) :
    DRF (sourceExactRepLaunch K reach p w) init := by
  intro sched final run hrace
  obtain ⟨g, inv⟩ := exactInv_run K reach p w hfits hH hinit run
  obtain ⟨i, j, x, y, q, k₁, k₂, m₁, m₂, hij, hi, hj, hacc1, hacc2, hwr, hna, hnhb⟩ := hrace
  have hne : i ≠ j := Nat.ne_of_lt hij
  have hord : HB (sourceExactRepLaunch K reach p w) final.history q i j ∨
      HB (sourceExactRepLaunch K reach p w) final.history q j i := by
    rcases hwr with hwr1 | hwr2
    · rcases classify_exact_plain_write inv hi hacc1 hwr1 with hpw | ⟨r, idx, rfl⟩
      · exact ordered_exact_plain_write_access hfits inv hne hi hj hacc1 hacc2 hpw
      · exfalso
        obtain ⟨o₁, rfl⟩ := no_plain_access_exactSig inv hi r idx hacc1
        obtain ⟨o₂, rfl⟩ := no_plain_access_exactSig inv hj r idx hacc2
        exact hna trivial
    · rcases classify_exact_plain_write inv hj hacc2 hwr2 with hpw | ⟨r, idx, rfl⟩
      · exact (ordered_exact_plain_write_access hfits inv hne.symm hj hi hacc2 hacc1 hpw).symm
      · exfalso
        obtain ⟨o₁, rfl⟩ := no_plain_access_exactSig inv hi r idx hacc1
        obtain ⟨o₂, rfl⟩ := no_plain_access_exactSig inv hj r idx hacc2
        exact hna trivial
  rcases hord with h1 | h2
  · exact hnhb h1
  · exact Nat.lt_asymm hij h2.lt

theorem sourceExact_single_drf (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init) :
    DRF (sourceExactSingleLaunch reach p w) init :=
  sourceExact_drf 1 reach p w hfits hH hinit

end VeriTile.Bench.MoeAllToAllInterNode.SourceExactHB
