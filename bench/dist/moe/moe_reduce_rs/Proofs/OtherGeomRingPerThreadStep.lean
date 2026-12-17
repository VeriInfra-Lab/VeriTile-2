import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadInv

/-!
# D4 (`moe_reduce_rs`) Issue #1968 (#1590 Parts 2+4): Per-Thread Parametric Ring Invariant Preservation

Proves that `PTGeomInv` is preserved by every signed `Dist.step` of `ringPTGeomLaunch` for
arbitrary `G : D4Geom` and `T ≥ 2` threads per ring CTA (`ptGeomInv_step`, `ptGeomInv_run`).
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

/-! ## 1. Generic List, Finset, Trace, and History Helpers -/

private theorem getElem?_append_some_iff {α : Type} {l : List α} {x y : α} {i : Nat} :
    (l ++ [x])[i]? = some y ↔ (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hlt : i < l.length
  · rw [List.getElem?_append_left hlt]
    constructor
    · intro h; exact Or.inl ⟨hlt, h⟩
    · rintro (⟨_, h⟩ | ⟨heq, _⟩)
      · exact h
      · omega
  · by_cases heq : i = l.length
    · subst heq; simp [eq_comm]
    · have hgt : (l ++ [x]).length ≤ i := by simp; omega
      rw [List.getElem?_eq_none hgt]
      constructor
      · intro h; cases h
      · rintro (⟨h1, _⟩ | ⟨h2, _⟩)
        · exact (hlt h1).elim
        · exact (heq h2).elim

private theorem exists_append_old {α : Type} {l : List α} {x y : α}
    (h : ∃ i : Nat, l[i]? = some y) : ∃ i : Nat, (l ++ [x])[i]? = some y := by
  obtain ⟨i, hi⟩ := h
  exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩

private theorem forall_ne_append {α : Type} {l : List α} {x y : α}
    (h : ∀ i : Nat, l[i]? ≠ some y) (hne : y ≠ x) :
    ∀ i : Nat, (l ++ [x])[i]? ≠ some y := by
  intro i hi
  rcases getElem?_append_some_iff.mp hi with ⟨_, h1⟩ | ⟨_, h2⟩
  · exact h i h1
  · exact hne h2

private theorem uniq_append_ne {α : Type} {l : List α} {x y : α}
    (h : ∀ i j : Nat, l[i]? = some y → l[j]? = some y → i = j) (hne : y ≠ x) :
    ∀ i j : Nat, (l ++ [x])[i]? = some y → (l ++ [x])[j]? = some y → i = j := by
  intro i j hi hj
  rcases getElem?_append_some_iff.mp hi with ⟨_, h1⟩ | ⟨_, h2⟩
  · rcases getElem?_append_some_iff.mp hj with ⟨_, h3⟩ | ⟨_, h4⟩
    · exact h i j h1 h3
    · exact (hne h4).elim
  · exact (hne h2).elim

private theorem uniq_append_fresh {α : Type} {l : List α} {x : α}
    (h : ∀ i : Nat, l[i]? ≠ some x) :
    ∀ i j : Nat, (l ++ [x])[i]? = some x → (l ++ [x])[j]? = some x → i = j := by
  intro i j hi hj
  rcases getElem?_append_some_iff.mp hi with ⟨_, h1⟩ | ⟨rfl, _⟩
  · exact (h i h1).elim
  · rcases getElem?_append_some_iff.mp hj with ⟨_, h3⟩ | ⟨rfl, _⟩
    · exact (h j h3).elim
    · rfl

private theorem card_filter_update_inc {α : Type} [Fintype α] [DecidableEq α]
    (f : α → Nat) (a₀ : α) (v T : Nat) (hlo : f a₀ < T) (hhi : T ≤ v) :
    (Finset.univ.filter fun a => T ≤ if a = a₀ then v else f a).card =
      (Finset.univ.filter fun a => T ≤ f a).card + 1 := by
  have heq : (Finset.univ.filter fun a => T ≤ if a = a₀ then v else f a) =
      insert a₀ (Finset.univ.filter fun a => T ≤ f a) := by
    ext a
    by_cases ha : a = a₀
    · subst ha; simp [hhi]
    · simp [ha]
  have hnotmem : a₀ ∉ Finset.univ.filter fun a => T ≤ f a := by simp; omega
  rw [heq, Finset.card_insert_of_notMem hnotmem]

private theorem card_filter_update_eq {α : Type} [Fintype α] [DecidableEq α]
    (f : α → Nat) (a₀ : α) (v T : Nat) (hiff : T ≤ v ↔ T ≤ f a₀) :
    (Finset.univ.filter fun a => T ≤ if a = a₀ then v else f a).card =
      (Finset.univ.filter fun a => T ≤ f a).card := by
  congr 1; ext a
  by_cases ha : a = a₀
  · subst ha; simp [hiff]
  · simp [ha]

private theorem sum_update_add {α : Type} [Fintype α] [DecidableEq α]
    (f : α → Nat) (a₀ : α) (d : Nat) :
    (∑ a : α, if a = a₀ then f a₀ + d else f a) = (∑ a : α, f a) + d := by
  rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ a₀),
      ← Finset.add_sum_erase Finset.univ f (Finset.mem_univ a₀)]
  simp only [↓reduceIte]
  have hrest : (∑ a ∈ Finset.univ.erase a₀, if a = a₀ then f a₀ + d else f a) =
      ∑ a ∈ Finset.univ.erase a₀, f a := by
    refine Finset.sum_congr rfl fun a ha => ?_
    simp [Finset.ne_of_mem_erase ha]
  rw [hrest]; omega

private theorem singleton_fireGroup_inv {P : Type} {l : Launch P} {a : Agent} {m m' : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e] m' vs) :
    ∃ s' p' v, Fire l m e s' p' v ∧
      m' = ⟨s', m.history ++ [.issued a e], p'⟩ ∧ vs = [v] := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil _ => exact ⟨_, _, _, f, rfl, rfl⟩

private theorem counterValue_append_segment {h : History} {a : Agent} {R W : Set Addr} {c : Counter} :
    Counter.value (fun _ => 0) ((h ++ [Occurrence.segment a R W]).filterMap Occurrence.event?) c =
      Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c := by
  rw [List.filterMap_append]; simp [Occurrence.event?]

private theorem counterValue_append_issued {h : History} {a : Agent} {em : Emission} {c : Counter} :
    Counter.value (fun _ => 0) ((h ++ [Occurrence.issued a em]).filterMap Occurrence.event?) c =
      match em.event.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c) b.amount
                  else Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c
      | none => Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c := by
  rw [List.filterMap_append]
  simp only [List.filterMap_cons, List.filterMap_nil, Occurrence.event?, Counter.value, List.foldl_append,
    List.foldl_cons, List.foldl_nil]
  cases hbm : em.event.bump? <;> simp

private theorem extendsRelease_seg_ne (a : Agent) (R W : Set Addr) (addr : Addr) (hnot : addr ∉ W) :
    (Occurrence.segment a R W).extendsRelease (.word addr) := by
  intro k m hacc hw
  cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
  exact (hnot hacc).elim

private theorem extendsRelease_issued_ne (a : Agent) (e : Emission) (addr : Addr)
    (h : ∀ k m, (k, addr, m) ∈ e.event.accesses → k.writes = true →
      k = .update ∧ ∃ sc ord, m = .atomic sc ord) :
    (Occurrence.issued a e).extendsRelease (.word addr) := by
  intro k m hacc hw
  simp only [Occurrence.access] at hacc
  exact h k m hacc hw

private theorem extendsRelease_all_append {h : History} {occ : Occurrence} {c : Counter}
    (hold : ∀ (k : Nat) (y : Occurrence), h[k]? = some y → y.extendsRelease c)
    (hnew : occ.extendsRelease c) :
    ∀ (k : Nat) (y : Occurrence), (h ++ [occ])[k]? = some y → y.extendsRelease c := by
  intro k y hky
  rcases getElem?_append_some_iff.mp hky with ⟨_, hk⟩ | ⟨_, rfl⟩
  · exact hold k y hk
  · exact hnew

private theorem extendsRelease_le_append {h : History} {occ : Occurrence} {c : Counter} {iLast : Nat}
    (hiL : iLast < h.length)
    (hold : ∀ (k : Nat) (y : Occurrence), k ≤ iLast → h[k]? = some y → y.extendsRelease c) :
    ∀ (k : Nat) (y : Occurrence), k ≤ iLast → (h ++ [occ])[k]? = some y → y.extendsRelease c := by
  intro k y hle hky
  have hklt : k < h.length := Nat.lt_of_le_of_lt hle hiL
  rw [List.getElem?_append_left hklt] at hky
  exact hold k y hle hky



private theorem chunk_sep (G : D4Geom) {a b : Nat} (hne : a ≠ b) :
    a * chunkStride G + chunkStride G ≤ b * chunkStride G ∨
    b * chunkStride G + chunkStride G ≤ a * chunkStride G := by
  by_cases hlt : a < b
  · left
    have h := Nat.mul_le_mul_right (chunkStride G) (show a + 1 ≤ b by omega)
    rw [Nat.add_mul, Nat.one_mul] at h; exact h
  · right
    have h := Nat.mul_le_mul_right (chunkStride G) (show b + 1 ≤ a by omega)
    rw [Nat.add_mul, Nat.one_mul] at h; exact h

private theorem cntAddr_not_in_prodWriteSet (G : D4Geom) (r r' : Fin G.numRanks)
    (ch ch' : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    G.cntAddr r' ch' ∉ prodWriteSet G r ch p := by
  intro hm
  change (decodeGemm G r ch p (G.cntAddr r' ch')).isSome = true at hm
  simp [decodeGemm, cntAddr] at hm

private theorem cntAddr_not_in_ringThrWriteSet (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (r r' : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T)
    (ch ch' : Fin G.nChunks) (rid : Fin G.numRanks) :
    G.cntAddr r' ch' ∉ ringThrWriteSet G T hT r pid thr ch rid := by
  intro hm
  change (if (rid.val + 1 == G.numRanks) then (decodeOutThr G T hT r ch pid thr (G.cntAddr r' ch')).isSome
          else (decodeSymmBufThr G T hT (G.ringPeer r) (G.ringSegment r rid) ch pid thr (G.cntAddr r' ch')).isSome) = true at hm
  split at hm <;> simp [decodeOutThr, decodeSymmBufThr, cntAddr] at hm

private theorem thrIdleSeg_reads (c : Cta) (t : Nat) (σ : DistState) : (thrIdleSeg c t).reads σ = ∅ := rfl

private theorem thrIdleSeg_writes (c : Cta) (t : Nat) (σ : DistState) : (thrIdleSeg c t).writes σ = ∅ := by
  ext a; simp [thrIdleSeg, mkThreadGlobalSeg]

private theorem thrIdleSeg_run (c : Cta) (t : Nat) (σ : DistState) : (thrIdleSeg c t).run σ = some σ := by
  simp [thrIdleSeg, mkThreadGlobalSeg]

/-! ## 2. Shared Preservation Helpers (Idle Segments, Barrier Arrivals, Barrier Waits) -/

/-- Generic preservation for any ring-thread idle segment step `k → k + 1` that crosses
zero milestone, barrier, or counter thresholds. -/
private theorem ring_idle_step {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c : Config (RingPTPC G)}
    {ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    (r₀ : Fin G.numRanks) (pid₀ : Fin G.numRingCtas) (thr₀ : Fin T)
    (nextCur : Option (Cursor (RingPTPC G)))
    (hk_bound : rs r₀ pid₀ thr₀ + 1 ≤ G.nChunks * chunkStride G + 1)
    (hcur : ringCursorAt G T r₀ pid₀ thr₀ (rs r₀ pid₀ thr₀ + 1) = nextCur)
    (hno0 : ∀ ch : Fin G.nChunks, ¬ (ch.val * chunkStride G + 2 ≤ rs r₀ pid₀ thr₀ + 1 ∧ rs r₀ pid₀ thr₀ + 1 < ch.val * chunkStride G + 8))
    (hskip : thr₀.val ≠ 0 → ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid ∧ rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 1 ∧
      ¬ (roundBase G ch rid + 10 ≤ rs r₀ pid₀ thr₀ + 1 ∧ rs r₀ pid₀ thr₀ + 1 < roundBase G ch rid + 16))
    (hbarArr : barArrOfStep G (rs r₀ pid₀ thr₀ + 1) = barArrOfStep G (rs r₀ pid₀ thr₀))
    (hbarWP : barWaitPassedOfStep G (rs r₀ pid₀ thr₀ + 1) = barWaitPassedOfStep G (rs r₀ pid₀ thr₀))
    (hnoWF : ∀ ch : Fin G.nChunks, rs r₀ pid₀ thr₀ + 1 ≠ ch.val * chunkStride G + 8)
    (hnoWS : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 2)
    (hnoWA : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 6)
    (hnoC : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 7)
    (hnoWB : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 10)
    (hnoRmw : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ ringRmwThresh G ch rid)
    (hnoSig : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ ringRmwThresh G ch rid + 4) :
    PTGeomInv G T hT persist vals s₀
      { c with
        pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀) nextCur
        history := c.history ++ [Occurrence.segment (ringThr G r₀ pid₀ thr₀) ∅ ∅] } := by
  let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ then rs r₀ pid₀ thr₀ + 1 else rs r pid thr
  let occ := Occurrence.segment (ringThr G r₀ pid₀ thr₀) ∅ ∅
  have hrs_ge_iff : ∀ {M : Nat}, rs r₀ pid₀ thr₀ + 1 ≠ M →
      ∀ r pid thr, (M ≤ rs' r pid thr ↔ M ≤ rs r pid thr) := fun {M} hne r pid thr => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h; omega
    · rfl
  have hrs_lt_iff : ∀ {M : Nat}, rs r₀ pid₀ thr₀ + 1 ≠ M →
      ∀ r pid thr, (rs' r pid thr < M ↔ rs r pid thr < M) := fun {M} hne r pid thr => by
    have := hrs_ge_iff hne r pid thr; omega
  have hbarArr_eq : ∀ r pid thr, barArrOfStep G (rs' r pid thr) = barArrOfStep G (rs r pid thr) := fun r pid thr => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h; exact hbarArr
    · rfl
  have hbarWP_eq : ∀ r pid thr, barWaitPassedOfStep G (rs' r pid thr) = barWaitPassedOfStep G (rs r pid thr) := fun r pid thr => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h; exact hbarWP
    · rfl
  refine ⟨ps, rs', {
    noPending := inv.noPending
    otherNone := fun a hnone => by
      have hne : a ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
        subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ thr₀).agent = none at hnone
        rw [ptGeomWho?_agent] at hnone; cases hnone
      dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a hnone
    psBound := inv.psBound
    rsBound := fun r pid thr => by
      dsimp only [rs']; split_ifs with h
      · exact hk_bound
      · exact inv.rsBound r pid thr
    prodPC := fun r ch p => by
      dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀)]
      exact inv.prodPC r ch p
    ringPC := fun r pid thr => by
      dsimp only [rs']
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
      · obtain ⟨rfl, rfl, rfl⟩ := h
        simp only [and_self, ↓reduceIte, Function.update_self]; exact hcur.symm
      · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
          obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
        simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
    ringNoWait0 := fun r pid thr ch => by
      dsimp only [rs']; split_ifs with h
      · exact hno0 ch
      · exact inv.ringNoWait0 r pid thr ch
    nonZeroSkip := fun r pid thr ch rid hne0 => by
      dsimp only [rs']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; exact hskip hne0 ch rid
      · exact inv.nonZeroSkip r pid thr ch rid hne0
    barCount := fun r pid => by
      change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
      rw [counterValue_append_segment]; change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _; rw [inv.barCount r pid]
      exact Finset.sum_congr rfl fun thr _ => (hbarArr_eq r pid thr).symm
    barArrTrace := fun r pid thr => by
      rw [barArrivalsIn_append_len, hbarArr_eq, inv.barArrTrace r pid thr]; simp [Occurrence.event?]
    barSync := fun r pid t₁ t₂ => by
      rw [hbarWP_eq, hbarArr_eq]; exact inv.barSync r pid t₁ t₂
    prodState := fun r ch => by
      rcases inv.prodState r ch with
        ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
      · exact .inl ⟨h1, h2, h3, h4,
          extendsRelease_all_append h5 (extendsRelease_seg_ne _ ∅ ∅ _ (by simp)),
          fun p => forall_ne_append (h6 p) (fun he => Occurrence.noConfusion he)⟩
      · exact .inr ⟨h1, pL, h2, h3, h4, h5,
          ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
           extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
           fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
          fun hne7 => extendsRelease_all_append (hrel7 hne7) (extendsRelease_seg_ne _ ∅ ∅ _ (by simp)),
          fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
            fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; cases h2'⟩,
          fun h47 p' => forall_ne_append (hflN h47 p') (fun he => Occurrence.noConfusion he)⟩
    prodMilestones := fun r ch p => by
      obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
      refine ⟨fun h => exists_append_old (m1 h), fun hne h0 => forall_ne_append (m2 hne h0) ?_,
        fun hne => uniq_append_ne (m3 hne) ?_, fun h => exists_append_old (m4 h),
        fun h => forall_ne_append (m5 h) (fun he => Occurrence.noConfusion he),
        fun h => forall_ne_append (m6 h) ?_, uniq_append_ne m7 ?_⟩
      · intro he; exact (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀) (Occurrence.segment.inj he).1
      · intro he; exact (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀) (Occurrence.segment.inj he).1
      · intro he; exact (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀) (Occurrence.segment.inj he).1
      · intro he; exact (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀) (Occurrence.segment.inj he).1
    ringState := fun r ch rid => by
      have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
          (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
        congr 1; ext pid; simp [hrs_ge_iff (hnoRmw ch rid)]
      dsimp only
      rw [hcard]
      rcases inv.ringState r ch rid with
        ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
      · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (fun he => Occurrence.noConfusion he)⟩
        rcases h2 pid with hlt | hge
        · exact .inl ((hrs_lt_iff (hnoRmw ch rid) r pid (thr0 hT)).mpr hlt)
        · exact .inr ((hrs_ge_iff (hnoSig ch rid) r pid (thr0 hT)).mpr hge)
      · refine .inr ⟨h1, pidL, fun pid hne => (hrs_ge_iff (hnoSig ch rid) r pid (thr0 hT)).mpr (h2 pid hne), h3,
          ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
           fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
        rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
        · exact .inl ⟨(hrs_lt_iff (hnoSig ch rid) r pidL (thr0 hT)).mpr hlt4, hm0,
            fun pid => forall_ne_append (hns pid) (fun he => Occurrence.noConfusion he)⟩
        · exact .inr ⟨(hrs_ge_iff (hnoSig ch rid) r pidL (thr0 hT)).mpr hge4, hm1, iS,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
            fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; cases h2'⟩
    ringMilestones := fun r pid thr ch rid => by
      obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
      refine ⟨fun h => exists_append_old (m1 ((hrs_ge_iff (hnoWF ch) r pid thr).mp h)),
        fun hpos h => exists_append_old (m2 hpos ((hrs_ge_iff (hnoWS ch rid) r pid (thr0 hT)).mp h)),
        fun hpos h => exists_append_old (m3 hpos ((hrs_ge_iff (hnoWA ch rid) r pid thr).mp h)),
        fun h => exists_append_old (m4 ((hrs_ge_iff (hnoC ch rid) r pid thr).mp h)),
        fun hne h => forall_ne_append (m5 hne ((hrs_lt_iff (hnoC ch rid) r pid thr).mp h))
          (fun he => by have hw := (Occurrence.segment.inj he).2.2; obtain ⟨a, ha⟩ := hne; rw [hw] at ha; exact ha),
        fun hne => uniq_append_ne (m6 hne)
          (fun he => by have hw := (Occurrence.segment.inj he).2.2; obtain ⟨a, ha⟩ := hne; rw [hw] at ha; exact ha),
        fun h => exists_append_old (m7 ((hrs_ge_iff (hnoWB ch rid) r pid thr).mp h)),
        fun h => exists_append_old (m8 ((hrs_ge_iff (hnoRmw ch rid) r pid (thr0 hT)).mp h)),
        fun h => forall_ne_append (m9 ((hrs_lt_iff (hnoRmw ch rid) r pid (thr0 hT)).mp h)) (fun he => Occurrence.noConfusion he)⟩
    flagImpliesProd := fun r pid thr ch h =>
      inv.flagImpliesProd r pid thr ch ((hrs_ge_iff (hnoWF ch) r pid thr).mp h)
    sigImpliesPrev := fun r pid ch rid hpos h pid' =>
      (hrs_ge_iff (hnoRmw ch ⟨rid.val - 1, by have := rid.isLt; omega⟩) (G.ringPrev r) pid' (thr0 hT)).mpr
        (inv.sigImpliesPrev r pid ch rid hpos ((hrs_ge_iff (hnoWS ch rid) r pid (thr0 hT)).mp h) pid')
    histClass := fun i x hix => by
      rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨_, rfl⟩
      · exact (inv.histClass i x hi).append hlt
      · exact orR2 (orR2 (orR2 (orR2 (orR2 (Or.inr (Or.inr ⟨_, rfl⟩))))))
    gemmVal := inv.gemmVal
    symmVal := fun r pid thr ch rid hlt t cl hp ht hge =>
      inv.symmVal r pid thr ch rid hlt t cl hp ht ((hrs_ge_iff (hnoC ch rid) r pid thr).mp hge)
    outVal := fun r pid thr ch t cl hp ht hge =>
      inv.outVal r pid thr ch t cl hp ht ((hrs_ge_iff (hnoC ch _) r pid thr).mp hge)
    frame := inv.frame }⟩

/-- Generic preservation for any ring-thread `barArrEm` fire step (`base + 3 → +4`,
`base + 7 → +8`, or `base + 17 → +18`). -/
private theorem ring_barArr_step {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c : Config (RingPTPC G)}
    {ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    (r₀ : Fin G.numRanks) (pid₀ : Fin G.numRingCtas) (thr₀ : Fin T)
    (nextPC : RingPTPC G)
    (hk_bound : rs r₀ pid₀ thr₀ + 1 ≤ G.nChunks * chunkStride G + 1)
    (hcur : ringCursorAt G T r₀ pid₀ thr₀ (rs r₀ pid₀ thr₀ + 1) = some (.ready nextPC))
    (hno0 : ∀ ch : Fin G.nChunks, ¬ (ch.val * chunkStride G + 2 ≤ rs r₀ pid₀ thr₀ + 1 ∧ rs r₀ pid₀ thr₀ + 1 < ch.val * chunkStride G + 8))
    (hskip : thr₀.val ≠ 0 → ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid ∧ rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 1 ∧
      ¬ (roundBase G ch rid + 10 ≤ rs r₀ pid₀ thr₀ + 1 ∧ rs r₀ pid₀ thr₀ + 1 < roundBase G ch rid + 16))
    (hbarArr : barArrOfStep G (rs r₀ pid₀ thr₀ + 1) = barArrOfStep G (rs r₀ pid₀ thr₀) + 1)
    (hbarWP : barWaitPassedOfStep G (rs r₀ pid₀ thr₀ + 1) = barWaitPassedOfStep G (rs r₀ pid₀ thr₀))
    (hnoWF : ∀ ch : Fin G.nChunks, rs r₀ pid₀ thr₀ + 1 ≠ ch.val * chunkStride G + 8)
    (hnoWS : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 2)
    (hnoWA : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 6)
    (hnoC : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 7)
    (hnoWB : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ roundBase G ch rid + 10)
    (hnoRmw : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ ringRmwThresh G ch rid)
    (hnoSig : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), rs r₀ pid₀ thr₀ + 1 ≠ ringRmwThresh G ch rid + 4)
    (hPreA : ∀ ch rid, 0 < rid.val → thr₀ = thr0 hT →
      barArrOfStep G (rs r₀ pid₀ thr₀ + 1) = barRoundA G ch rid →
      ∃ iWS < c.history.length, c.history[iWS]? = some (Occurrence.issued (ringThr G r₀ pid₀ (thr0 hT)) (waitSigEm G r₀ pid₀ (thr0 hT) ch rid)))
    (hPreB : ∀ ch rid,
      barArrOfStep G (rs r₀ pid₀ thr₀ + 1) = barRoundB G ch rid →
      ∃ iC < c.history.length, c.history[iC]? = some (Occurrence.segment (ringThr G r₀ pid₀ thr₀)
        (ringThrReadSet G T hT r₀ pid₀ thr₀ ch rid) (ringThrWriteSet G T hT r₀ pid₀ thr₀ ch rid))) :
    PTGeomInv G T hT persist vals s₀
      { mem := c.mem
        history := c.history ++ [Occurrence.issued (ringThr G r₀ pid₀ thr₀) (barArrEm G r₀ pid₀ thr₀)]
        pending := c.pending
        pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀) (some (.ready nextPC)) } := by
  let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ then rs r₀ pid₀ thr₀ + 1 else rs r pid thr
  let occ := Occurrence.issued (ringThr G r₀ pid₀ thr₀) (barArrEm G r₀ pid₀ thr₀)
  have hrs_ge_iff : ∀ {M : Nat}, rs r₀ pid₀ thr₀ + 1 ≠ M →
      ∀ r pid thr, (M ≤ rs' r pid thr ↔ M ≤ rs r pid thr) := fun {M} hne r pid thr => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h; omega
    · rfl
  have hrs_lt_iff : ∀ {M : Nat}, rs r₀ pid₀ thr₀ + 1 ≠ M →
      ∀ r pid thr, (rs' r pid thr < M ↔ rs r pid thr < M) := fun {M} hne r pid thr => by
    have := hrs_ge_iff hne r pid thr; omega
  have hbarWP_eq : ∀ r pid thr, barWaitPassedOfStep G (rs' r pid thr) = barWaitPassedOfStep G (rs r pid thr) := fun r pid thr => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h; exact hbarWP
    · rfl
  have hext_cnt : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
    extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by simp [barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc)
  refine ⟨ps, rs', {
    noPending := inv.noPending
    otherNone := fun a hnone => by
      have hne : a ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
        subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ thr₀).agent = none at hnone
        rw [ptGeomWho?_agent] at hnone; cases hnone
      dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a hnone
    psBound := inv.psBound
    rsBound := fun r pid thr => by
      dsimp only [rs']; split_ifs with h
      · exact hk_bound
      · exact inv.rsBound r pid thr
    prodPC := fun r ch p => by
      dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀)]
      exact inv.prodPC r ch p
    ringPC := fun r pid thr => by
      dsimp only [rs']
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
      · obtain ⟨rfl, rfl, rfl⟩ := h
        simp only [and_self, ↓reduceIte, Function.update_self]; exact hcur.symm
      · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
          obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
        simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
    ringNoWait0 := fun r pid thr ch => by
      dsimp only [rs']; split_ifs with h
      · exact hno0 ch
      · exact inv.ringNoWait0 r pid thr ch
    nonZeroSkip := fun r pid thr ch rid hne0 => by
      dsimp only [rs']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; exact hskip hne0 ch rid
      · exact inv.nonZeroSkip r pid thr ch rid hne0
    barCount := fun r pid => by
      change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
      rw [counterValue_append_issued]
      dsimp only [occ, barArrEm, Event.bump?]
      by_cases h : r = r₀ ∧ pid = pid₀
      · obtain ⟨rfl, rfl⟩ := h
        simp only [↓reduceIte, SignalOp.apply]
        change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) + 1 = _
        rw [inv.barCount r pid, ← sum_update_add (fun thr => barArrOfStep G (rs r pid thr)) thr₀ 1]
        refine Finset.sum_congr rfl fun thr _ => ?_
        dsimp only [rs']
        by_cases ht : thr = thr₀
        · subst ht; simp [hbarArr]
        · simp [ht]
      · have hne : ctaBar G r₀ pid₀ ≠ ctaBar G r pid := fun he => by
          obtain ⟨rfl, rfl⟩ := ctaBar_inj he; exact h ⟨rfl, rfl⟩
        simp only [hne, ↓reduceIte]
        change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _
        rw [inv.barCount r pid]
        refine Finset.sum_congr rfl fun thr _ => ?_
        dsimp only [rs']
        have hne' : ¬ (r = r₀ ∧ pid = pid₀ ∧ thr = thr₀) := fun ⟨h1, h2, _⟩ => h ⟨h1, h2⟩
        simp [hne']
    barArrTrace := fun r pid thr => by
      rw [barArrivalsIn_append_len, inv.barArrTrace r pid thr]
      dsimp only [occ, Occurrence.event?, barArrEm, Event.bump?, rs']
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
      · obtain ⟨rfl, rfl, rfl⟩ := h; simp [hbarArr]
      · have hne : ringThr G r₀ pid₀ thr₀ ≠ ringThr G r pid thr := fun he => by
          obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
        simp [h, hne]
    barSync := fun r pid t₁ t₂ => by
      rw [hbarWP_eq]
      have hge : barArrOfStep G (rs r pid t₂) ≤ barArrOfStep G (rs' r pid t₂) := by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; omega
        · exact le_refl _
      exact le_trans (inv.barSync r pid t₁ t₂) hge
    prodState := fun r ch => by
      rcases inv.prodState r ch with
        ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
      · exact .inl ⟨h1, h2, h3, h4, extendsRelease_all_append h5 (hext_cnt r ch),
          fun p => forall_ne_append (h6 p) (by intro he; have h1 := (Occurrence.issued.inj he).2; simp [flagSetEm, barArrEm] at h1)⟩
      · exact .inr ⟨h1, pL, h2, h3, h4, h5,
          ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
           extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
           fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
          fun hne7 => extendsRelease_all_append (hrel7 hne7) (hext_cnt r ch),
          fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
            fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; simp [flagSetEm, barArrEm] at h2'⟩,
          fun h47 p' => forall_ne_append (hflN h47 p') (by intro he; simp [flagSetEm, barArrEm] at he)⟩
    prodMilestones := fun r ch p => by
      obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
      refine ⟨fun h => exists_append_old (m1 h),
        fun hne h0 => forall_ne_append (m2 hne h0) (fun he => Occurrence.noConfusion he),
        fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
        fun h => exists_append_old (m4 h),
        fun h => forall_ne_append (m5 h) (by intro he; simp [cntRmwEm, barArrEm] at he),
        fun h => forall_ne_append (m6 h) (fun he => Occurrence.noConfusion he),
        uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
    ringState := fun r ch rid => by
      have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
          (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
        congr 1; ext pid; simp [hrs_ge_iff (hnoRmw ch rid)]
      dsimp only; rw [hcard]
      rcases inv.ringState r ch rid with
        ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
      · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (by intro he; simp [sigSetEm, barArrEm] at he)⟩
        rcases h2 pid with hlt | hge
        · exact .inl ((hrs_lt_iff (hnoRmw ch rid) r pid (thr0 hT)).mpr hlt)
        · exact .inr ((hrs_ge_iff (hnoSig ch rid) r pid (thr0 hT)).mpr hge)
      · refine .inr ⟨h1, pidL, fun pid hne => (hrs_ge_iff (hnoSig ch rid) r pid (thr0 hT)).mpr (h2 pid hne), h3,
          ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
           fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
        rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
        · exact .inl ⟨(hrs_lt_iff (hnoSig ch rid) r pidL (thr0 hT)).mpr hlt4, hm0,
            fun pid => forall_ne_append (hns pid) (by intro he; simp [sigSetEm, barArrEm] at he)⟩
        · exact .inr ⟨(hrs_ge_iff (hnoSig ch rid) r pidL (thr0 hT)).mpr hge4, hm1, iS,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
            fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; simp [sigSetEm, barArrEm] at h2'⟩
    ringMilestones := fun r pid thr ch rid => by
      obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
      refine ⟨fun h => exists_append_old (m1 ((hrs_ge_iff (hnoWF ch) r pid thr).mp h)),
        fun hpos h => exists_append_old (m2 hpos ((hrs_ge_iff (hnoWS ch rid) r pid (thr0 hT)).mp h)),
        fun hpos h => exists_append_old (m3 hpos ((hrs_ge_iff (hnoWA ch rid) r pid thr).mp h)),
        fun h => exists_append_old (m4 ((hrs_ge_iff (hnoC ch rid) r pid thr).mp h)),
        fun hne h => forall_ne_append (m5 hne ((hrs_lt_iff (hnoC ch rid) r pid thr).mp h)) (fun he => Occurrence.noConfusion he),
        fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
        fun h => exists_append_old (m7 ((hrs_ge_iff (hnoWB ch rid) r pid thr).mp h)),
        fun h => exists_append_old (m8 ((hrs_ge_iff (hnoRmw ch rid) r pid (thr0 hT)).mp h)),
        fun h => forall_ne_append (m9 ((hrs_lt_iff (hnoRmw ch rid) r pid (thr0 hT)).mp h)) (by intro he; simp [rsCntRmwEm, barArrEm] at he)⟩
    flagImpliesProd := fun r pid thr ch h =>
      inv.flagImpliesProd r pid thr ch ((hrs_ge_iff (hnoWF ch) r pid thr).mp h)
    sigImpliesPrev := fun r pid ch rid hpos h pid' =>
      (hrs_ge_iff (hnoRmw ch ⟨rid.val - 1, by have := rid.isLt; omega⟩) (G.ringPrev r) pid' (thr0 hT)).mpr
        (inv.sigImpliesPrev r pid ch rid hpos ((hrs_ge_iff (hnoWS ch rid) r pid (thr0 hT)).mp h) pid')
    histClass := fun i x hix => by
      rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
      · exact (inv.histClass i x hi).append hlt
      · refine orR2 (orR2 (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, thr₀, rfl, ?_, ?_⟩))))
        · intro ch rid hpos ht0 hcnt
          have hlen : (c.history ++ [occ]).length = c.history.length + 1 := by simp
          rw [← hlen, barArrivalsIn_append_len, inv.barArrTrace r₀ pid₀ thr₀] at hcnt
          simp only [Occurrence.event?, barArrEm, Event.bump?, and_self, ↓reduceIte] at hcnt
          rw [← hbarArr] at hcnt
          obtain ⟨iWS, hltWS, hiWS⟩ := hPreA ch rid hpos ht0 hcnt
          exact ⟨iWS, hltWS, by rw [List.getElem?_append_left hltWS]; exact hiWS⟩
        · intro ch rid hcnt
          have hlen : (c.history ++ [occ]).length = c.history.length + 1 := by simp
          rw [← hlen, barArrivalsIn_append_len, inv.barArrTrace r₀ pid₀ thr₀] at hcnt
          simp only [Occurrence.event?, barArrEm, Event.bump?, and_self, ↓reduceIte] at hcnt
          rw [← hbarArr] at hcnt
          obtain ⟨iC, hltC, hiC⟩ := hPreB ch rid hcnt
          exact ⟨iC, hltC, by rw [List.getElem?_append_left hltC]; exact hiC⟩
    gemmVal := inv.gemmVal
    symmVal := fun r pid thr ch rid hlt t cl hp ht hge =>
      inv.symmVal r pid thr ch rid hlt t cl hp ht ((hrs_ge_iff (hnoC ch rid) r pid thr).mp hge)
    outVal := fun r pid thr ch t cl hp ht hge =>
      inv.outVal r pid thr ch t cl hp ht ((hrs_ge_iff (hnoC ch _) r pid thr).mp hge)
    frame := inv.frame }⟩

/-- Generic preservation for any ring-thread `barWaitEm ... m` fire step (`base + 5 → +6`,
`base + 9 → +10/+16`, or `base + 19 → ringNextStep`), using `all_arrived_of_sum_ge`! -/
private theorem ring_barWait_step {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c : Config (RingPTPC G)}
    {ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    (r₀ : Fin G.numRanks) (pid₀ : Fin G.numRingCtas) (thr₀ : Fin T)
    (m : Nat) (hm_pos : 0 < m)
    (vNew : Nat) (nextPC : RingPTPC G)
    (hge_sum : m * T ≤ ∑ thr : Fin T, barArrOfStep G (rs r₀ pid₀ thr))
    (hk_bound : vNew ≤ G.nChunks * chunkStride G + 1)
    (hcur : ringCursorAt G T r₀ pid₀ thr₀ vNew = some (.ready nextPC))
    (hno0 : ∀ ch : Fin G.nChunks, ¬ (ch.val * chunkStride G + 2 ≤ vNew ∧ vNew < ch.val * chunkStride G + 8))
    (hskip : thr₀.val ≠ 0 → ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      vNew ≠ roundBase G ch rid ∧ vNew ≠ roundBase G ch rid + 1 ∧
      ¬ (roundBase G ch rid + 10 ≤ vNew ∧ vNew < roundBase G ch rid + 16))
    (hbarArr : barArrOfStep G vNew = barArrOfStep G (rs r₀ pid₀ thr₀))
    (hbarWP : barWaitPassedOfStep G vNew = m)
    (hiffWF : ∀ ch : Fin G.nChunks, ch.val * chunkStride G + 8 ≤ vNew ↔ ch.val * chunkStride G + 8 ≤ rs r₀ pid₀ thr₀)
    (hiffWS : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), thr₀ = thr0 hT →
      (roundBase G ch rid + 2 ≤ vNew ↔ roundBase G ch rid + 2 ≤ rs r₀ pid₀ thr₀))
    (hWA_new : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), 0 < rid.val →
      roundBase G ch rid + 6 ≤ vNew → rs r₀ pid₀ thr₀ < roundBase G ch rid + 6 → m = barRoundA G ch rid)
    (hiffC : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      roundBase G ch rid + 7 ≤ vNew ↔ roundBase G ch rid + 7 ≤ rs r₀ pid₀ thr₀)
    (hWB_new : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      roundBase G ch rid + 10 ≤ vNew → rs r₀ pid₀ thr₀ < roundBase G ch rid + 10 → m = barRoundB G ch rid)
    (hiffRmw : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), thr₀ = thr0 hT →
      (ringRmwThresh G ch rid ≤ vNew ↔ ringRmwThresh G ch rid ≤ rs r₀ pid₀ thr₀))
    (hiffSig : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), thr₀ = thr0 hT →
      (ringRmwThresh G ch rid + 4 ≤ vNew ↔ ringRmwThresh G ch rid + 4 ≤ rs r₀ pid₀ thr₀)) :
    PTGeomInv G T hT persist vals s₀
      { mem := c.mem
        history := c.history ++ [Occurrence.issued (ringThr G r₀ pid₀ thr₀) (barWaitEm G T r₀ pid₀ thr₀ m)]
        pending := c.pending
        pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀) (some (.ready nextPC)) } := by
  let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ then vNew else rs r pid thr
  let occ := Occurrence.issued (ringThr G r₀ pid₀ thr₀) (barWaitEm G T r₀ pid₀ thr₀ m)
  have hall_m : ∀ thr : Fin T, m ≤ barArrOfStep G (rs r₀ pid₀ thr) :=
    all_arrived_of_sum_ge
      (fun t => barArrOfStep_le_waitPassed_succ G (rs r₀ pid₀ t))
      (fun t₁ t₂ => inv.barSync r₀ pid₀ t₁ t₂)
      hge_sum
  have hbarArr_eq : ∀ r pid thr, barArrOfStep G (rs' r pid thr) = barArrOfStep G (rs r pid thr) := fun r pid thr => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h; exact hbarArr
    · rfl
  have hext_cnt : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
    extendsRelease_issued_ne _ _ _ (fun k mo hacc _ => by simp [barWaitEm, Event.accesses, ctaBar] at hacc)
  have hrs_t0_rmw : ∀ r pid ch rid,
      (ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT) ↔ ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)) := fun r pid ch rid => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, ht⟩ := h; have hte : thr₀ = thr0 hT := ht.symm; subst hte; exact hiffRmw ch rid rfl
    · rfl
  have hrs_t0_sig : ∀ r pid ch rid,
      (ringRmwThresh G ch rid + 4 ≤ rs' r pid (thr0 hT) ↔ ringRmwThresh G ch rid + 4 ≤ rs r pid (thr0 hT)) := fun r pid ch rid => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, ht⟩ := h; have hte : thr₀ = thr0 hT := ht.symm; subst hte; exact hiffSig ch rid rfl
    · rfl
  have hrs_t0_ws : ∀ r pid ch rid,
      (roundBase G ch rid + 2 ≤ rs' r pid (thr0 hT) ↔ roundBase G ch rid + 2 ≤ rs r pid (thr0 hT)) := fun r pid ch rid => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, ht⟩ := h; have hte : thr₀ = thr0 hT := ht.symm; subst hte; exact hiffWS ch rid rfl
    · rfl
  have hrs_wf : ∀ r pid thr (ch : Fin G.nChunks),
      (ch.val * chunkStride G + 8 ≤ rs' r pid thr ↔ ch.val * chunkStride G + 8 ≤ rs r pid thr) := fun r pid thr ch => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h; exact hiffWF ch
    · rfl
  have hrs_c : ∀ r pid thr ch rid,
      (roundBase G ch rid + 7 ≤ rs' r pid thr ↔ roundBase G ch rid + 7 ≤ rs r pid thr) := fun r pid thr ch rid => by
    dsimp only [rs']; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h; exact hiffC ch rid
    · rfl
  refine ⟨ps, rs', {
    noPending := inv.noPending
    otherNone := fun a hnone => by
      have hne : a ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
        subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ thr₀).agent = none at hnone
        rw [ptGeomWho?_agent] at hnone; cases hnone
      dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a hnone
    psBound := inv.psBound
    rsBound := fun r pid thr => by
      dsimp only [rs']; split_ifs with h
      · exact hk_bound
      · exact inv.rsBound r pid thr
    prodPC := fun r ch p => by
      dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀)]
      exact inv.prodPC r ch p
    ringPC := fun r pid thr => by
      dsimp only [rs']
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
      · obtain ⟨rfl, rfl, rfl⟩ := h
        simp only [and_self, ↓reduceIte, Function.update_self]; exact hcur.symm
      · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
          obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
        simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
    ringNoWait0 := fun r pid thr ch => by
      dsimp only [rs']; split_ifs with h
      · exact hno0 ch
      · exact inv.ringNoWait0 r pid thr ch
    nonZeroSkip := fun r pid thr ch rid hne0 => by
      dsimp only [rs']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; exact hskip hne0 ch rid
      · exact inv.nonZeroSkip r pid thr ch rid hne0
    barCount := fun r pid => by
      change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
      rw [counterValue_append_issued]
      dsimp only [occ, barWaitEm, Event.bump?]
      change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _
      rw [inv.barCount r pid]
      exact Finset.sum_congr rfl fun thr _ => (hbarArr_eq r pid thr).symm
    barArrTrace := fun r pid thr => by
      rw [barArrivalsIn_append_len, hbarArr_eq, inv.barArrTrace r pid thr]
      simp [Occurrence.event?, barWaitEm, Event.bump?]
    barSync := fun r pid t₁ t₂ => by
      rw [hbarArr_eq]
      dsimp only [rs']
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ t₁ = thr₀
      · obtain ⟨rfl, rfl, rfl⟩ := h
        simp only [and_self, ↓reduceIte, hbarWP]
        exact hall_m t₂
      · simp only [h, ↓reduceIte]; exact inv.barSync r pid t₁ t₂
    prodState := fun r ch => by
      rcases inv.prodState r ch with
        ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
      · exact .inl ⟨h1, h2, h3, h4, extendsRelease_all_append h5 (hext_cnt r ch),
          fun p => forall_ne_append (h6 p) (by intro he; simp [flagSetEm, barWaitEm] at he)⟩
      · exact .inr ⟨h1, pL, h2, h3, h4, h5,
          ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
           extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
           fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
          fun hne7 => extendsRelease_all_append (hrel7 hne7) (hext_cnt r ch),
          fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
            fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; simp [flagSetEm, barWaitEm] at h2'⟩,
          fun h47 p' => forall_ne_append (hflN h47 p') (by intro he; simp [flagSetEm, barWaitEm] at he)⟩
    prodMilestones := fun r ch p => by
      obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
      refine ⟨fun h => exists_append_old (m1 h),
        fun hne h0 => forall_ne_append (m2 hne h0) (fun he => Occurrence.noConfusion he),
        fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
        fun h => exists_append_old (m4 h),
        fun h => forall_ne_append (m5 h) (by intro he; simp [cntRmwEm, barWaitEm] at he),
        fun h => forall_ne_append (m6 h) (fun he => Occurrence.noConfusion he),
        uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
    ringState := fun r ch rid => by
      have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
          (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
        congr 1; ext pid; simp [hrs_t0_rmw]
      dsimp only; rw [hcard]
      rcases inv.ringState r ch rid with
        ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
      · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (by intro he; simp [sigSetEm, barWaitEm] at he)⟩
        rcases h2 pid with hlt | hge
        · exact .inl (by have := hrs_t0_rmw r pid ch rid; omega)
        · exact .inr ((hrs_t0_sig r pid ch rid).mpr hge)
      · refine .inr ⟨h1, pidL, fun pid hne => (hrs_t0_sig r pid ch rid).mpr (h2 pid hne), h3,
          ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
           fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
        rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
        · exact .inl ⟨by have := hrs_t0_sig r pidL ch rid; omega, hm0,
            fun pid => forall_ne_append (hns pid) (by intro he; simp [sigSetEm, barWaitEm] at he)⟩
        · exact .inr ⟨(hrs_t0_sig r pidL ch rid).mpr hge4, hm1, iS,
            by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
            fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; simp [sigSetEm, barWaitEm] at h2'⟩
    ringMilestones := fun r pid thr ch rid => by
      obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
      refine ⟨fun h => exists_append_old (m1 ((hrs_wf r pid thr ch).mp h)),
        fun hpos h => exists_append_old (m2 hpos ((hrs_t0_ws r pid ch rid).mp h)),
        fun hpos h => ?_,
        fun h => exists_append_old (m4 ((hrs_c r pid thr ch rid).mp h)),
        fun hne h => forall_ne_append (m5 hne (by have := hrs_c r pid thr ch rid; omega)) (fun he => Occurrence.noConfusion he),
        fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
        fun h => ?_,
        fun h => exists_append_old (m8 ((hrs_t0_rmw r pid ch rid).mp h)),
        fun h => forall_ne_append (m9 (by have := hrs_t0_rmw r pid ch rid; omega)) (by intro he; simp [rsCntRmwEm, barWaitEm] at he)⟩
      · by_cases h' : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
        · obtain ⟨rfl, rfl, rfl⟩ := h'
          dsimp only [rs'] at h; simp only [and_self, ↓reduceIte] at h
          by_cases hold : roundBase G ch rid + 6 ≤ rs r pid thr
          · exact exists_append_old (m3 hpos hold)
          · have hm_eq := hWA_new ch rid hpos h (by omega)
            subst hm_eq
            exact ⟨c.history.length, by simp⟩
        · dsimp only [rs'] at h; simp only [h', ↓reduceIte] at h
          exact exists_append_old (m3 hpos h)
      · by_cases h' : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
        · obtain ⟨rfl, rfl, rfl⟩ := h'
          dsimp only [rs'] at h; simp only [and_self, ↓reduceIte] at h
          by_cases hold : roundBase G ch rid + 10 ≤ rs r pid thr
          · exact exists_append_old (m7 hold)
          · have hm_eq := hWB_new ch rid h (by omega)
            subst hm_eq
            exact ⟨c.history.length, by simp⟩
        · dsimp only [rs'] at h; simp only [h', ↓reduceIte] at h
          exact exists_append_old (m7 h)
    flagImpliesProd := fun r pid thr ch h =>
      inv.flagImpliesProd r pid thr ch ((hrs_wf r pid thr ch).mp h)
    sigImpliesPrev := fun r pid ch rid hpos h pid' =>
      (hrs_t0_rmw (G.ringPrev r) pid' ch ⟨rid.val - 1, by have := rid.isLt; omega⟩).mpr
        (inv.sigImpliesPrev r pid ch rid hpos ((hrs_t0_ws r pid ch rid).mp h) pid')
    histClass := fun i x hix => by
      rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
      · exact (inv.histClass i x hi).append hlt
      · exact orR2 (orR2 (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, thr₀, m, hm_pos, rfl⟩)))))
    gemmVal := inv.gemmVal
    symmVal := fun r pid thr ch rid hlt t cl hp ht hge =>
      inv.symmVal r pid thr ch rid hlt t cl hp ht ((hrs_c r pid thr ch rid).mp hge)
    outVal := fun r pid thr ch t cl hp ht hge =>
      inv.outVal r pid thr ch t cl hp ht ((hrs_c r pid thr ch _).mp hge)
    frame := inv.frame }⟩

/-! ## 3. Main Step Preservation (`ptGeomInv_step`, `ptGeomInv_run`) -/

/-- Preservation of `PTGeomInv` across any signed `Dist.step` of `ringPTGeomLaunch`. -/
private theorem ptGeomInv_step_prod_seg {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c : Config (RingPTPC G)}
    {ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {pc : RingPTPC G} {seg : Segment} {mem' : DistState}
    (r₀ : Fin G.numRanks) (ch₀ : Fin G.nChunks) (p₀ : Fin G.numProdPerChunk)
    (atPC : c.pc (prodAgent G r₀ ch₀ p₀) = some (.ready pc))
    (code : seg = ((ringPTGeomLaunch G T hT persist reach w vals).program (prodAgent G r₀ ch₀ p₀)).segment pc)
    (success : seg.run c.mem = some mem') :
    PTGeomInv G T hT persist vals s₀
      { mem := mem'
        history := c.history ++ [Occurrence.segment (prodAgent G r₀ ch₀ p₀) (seg.reads c.mem) (seg.writes c.mem)]
        pending := c.pending
        pc := Function.update c.pc (prodAgent G r₀ ch₀ p₀)
          (((ringPTGeomLaunch G T hT persist reach w vals).program (prodAgent G r₀ ch₀ p₀)).next pc c.mem).cursor } := by
  rw [ringPTGeomLaunch_prog_prod] at code ⊢
  have hpc := inv.prodPC r₀ ch₀ p₀; rw [atPC] at hpc
  have hbd := inv.psBound r₀ ch₀ p₀
  rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ | _
  · -- ps = 0: prodStore → 1
    rw [hv] at hpc; simp only [prodCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc
    subst hpc
    dsimp only [prodProg] at code success ⊢
    subst code
    simp only [prodStoreSeg, mkThreadGlobalSeg, Option.some.injEq] at success ⊢
    subst success
    let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 1 else ps r ch p
    let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ (prodWriteSet G r₀ ch₀ p₀)
    have hdec_ne : ∀ addr : Addr, addr.region ≠ "gemm_out" → decodeGemm G r₀ ch₀ p₀ addr = none :=
      fun addr hne => by simp [decodeGemm, hne]
    have hps_ge2 : ∀ r ch p, 2 ≤ ps' r ch p ↔ 2 ≤ ps r ch p := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    have hps_eq7 : ∀ r ch p, ps' r ch p = 7 ↔ ps r ch p = 7 := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    have hps_eq47 : ∀ r ch p, (ps' r ch p = 4 ∨ ps' r ch p = 7) ↔ (ps r ch p = 4 ∨ ps r ch p = 7) := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    refine ⟨ps', rs, {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
          subst he; change ptGeomWho? G T (PTGeomWho.prod (T := T) r₀ ch₀ p₀).agent = none at hnone
          rw [ptGeomWho?_agent] at hnone; cases hnone
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
      psBound := fun r ch p => by dsimp only [ps']; split_ifs; omega; exact inv.psBound r ch p
      rsBound := inv.rsBound
      prodPC := fun r ch p => by
        dsimp only [ps']
        by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, Next.cursor, prodCursorAt]
        · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
          simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.prodPC r ch p
      ringPC := fun r pid thr => by
        dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr).symm]
        exact inv.ringPC r pid thr
      ringNoWait0 := inv.ringNoWait0
      nonZeroSkip := inv.nonZeroSkip
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
        rw [counterValue_append_segment]; exact inv.barCount r pid
      barArrTrace := fun r pid thr => by
        rw [barArrivalsIn_append_len, inv.barArrTrace r pid thr]; simp [Occurrence.event?]
      barSync := inv.barSync
      prodState := fun r ch => by
        have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p).card =
            (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card := by
          congr 1; ext p; simp [hps_ge2]
        dsimp only; rw [hcard]; simp only [hdec_ne (G.cntAddr r ch) (by simp [cntAddr]), hdec_ne (G.flagAddr r ch) (by simp [flagAddr]), Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
        rcases inv.prodState r ch with
          ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
        · refine .inl ⟨h1, fun p => ?_, h3, h4,
            extendsRelease_all_append h5 (extendsRelease_seg_ne _ _ _ _ (cntAddr_not_in_prodWriteSet G r₀ r ch₀ ch p₀)),
            fun p => forall_ne_append (h6 p) (fun he => Occurrence.noConfusion he)⟩
          dsimp only [ps']; split_ifs with h
          · exact .inr (.inl rfl)
          · exact h2 p
        · have hneL : ¬ (r = r₀ ∧ ch = ch₀ ∧ pL = p₀) := by
            rintro ⟨rfl, rfl, rfl⟩; rcases h2 with h | h | h | h <;> omega
          have hne_all : ∀ p, ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := fun p => by
            rintro ⟨rfl, rfl, rfl⟩
            by_cases he : p = pL
            · subst he; exact hneL ⟨rfl, rfl, rfl⟩
            · rcases h3 p he with h | h <;> omega
          refine .inr ⟨h1, pL, by simpa [ps', hneL] using h2, fun p hp => by simpa [ps', hne_all p] using h3 p hp,
            by simpa [ps', hneL] using h4, by simpa [ps', hneL] using h5,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
             fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
            fun hne7 => extendsRelease_all_append (hrel7 (by simpa [hps_eq7] using hne7))
              (extendsRelease_seg_ne _ _ _ _ (cntAddr_not_in_prodWriteSet G r₀ r ch₀ ch p₀)),
            fun h47 => let ⟨iF, hiF, huF⟩ := hflY ((hps_eq47 r ch pL).mp h47);
              ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
               fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; cases h2'⟩,
            fun h47 p' => forall_ne_append (hflN (by simpa [hps_eq47] using h47) p') (fun he => Occurrence.noConfusion he)⟩
      prodMilestones := fun r ch p => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
        by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := h
          refine ⟨fun _ => ⟨c.history.length, by simp [prodWriteSet]⟩,
            fun _ h0 => by dsimp only [ps'] at h0; simp at h0,
            fun hne => uniq_append_fresh (m2 hne hv),
            fun h => by dsimp only [ps'] at h; simp at h,
            fun _ => forall_ne_append (m5 (by omega)) (fun he => Occurrence.noConfusion he),
            fun _ => forall_ne_append (m6 (by omega)) (fun he => by
              have hw := (Occurrence.segment.inj he).2.2; have hmem : G.cntAddr r ch ∈ prodResetSet G r ch := by simp [prodResetSet]
              rw [hw] at hmem; exact cntAddr_not_in_prodWriteSet G r r ch ch p hmem),
            uniq_append_ne m7 (fun he => by
              have hw := (Occurrence.segment.inj he).2.2; have hmem : G.cntAddr r ch ∈ prodResetSet G r ch := by simp [prodResetSet]
              rw [hw] at hmem; exact cntAddr_not_in_prodWriteSet G r r ch ch p hmem)⟩
        · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
          dsimp only [ps']; simp only [h, ↓reduceIte]
          refine ⟨fun h1 => exists_append_old (m1 h1),
            fun hneW h0 => forall_ne_append (m2 hneW h0) (fun he => hne (Occurrence.segment.inj he).1),
            fun hneW => uniq_append_ne (m3 hneW) (fun he => hne (Occurrence.segment.inj he).1),
            fun h2 => exists_append_old (m4 h2),
            fun hlt => forall_ne_append (m5 hlt) (fun he => Occurrence.noConfusion he),
            fun h7 => forall_ne_append (m6 h7) (fun he => hne (Occurrence.segment.inj he).1),
            uniq_append_ne m7 (fun he => hne (Occurrence.segment.inj he).1)⟩
      ringState := fun r ch rid => by
        dsimp only
        simp only [hdec_ne (G.rsCntAddr r ch (G.ringSegment r rid)) (by simp [rsCntAddr]), hdec_ne (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (by simp [symmSigAddr]), Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
        rcases inv.ringState r ch rid with
          ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
        · exact .inl ⟨h1, h2, h3, h4, fun pid => forall_ne_append (h5 pid) (fun he => Occurrence.noConfusion he)⟩
        · refine .inr ⟨h1, pidL, h2, h3,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
          rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
          · exact .inl ⟨hlt4, hm0, fun pid => forall_ne_append (hns pid) (fun he => Occurrence.noConfusion he)⟩
          · exact .inr ⟨hge4, hm1, iS, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
              fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; cases h2'⟩
      ringMilestones := fun r pid thr ch rid => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
        refine ⟨fun h => exists_append_old (m1 h), fun hpos h => exists_append_old (m2 hpos h),
          fun hpos h => exists_append_old (m3 hpos h), fun h => exists_append_old (m4 h),
          fun hne h => forall_ne_append (m5 hne h) (fun he => (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr) (Occurrence.segment.inj he).1.symm),
          fun hne => uniq_append_ne (m6 hne) (fun he => (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr) (Occurrence.segment.inj he).1.symm),
          fun h => exists_append_old (m7 h), fun h => exists_append_old (m8 h),
          fun h => forall_ne_append (m9 h) (fun he => Occurrence.noConfusion he)⟩
      flagImpliesProd := fun r pid thr ch h p => (hps_ge2 r ch p).mpr (inv.flagImpliesProd r pid thr ch h p)
      sigImpliesPrev := inv.sigImpliesPrev
      histClass := fun i x hix => by
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨_, rfl⟩
        · exact (inv.histClass i x hi).append hlt
        · exact Or.inl ⟨r₀, ch₀, p₀, rfl⟩
      gemmVal := fun r seg t slot ch cl hge => by
        dsimp only [ps'] at hge ⊢
        by_cases h : r = r₀ ∧ ch = ch₀ ∧ G.prodOwnerCta seg t slot cl = p₀
        · obtain ⟨rfl, rfl, hown⟩ := h
          have hd : decodeGemm G r ch p₀ (G.gemmAddr r seg t slot ch cl) = some (seg, t, slot, cl) :=
            decodeGemm_eq_some_iff.mpr ⟨rfl, hown⟩
          simp [hd]
        · have hd : decodeGemm G r₀ ch₀ p₀ (G.gemmAddr r seg t slot ch cl) = none := by
            cases hd' : decodeGemm G r₀ ch₀ p₀ (G.gemmAddr r seg t slot ch cl) with
            | none => rfl
            | some u =>
              rcases u with ⟨seg', t', s', cl'⟩
              obtain ⟨haddr, hown⟩ := decodeGemm_eq_some_iff.mp hd'
              obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ := G.gemmAddr_inj haddr
              exact (h ⟨rfl, rfl, hown⟩).elim
          simp only [h, ↓reduceIte] at hge
          simp only [hd, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
          exact inv.gemmVal r seg t slot ch cl hge
      symmVal := fun r pid thr ch rid hlt t cl hp ht hge => by
        dsimp only
        simp only [hdec_ne (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl) (by simp [symmBufAddr]), Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
        exact inv.symmVal r pid thr ch rid hlt t cl hp ht hge
      outVal := fun r pid thr ch t cl hp ht hge => by
        dsimp only
        simp only [hdec_ne (G.outAddr r t ch cl) (by simp [outAddr]), Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
        exact inv.outVal r pid thr ch t cl hp ht hge
      frame := fun p hnot => by
        dsimp only
        cases hd : decodeGemm G r₀ ch₀ p₀ p with
        | none => simp [inv.frame p hnot]
        | some u =>
          rcases u with ⟨seg, t, slot, cl⟩
          exact (hnot (Or.inl ⟨r₀, seg, t, slot, ch₀, cl, (decodeGemm_eq_some_iff.mp hd).1⟩)).elim }⟩
  · rw [hv] at hpc; simp [prodCursorAt] at hpc
  · -- ps = 2: prodSetFlag → 3 (idle segment)
    rw [hv] at hpc; simp only [prodCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc
    subst hpc; dsimp only [prodProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 3 else ps r ch p
    let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ ∅
    have hps_ge2 : ∀ r ch p, 2 ≤ ps' r ch p ↔ 2 ≤ ps r ch p := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    have hps_eq7 : ∀ r ch p, ps' r ch p = 7 ↔ ps r ch p = 7 := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    have hps_eq47 : ∀ r ch p, (ps' r ch p = 4 ∨ ps' r ch p = 7) ↔ (ps r ch p = 4 ∨ ps r ch p = 7) := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    refine ⟨ps', rs, {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
          subst he; change ptGeomWho? G T (PTGeomWho.prod (T := T) r₀ ch₀ p₀).agent = none at hnone
          rw [ptGeomWho?_agent] at hnone; cases hnone
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
      psBound := fun r ch p => by dsimp only [ps']; split_ifs; omega; exact inv.psBound r ch p
      rsBound := inv.rsBound
      prodPC := fun r ch p => by
        dsimp only [ps']
        by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, Next.cursor, prodCursorAt]
        · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
          simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.prodPC r ch p
      ringPC := fun r pid thr => by
        dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr).symm]
        exact inv.ringPC r pid thr
      ringNoWait0 := inv.ringNoWait0
      nonZeroSkip := inv.nonZeroSkip
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
        rw [counterValue_append_segment]; exact inv.barCount r pid
      barArrTrace := fun r pid thr => by
        rw [barArrivalsIn_append_len, inv.barArrTrace r pid thr]; simp [Occurrence.event?]
      barSync := inv.barSync
      prodState := fun r ch => by
        have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p).card =
            (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card := by
          congr 1; ext p; simp [hps_ge2]
        dsimp only; rw [hcard]
        rcases inv.prodState r ch with
          ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
        · have hne : ∀ p, ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := fun p => by
            rintro ⟨rfl, rfl, rfl⟩; rcases h2 p with h | h | h | h <;> omega
          exact .inl ⟨h1, fun p => by simpa [ps', hne p] using h2 p, h3, h4,
            extendsRelease_all_append h5 (extendsRelease_seg_ne _ ∅ ∅ _ (by simp)),
            fun p => forall_ne_append (h6 p) (fun he => Occurrence.noConfusion he)⟩
        · refine .inr ⟨h1, pL, ?_, fun p hp => ?_, by simpa [hps_eq7] using h4, by simpa [hps_eq47] using h5,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
             fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
            fun hne7 => extendsRelease_all_append (hrel7 (by simpa [hps_eq7] using hne7)) (extendsRelease_seg_ne _ ∅ ∅ _ (by simp)),
            fun h47 => let ⟨iF, hiF, huF⟩ := hflY ((hps_eq47 r ch pL).mp h47);
              ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
               fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; cases h2'⟩,
            fun h47 p' => forall_ne_append (hflN (by simpa [hps_eq47] using h47) p') (fun he => Occurrence.noConfusion he)⟩
          · dsimp only [ps']; split_ifs with h
            · exact .inr (.inl rfl)
            · exact h2
          · dsimp only [ps']; split_ifs with h
            · obtain ⟨rfl, rfl, rfl⟩ := h; rcases h3 p hp with h' | h' <;> omega
            · exact h3 p hp
      prodMilestones := fun r ch p => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
        have hge1 : 1 ≤ ps' r ch p ↔ 1 ≤ ps r ch p := by
          dsimp only [ps']; split_ifs with h
          · obtain ⟨rfl, rfl, rfl⟩ := h; omega
          · rfl
        have heq0 : ps' r ch p = 0 ↔ ps r ch p = 0 := by
          dsimp only [ps']; split_ifs with h
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [hv]
          · rfl
        refine ⟨fun h => exists_append_old (m1 (hge1.mp h)),
          fun hne h0 => forall_ne_append (m2 hne (heq0.mp h0)) (fun he => by have hw := (Occurrence.segment.inj he).2.2; obtain ⟨a, ha⟩ := hne; rw [hw] at ha; exact ha),
          fun hne => uniq_append_ne (m3 hne) (fun he => by have hw := (Occurrence.segment.inj he).2.2; obtain ⟨a, ha⟩ := hne; rw [hw] at ha; exact ha),
          fun h => exists_append_old (m4 ((hps_ge2 r ch p).mp h)),
          fun h => forall_ne_append (m5 (by have := hps_ge2 r ch p; omega)) (fun he => Occurrence.noConfusion he),
          fun h => forall_ne_append (m6 (by have := hps_eq7 r ch p; omega))
            (fun he => by have hw := (Occurrence.segment.inj he).2.2; have hmem : G.cntAddr r ch ∈ prodResetSet G r ch := (by simp [prodResetSet]); rw [hw] at hmem; exact hmem),
          uniq_append_ne m7 (fun he => by have hw := (Occurrence.segment.inj he).2.2; have hmem : G.cntAddr r ch ∈ prodResetSet G r ch := (by simp [prodResetSet]); rw [hw] at hmem; exact hmem)⟩
      ringState := fun r ch rid => by
        rcases inv.ringState r ch rid with
          ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
        · exact .inl ⟨h1, h2, h3, h4, fun pid => forall_ne_append (h5 pid) (fun he => Occurrence.noConfusion he)⟩
        · refine .inr ⟨h1, pidL, h2, h3,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
          rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
          · exact .inl ⟨hlt4, hm0, fun pid => forall_ne_append (hns pid) (fun he => Occurrence.noConfusion he)⟩
          · exact .inr ⟨hge4, hm1, iS, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
              fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; cases h2'⟩
      ringMilestones := fun r pid thr ch rid => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
        refine ⟨fun h => exists_append_old (m1 h), fun hpos h => exists_append_old (m2 hpos h),
          fun hpos h => exists_append_old (m3 hpos h), fun h => exists_append_old (m4 h),
          fun hne h => forall_ne_append (m5 hne h) (fun he => (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr) (Occurrence.segment.inj he).1.symm),
          fun hne => uniq_append_ne (m6 hne) (fun he => (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr) (Occurrence.segment.inj he).1.symm),
          fun h => exists_append_old (m7 h), fun h => exists_append_old (m8 h),
          fun h => forall_ne_append (m9 h) (fun he => Occurrence.noConfusion he)⟩
      flagImpliesProd := fun r pid thr ch h p => (hps_ge2 r ch p).mpr (inv.flagImpliesProd r pid thr ch h p)
      sigImpliesPrev := inv.sigImpliesPrev
      histClass := fun i x hix => by
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨_, rfl⟩
        · exact (inv.histClass i x hi).append hlt
        · exact orR2 (orR2 (orR2 (orR2 (orR2 (Or.inr (Or.inr ⟨_, rfl⟩))))))
      gemmVal := fun r seg t slot ch cl hge => inv.gemmVal r seg t slot ch cl (by
        dsimp only [ps'] at hge
        split_ifs at hge with h
        · obtain ⟨rfl, rfl, hown⟩ := h; rw [hown] at *; omega
        · exact hge)
      symmVal := inv.symmVal
      outVal := inv.outVal
      frame := inv.frame }⟩
  · rw [hv] at hpc; simp [prodCursorAt] at hpc
  · -- ps = 4: prodResetCnt → 7
    rw [hv] at hpc; simp only [prodCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc
    subst hpc; dsimp only [prodProg] at code success ⊢; subst code
    simp only [prodResetSeg, mkThreadGlobalSeg, Option.some.injEq] at success ⊢
    subst success
    rcases inv.prodState r₀ ch₀ with
      ⟨_, hvals, _⟩ | ⟨hdone0, pL0, hpl0, hoth0, _, hfl0, ⟨iL0, hiL0, hrelL0, hallL0⟩, _, hflY0, _⟩
    · rcases hvals p₀ with h | h | h | h <;> omega
    have hp0_eq : p₀ = pL0 := by by_contra hne; rcases hoth0 p₀ hne with h | h <;> omega
    subst hp0_eq
    let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 7 else ps r ch p
    let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ (prodResetSet G r₀ ch₀)
    have hps_ge2 : ∀ r ch p, 2 ≤ ps' r ch p ↔ 2 ≤ ps r ch p := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    have hps_eq47 : ∀ r ch p, (ps' r ch p = 4 ∨ ps' r ch p = 7) ↔ (ps r ch p = 4 ∨ ps r ch p = 7) := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; simp [hv]
      · rfl
    have hcell_ne : ∀ addr, addr ≠ G.cntAddr r₀ ch₀ →
        (if (addr == G.cntAddr r₀ ch₀) = true then MemCell.of .nat 0 else c.mem.cell addr) = c.mem.cell addr :=
      fun addr hne => by simp [hne]
    refine ⟨ps', rs, {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
          subst he; change ptGeomWho? G T (PTGeomWho.prod (T := T) r₀ ch₀ p₀).agent = none at hnone
          rw [ptGeomWho?_agent] at hnone; cases hnone
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
      psBound := fun r ch p => by dsimp only [ps']; split_ifs; omega; exact inv.psBound r ch p
      rsBound := inv.rsBound
      prodPC := fun r ch p => by
        dsimp only [ps']
        by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, Next.cursor, prodCursorAt]
        · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
          simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.prodPC r ch p
      ringPC := fun r pid thr => by
        dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr).symm]
        exact inv.ringPC r pid thr
      ringNoWait0 := inv.ringNoWait0
      nonZeroSkip := inv.nonZeroSkip
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
        rw [counterValue_append_segment]; exact inv.barCount r pid
      barArrTrace := fun r pid thr => by
        rw [barArrivalsIn_append_len, inv.barArrTrace r pid thr]; simp [Occurrence.event?]
      barSync := inv.barSync
      prodState := fun r ch => by
        have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p).card =
            (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card := by
          congr 1; ext p; simp [hps_ge2]
        dsimp only; rw [hcard]
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · obtain ⟨rfl, rfl⟩ := hrc
          refine .inr ⟨hdone0, p₀, .inr (.inr (.inr (by simp [ps']))),
            fun p hp => by simp [ps', hp]; exact hoth0 p hp,
            by simp [ps'], by rw [hcell_ne (G.flagAddr r ch) (by intro h; have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)]; simpa [ps', hv] using hfl0,
            ⟨iL0, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL0).1]; exact hiL0,
             extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL0).1 hrelL0,
             fun p' => let ⟨j, hjle, hj⟩ := hallL0 p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
            fun hne7 => by simp [ps'] at hne7,
            fun _ => let ⟨iF, hiF, huF⟩ := hflY0 (.inl hv);
              ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
               fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; cases h2'⟩,
            fun h47 => by simp [ps'] at h47⟩
        · have hne_addr : G.cntAddr r ch ≠ G.cntAddr r₀ ch₀ := fun he => by
            obtain ⟨rfl, rfl⟩ := G.cntAddr_inj he; exact hrc ⟨rfl, rfl⟩
          have hext : occ.extendsRelease (.word (G.cntAddr r ch)) :=
            extendsRelease_seg_ne _ _ _ _ (by simp [prodResetSet, hne_addr])
          have hps_eq : ∀ p, ps' r ch p = ps r ch p := fun p => by
            dsimp only [ps']; split_ifs with h; exact (hrc ⟨h.1, h.2.1⟩).elim; rfl
          rw [hcell_ne (G.cntAddr r ch) hne_addr,
              hcell_ne (G.flagAddr r ch) (by intro h; have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)]
          rcases inv.prodState r ch with
            ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
          · exact .inl ⟨h1, fun p => by rw [hps_eq]; exact h2 p, h3, h4,
              extendsRelease_all_append h5 hext, fun p => forall_ne_append (h6 p) (fun he => Occurrence.noConfusion he)⟩
          · exact .inr ⟨h1, pL, by rw [hps_eq]; exact h2, fun p hp => by rw [hps_eq]; exact h3 p hp,
              by rw [hps_eq]; exact h4, by rw [hps_eq]; exact h5,
              ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
               extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
               fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
              fun hne7 => extendsRelease_all_append (hrel7 (by rwa [hps_eq] at hne7)) hext,
              fun h47 => let ⟨iF, hiF, huF⟩ := hflY (by rwa [hps_eq] at h47);
                ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
                 fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; cases h2'⟩,
              fun h47 p' => forall_ne_append (hflN (by rwa [hps_eq] at h47) p') (fun he => Occurrence.noConfusion he)⟩
      prodMilestones := fun r ch p => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
        by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := h
          refine ⟨fun _ => exists_append_old (m1 (by omega)),
            fun _ h0 => by dsimp only [ps'] at h0; simp at h0,
            fun hne => uniq_append_ne (m3 hne) (fun he => by
              have hw := (Occurrence.segment.inj he).2.2; have hmem : G.cntAddr r ch ∈ ({a | (a == G.cntAddr r ch) = true} : Set Addr) := by simp
              rw [← hw] at hmem; exact cntAddr_not_in_prodWriteSet G r r ch ch p hmem),
            fun _ => exists_append_old (m4 (by omega)),
            fun hlt => by dsimp only [ps'] at hlt; simp at hlt,
            fun h7 => by dsimp only [ps'] at h7; simp at h7,
            uniq_append_fresh (m6 (by omega))⟩
        · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
          dsimp only [ps']; simp only [h, ↓reduceIte]
          refine ⟨fun h1 => exists_append_old (m1 h1),
            fun hneW h0 => forall_ne_append (m2 hneW h0) (fun he => hne (Occurrence.segment.inj he).1),
            fun hneW => uniq_append_ne (m3 hneW) (fun he => hne (Occurrence.segment.inj he).1),
            fun h2 => exists_append_old (m4 h2),
            fun hlt => forall_ne_append (m5 hlt) (fun he => Occurrence.noConfusion he),
            fun h7 => forall_ne_append (m6 h7) (fun he => hne (Occurrence.segment.inj he).1),
            uniq_append_ne m7 (fun he => hne (Occurrence.segment.inj he).1)⟩
      ringState := fun r ch rid => by
        dsimp only
        rw [hcell_ne (G.rsCntAddr r ch (G.ringSegment r rid)) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this),
            hcell_ne (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (by intro h; have := congrArg Addr.region h; simp [symmSigAddr, cntAddr] at this)]
        rcases inv.ringState r ch rid with
          ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
        · exact .inl ⟨h1, h2, h3, h4, fun pid => forall_ne_append (h5 pid) (fun he => Occurrence.noConfusion he)⟩
        · refine .inr ⟨h1, pidL, h2, h3,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
          rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
          · exact .inl ⟨hlt4, hm0, fun pid => forall_ne_append (hns pid) (fun he => Occurrence.noConfusion he)⟩
          · exact .inr ⟨hge4, hm1, iS, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
              fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; cases h2'⟩
      ringMilestones := fun r pid thr ch rid => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
        refine ⟨fun h => exists_append_old (m1 h), fun hpos h => exists_append_old (m2 hpos h),
          fun hpos h => exists_append_old (m3 hpos h), fun h => exists_append_old (m4 h),
          fun hne h => forall_ne_append (m5 hne h) (fun he => (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr) (Occurrence.segment.inj he).1.symm),
          fun hne => uniq_append_ne (m6 hne) (fun he => (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr) (Occurrence.segment.inj he).1.symm),
          fun h => exists_append_old (m7 h), fun h => exists_append_old (m8 h),
          fun h => forall_ne_append (m9 h) (fun he => Occurrence.noConfusion he)⟩
      flagImpliesProd := fun r pid thr ch h p => (hps_ge2 r ch p).mpr (inv.flagImpliesProd r pid thr ch h p)
      sigImpliesPrev := inv.sigImpliesPrev
      histClass := fun i x hix => by
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
        · exact (inv.histClass i x hi).append hlt
        · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iL0, (List.getElem?_eq_some_iff.mp hiL0).1, ?_, ?_, ?_⟩)))
          · rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL0).1]; exact hiL0
          · exact extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL0).1 hrelL0
          · intro p'; obtain ⟨j, hjle, hj⟩ := hallL0 p'
            exact ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩
      gemmVal := fun r seg t slot ch cl hge => by
        dsimp only
        rw [hcell_ne (G.gemmAddr r seg t slot ch cl) (by intro h; have := congrArg Addr.region h; simp [gemmAddr, cntAddr] at this)]
        refine inv.gemmVal r seg t slot ch cl ?_
        dsimp only [ps'] at hge
        split_ifs at hge with h
        · obtain ⟨rfl, rfl, hown⟩ := h; rw [hown] at *; omega
        · exact hge
      symmVal := fun r pid thr ch rid hlt t cl hp ht hge => by
        dsimp only
        rw [hcell_ne (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl) (by intro h; have := congrArg Addr.region h; simp [symmBufAddr, cntAddr] at this)]
        exact inv.symmVal r pid thr ch rid hlt t cl hp ht hge
      outVal := fun r pid thr ch t cl hp ht hge => by
        dsimp only
        rw [hcell_ne (G.outAddr r t ch cl) (by intro h; have := congrArg Addr.region h; simp [outAddr, cntAddr] at this)]
        exact inv.outVal r pid thr ch t cl hp ht hge
      frame := fun p hnot => by
        dsimp only
        rw [hcell_ne p (fun h => hnot (Or.inr (Or.inl ⟨r₀, ch₀, h⟩)))]
        exact inv.frame p hnot }⟩
  · -- ps = 5: prodDone → 6 (idle segment)
    rw [hv] at hpc; simp only [prodCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc
    subst hpc; dsimp only [prodProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 6 else ps r ch p
    let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ ∅
    have hps_ge2 : ∀ r ch p, 2 ≤ ps' r ch p ↔ 2 ≤ ps r ch p := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    have hps_eq7 : ∀ r ch p, ps' r ch p = 7 ↔ ps r ch p = 7 := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    have hps_eq47 : ∀ r ch p, (ps' r ch p = 4 ∨ ps' r ch p = 7) ↔ (ps r ch p = 4 ∨ ps r ch p = 7) := fun r ch p => by
      dsimp only [ps']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; omega
      · rfl
    refine ⟨ps', rs, {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
          subst he; change ptGeomWho? G T (PTGeomWho.prod (T := T) r₀ ch₀ p₀).agent = none at hnone
          rw [ptGeomWho?_agent] at hnone; cases hnone
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
      psBound := fun r ch p => by dsimp only [ps']; split_ifs; omega; exact inv.psBound r ch p
      rsBound := inv.rsBound
      prodPC := fun r ch p => by
        dsimp only [ps']
        by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, Next.cursor, prodCursorAt]
        · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
          simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.prodPC r ch p
      ringPC := fun r pid thr => by
        dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr).symm]
        exact inv.ringPC r pid thr
      ringNoWait0 := inv.ringNoWait0
      nonZeroSkip := inv.nonZeroSkip
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
        rw [counterValue_append_segment]; exact inv.barCount r pid
      barArrTrace := fun r pid thr => by
        rw [barArrivalsIn_append_len, inv.barArrTrace r pid thr]; simp [Occurrence.event?]
      barSync := inv.barSync
      prodState := fun r ch => by
        have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p).card =
            (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card := by
          congr 1; ext p; simp [hps_ge2]
        dsimp only; rw [hcard]
        rcases inv.prodState r ch with
          ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
        · exact .inl ⟨h1, fun p => by dsimp only [ps']; split_ifs; exact .inr (.inr (.inr rfl)); exact h2 p,
            h3, h4, extendsRelease_all_append h5 (extendsRelease_seg_ne _ ∅ ∅ _ (by simp)),
            fun p => forall_ne_append (h6 p) (fun he => Occurrence.noConfusion he)⟩
        · have hneL : ¬ (r = r₀ ∧ ch = ch₀ ∧ pL = p₀) := by
            rintro ⟨rfl, rfl, rfl⟩; rcases h2 with h | h | h | h <;> omega
          exact .inr ⟨h1, pL, by simpa [ps', hneL] using h2,
            fun p hp => by dsimp only [ps']; split_ifs; exact .inr rfl; exact h3 p hp,
            by simpa [hps_eq7] using h4, by simpa [hps_eq47] using h5,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
             fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
            fun hne7 => extendsRelease_all_append (hrel7 (by simpa [hps_eq7] using hne7)) (extendsRelease_seg_ne _ ∅ ∅ _ (by simp)),
            fun h47 => let ⟨iF, hiF, huF⟩ := hflY ((hps_eq47 r ch pL).mp h47);
              ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
               fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; cases h2'⟩,
            fun h47 p' => forall_ne_append (hflN (by simpa [hps_eq47] using h47) p') (fun he => Occurrence.noConfusion he)⟩
      prodMilestones := fun r ch p => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
        have hge1 : 1 ≤ ps' r ch p ↔ 1 ≤ ps r ch p := by
          dsimp only [ps']; split_ifs with h
          · obtain ⟨rfl, rfl, rfl⟩ := h; omega
          · rfl
        have heq0 : ps' r ch p = 0 ↔ ps r ch p = 0 := by
          dsimp only [ps']; split_ifs with h
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [hv]
          · rfl
        refine ⟨fun h => exists_append_old (m1 (hge1.mp h)),
          fun hne h0 => forall_ne_append (m2 hne (heq0.mp h0)) (fun he => by have hw := (Occurrence.segment.inj he).2.2; obtain ⟨a, ha⟩ := hne; rw [hw] at ha; exact ha),
          fun hne => uniq_append_ne (m3 hne) (fun he => by have hw := (Occurrence.segment.inj he).2.2; obtain ⟨a, ha⟩ := hne; rw [hw] at ha; exact ha),
          fun h => exists_append_old (m4 ((hps_ge2 r ch p).mp h)),
          fun h => forall_ne_append (m5 (by have := hps_ge2 r ch p; omega)) (fun he => Occurrence.noConfusion he),
          fun h => forall_ne_append (m6 (by have := hps_eq7 r ch p; omega))
            (fun he => by have hw := (Occurrence.segment.inj he).2.2; have hmem : G.cntAddr r ch ∈ prodResetSet G r ch := (by simp [prodResetSet]); rw [hw] at hmem; exact hmem),
          uniq_append_ne m7 (fun he => by have hw := (Occurrence.segment.inj he).2.2; have hmem : G.cntAddr r ch ∈ prodResetSet G r ch := (by simp [prodResetSet]); rw [hw] at hmem; exact hmem)⟩
      ringState := fun r ch rid => by
        rcases inv.ringState r ch rid with
          ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
        · exact .inl ⟨h1, h2, h3, h4, fun pid => forall_ne_append (h5 pid) (fun he => Occurrence.noConfusion he)⟩
        · refine .inr ⟨h1, pidL, h2, h3,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
          rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
          · exact .inl ⟨hlt4, hm0, fun pid => forall_ne_append (hns pid) (fun he => Occurrence.noConfusion he)⟩
          · exact .inr ⟨hge4, hm1, iS, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
              fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; cases h2'⟩
      ringMilestones := fun r pid thr ch rid => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
        refine ⟨fun h => exists_append_old (m1 h), fun hpos h => exists_append_old (m2 hpos h),
          fun hpos h => exists_append_old (m3 hpos h), fun h => exists_append_old (m4 h),
          fun hne h => forall_ne_append (m5 hne h) (fun he => (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr) (Occurrence.segment.inj he).1.symm),
          fun hne => uniq_append_ne (m6 hne) (fun he => (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr) (Occurrence.segment.inj he).1.symm),
          fun h => exists_append_old (m7 h), fun h => exists_append_old (m8 h),
          fun h => forall_ne_append (m9 h) (fun he => Occurrence.noConfusion he)⟩
      flagImpliesProd := fun r pid thr ch h p => (hps_ge2 r ch p).mpr (inv.flagImpliesProd r pid thr ch h p)
      sigImpliesPrev := inv.sigImpliesPrev
      histClass := fun i x hix => by
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨_, rfl⟩
        · exact (inv.histClass i x hi).append hlt
        · exact orR2 (orR2 (orR2 (orR2 (orR2 (Or.inr (Or.inr ⟨_, rfl⟩))))))
      gemmVal := fun r seg t slot ch cl hge => inv.gemmVal r seg t slot ch cl (by
        dsimp only [ps'] at hge; split_ifs at hge with h
        · obtain ⟨rfl, rfl, hown⟩ := h; rw [hown] at *; omega
        · exact hge)
      symmVal := inv.symmVal
      outVal := inv.outVal
      frame := inv.frame }⟩
  · rw [hv] at hpc; simp [prodCursorAt] at hpc
  · rw [hv] at hpc; simp [prodCursorAt] at hpc


private theorem ptGeomInv_step_ring_seg {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c : Config (RingPTPC G)}
    {ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {pc : RingPTPC G} {seg : Segment} {mem' : DistState}
    (r₀ : Fin G.numRanks) (pid₀ : Fin G.numRingCtas) (thr₀ : Fin T)
    (atPC : c.pc (ringThr G r₀ pid₀ thr₀) = some (.ready pc))
    (code : seg = ((ringPTGeomLaunch G T hT persist reach w vals).program (ringThr G r₀ pid₀ thr₀)).segment pc)
    (success : seg.run c.mem = some mem') :
    PTGeomInv G T hT persist vals s₀
      { mem := mem'
        history := c.history ++ [Occurrence.segment (ringThr G r₀ pid₀ thr₀) (seg.reads c.mem) (seg.writes c.mem)]
        pending := c.pending
        pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀)
          (((ringPTGeomLaunch G T hT persist reach w vals).program (ringThr G r₀ pid₀ thr₀)).next pc c.mem).cursor } := by
  rw [ringPTGeomLaunch_prog_ring] at code ⊢
  have hpc := inv.ringPC r₀ pid₀ thr₀; rw [atPC] at hpc
  have hcases := ringCursorAt_ready_cases (inv.rsBound r₀ pid₀ thr₀)
    (inv.ringNoWait0 r₀ pid₀ thr₀) (fun hne ch rid => inv.nonZeroSkip r₀ pid₀ thr₀ ch rid hne) hpc.symm
  rcases hcases with
    ⟨ch₀, hrs, rfl⟩ |
    ⟨ch₀, rid₀,
      ⟨hpos, ht0, hrs, rfl⟩ | ⟨hpos, hrs, rfl⟩ | ⟨hpos, hrs, rfl⟩ | ⟨hrs, rfl⟩ |
      ⟨hrs, rfl⟩ | ⟨ht0, hrs, rfl⟩ | ⟨ht0, hrs, rfl⟩ | ⟨ht0, hrs, rfl⟩ |
      ⟨hrs, rfl⟩ | ⟨hrs, rfl⟩⟩ |
    ⟨hrs, rfl⟩
  -- Case 1: rWaitFlag ch₀ (ch₀*S + 0 → +1, idle)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _ (by
      have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
      rw [Nat.add_mul, Nat.one_mul] at hle; have := chunkStride_pos G; unfold chunkStride at *; have := G.hRanks; omega)
      (by rw [hrs]; exact ringCursorAt_waitFlagW G T r₀ pid₀ thr₀ ch₀)
      (fun ch => by rw [hrs]; by_cases h : ch = ch₀; { subst h; omega }; { have := chunk_sep G (Fin.val_ne_of_ne h); unfold chunkStride at *; have := G.hRanks; omega })
      (fun _ ch rid => by rw [hrs]; unfold roundBase chunkStride; have := G.hRanks; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  omega })
      (by rw [hrs, barArrOfStep_waitFlagW, barArrOfStep_waitFlag])
      (by rw [hrs, barWaitPassedOfStep_waitFlagW, barWaitPassedOfStep_waitFlag])
      (fun ch => by rw [hrs]; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase chunkStride; have := G.hRanks; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  omega })
      (fun ch rid => by rw [hrs]; unfold roundBase chunkStride; have := G.hRanks; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  omega })
      (fun ch rid => by rw [hrs]; unfold roundBase chunkStride; have := G.hRanks; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  omega })
      (fun ch rid => by rw [hrs]; unfold roundBase chunkStride; have := G.hRanks; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase chunkStride; have := G.hRanks; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase chunkStride; have := G.hRanks; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  omega })
  -- Case 2: rWaitSig ch₀ rid₀ (base + 0 → +1, idle)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 1 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun hne => (hne ht0).elim)
      (by rw [hrs, barArrOfStep_round G ch₀ rid₀ 1 (by omega)]; rw [show roundBase G ch₀ rid₀ = roundBase G ch₀ rid₀ + 0 from rfl, barArrOfStep_round G ch₀ rid₀ 0 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, barWaitPassedOfStep_round G ch₀ rid₀ 1 (by omega)]; rw [show roundBase G ch₀ rid₀ = roundBase G ch₀ rid₀ + 0 from rfl, barWaitPassedOfStep_round G ch₀ rid₀ 0 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 3: rBarAArr ch₀ rid₀ (base + 2 → +3, idle)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 2 + 1 = roundBase G ch₀ rid₀ + 3 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 3 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun _ ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (by rw [hrs, show roundBase G ch₀ rid₀ + 2 + 1 = roundBase G ch₀ rid₀ + 3 by omega, barArrOfStep_round G ch₀ rid₀ 3 (by omega), barArrOfStep_round G ch₀ rid₀ 2 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 2 + 1 = roundBase G ch₀ rid₀ + 3 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 3 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 2 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 4: rBarAWait ch₀ rid₀ (base + 4 → +5, idle)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 4 + 1 = roundBase G ch₀ rid₀ + 5 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 5 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun _ ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (by rw [hrs, show roundBase G ch₀ rid₀ + 4 + 1 = roundBase G ch₀ rid₀ + 5 by omega, barArrOfStep_round G ch₀ rid₀ 5 (by omega), barArrOfStep_round G ch₀ rid₀ 4 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 4 + 1 = roundBase G ch₀ rid₀ + 5 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 5 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 4 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 5: rCompute ch₀ rid₀ (base + 6 → +7, ACTUAL COMPUTE SEGMENT!)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    simp only [ringComputeSeg, mkThreadGlobalSeg, Option.some.injEq] at success ⊢
    subst success
    let seg₀ := G.ringSegment r₀ rid₀
    let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ then roundBase G ch₀ rid₀ + 7 else rs r pid thr
    let occ := Occurrence.segment (ringThr G r₀ pid₀ thr₀)
      (ringThrReadSet G T hT r₀ pid₀ thr₀ ch₀ rid₀) (ringThrWriteSet G T hT r₀ pid₀ thr₀ ch₀ rid₀)
    have hwf_ge : ch₀.val * chunkStride G + 8 ≤ rs r₀ pid₀ thr₀ := by rw [hrs]; unfold roundBase; omega
    have hprod_all : ∀ p, 2 ≤ ps r₀ ch₀ p := inv.flagImpliesProd r₀ pid₀ thr₀ ch₀ hwf_ge
    have hgemm_ready : ∀ t slot cl,
        c.mem.cell (G.gemmAddr r₀ seg₀ t slot ch₀ cl) = .of .fp16 (some (vals r₀ seg₀ t slot ch₀ cl)) :=
      fun t slot cl => inv.gemmVal r₀ seg₀ t slot ch₀ cl (by have := hprod_all (G.prodOwnerCta seg₀ t slot cl); omega)
    have hsymm_ready : 0 < rid₀.val → ∀ t cl, G.ringOwnerCta t cl = pid₀ → ringOwnerThr G T hT t cl = thr₀ →
        c.mem.cell (G.symmBufAddr r₀ seg₀ t ch₀ cl) =
          .of .fp16 (some (G.ringPartialSum
            (fun q => ∑ slot : Fin G.topk, vals q seg₀ t slot ch₀ cl) seg₀ (rid₀.val - 1))) := by
      intro hpos t cl hpid hthr
      -- Via barSync at Bar A: thread 0 on (r₀, pid₀) passed waitSig!
      have hbarA_le : barRoundA G ch₀ rid₀ ≤ barWaitPassedOfStep G (rs r₀ pid₀ thr₀) := by
        rw [hrs, barWaitPassedOfStep_round G ch₀ rid₀ 6 (by omega)]
        unfold barWaitPassedInRound barRoundA; simp [show rid₀.val ≠ 0 by omega]; omega
      have ht0_ge4 : roundBase G ch₀ rid₀ + 4 ≤ rs r₀ pid₀ (thr0 hT) :=
        roundBase_add4_of_barRoundA_le G ch₀ rid₀ hpos (le_trans hbarA_le (inv.barSync r₀ pid₀ thr₀ (thr0 hT)))
      -- Via sigImpliesPrev: thread 0 on (ringPrev r₀, pid₀) passed rsCntRmw for rid₀ - 1!
      set ridPrev : Fin G.numRanks := ⟨rid₀.val - 1, by have := rid₀.isLt; omega⟩
      have hprev_rmw : ringRmwThresh G ch₀ ridPrev ≤ rs (G.ringPrev r₀) pid₀ (thr0 hT) :=
        inv.sigImpliesPrev r₀ pid₀ ch₀ rid₀ hpos (by omega) pid₀
      -- Via barSync at Bar B on ringPrev r₀: thread thr₀ passed rCompute for rid₀ - 1!
      have hbarB_prev : barRoundB G ch₀ ridPrev ≤ barWaitPassedOfStep G (rs (G.ringPrev r₀) pid₀ (thr0 hT)) :=
        barRoundB_le_barWaitPassed G ch₀ ridPrev (by unfold ringRmwThresh at hprev_rmw; omega)
      have hprev_ge8 : roundBase G ch₀ ridPrev + 8 ≤ rs (G.ringPrev r₀) pid₀ thr₀ :=
        roundBase_add8_of_barRoundB_le G ch₀ ridPrev (le_trans hbarB_prev (inv.barSync (G.ringPrev r₀) pid₀ (thr0 hT) thr₀))
      have hsv := inv.symmVal (G.ringPrev r₀) pid₀ thr₀ ch₀ ridPrev (by dsimp only [ridPrev]; have := rid₀.isLt; omega)
        t cl hpid hthr (by omega)
      rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r₀ rid₀ hpos] at hsv
      exact hsv
    have hcomputed : ∀ t cl, G.ringOwnerCta t cl = pid₀ → ringOwnerThr G T hT t cl = thr₀ →
        (let localSum : ℝ := ∑ slot : Fin G.topk, fp16Real (c.mem.cell (G.gemmAddr r₀ seg₀ t slot ch₀ cl))
         (if rid₀.val = 0 then localSum else fp16Real (c.mem.cell (G.symmBufAddr r₀ seg₀ t ch₀ cl)) + localSum)) =
        G.ringPartialSum (fun q => ∑ slot : Fin G.topk, vals q seg₀ t slot ch₀ cl) seg₀ rid₀.val := by
      intro t cl hpid hthr
      have hloc : (∑ slot : Fin G.topk, fp16Real (c.mem.cell (G.gemmAddr r₀ seg₀ t slot ch₀ cl))) =
          ∑ slot : Fin G.topk, vals r₀ seg₀ t slot ch₀ cl := by
        refine Finset.sum_congr rfl fun slot _ => by rw [hgemm_ready t slot cl, fp16Real_of]
      by_cases hz : rid₀.val = 0
      · simp only [hz, ↓reduceIte, hloc, G.ringPartialSum_zero]
        have hr0 : G.ringRankAt seg₀ ⟨0, G.numRanks_pos⟩ = r₀ := by
          have hrid0 : rid₀ = ⟨0, G.numRanks_pos⟩ := Fin.ext hz
          rw [← hrid0]; exact G.ringRankAt_ringSegment r₀ rid₀
        rw [hr0]
      · have hpos : 0 < rid₀.val := by omega
        simp only [hz, ↓reduceIte, hloc, hsymm_ready hpos t cl hpid hthr, fp16Real_of]
        have hrid_eq : rid₀.val = (rid₀.val - 1) + 1 := by omega
        conv_rhs => rw [hrid_eq]
        rw [G.ringPartialSum_succ (fun q => ∑ slot : Fin G.topk, vals q seg₀ t slot ch₀ cl) seg₀
          (k := rid₀.val - 1) (by have := rid₀.isLt; omega)]
        have hfin : (⟨(rid₀.val - 1) + 1, by have := rid₀.isLt; omega⟩ : Fin G.numRanks) = rid₀ := Fin.ext hrid_eq.symm
        rw [hfin, G.ringRankAt_ringSegment]
    have hdec_out_ne : ∀ addr : Addr, addr.region ≠ "moe_out" → decodeOutThr G T hT r₀ ch₀ pid₀ thr₀ addr = none :=
      fun addr ho => by simp [decodeOutThr, ho]
    have hdec_symm_ne : ∀ addr : Addr, addr.region ≠ "symm_reduced_topk" →
        decodeSymmBufThr G T hT (G.ringPeer r₀) (G.ringSegment r₀ rid₀) ch₀ pid₀ thr₀ addr = none :=
      fun addr hs => by simp [decodeSymmBufThr, hs]
    have hrs_ge_iff : ∀ {M : Nat}, roundBase G ch₀ rid₀ + 7 ≠ M →
        ∀ r pid thr, (M ≤ rs' r pid thr ↔ M ≤ rs r pid thr) := fun {M} hne r pid thr => by
      dsimp only [rs']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs]; omega
      · rfl
    have hno_wf : ∀ ch : Fin G.nChunks, roundBase G ch₀ rid₀ + 7 ≠ ch.val * chunkStride G + 8 := fun ch => by
      unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
    have hno_ws : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 7 ≠ roundBase G ch rid + 2 := fun ch rid => by
      unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
    have hno_wa : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 7 ≠ roundBase G ch rid + 6 := fun ch rid => by
      unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
    have hno_wb : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 7 ≠ roundBase G ch rid + 10 := fun ch rid => by
      unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
    have hno_rmw : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 7 ≠ ringRmwThresh G ch rid := fun ch rid => by
      unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
    have hno_sig : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 7 ≠ ringRmwThresh G ch rid + 4 := fun ch rid => by
      unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
    have hbarArr_eq : ∀ r pid thr, barArrOfStep G (rs' r pid thr) = barArrOfStep G (rs r pid thr) := fun r pid thr => by
      dsimp only [rs']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h
        rw [hrs, barArrOfStep_round G ch₀ rid₀ 7 (by omega), barArrOfStep_round G ch₀ rid₀ 6 (by omega)]
        unfold barArrInRound; simp
      · rfl
    have hbarWP_eq : ∀ r pid thr, barWaitPassedOfStep G (rs' r pid thr) = barWaitPassedOfStep G (rs r pid thr) := fun r pid thr => by
      dsimp only [rs']; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h
        rw [hrs, barWaitPassedOfStep_round G ch₀ rid₀ 7 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 6 (by omega)]
        unfold barWaitPassedInRound; simp
      · rfl
    refine ⟨ps, rs', {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
          subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ thr₀).agent = none at hnone
          rw [ptGeomWho?_agent] at hnone; cases hnone
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
      psBound := inv.psBound
      rsBound := fun r pid thr => by
        dsimp only [rs']; split_ifs with h
        · unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega
        · exact inv.rsBound r pid thr
      prodPC := fun r ch p => by
        dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀)]
        exact inv.prodPC r ch p
      ringPC := fun r pid thr => by
        dsimp only [rs']
        by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
        · obtain ⟨rfl, rfl, rfl⟩ := h
          simp only [and_self, ↓reduceIte, Function.update_self, ringNext, Next.cursor]
          exact (ringCursorAt_round G T r pid thr ch₀ rid₀ 7 (by omega)).symm
        · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
            obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
          simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
      ringNoWait0 := fun r pid thr ch => by
        dsimp only [rs']; split_ifs with h
        · unfold roundBase; by_cases h' : ch.val = ch₀.val; { rw [h']; omega }; { have := chunk_sep G h'; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
        · exact inv.ringNoWait0 r pid thr ch
      nonZeroSkip := fun r pid thr ch rid hne0 => by
        dsimp only [rs']; split_ifs with h
        · unfold roundBase; by_cases h' : ch.val = ch₀.val; { rw [h']; omega }; { have := chunk_sep G h'; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        · exact inv.nonZeroSkip r pid thr ch rid hne0
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
        rw [counterValue_append_segment]; change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _; rw [inv.barCount r pid]
        exact Finset.sum_congr rfl fun thr _ => (hbarArr_eq r pid thr).symm
      barArrTrace := fun r pid thr => by
        rw [barArrivalsIn_append_len, hbarArr_eq, inv.barArrTrace r pid thr]; simp [Occurrence.event?]
      barSync := fun r pid t₁ t₂ => by rw [hbarWP_eq, hbarArr_eq]; exact inv.barSync r pid t₁ t₂
      prodState := fun r ch => by
        dsimp only
        simp only [hdec_out_ne (G.cntAddr r ch) (by simp [cntAddr]), hdec_symm_ne (G.cntAddr r ch) (by simp [cntAddr]), hdec_out_ne (G.flagAddr r ch) (by simp [flagAddr]), hdec_symm_ne (G.flagAddr r ch) (by simp [flagAddr]), Option.isSome_none, ite_self, Bool.false_eq_true, ↓reduceIte]
        rcases inv.prodState r ch with
          ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
        · exact .inl ⟨h1, h2, h3, h4,
            extendsRelease_all_append h5 (extendsRelease_seg_ne _ _ _ _ (cntAddr_not_in_ringThrWriteSet G T hT r₀ r pid₀ thr₀ ch₀ ch rid₀)),
            fun p => forall_ne_append (h6 p) (fun he => Occurrence.noConfusion he)⟩
        · exact .inr ⟨h1, pL, h2, h3, h4, h5,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
             fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
            fun hne7 => extendsRelease_all_append (hrel7 hne7)
              (extendsRelease_seg_ne _ _ _ _ (cntAddr_not_in_ringThrWriteSet G T hT r₀ r pid₀ thr₀ ch₀ ch rid₀)),
            fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
              fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; cases h2'⟩,
            fun h47 p' => forall_ne_append (hflN h47 p') (fun he => Occurrence.noConfusion he)⟩
      prodMilestones := fun r ch p => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
        refine ⟨fun h => exists_append_old (m1 h),
          fun hne h0 => forall_ne_append (m2 hne h0) (fun he => prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀ (Occurrence.segment.inj he).1),
          fun hne => uniq_append_ne (m3 hne) (fun he => prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀ (Occurrence.segment.inj he).1),
          fun h => exists_append_old (m4 h),
          fun h => forall_ne_append (m5 h) (fun he => Occurrence.noConfusion he),
          fun h => forall_ne_append (m6 h) (fun he => prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀ (Occurrence.segment.inj he).1),
          uniq_append_ne m7 (fun he => prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀ (Occurrence.segment.inj he).1)⟩
      ringState := fun r ch rid => by
        have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
            (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
          congr 1; ext pid; simp [hrs_ge_iff (hno_rmw ch rid)]
        dsimp only; rw [hcard]; simp only [hdec_out_ne (G.rsCntAddr r ch (G.ringSegment r rid)) (by simp [rsCntAddr]), hdec_symm_ne (G.rsCntAddr r ch (G.ringSegment r rid)) (by simp [rsCntAddr]), hdec_out_ne (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (by simp [symmSigAddr]), hdec_symm_ne (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (by simp [symmSigAddr]), Option.isSome_none, ite_self, Bool.false_eq_true, ↓reduceIte]
        rcases inv.ringState r ch rid with
          ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
        · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (fun he => Occurrence.noConfusion he)⟩
          rcases h2 pid with hlt | hge
          · exact .inl (by have := hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT); omega)
          · exact .inr ((hrs_ge_iff (hno_sig ch rid) r pid (thr0 hT)).mpr hge)
        · refine .inr ⟨h1, pidL, fun pid hne => (hrs_ge_iff (hno_sig ch rid) r pid (thr0 hT)).mpr (h2 pid hne), h3,
            ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
             fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
          rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
          · exact .inl ⟨by have := hrs_ge_iff (hno_sig ch rid) r pidL (thr0 hT); omega, hm0,
              fun pid => forall_ne_append (hns pid) (fun he => Occurrence.noConfusion he)⟩
          · exact .inr ⟨(hrs_ge_iff (hno_sig ch rid) r pidL (thr0 hT)).mpr hge4, hm1, iS,
              by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
              fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; cases h2'⟩
      ringMilestones := fun r pid thr ch rid => by
        obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
        have hne_occ : ∀ (hneW : (ringThrWriteSet G T hT r pid thr ch rid).Nonempty),
            (r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ ∧ ch = ch₀ ∧ rid = rid₀ → False) →
            Occurrence.segment (ringThr G r pid thr) (ringThrReadSet G T hT r pid thr ch rid)
              (ringThrWriteSet G T hT r pid thr ch rid) ≠ occ := fun hneW hdiff he => by
          obtain ⟨ha, _, hW⟩ := Occurrence.segment.inj he
          obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj ha
          obtain ⟨addr, haddr⟩ := hneW
          have haddr' : addr ∈ ringThrWriteSet G T hT r pid thr ch₀ rid₀ := hW ▸ haddr
          unfold ringThrWriteSet at haddr haddr'
          simp only [Set.mem_setOf_eq] at haddr haddr'
          by_cases hl1 : (rid.val + 1 == G.numRanks) = true <;> by_cases hl2 : (rid₀.val + 1 == G.numRanks) = true
          · simp only [hl1, ↓reduceIte] at haddr; simp only [hl2, ↓reduceIte] at haddr'
            obtain ⟨⟨t1, cl1⟩, h1⟩ := Option.isSome_iff_exists.mp haddr
            obtain ⟨⟨t2, cl2⟩, h2⟩ := Option.isSome_iff_exists.mp haddr'
            obtain ⟨_, _, hch, _⟩ := G.outAddr_inj ((decodeOutThr_eq_some_iff.mp h1).1.symm.trans (decodeOutThr_eq_some_iff.mp h2).1)
            have hrid : rid = rid₀ := Fin.ext (by simp only [beq_iff_eq] at hl1 hl2; omega)
            exact hdiff ⟨rfl, rfl, rfl, hch, hrid⟩
          · simp only [hl1, ↓reduceIte] at haddr; simp only [hl2, Bool.false_eq_true, ↓reduceIte] at haddr'
            obtain ⟨⟨t1, cl1⟩, h1⟩ := Option.isSome_iff_exists.mp haddr
            obtain ⟨⟨t2, cl2⟩, h2⟩ := Option.isSome_iff_exists.mp haddr'
            have := congrArg Addr.region ((decodeOutThr_eq_some_iff.mp h1).1.symm.trans (decodeSymmBufThr_eq_some_iff.mp h2).1)
            simp [outAddr, symmBufAddr] at this
          · simp only [hl1, Bool.false_eq_true, ↓reduceIte] at haddr; simp only [hl2, ↓reduceIte] at haddr'
            obtain ⟨⟨t1, cl1⟩, h1⟩ := Option.isSome_iff_exists.mp haddr
            obtain ⟨⟨t2, cl2⟩, h2⟩ := Option.isSome_iff_exists.mp haddr'
            have := congrArg Addr.region ((decodeSymmBufThr_eq_some_iff.mp h1).1.symm.trans (decodeOutThr_eq_some_iff.mp h2).1)
            simp [outAddr, symmBufAddr] at this
          · simp only [hl1, Bool.false_eq_true, ↓reduceIte] at haddr; simp only [hl2, Bool.false_eq_true, ↓reduceIte] at haddr'
            obtain ⟨⟨t1, cl1⟩, h1⟩ := Option.isSome_iff_exists.mp haddr
            obtain ⟨⟨t2, cl2⟩, h2⟩ := Option.isSome_iff_exists.mp haddr'
            obtain ⟨_, hseg, _, hch, _⟩ := G.symmBufAddr_inj ((decodeSymmBufThr_eq_some_iff.mp h1).1.symm.trans (decodeSymmBufThr_eq_some_iff.mp h2).1)
            exact hdiff ⟨rfl, rfl, rfl, hch, G.ringSegment_inj_right hseg⟩
        refine ⟨fun h => exists_append_old (m1 ((hrs_ge_iff (hno_wf ch) r pid thr).mp h)),
          fun hpos h => exists_append_old (m2 hpos ((hrs_ge_iff (hno_ws ch rid) r pid (thr0 hT)).mp h)),
          fun hpos h => exists_append_old (m3 hpos ((hrs_ge_iff (hno_wa ch rid) r pid thr).mp h)),
          fun h => ?_, fun hneW h => ?_, fun hneW => ?_,
          fun h => exists_append_old (m7 ((hrs_ge_iff (hno_wb ch rid) r pid thr).mp h)),
          fun h => exists_append_old (m8 ((hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT)).mp h)),
          fun h => forall_ne_append (m9 (by have := hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT); omega)) (fun he => Occurrence.noConfusion he)⟩
        · by_cases h' : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ ∧ ch = ch₀ ∧ rid = rid₀
          · obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h'; exact ⟨c.history.length, by simp [ringThrWriteSet]⟩
          · have hne7 : roundBase G ch₀ rid₀ + 7 ≠ roundBase G ch rid + 7 ∨ ¬ (r = r₀ ∧ pid = pid₀ ∧ thr = thr₀) := by
              by_cases ha : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
              · left; intro heq
                have hc : ch = ch₀ ∧ rid = rid₀ := by
                  unfold roundBase at heq
                  by_cases hch : ch.val = ch₀.val
                  · rw [hch] at heq; exact ⟨Fin.ext hch, Fin.ext (by omega)⟩
                  · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at heq hsep; omega
                exact h' ⟨ha.1, ha.2.1, ha.2.2, hc.1, hc.2⟩
              · exact .inr ha
            rcases hne7 with hneM | hna
            · exact exists_append_old (m4 ((hrs_ge_iff hneM r pid thr).mp h))
            · dsimp only [rs'] at h; simp only [hna, ↓reduceIte] at h; exact exists_append_old (m4 h)
        · by_cases h' : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ ∧ ch = ch₀ ∧ rid = rid₀
          · obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h'; dsimp only [rs'] at h; simp at h
          · have hlt_old : rs r pid thr < roundBase G ch rid + 7 := by
              dsimp only [rs'] at h; split_ifs at h with ha
              · obtain ⟨rfl, rfl, rfl⟩ := ha; rw [hrs]; omega
              · exact h
            exact forall_ne_append (m5 hneW hlt_old) (hne_occ hneW h')
        · by_cases h' : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ ∧ ch = ch₀ ∧ rid = rid₀
          · obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h'
            exact uniq_append_fresh (m5 hneW (by rw [hrs]; omega))
          · exact uniq_append_ne (m6 hneW) (hne_occ hneW h')
      flagImpliesProd := fun r pid thr ch h =>
        inv.flagImpliesProd r pid thr ch ((hrs_ge_iff (hno_wf ch) r pid thr).mp h)
      sigImpliesPrev := fun r pid ch rid hpos h pid' =>
        (hrs_ge_iff (hno_rmw ch ⟨rid.val - 1, by have := rid.isLt; omega⟩) (G.ringPrev r) pid' (thr0 hT)).mpr
          (inv.sigImpliesPrev r pid ch rid hpos ((hrs_ge_iff (hno_ws ch rid) r pid (thr0 hT)).mp h) pid')
      histClass := fun i x hix => by
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
        · exact (inv.histClass i x hi).append hlt
        · obtain ⟨iWF, hiWF⟩ := (inv.ringMilestones r₀ pid₀ thr₀ ch₀ rid₀).1 hwf_ge
          refine orR2 (orR2 (orR2 (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, thr₀, ch₀, rid₀, rfl,
            ⟨iWF, (List.getElem?_eq_some_iff.mp hiWF).1, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiWF).1]; exact hiWF⟩, ?_⟩)))))
          intro hpos
          obtain ⟨iWA, hiWA⟩ := (inv.ringMilestones r₀ pid₀ thr₀ ch₀ rid₀).2.2.1 hpos (by rw [hrs])
          exact ⟨iWA, (List.getElem?_eq_some_iff.mp hiWA).1, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiWA).1]; exact hiWA⟩
      gemmVal := fun r seg t slot ch cl hge => by
        dsimp only
        simp only [hdec_out_ne (G.gemmAddr r seg t slot ch cl) (by simp [gemmAddr]), hdec_symm_ne (G.gemmAddr r seg t slot ch cl) (by simp [gemmAddr]), Option.isSome_none, ite_self, Bool.false_eq_true, ↓reduceIte]
        exact inv.gemmVal r seg t slot ch cl hge
      symmVal := fun r pid thr ch rid hlt t cl hp ht hge => by
        dsimp only
        by_cases hsame : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ ∧ ch = ch₀ ∧ rid = rid₀
        · obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := hsame
          have hnotLast : (rid.val + 1 == G.numRanks) = false := beq_false_of_ne (by omega)
          have hd : decodeSymmBufThr G T hT (G.ringPeer r) (G.ringSegment r rid) ch pid thr
              (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl) = some (t, cl) :=
            decodeSymmBufThr_eq_some_iff.mpr ⟨rfl, hp, ht⟩
          simp only [hnotLast, Bool.false_eq_true, ↓reduceIte, hd, Option.isSome_some]
          exact congrArg (fun x => MemCell.of .fp16 (some x)) (hcomputed t cl hp ht)
        · have hge_old : roundBase G ch rid + 7 ≤ rs r pid thr := by
            dsimp only [rs'] at hge; split_ifs at hge with ha
            · obtain ⟨rfl, rfl, rfl⟩ := ha
              have hne_cr : ¬ (ch = ch₀ ∧ rid = rid₀) := fun ⟨hc, hr⟩ => hsame ⟨rfl, rfl, rfl, hc, hr⟩
              have hne7 : roundBase G ch₀ rid₀ + 7 ≠ roundBase G ch rid + 7 := fun heq => by
                unfold roundBase at heq
                by_cases hch : ch.val = ch₀.val
                · rw [hch] at heq; exact hne_cr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at heq hsep; omega
              rw [hrs]; omega
            · exact hge
          have hnotW : (if (rid₀.val + 1 == G.numRanks) = true
              then (decodeOutThr G T hT r₀ ch₀ pid₀ thr₀ (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl)).isSome
              else (decodeSymmBufThr G T hT (G.ringPeer r₀) (G.ringSegment r₀ rid₀) ch₀ pid₀ thr₀ (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl)).isSome) = false := by
            split_ifs with hl
            · simp [decodeOutThr, symmBufAddr]
            · cases hd : decodeSymmBufThr G T hT (G.ringPeer r₀) seg₀ ch₀ pid₀ thr₀
                  (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl) with
              | none => rfl
              | some u =>
                rcases u with ⟨t', cl'⟩
                obtain ⟨haddr, hpid', hthr'⟩ := decodeSymmBufThr_eq_some_iff.mp hd
                obtain ⟨hpeer, hseg, ht_eq, hch_eq, hcl_eq⟩ := G.symmBufAddr_inj haddr
                have hr_eq := G.ringPeer_inj hpeer
                subst hr_eq; subst hch_eq; subst ht_eq; subst hcl_eq
                have hrid_eq := G.ringSegment_inj_right hseg
                subst hrid_eq
                rw [hp] at hpid'; rw [ht] at hthr'; subst hpid'; subst hthr'
                exact (hsame ⟨rfl, rfl, rfl, rfl, rfl⟩).elim
          simp only [hnotW, Bool.false_eq_true, ↓reduceIte]
          exact inv.symmVal r pid thr ch rid hlt t cl hp ht hge_old
      outVal := fun r pid thr ch t cl hp ht hge => by
        dsimp only
        let ridLast : Fin G.numRanks := ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩
        by_cases hsame : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ ∧ ch = ch₀ ∧ ridLast = rid₀
        · obtain ⟨rfl, rfl, rfl, rfl, hrl⟩ := hsame
          have hlast : (rid₀.val + 1 == G.numRanks) = true := beq_iff_eq.mpr (by rw [← hrl]; dsimp only [ridLast]; have := G.hRanks; omega)
          have hd : decodeOutThr G T hT r ch pid thr (G.outAddr r t ch cl) = some (t, cl) :=
            decodeOutThr_eq_some_iff.mpr ⟨rfl, hp, ht⟩
          simp only [hlast, ↓reduceIte, hd, Option.isSome_some]
          have hsegLast : G.ringSegment r rid₀ = r := by rw [← hrl]; exact G.ringSegment_last r
          have hcomp := hcomputed t cl hp ht
          dsimp only [seg₀] at hcomp
          rw [hcomp, hsegLast, ← hrl]
        · have hge_old : roundBase G ch ridLast + 7 ≤ rs r pid thr := by
            dsimp only [rs'] at hge; split_ifs at hge with ha
            · obtain ⟨rfl, rfl, rfl⟩ := ha
              have hne_cr : ¬ (ch = ch₀ ∧ ridLast = rid₀) := fun ⟨hc, hr⟩ => hsame ⟨rfl, rfl, rfl, hc, hr⟩
              have hne7 : roundBase G ch₀ rid₀ + 7 ≠ roundBase G ch ridLast + 7 := fun heq => by
                unfold roundBase at heq
                by_cases hch : ch.val = ch₀.val
                · rw [hch] at heq; exact hne_cr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                · have hsep := chunk_sep G hch; have := rid₀.isLt; have := ridLast.isLt; unfold chunkStride at heq hsep; omega
              rw [hrs]; dsimp only [ridLast] at hne7 ⊢; omega
            · exact hge
          have hnotW : (if (rid₀.val + 1 == G.numRanks) = true
              then (decodeOutThr G T hT r₀ ch₀ pid₀ thr₀ (G.outAddr r t ch cl)).isSome
              else (decodeSymmBufThr G T hT (G.ringPeer r₀) (G.ringSegment r₀ rid₀) ch₀ pid₀ thr₀ (G.outAddr r t ch cl)).isSome) = false := by
            split_ifs with hl
            · cases hd : decodeOutThr G T hT r₀ ch₀ pid₀ thr₀ (G.outAddr r t ch cl) with
              | none => rfl
              | some u =>
                rcases u with ⟨t', cl'⟩
                obtain ⟨haddr, hpid', hthr'⟩ := decodeOutThr_eq_some_iff.mp hd
                obtain ⟨rfl, rfl, rfl, rfl⟩ := G.outAddr_inj haddr
                rw [hp] at hpid'; rw [ht] at hthr'; subst hpid'; subst hthr'
                have hrl : ridLast = rid₀ := Fin.ext (by dsimp only [ridLast]; simp only [beq_iff_eq] at hl; omega)
                exact (hsame ⟨rfl, rfl, rfl, rfl, hrl⟩).elim
            · simp [decodeSymmBufThr, outAddr]
          simp only [hnotW, Bool.false_eq_true, ↓reduceIte]
          exact inv.outVal r pid thr ch t cl hp ht hge_old
      frame := fun p hnot => by
        dsimp only
        cases hl : (rid₀.val + 1 == G.numRanks)
        · simp only [Bool.false_eq_true, ↓reduceIte]
          cases hd : decodeSymmBufThr G T hT (G.ringPeer r₀) (G.ringSegment r₀ rid₀) ch₀ pid₀ thr₀ p with
          | none => simp [inv.frame p hnot]
          | some u =>
            rcases u with ⟨t', cl'⟩
            exact (hnot (orR2 (orR2 (Or.inr (Or.inr (Or.inl ⟨G.ringPeer r₀, G.ringSegment r₀ rid₀, t', ch₀, cl', (decodeSymmBufThr_eq_some_iff.mp hd).1⟩)))))).elim
        · simp only [↓reduceIte]
          cases hd : decodeOutThr G T hT r₀ ch₀ pid₀ thr₀ p with
          | none => simp [inv.frame p hnot]
          | some u =>
            rcases u with ⟨t', cl'⟩
            exact (hnot (orR2 (orR2 (Or.inr (Or.inr (Or.inr ⟨r₀, t', ch₀, cl', (decodeOutThr_eq_some_iff.mp hd).1⟩)))))).elim }⟩
  -- Case 6: rBarBWait (base + 8 → +9, idle)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 8 + 1 = roundBase G ch₀ rid₀ + 9 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 9 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun _ ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (by rw [hrs, show roundBase G ch₀ rid₀ + 8 + 1 = roundBase G ch₀ rid₀ + 9 by omega, barArrOfStep_round G ch₀ rid₀ 9 (by omega), barArrOfStep_round G ch₀ rid₀ 8 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 8 + 1 = roundBase G ch₀ rid₀ + 9 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 9 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 8 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 7: rRsRmw (base + 10 → +11, idle, thr 0)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 10 + 1 = roundBase G ch₀ rid₀ + 11 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 11 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun hne => (hne ht0).elim)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 10 + 1 = roundBase G ch₀ rid₀ + 11 by omega, barArrOfStep_round G ch₀ rid₀ 11 (by omega), barArrOfStep_round G ch₀ rid₀ 10 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 10 + 1 = roundBase G ch₀ rid₀ + 11 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 11 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 10 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 8: rFence (base + 12 → +13, idle, thr 0)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 12 + 1 = roundBase G ch₀ rid₀ + 13 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 13 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun hne => (hne ht0).elim)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 12 + 1 = roundBase G ch₀ rid₀ + 13 by omega, barArrOfStep_round G ch₀ rid₀ 13 (by omega), barArrOfStep_round G ch₀ rid₀ 12 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 12 + 1 = roundBase G ch₀ rid₀ + 13 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 13 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 12 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 9: rSignal (base + 14 → +15, idle, thr 0)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 14 + 1 = roundBase G ch₀ rid₀ + 15 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 15 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun hne => (hne ht0).elim)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 14 + 1 = roundBase G ch₀ rid₀ + 15 by omega, barArrOfStep_round G ch₀ rid₀ 15 (by omega), barArrOfStep_round G ch₀ rid₀ 14 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 14 + 1 = roundBase G ch₀ rid₀ + 15 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 15 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 14 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 10: rBarCArr (base + 16 → +17, idle)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 16 + 1 = roundBase G ch₀ rid₀ + 17 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 17 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun _ ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (by rw [hrs, show roundBase G ch₀ rid₀ + 16 + 1 = roundBase G ch₀ rid₀ + 17 by omega, barArrOfStep_round G ch₀ rid₀ 17 (by omega), barArrOfStep_round G ch₀ rid₀ 16 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 16 + 1 = roundBase G ch₀ rid₀ + 17 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 17 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 16 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 11: rBarCWait (base + 18 → +19, idle)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    apply ring_idle_step inv r₀ pid₀ thr₀ _
      (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 18 + 1 = roundBase G ch₀ rid₀ + 19 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 19 (by omega))
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun _ ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (by rw [hrs, show roundBase G ch₀ rid₀ + 18 + 1 = roundBase G ch₀ rid₀ + 19 by omega, barArrOfStep_round G ch₀ rid₀ 19 (by omega), barArrOfStep_round G ch₀ rid₀ 18 (by omega)]; unfold barArrInRound; simp)
      (by rw [hrs, show roundBase G ch₀ rid₀ + 18 + 1 = roundBase G ch₀ rid₀ + 19 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 19 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 18 (by omega)]; unfold barWaitPassedInRound; simp)
      (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Case 12: rDone (N*S → N*S + 1, idle)
  · dsimp only [ringThrProg] at code success ⊢; subst code
    rw [thrIdleSeg_run] at success; cases success; rw [thrIdleSeg_reads, thrIdleSeg_writes]
    have hch_lt : ∀ ch : Fin G.nChunks, (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
      fun ch => Nat.mul_le_mul_right _ ch.isLt
    apply ring_idle_step inv r₀ pid₀ thr₀ none (by rw [hrs])
      (by rw [hrs]; exact ringCursorAt_none G T r₀ pid₀ thr₀)
      (fun ch => by rw [hrs]; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; unfold chunkStride at h1 ⊢; have := G.hRanks; omega)
      (fun _ ch rid => by rw [hrs]; unfold roundBase; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; have := rid.isLt; unfold chunkStride at h1 ⊢; omega)
      (by rw [hrs]; unfold barArrOfStep; simp)
      (by rw [hrs]; unfold barWaitPassedOfStep; simp)
      (fun ch => by rw [hrs]; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; unfold chunkStride at h1 ⊢; have := G.hRanks; omega)
      (fun ch rid => by rw [hrs]; unfold roundBase; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; have := rid.isLt; unfold chunkStride at h1 ⊢; omega)
      (fun ch rid => by rw [hrs]; unfold roundBase; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; have := rid.isLt; unfold chunkStride at h1 ⊢; omega)
      (fun ch rid => by rw [hrs]; unfold roundBase; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; have := rid.isLt; unfold chunkStride at h1 ⊢; omega)
      (fun ch rid => by rw [hrs]; unfold roundBase; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; have := rid.isLt; unfold chunkStride at h1 ⊢; omega)
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; have := rid.isLt; unfold chunkStride at h1 ⊢; omega)
      (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; have h1 := hch_lt ch; rw [Nat.add_mul, Nat.one_mul] at h1; have := rid.isLt; unfold chunkStride at h1 ⊢; omega)


private theorem ptGeomInv_step_prod_fire {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c : Config (RingPTPC G)}
    {ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {e : Emission} {es : List Emission} {cont : List (Option MemCell) → RingPTPC G}
    {final : Machine} {vals' : List (Option MemCell)}
    (r₀ : Fin G.numRanks) (ch₀ : Fin G.nChunks) (p₀ : Fin G.numProdPerChunk)
    (atPC : c.pc (prodAgent G r₀ ch₀ p₀) = some (.waiting e es cont))
    (events : FireGroup (ringPTGeomLaunch G T hT persist reach w vals) (prodAgent G r₀ ch₀ p₀) c.toMachine (e :: es) final vals') :
    PTGeomInv G T hT persist vals s₀
      { final with pc := Function.update c.pc (prodAgent G r₀ ch₀ p₀) (some (.ready (cont vals'))) } := by
  have hpc := inv.prodPC r₀ ch₀ p₀; rw [atPC] at hpc
  have hbd := inv.psBound r₀ ch₀ p₀
  rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ | _
  · rw [hv] at hpc; simp [prodCursorAt] at hpc
  · -- ps = 1: cntRmwEm → 2 (if last) or 5 (if not last)
    rw [hv] at hpc; simp only [prodCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | bump _ _ old hread =>
      rcases inv.prodState r₀ ch₀ with
        ⟨hdone0, hvals0, hmc0, hfl0, hrel0, hnf0⟩ | ⟨_, pL0, hpl0, hoth0, _⟩
      · have hold_eq : old = (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ p).card := by
          have hr := hread rfl; simp [Machine.count?, hmc0] at hr; exact hr.symm
        have hcell_ne : ∀ addr, addr ≠ G.cntAddr r₀ ch₀ → (w.put c.mem (G.cntAddr r₀ ch₀) (.of .nat (old + 1))).cell addr = c.mem.cell addr :=
          fun addr hne => w.read_other c.mem (G.cntAddr r₀ ch₀) addr _ hne
        have hcell_self : (w.put c.mem (G.cntAddr r₀ ch₀) (.of .nat (old + 1))).cell (G.cntAddr r₀ ch₀) = .of .nat (old + 1) := w.read_same _ _ _
        let isLast := old + 1 == G.numProdPerChunk
        let vNew := if isLast then 2 else 5
        let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then vNew else ps r ch p
        let occ := Occurrence.issued (prodAgent G r₀ ch₀ p₀) (cntRmwEm G r₀ ch₀ p₀)
        have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
          extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
            simp only [cntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
            exact ⟨hacc.1, .gpu, .acqRel, hacc.2.2⟩)
        have hcard_inc : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r₀ ch₀ p).card = old + 1 := by
          rw [hold_eq]
          have := card_filter_update_inc (fun p => ps r₀ ch₀ p) p₀ vNew 2 (by dsimp only; rw [hv]; omega) (by dsimp only [vNew]; split_ifs <;> omega)
          convert this using 2; ext p; by_cases hp : p = p₀ <;> simp [ps', hp]
        change PTGeomInv G T hT persist vals s₀ { mem := w.put c.mem (G.cntAddr r₀ ch₀) (.of .nat (old + 1)), history := c.history ++ [occ], pending := c.pending, pc := Function.update c.pc (prodAgent G r₀ ch₀ p₀) (some (.ready (prodCntCont G [some (.of .nat old)]))) }
        refine ⟨ps', rs, {
          noPending := inv.noPending
          otherNone := fun a' hnone => by
            have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
              subst he; change ptGeomWho? G T (PTGeomWho.prod (T := T) r₀ ch₀ p₀).agent = none at hnone
              rw [ptGeomWho?_agent] at hnone; cases hnone
            dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
          psBound := fun r ch p => by dsimp only [ps', vNew]; by_cases h1 : r = r₀ ∧ ch = ch₀ ∧ p = p₀; { simp only [h1]; split_ifs <;> omega }; { simp only [h1]; exact inv.psBound r ch p }
          rsBound := inv.rsBound
          prodPC := fun r ch p => by
            dsimp only [ps']
            by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
            · obtain ⟨rfl, rfl, rfl⟩ := h
              simp only [and_self, ↓reduceIte, Function.update_self, MemCell.of, prodCntCont]
              dsimp only [vNew, isLast]
              by_cases hc : old + 1 = G.numProdPerChunk <;> simp [hc, prodCursorAt]
            · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
                obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
              simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.prodPC r ch p
          ringPC := fun r pid thr => by
            dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr).symm]
            exact inv.ringPC r pid thr
          ringNoWait0 := inv.ringNoWait0
          nonZeroSkip := inv.nonZeroSkip
          barCount := fun r pid => by
            change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
            rw [counterValue_append_issued]; simp only [cntRmwEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]; exact inv.barCount r pid
          barArrTrace := fun r pid thr => by
            rw [barArrivalsIn_append_len, inv.barArrTrace r pid thr]; simp [occ, Occurrence.event?, cntRmwEm, Event.bump?, ctaBar]
          barSync := inv.barSync
          prodState := fun r ch => by
            by_cases hrc : r = r₀ ∧ ch = ch₀
            · obtain ⟨rfl, rfl⟩ := hrc
              dsimp only; rw [hcard_inc]
              have hfl_eq : (w.put c.mem (G.cntAddr r ch) (.of .nat (old + 1))).cell (G.flagAddr r ch) = .of .nat 0 := by
                rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)]; exact hfl0
              by_cases hlast : old + 1 = G.numProdPerChunk
              · refine .inr ⟨hlast, p₀, ?_, fun p hp => ?_, by rw [hcell_self, hlast]; simp [ps', vNew, isLast, hlast],
                  by rw [hfl_eq]; simp [ps', vNew, isLast, hlast],
                  ⟨c.history.length, by simp [occ],
                   fun k y hle hky => extendsRelease_all_append hrel0 (hhext r ch) k y hky, fun p' => ?_⟩,
                  fun _ => extendsRelease_all_append hrel0 (hhext r ch),
                  fun h47 => by simp [ps', vNew, isLast, hlast] at h47,
                  fun _ p' => forall_ne_append (hnf0 p') (by intro he; simp [occ, flagSetEm, cntRmwEm] at he)⟩
                · simp [ps', vNew, isLast, hlast]
                · have hmem : p ∈ Finset.univ.filter fun q : Fin G.numProdPerChunk => 2 ≤ ps' r ch q := by
                    rw [Finset.eq_univ_of_card (Finset.univ.filter fun q : Fin G.numProdPerChunk => 2 ≤ ps' r ch q) (by rw [hcard_inc, hlast, Fintype.card_fin])]; exact Finset.mem_univ p
                  simp only [Finset.mem_filter, Finset.mem_univ, true_and, ps', hp, ↓reduceIte] at hmem
                  dsimp only [ps']; simp only [hp, and_false, ↓reduceIte]
                  rcases hvals0 p with h | h | h | h
                  · omega
                  · omega
                  · exact .inl h
                  · exact .inr h
                · by_cases hp' : p' = p₀
                  · subst hp'; exact ⟨c.history.length, le_refl _, by simp [occ]⟩
                  · have hmem : p' ∈ Finset.univ.filter fun q : Fin G.numProdPerChunk => 2 ≤ ps' r ch q := by
                      rw [Finset.eq_univ_of_card (Finset.univ.filter fun q : Fin G.numProdPerChunk => 2 ≤ ps' r ch q) (by rw [hcard_inc, hlast, Fintype.card_fin])]; exact Finset.mem_univ p'
                    simp only [Finset.mem_filter, Finset.mem_univ, true_and, ps', hp', ↓reduceIte] at hmem
                    obtain ⟨j, hj⟩ := (inv.prodMilestones r ch p').2.2.2.1 hmem
                    have hjlt := (List.getElem?_eq_some_iff.mp hj).1
                    exact ⟨j, Nat.le_of_lt hjlt, by rw [List.getElem?_append_left hjlt]; exact hj⟩
              · have hlt_new : old + 1 < G.numProdPerChunk := by omega
                have hneB : (old + 1 == G.numProdPerChunk) = false := beq_false_of_ne hlast
                exact .inl ⟨hlt_new, fun p => by
                    dsimp only [ps', vNew, isLast]; simp only [hneB, Bool.false_eq_true, ↓reduceIte]
                    split_ifs
                    · exact .inr (.inr (.inl rfl))
                    · exact hvals0 p,
                  hcell_self, hfl_eq, extendsRelease_all_append hrel0 (hhext r ch),
                  fun p => forall_ne_append (hnf0 p) (by intro he; simp [occ, flagSetEm, cntRmwEm] at he)⟩
            · have hne_addr : G.cntAddr r ch ≠ G.cntAddr r₀ ch₀ := fun he => by
                obtain ⟨rfl, rfl⟩ := G.cntAddr_inj he; exact hrc ⟨rfl, rfl⟩
              have hps_eq : ∀ p, ps' r ch p = ps r ch p := fun p => by
                dsimp only [ps']; split_ifs with h; exact (hrc ⟨h.1, h.2.1⟩).elim; rfl
              have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p).card =
                  (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card := by
                congr 1; ext p; simp [hps_eq]
              dsimp only; rw [hcard, hcell_ne (G.cntAddr r ch) hne_addr,
                hcell_ne (G.flagAddr r ch) (by intro h; have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)]
              rcases inv.prodState r ch with
                ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
              · exact .inl ⟨h1, fun p => by rw [hps_eq]; exact h2 p, h3, h4,
                  extendsRelease_all_append h5 (hhext r ch),
                  fun p => forall_ne_append (h6 p) (by intro he; simp [occ, flagSetEm, cntRmwEm] at he)⟩
              · exact .inr ⟨h1, pL, by rw [hps_eq]; exact h2, fun p hp => by rw [hps_eq]; exact h3 p hp,
                  by rw [hps_eq]; exact h4, by rw [hps_eq]; exact h5,
                  ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
                   extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
                   fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
                  fun hne7 => extendsRelease_all_append (hrel7 (by rwa [hps_eq] at hne7)) (hhext r ch),
                  fun h47 => let ⟨iF, hiF, huF⟩ := hflY (by rwa [hps_eq] at h47);
                    ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
                     fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; simp [occ, flagSetEm, cntRmwEm] at h2'⟩,
                  fun h47 p' => forall_ne_append (hflN (by rwa [hps_eq] at h47) p') (by intro he; simp [occ, flagSetEm, cntRmwEm] at he)⟩
          prodMilestones := fun r ch p => by
            obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
            by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
            · obtain ⟨rfl, rfl, rfl⟩ := h
              refine ⟨fun _ => exists_append_old (m1 (by omega)),
                fun _ h0 => by dsimp only [ps', vNew] at h0; split_ifs at h0; omega,
                fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
                fun _ => ⟨c.history.length, by simp [occ]⟩,
                fun hlt => by dsimp only [ps', vNew] at hlt; split_ifs at hlt <;> omega,
                fun _ => forall_ne_append (m6 (by omega)) (fun he => Occurrence.noConfusion he),
                uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
            · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
                obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
              dsimp only [ps']; simp only [h, ↓reduceIte]
              refine ⟨fun h1 => exists_append_old (m1 h1),
                fun hneW h0 => forall_ne_append (m2 hneW h0) (fun he => Occurrence.noConfusion he),
                fun hneW => uniq_append_ne (m3 hneW) (fun he => Occurrence.noConfusion he),
                fun h2 => exists_append_old (m4 h2),
                fun hlt => forall_ne_append (m5 hlt) (fun he => hne (Occurrence.issued.inj he).1),
                fun h7 => forall_ne_append (m6 h7) (fun he => Occurrence.noConfusion he),
                uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
          ringState := fun r ch rid => by
            dsimp only
            rw [hcell_ne (G.rsCntAddr r ch (G.ringSegment r rid)) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this),
                hcell_ne (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (by intro h; have := congrArg Addr.region h; simp [symmSigAddr, cntAddr] at this)]
            rcases inv.ringState r ch rid with
              ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
            · exact .inl ⟨h1, h2, h3, h4, fun pid => forall_ne_append (h5 pid) (by intro he; simp [occ, sigSetEm, cntRmwEm] at he)⟩
            · refine .inr ⟨h1, pidL, h2, h3,
                ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
                 fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
              rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
              · exact .inl ⟨hlt4, hm0, fun pid => forall_ne_append (hns pid) (by intro he; simp [occ, sigSetEm, cntRmwEm] at he)⟩
              · exact .inr ⟨hge4, hm1, iS, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
                  fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; simp [occ, sigSetEm, cntRmwEm] at h2'⟩
          ringMilestones := fun r pid thr ch rid => by
            obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
            refine ⟨fun h => exists_append_old (m1 h), fun hpos h => exists_append_old (m2 hpos h),
              fun hpos h => exists_append_old (m3 hpos h), fun h => exists_append_old (m4 h),
              fun hne h => forall_ne_append (m5 hne h) (fun he => Occurrence.noConfusion he),
              fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
              fun h => exists_append_old (m7 h), fun h => exists_append_old (m8 h),
              fun h => forall_ne_append (m9 h) (by intro he; simp [occ, rsCntRmwEm, cntRmwEm] at he)⟩
          flagImpliesProd := fun r pid thr ch h p => by
            have := inv.flagImpliesProd r pid thr ch h p
            dsimp only [ps', vNew]; split_ifs <;> omega
          sigImpliesPrev := inv.sigImpliesPrev
          histClass := fun i x hix => by
            rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
            · exact (inv.histClass i x hi).append hlt
            · obtain ⟨iSt, hiSt⟩ := (inv.prodMilestones r₀ ch₀ p₀).1 (by omega)
              have hlt := (List.getElem?_eq_some_iff.mp hiSt).1
              exact Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iSt, hlt, by rw [List.getElem?_append_left hlt]; exact hiSt⟩)
          gemmVal := fun r seg t slot ch cl hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [gemmAddr, cntAddr] at this)]
            exact inv.gemmVal r seg t slot ch cl (by dsimp only [ps', vNew] at hge; by_cases h : r = r₀ ∧ ch = ch₀ ∧ G.prodOwnerCta seg t slot cl = p₀; { obtain ⟨rfl, rfl, hown⟩ := h; rw [hown, hv] }; { simp only [h, ↓reduceIte] at hge; exact hge })
          symmVal := fun r pid thr ch rid hlt t cl hp ht hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [symmBufAddr, cntAddr] at this)]
            exact inv.symmVal r pid thr ch rid hlt t cl hp ht hge
          outVal := fun r pid thr ch t cl hp ht hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [outAddr, cntAddr] at this)]
            exact inv.outVal r pid thr ch t cl hp ht hge
          frame := fun p hnot => by
            rw [hcell_ne p (fun h => hnot (Or.inr (Or.inl ⟨r₀, ch₀, h⟩)))]
            exact inv.frame p hnot }⟩
      · by_cases he : p₀ = pL0
        · subst he; rcases hpl0 with h | h | h | h <;> omega
        · rcases hoth0 p₀ he with h | h <;> omega
  · rw [hv] at hpc; simp [prodCursorAt] at hpc
  · -- ps = 3: flagSetEm → 4
    rw [hv] at hpc; simp only [prodCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | bump _ _ old _ =>
      rcases inv.prodState r₀ ch₀ with
        ⟨_, hvals, _⟩ | ⟨hdone0, pL0, hpl0, hoth0, hmc0, _, ⟨iL0, hiL0, hrelL0, hallL0⟩, hrel70, _, hflN0⟩
      · rcases hvals p₀ with h | h | h | h <;> omega
      have hp0_eq : p₀ = pL0 := by by_contra hne; rcases hoth0 p₀ hne with h | h <;> omega
      subst hp0_eq
      have hcell_ne : ∀ addr, addr ≠ G.flagAddr r₀ ch₀ → (w.put c.mem (G.flagAddr r₀ ch₀) (.of .nat 1)).cell addr = c.mem.cell addr :=
        fun addr hne => w.read_other c.mem (G.flagAddr r₀ ch₀) addr _ hne
      have hcell_self : (w.put c.mem (G.flagAddr r₀ ch₀) (.of .nat 1)).cell (G.flagAddr r₀ ch₀) = .of .nat 1 := w.read_same _ _ _
      let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 4 else ps r ch p
      let occ := Occurrence.issued (prodAgent G r₀ ch₀ p₀) (flagSetEm G persist r₀ ch₀ p₀)
      have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
        extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
          simp only [flagSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          have := congrArg Addr.region hacc.2.1; simp [cntAddr, flagAddr] at this)
      have hps_ge2 : ∀ r ch p, 2 ≤ ps' r ch p ↔ 2 ≤ ps r ch p := fun r ch p => by
        dsimp only [ps']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; omega
        · rfl
      change PTGeomInv G T hT persist vals s₀ { mem := w.put c.mem (G.flagAddr r₀ ch₀) (.of .nat 1), history := c.history ++ [occ], pending := c.pending, pc := Function.update c.pc (prodAgent G r₀ ch₀ p₀) (some (.ready .prodResetCnt)) }
      refine ⟨ps', rs, {
        noPending := inv.noPending
        otherNone := fun a' hnone => by
          have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
            subst he; change ptGeomWho? G T (PTGeomWho.prod (T := T) r₀ ch₀ p₀).agent = none at hnone
            rw [ptGeomWho?_agent] at hnone; cases hnone
          dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
        psBound := fun r ch p => by dsimp only [ps']; split_ifs; omega; exact inv.psBound r ch p
        rsBound := inv.rsBound
        prodPC := fun r ch p => by
          dsimp only [ps']
          by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, prodCursorAt]
          · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun he => by
              obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj he; exact h ⟨rfl, rfl, rfl⟩
            simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.prodPC r ch p
        ringPC := fun r pid thr => by
          dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr).symm]
          exact inv.ringPC r pid thr
        ringNoWait0 := inv.ringNoWait0
        nonZeroSkip := inv.nonZeroSkip
        barCount := fun r pid => by
          change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
          rw [counterValue_append_issued]; simp only [flagSetEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]; exact inv.barCount r pid
        barArrTrace := fun r pid thr => by
          rw [barArrivalsIn_append_len, inv.barArrTrace r pid thr]; simp [occ, Occurrence.event?, flagSetEm, Event.bump?, ctaBar]
        barSync := inv.barSync
        prodState := fun r ch => by
          have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p).card =
              (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card := by
            congr 1; ext p; simp [hps_ge2]
          dsimp only; rw [hcard]
          by_cases hrc : r = r₀ ∧ ch = ch₀
          · obtain ⟨rfl, rfl⟩ := hrc
            refine .inr ⟨hdone0, p₀, .inr (.inr (.inl (by simp [ps']))),
              fun p hp => by simp [ps', hp]; exact hoth0 p hp,
              by rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this)]; simpa [ps', hv] using hmc0,
              by simpa [ps'] using hcell_self,
              ⟨iL0, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL0).1]; exact hiL0,
               extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL0).1 hrelL0,
               fun p' => let ⟨j, hjle, hj⟩ := hallL0 p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
              fun _ => extendsRelease_all_append (hrel70 (by omega)) (hhext r ch),
              fun _ => ⟨c.history.length, by simp [occ], fun p' k hk => by
                rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨rfl, _⟩
                · exact (hflN0 (by omega) p' k h1').elim
                · rfl⟩,
              fun h47 => by simp [ps'] at h47⟩
          · have hne_addr : G.flagAddr r ch ≠ G.flagAddr r₀ ch₀ := fun he => by
              obtain ⟨rfl, rfl⟩ := G.flagAddr_inj he; exact hrc ⟨rfl, rfl⟩
            have hps_eq : ∀ p, ps' r ch p = ps r ch p := fun p => by
              dsimp only [ps']; split_ifs with h; exact (hrc ⟨h.1, h.2.1⟩).elim; rfl
            have hne_occ : ∀ p', Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p') ≠ occ := fun p' he => by
              obtain ⟨rfl, rfl, _⟩ := prodAgent_inj (Occurrence.issued.inj he).1; exact hrc ⟨rfl, rfl⟩
            rw [hcell_ne (G.cntAddr r ch) (by intro h; have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this),
                hcell_ne (G.flagAddr r ch) hne_addr]
            rcases inv.prodState r ch with
              ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
            · exact .inl ⟨h1, fun p => by rw [hps_eq]; exact h2 p, h3, h4,
                extendsRelease_all_append h5 (hhext r ch), fun p => forall_ne_append (h6 p) (hne_occ p)⟩
            · exact .inr ⟨h1, pL, by rw [hps_eq]; exact h2, fun p hp => by rw [hps_eq]; exact h3 p hp,
                by rw [hps_eq]; exact h4, by rw [hps_eq]; exact h5,
                ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
                 extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
                 fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
                fun hne7 => extendsRelease_all_append (hrel7 (by rwa [hps_eq] at hne7)) (hhext r ch),
                fun h47 => let ⟨iF, hiF, huF⟩ := hflY (by rwa [hps_eq] at h47);
                  ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
                   fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; exact (hne_occ p' h2').elim⟩,
                fun h47 p' => forall_ne_append (hflN (by rwa [hps_eq] at h47) p') (hne_occ p')⟩
        prodMilestones := fun r ch p => by
          obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
          have hge1 : 1 ≤ ps' r ch p ↔ 1 ≤ ps r ch p := by
            dsimp only [ps']; split_ifs with h
            · obtain ⟨rfl, rfl, rfl⟩ := h; omega
            · rfl
          have heq0 : ps' r ch p = 0 ↔ ps r ch p = 0 := by
            dsimp only [ps']; split_ifs with h
            · obtain ⟨rfl, rfl, rfl⟩ := h; simp [hv]
            · rfl
          have heq7 : ps' r ch p = 7 ↔ ps r ch p = 7 := by
            dsimp only [ps']; split_ifs with h
            · obtain ⟨rfl, rfl, rfl⟩ := h; omega
            · rfl
          refine ⟨fun h => exists_append_old (m1 (hge1.mp h)),
            fun hne h0 => forall_ne_append (m2 hne (heq0.mp h0)) (fun he => Occurrence.noConfusion he),
            fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
            fun h => exists_append_old (m4 ((hps_ge2 r ch p).mp h)),
            fun h => forall_ne_append (m5 (by have := hps_ge2 r ch p; omega)) (by intro he; simp [occ, cntRmwEm, flagSetEm] at he),
            fun h => forall_ne_append (m6 (by have := heq7; omega)) (fun he => Occurrence.noConfusion he),
            uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
        ringState := fun r ch rid => by
          dsimp only
          rw [hcell_ne (G.rsCntAddr r ch (G.ringSegment r rid)) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, flagAddr] at this),
              hcell_ne (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (by intro h; have := congrArg Addr.region h; simp [symmSigAddr, flagAddr] at this)]
          rcases inv.ringState r ch rid with
            ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
          · exact .inl ⟨h1, h2, h3, h4, fun pid => forall_ne_append (h5 pid) (by intro he; simp [occ, sigSetEm, flagSetEm] at he)⟩
          · refine .inr ⟨h1, pidL, h2, h3,
              ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
               fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
            rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
            · exact .inl ⟨hlt4, hm0, fun pid => forall_ne_append (hns pid) (by intro he; simp [occ, sigSetEm, flagSetEm] at he)⟩
            · exact .inr ⟨hge4, hm1, iS, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
                fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; simp [occ, sigSetEm, flagSetEm] at h2'⟩
        ringMilestones := fun r pid thr ch rid => by
          obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
          refine ⟨fun h => exists_append_old (m1 h), fun hpos h => exists_append_old (m2 hpos h),
            fun hpos h => exists_append_old (m3 hpos h), fun h => exists_append_old (m4 h),
            fun hne h => forall_ne_append (m5 hne h) (fun he => Occurrence.noConfusion he),
            fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
            fun h => exists_append_old (m7 h), fun h => exists_append_old (m8 h),
            fun h => forall_ne_append (m9 h) (by intro he; simp [occ, rsCntRmwEm, flagSetEm] at he)⟩
        flagImpliesProd := fun r pid thr ch h p => (hps_ge2 r ch p).mpr (inv.flagImpliesProd r pid thr ch h p)
        sigImpliesPrev := inv.sigImpliesPrev
        histClass := fun i x hix => by
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x hi).append hlt
          · refine Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iL0, (List.getElem?_eq_some_iff.mp hiL0).1, ?_, ?_, ?_⟩))
            · rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL0).1]; exact hiL0
            · exact extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL0).1 hrelL0
            · intro p'; obtain ⟨j, hjle, hj⟩ := hallL0 p'
              exact ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩
        gemmVal := fun r seg t slot ch cl hge => by
          rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [gemmAddr, flagAddr] at this)]
          refine inv.gemmVal r seg t slot ch cl ?_
          dsimp only [ps'] at hge
          split_ifs at hge with h
          · obtain ⟨rfl, rfl, hown⟩ := h; rw [hown] at *; omega
          · exact hge
        symmVal := fun r pid thr ch rid hlt t cl hp ht hge => by
          rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [symmBufAddr, flagAddr] at this)]
          exact inv.symmVal r pid thr ch rid hlt t cl hp ht hge
        outVal := fun r pid thr ch t cl hp ht hge => by
          rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [outAddr, flagAddr] at this)]
          exact inv.outVal r pid thr ch t cl hp ht hge
        frame := fun p hnot => by
          rw [hcell_ne p (fun h => hnot (Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, h⟩))))]
          exact inv.frame p hnot }⟩
  · rw [hv] at hpc; simp [prodCursorAt] at hpc
  · rw [hv] at hpc; simp [prodCursorAt] at hpc
  · rw [hv] at hpc; simp [prodCursorAt] at hpc
  · rw [hv] at hpc; simp [prodCursorAt] at hpc


private theorem ptGeomInv_step_ring_barCWait {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c : Config (RingPTPC G)}
    {ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {final : Machine} {vals' : List (Option MemCell)}
    (r₀ : Fin G.numRanks) (pid₀ : Fin G.numRingCtas) (thr₀ : Fin T)
    (ch₀ : Fin G.nChunks) (rid₀ : Fin G.numRanks)
    (hrs : rs r₀ pid₀ thr₀ = roundBase G ch₀ rid₀ + 19)
    (events : FireGroup (ringPTGeomLaunch G T hT persist reach w vals) (ringThr G r₀ pid₀ thr₀) c.toMachine
      [barWaitEm G T r₀ pid₀ thr₀ (barRoundC G ch₀ rid₀)] final vals') :
    PTGeomInv G T hT persist vals s₀
      { final with pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀) (some (.ready (ringNextPC G thr₀ ch₀ rid₀))) } := by
  obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
  subst hfin; subst hvs
  cases fstep with
  | wait _ _ _ _ _ n hcount hholds =>
    simp only [Cmp.holds] at hholds
    have hval_eq : n = ∑ thr : Fin T, barArrOfStep G (rs r₀ pid₀ thr) := by
      have hcv : Counter.value (fun _ => 0) c.trace (ctaBar G r₀ pid₀) = n := by
        simp only [Machine.count?, ringPTGeomLaunch] at hcount
        exact Option.some.inj hcount
      rw [← hcv, inv.barCount r₀ pid₀]
    rw [hval_eq] at hholds
    have hstep_le : ringNextStep G thr₀ ch₀ rid₀ ≤ roundBase G ch₀ rid₀ + 22 := by
      unfold ringNextStep; split_ifs <;> omega
    have hstep_ge : roundBase G ch₀ rid₀ + 20 ≤ ringNextStep G thr₀ ch₀ rid₀ := by
      unfold ringNextStep; split_ifs <;> omega
    apply ring_barWait_step inv r₀ pid₀ thr₀ (barRoundC G ch₀ rid₀) (barRoundC_pos G ch₀ rid₀)
      (ringNextStep G thr₀ ch₀ rid₀) _ hholds
      (by unfold ringNextStep; split_ifs with hrid h0
          · unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; unfold chunkStride at hle ⊢; omega
          · unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; unfold chunkStride at hle ⊢; omega
          · have hlast : rid₀.val + 1 = G.numRanks := by have := rid₀.isLt; omega
            have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle
            unfold roundBase; unfold chunkStride at hle ⊢; omega)
      (ringCursorAt_next G r₀ pid₀ thr₀ ch₀ rid₀)
      (fun ch => by
        unfold ringNextStep; split_ifs with hrid h0
        · unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; omega }
        · unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; omega }
        · have hlast : rid₀.val + 1 = G.numRanks := by have := rid₀.isLt; omega
          have hidx : roundBase G ch₀ rid₀ + 20 = (ch₀.val + 1) * chunkStride G := by
            unfold roundBase chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
          rw [hidx]; by_cases h : ch.val = ch₀.val + 1; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; omega })
      (fun hne0 ch rid => by
        have hbf : (thr₀.val == 0) = false := beq_false_of_ne hne0
        unfold ringNextStep; rw [hbf]; simp only [Bool.false_eq_true, ↓reduceIte]
        split_ifs with hrid
        · unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega }
        · have hlast : rid₀.val + 1 = G.numRanks := by have := rid₀.isLt; omega
          have hidx : roundBase G ch₀ rid₀ + 20 = (ch₀.val + 1) * chunkStride G := by
            unfold roundBase chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
          rw [hidx]; unfold roundBase; by_cases h : ch.val = ch₀.val + 1; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega })
      (by rw [hrs, barArrOfStep_next, barArrOfStep_round G ch₀ rid₀ 19 (by omega)]; unfold barArrInRound barRoundC; split_ifs <;> omega)
      (barWaitPassedOfStep_next G thr₀ ch₀ rid₀)
      (fun ch => by
        rw [hrs]; unfold ringNextStep; split_ifs with hrid h0
        · unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; omega }
        · unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; omega }
        · have hlast : rid₀.val + 1 = G.numRanks := by have := rid₀.isLt; omega
          have hidx : roundBase G ch₀ rid₀ + 20 = (ch₀.val + 1) * chunkStride G := by
            unfold roundBase chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
          rw [hidx]; by_cases h : ch.val = ch₀.val + 1
          · rw [h]; omega
          · have hsep := chunk_sep G h; have hcs : 10 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
            omega)
      (fun ch rid ht0 => by
        have hbt : (thr₀.val == 0) = true := beq_iff_eq.mpr (by rw [ht0])
        rw [hrs]; unfold ringNextStep; rw [hbt]; simp only [↓reduceIte]
        have hno : roundBase G ch₀ rid₀ + 20 ≠ roundBase G ch rid + 2 := by
          unfold roundBase
          by_cases h : ch.val = ch₀.val
          · rw [h]; omega
          · have hsep := chunk_sep G h; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at hsep ⊢; omega
        split_ifs <;> omega)
      (fun ch rid _ hge hlt => by
        rw [hrs] at hlt; unfold ringNextStep at hge
        split_ifs at hge with hrid h0
        · unfold roundBase at hge hlt; by_cases h : ch.val = ch₀.val; { rw [h] at hge hlt; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  have := rid.isLt; omega }
        · unfold roundBase at hge hlt; by_cases h : ch.val = ch₀.val; { rw [h] at hge hlt; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  have := rid.isLt; omega }
        · have hlast : rid₀.val + 1 = G.numRanks := by have := rid₀.isLt; omega
          unfold roundBase at hge hlt; by_cases h : ch.val = ch₀.val; { rw [h] at hge hlt; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks;  have := rid.isLt; omega })
      (fun ch rid => by
        rw [hrs]; unfold ringNextStep
        have hno : ∀ k, roundBase G ch₀ rid₀ + 19 < k → k ≤ roundBase G ch₀ rid₀ + 22 → k ≠ roundBase G ch rid + 7 := fun k h1 h2 => by
          unfold roundBase at h1 h2 ⊢
          by_cases h : ch.val = ch₀.val
          · rw [h]; omega
          · have hsep := chunk_sep G h; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at h1 h2 hsep ⊢; omega
        split_ifs <;>
          exact ⟨fun hle => by by_contra hlt; exact hno _ (by omega) (by omega) rfl, fun hle => by omega⟩)
      (fun ch rid hge hlt => by
        rw [hrs] at hlt; unfold ringNextStep at hge
        have hno : ∀ k, roundBase G ch₀ rid₀ + 19 < k → k ≤ roundBase G ch₀ rid₀ + 22 → k ≠ roundBase G ch rid + 10 := fun k h1 h2 => by
          unfold roundBase at h1 h2 ⊢
          by_cases h : ch.val = ch₀.val
          · rw [h]; omega
          · have hsep := chunk_sep G h; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at h1 h2 hsep ⊢; omega
        split_ifs at hge <;> exact (hno _ (by omega) (by omega) rfl).elim)
      (fun ch rid ht0 => by
        have hbt : (thr₀.val == 0) = true := beq_iff_eq.mpr (by rw [ht0])
        rw [hrs]; unfold ringNextStep; rw [hbt]; simp only [↓reduceIte]
        have hno : roundBase G ch₀ rid₀ + 20 ≠ ringRmwThresh G ch rid := by
          unfold ringRmwThresh roundBase
          by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        split_ifs <;> omega)
      (fun ch rid ht0 => by
        have hbt : (thr₀.val == 0) = true := beq_iff_eq.mpr (by rw [ht0])
        rw [hrs]; unfold ringNextStep; rw [hbt]; simp only [↓reduceIte]
        have hno : roundBase G ch₀ rid₀ + 20 ≠ ringRmwThresh G ch rid + 4 := by
          unfold ringRmwThresh roundBase
          by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        split_ifs <;> omega)





private theorem ptGeomInv_step_ring_fire {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c : Config (RingPTPC G)}
    {ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {e : Emission} {es : List Emission} {cont : List (Option MemCell) → RingPTPC G}
    {final : Machine} {vals' : List (Option MemCell)}
    (r₀ : Fin G.numRanks) (pid₀ : Fin G.numRingCtas) (thr₀ : Fin T)
    (atPC : c.pc (ringThr G r₀ pid₀ thr₀) = some (.waiting e es cont))
    (events : FireGroup (ringPTGeomLaunch G T hT persist reach w vals) (ringThr G r₀ pid₀ thr₀) c.toMachine (e :: es) final vals') :
    PTGeomInv G T hT persist vals s₀
      { final with pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀) (some (.ready (cont vals'))) } := by
  have hpc := inv.ringPC r₀ pid₀ thr₀; rw [atPC] at hpc
  have hcases := ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀ thr₀)
    (inv.ringNoWait0 r₀ pid₀ thr₀) (fun hne ch rid => inv.nonZeroSkip r₀ pid₀ thr₀ ch rid hne) hpc.symm
  rcases hcases with
    ⟨ch₀, hrs, rfl, rfl, rfl⟩ |
    ⟨ch₀, rid₀,
      ⟨hpos, ht0, hrs, rfl, rfl, rfl⟩ | ⟨hpos, hrs, rfl, rfl, rfl⟩ | ⟨hpos, hrs, rfl, rfl, rfl⟩ |
      ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩ |
      ⟨ht0, hrs, rfl, rfl, rfl⟩ | ⟨ht0, hrs, rfl, rfl, rfl⟩ | ⟨ht0, hrs, rfl, rfl, rfl⟩ |
      ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩⟩
  -- Fire 1: waitFlagEm (ch₀*S + 1 → ch₀*S + 8)
  · obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | wait _ _ _ _ _ n hcount hholds =>
      simp only [Cmp.holds] at hholds; subst hholds
      have hfl1 : c.mem.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := by
        rcases inv.prodState r₀ ch₀ with ⟨_, _, _, hm0, _⟩ | ⟨_, pL, _, _, _, hm, _⟩
        · simp [Machine.count?, hm0] at hcount
        · split_ifs at hm with h47
          · exact hm
          · simp [Machine.count?, hm] at hcount
      rcases inv.prodState r₀ ch₀ with ⟨_, _, _, hm0, _⟩ | ⟨hdone0, pL0, _, _, _, hm0, _, _, hflY0, _⟩
      · rw [hm0] at hfl1; cases hfl1
      have h47 : ps r₀ ch₀ pL0 = 4 ∨ ps r₀ ch₀ pL0 = 7 := by
        by_contra hnot; simp [hnot] at hm0; rw [hm0] at hfl1; cases hfl1
      obtain ⟨iFlag0, hiFlag0, _⟩ := hflY0 h47
      have hall_prod : ∀ p, 2 ≤ ps r₀ ch₀ p := fun p => by
        have hmem : p ∈ Finset.univ.filter fun q : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ q := by
          rw [Finset.eq_univ_of_card (Finset.univ.filter fun q : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ q) (by rw [hdone0, Fintype.card_fin])]; exact Finset.mem_univ p
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hmem; exact hmem
      let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr₀ then ch₀.val * chunkStride G + 8 else rs r pid thr
      let occ := Occurrence.issued (ringThr G r₀ pid₀ thr₀) (waitFlagEm G r₀ pid₀ thr₀ ch₀)
      have hbarArr_eq : ∀ r pid thr, barArrOfStep G (rs' r pid thr) = barArrOfStep G (rs r pid thr) := fun r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h
          rw [hrs, barArrOfStep_waitFlagW, show ch₀.val * chunkStride G + 8 = roundBase G ch₀ ⟨0, G.numRanks_pos⟩ + 6 by unfold roundBase; simp,
              barArrOfStep_round G ch₀ ⟨0, G.numRanks_pos⟩ 6 (by omega)]
          unfold barArrInRound; simp
        · rfl
      have hbarWP_eq : ∀ r pid thr, barWaitPassedOfStep G (rs' r pid thr) = barWaitPassedOfStep G (rs r pid thr) := fun r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h
          rw [hrs, barWaitPassedOfStep_waitFlagW, show ch₀.val * chunkStride G + 8 = roundBase G ch₀ ⟨0, G.numRanks_pos⟩ + 6 by unfold roundBase; simp,
              barWaitPassedOfStep_round G ch₀ ⟨0, G.numRanks_pos⟩ 6 (by omega)]
          unfold barWaitPassedInRound; simp
        · rfl
      have hch_lt : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
      have hrs_iff_gt8 : ∀ {M : Nat}, (∀ k, ch₀.val * chunkStride G + 1 < k → k ≤ ch₀.val * chunkStride G + 8 → k ≠ M) →
          ∀ r pid thr, (M ≤ rs' r pid thr ↔ M ≤ rs r pid thr) := fun {M} hno r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs]
          constructor
          · intro hle; by_contra hlt; exact hno M (by omega) hle rfl
          · intro hle; omega
        · rfl
      have hno_ws : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks) (hpos : 0 < rid.val),
          ∀ k, ch₀.val * chunkStride G + 1 < k → k ≤ ch₀.val * chunkStride G + 8 → k ≠ roundBase G ch rid + 2 :=
        fun ch rid hpos k h1 h2 => by unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega }
      have hno_wa : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks) (hpos : 0 < rid.val),
          ∀ k, ch₀.val * chunkStride G + 1 < k → k ≤ ch₀.val * chunkStride G + 8 → k ≠ roundBase G ch rid + 6 :=
        fun ch rid hpos k h1 h2 => by unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega }
      have hno_c : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
          ∀ k, ch₀.val * chunkStride G + 1 < k → k ≤ ch₀.val * chunkStride G + 8 → k ≠ roundBase G ch rid + 7 :=
        fun ch rid k h1 h2 => by unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega }
      have hno_wb : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
          ∀ k, ch₀.val * chunkStride G + 1 < k → k ≤ ch₀.val * chunkStride G + 8 → k ≠ roundBase G ch rid + 10 :=
        fun ch rid k h1 h2 => by unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega }
      have hno_rmw : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
          ∀ k, ch₀.val * chunkStride G + 1 < k → k ≤ ch₀.val * chunkStride G + 8 → k ≠ ringRmwThresh G ch rid :=
        fun ch rid k h1 h2 => by unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega }
      have hno_sig : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
          ∀ k, ch₀.val * chunkStride G + 1 < k → k ≤ ch₀.val * chunkStride G + 8 → k ≠ ringRmwThresh G ch rid + 4 :=
        fun ch rid k h1 h2 => by unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega }
      have hext_cnt : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
        extendsRelease_issued_ne _ _ _ (fun k mo hacc hw => by simp [waitFlagEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw)
      refine ⟨ps, rs', {
        noPending := inv.noPending
        otherNone := fun a' hnone => by
          have hne : a' ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
            subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ thr₀).agent = none at hnone
            rw [ptGeomWho?_agent] at hnone; cases hnone
          dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
        psBound := inv.psBound
        rsBound := fun r pid thr => by
          dsimp only [rs']; split_ifs
          · rw [Nat.add_mul, Nat.one_mul] at hch_lt; unfold chunkStride at hch_lt ⊢; have := G.hRanks; omega
          · exact inv.rsBound r pid thr
        prodPC := fun r ch p => by
          dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀)]; exact inv.prodPC r ch p
        ringPC := fun r pid thr => by
          dsimp only [rs']
          by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
          · obtain ⟨rfl, rfl, rfl⟩ := h
            simp only [and_self, ↓reduceIte, Function.update_self]
            have hidx : ch₀.val * chunkStride G + 8 = roundBase G ch₀ ⟨0, G.numRanks_pos⟩ + 6 := by unfold roundBase; simp
            rw [hidx]; exact (ringCursorAt_round G T r pid thr ch₀ ⟨0, G.numRanks_pos⟩ 6 (by omega)).symm
          · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ thr₀ := fun he => by
              obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
            simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
        ringNoWait0 := fun r pid thr ch => by
          dsimp only [rs']; split_ifs
          · by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; omega }
          · exact inv.ringNoWait0 r pid thr ch
        nonZeroSkip := fun r pid thr ch rid hne0 => by
          dsimp only [rs']; split_ifs
          · unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid.isLt; omega }
          · exact inv.nonZeroSkip r pid thr ch rid hne0
        barCount := fun r pid => by
          change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
          rw [counterValue_append_issued]; simp only [waitFlagEm, Event.bump?]
          change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _
          rw [inv.barCount r pid]; exact Finset.sum_congr rfl fun thr _ => (hbarArr_eq r pid thr).symm
        barArrTrace := fun r pid thr => by
          rw [barArrivalsIn_append_len, hbarArr_eq, inv.barArrTrace r pid thr]
          simp [Occurrence.event?, waitFlagEm, Event.bump?]
        barSync := fun r pid t₁ t₂ => by rw [hbarWP_eq, hbarArr_eq]; exact inv.barSync r pid t₁ t₂
        prodState := fun r ch => by
          rcases inv.prodState r ch with
            ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
          · exact .inl ⟨h1, h2, h3, h4, extendsRelease_all_append h5 (hext_cnt r ch),
              fun p => forall_ne_append (h6 p) (by intro he; simp [flagSetEm, waitFlagEm] at he)⟩
          · exact .inr ⟨h1, pL, h2, h3, h4, h5,
              ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
               extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
               fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
              fun hne7 => extendsRelease_all_append (hrel7 hne7) (hext_cnt r ch),
              fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
                fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; simp [flagSetEm, waitFlagEm] at h2'⟩,
              fun h47 p' => forall_ne_append (hflN h47 p') (by intro he; simp [flagSetEm, waitFlagEm] at he)⟩
        prodMilestones := fun r ch p => by
          obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
          refine ⟨fun h => exists_append_old (m1 h),
            fun hne h0 => forall_ne_append (m2 hne h0) (fun he => Occurrence.noConfusion he),
            fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
            fun h => exists_append_old (m4 h),
            fun h => forall_ne_append (m5 h) (by intro he; simp [cntRmwEm, waitFlagEm] at he),
            fun h => forall_ne_append (m6 h) (fun he => Occurrence.noConfusion he),
            uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
        ringState := fun r ch rid => by
          have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
              (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
            congr 1; ext pid; simp [hrs_iff_gt8 (hno_rmw ch rid)]
          dsimp only; rw [hcard]
          rcases inv.ringState r ch rid with
            ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
          · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (by intro he; simp [sigSetEm, waitFlagEm] at he)⟩
            rcases h2 pid with hlt | hge
            · exact .inl (by have := hrs_iff_gt8 (hno_rmw ch rid) r pid (thr0 hT); omega)
            · exact .inr ((hrs_iff_gt8 (hno_sig ch rid) r pid (thr0 hT)).mpr hge)
          · refine .inr ⟨h1, pidL, fun pid hne => (hrs_iff_gt8 (hno_sig ch rid) r pid (thr0 hT)).mpr (h2 pid hne), h3,
              ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
               fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
            rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
            · exact .inl ⟨by have := hrs_iff_gt8 (hno_sig ch rid) r pidL (thr0 hT); omega, hm0,
                fun pid => forall_ne_append (hns pid) (by intro he; simp [sigSetEm, waitFlagEm] at he)⟩
            · exact .inr ⟨(hrs_iff_gt8 (hno_sig ch rid) r pidL (thr0 hT)).mpr hge4, hm1, iS,
                by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
                fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; simp [sigSetEm, waitFlagEm] at h2'⟩
        ringMilestones := fun r pid thr ch rid => by
          obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
          refine ⟨fun h => ?_,
            fun hpos h => exists_append_old (m2 hpos ((hrs_iff_gt8 (hno_ws ch rid hpos) r pid (thr0 hT)).mp h)),
            fun hpos h => exists_append_old (m3 hpos ((hrs_iff_gt8 (hno_wa ch rid hpos) r pid thr).mp h)),
            fun h => exists_append_old (m4 ((hrs_iff_gt8 (hno_c ch rid) r pid thr).mp h)),
            fun hne h => forall_ne_append (m5 hne (by have := hrs_iff_gt8 (hno_c ch rid) r pid thr; omega)) (fun he => Occurrence.noConfusion he),
            fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
            fun h => exists_append_old (m7 ((hrs_iff_gt8 (hno_wb ch rid) r pid thr).mp h)),
            fun h => exists_append_old (m8 ((hrs_iff_gt8 (hno_rmw ch rid) r pid (thr0 hT)).mp h)),
            fun h => forall_ne_append (m9 (by have := hrs_iff_gt8 (hno_rmw ch rid) r pid (thr0 hT); omega)) (by intro he; simp [rsCntRmwEm, waitFlagEm] at he)⟩
          · by_cases h' : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
            · obtain ⟨rfl, rfl, rfl⟩ := h'
              dsimp only [rs'] at h; simp only [and_self, ↓reduceIte] at h
              by_cases hch : ch = ch₀
              · subst hch; exact ⟨c.history.length, by simp⟩
              · have hne : ch.val ≠ ch₀.val := Fin.val_ne_of_ne hch
                have hlt : ch.val < ch₀.val := by
                  by_contra hge; have hle : ch₀.val + 1 ≤ ch.val := by omega
                  have hmul := Nat.mul_le_mul_right (chunkStride G) hle
                  rw [Nat.add_mul, Nat.one_mul] at hmul; unfold chunkStride at hmul h; have := G.hRanks; omega
                have hmul := Nat.mul_le_mul_right (chunkStride G) (by omega : ch.val + 1 ≤ ch₀.val)
                rw [Nat.add_mul, Nat.one_mul] at hmul; unfold chunkStride at hmul; have := G.hRanks
                exact exists_append_old (m1 (by rw [hrs]; unfold chunkStride; omega))
            · dsimp only [rs'] at h; simp only [h', ↓reduceIte] at h; exact exists_append_old (m1 h)
        flagImpliesProd := fun r pid thr ch h p => by
          by_cases h' : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
          · obtain ⟨rfl, rfl, rfl⟩ := h'
            dsimp only [rs'] at h; simp only [and_self, ↓reduceIte] at h
            by_cases hch : ch = ch₀
            · subst hch; exact hall_prod p
            · have hne : ch.val ≠ ch₀.val := Fin.val_ne_of_ne hch
              have hlt : ch.val < ch₀.val := by
                by_contra hge; have hle : ch₀.val + 1 ≤ ch.val := by omega
                have hmul := Nat.mul_le_mul_right (chunkStride G) hle
                rw [Nat.add_mul, Nat.one_mul] at hmul; unfold chunkStride at hmul h; have := G.hRanks; omega
              have hmul := Nat.mul_le_mul_right (chunkStride G) (by omega : ch.val + 1 ≤ ch₀.val)
              rw [Nat.add_mul, Nat.one_mul] at hmul; unfold chunkStride at hmul; have := G.hRanks
              exact inv.flagImpliesProd r pid thr ch (by rw [hrs]; unfold chunkStride; omega) p
          · dsimp only [rs'] at h; simp only [h', ↓reduceIte] at h; exact inv.flagImpliesProd r pid thr ch h p
        sigImpliesPrev := fun r pid ch rid hpos h pid' =>
          (hrs_iff_gt8 (hno_rmw ch ⟨rid.val - 1, by have := rid.isLt; omega⟩) (G.ringPrev r) pid' (thr0 hT)).mpr
            (inv.sigImpliesPrev r pid ch rid hpos ((hrs_iff_gt8 (hno_ws ch rid hpos) r pid (thr0 hT)).mp h) pid')
        histClass := fun i x hix => by
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x hi).append hlt
          · have hlt := (List.getElem?_eq_some_iff.mp hiFlag0).1
            exact orR2 (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, thr₀, ch₀, rfl, pL0, iFlag0, hlt,
              by rw [List.getElem?_append_left hlt]; exact hiFlag0⟩)))
        gemmVal := inv.gemmVal
        symmVal := fun r pid thr ch rid hlt t cl hp ht hge =>
          inv.symmVal r pid thr ch rid hlt t cl hp ht ((hrs_iff_gt8 (hno_c ch rid) r pid thr).mp hge)
        outVal := fun r pid thr ch t cl hp ht hge =>
          inv.outVal r pid thr ch t cl hp ht ((hrs_iff_gt8 (hno_c ch _) r pid thr).mp hge)
        frame := inv.frame }⟩
  -- Fire 2: waitSigEm (base + 1 → +2, thr 0, rid > 0)
  · have hthr0 : thr₀ = thr0 hT := Fin.ext ht0
    subst hthr0
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | wait _ _ _ _ _ n hcount hholds =>
      simp only [Cmp.holds] at hholds; subst hholds
      set rPrev := G.ringPrev r₀
      set ridPrev : Fin G.numRanks := ⟨rid₀.val - 1, by have := rid₀.isLt; omega⟩
      have haddr_eq : G.symmSigAddr (G.ringPeer rPrev) ch₀ (G.ringSegment rPrev ridPrev) =
          G.symmSigAddr r₀ ch₀ (G.ringSegment r₀ rid₀) := by
        rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r₀ rid₀ hpos]
      have hsig1 : c.mem.cell (G.symmSigAddr (G.ringPeer rPrev) ch₀ (G.ringSegment rPrev ridPrev)) = .of .nat 1 := by
        rw [haddr_eq]
        rcases inv.ringState rPrev ch₀ ridPrev with ⟨_, _, _, hm0, _⟩ | ⟨_, _, _, _, _, (⟨_, hm0, _⟩ | ⟨_, hm1, _⟩)⟩
        · rw [haddr_eq] at hm0; simp [Machine.count?, hm0] at hcount
        · rw [haddr_eq] at hm0; simp [Machine.count?, hm0] at hcount
        · rw [haddr_eq] at hm1; exact hm1
      rcases inv.ringState rPrev ch₀ ridPrev with
        ⟨_, _, _, hm0, _⟩ | ⟨hdoneP, pidL0, _, _, _, (⟨_, hm0, _⟩ | ⟨_, _, iSig0, hiSig0, _⟩)⟩
      · rw [hm0] at hsig1; cases hsig1
      · rw [hm0] at hsig1; cases hsig1
      have hall_prev : ∀ pid', ringRmwThresh G ch₀ ridPrev ≤ rs rPrev pid' (thr0 hT) := fun pid' => by
        have hmem : pid' ∈ Finset.univ.filter fun q : Fin G.numRingCtas => ringRmwThresh G ch₀ ridPrev ≤ rs rPrev q (thr0 hT) := by
          rw [Finset.eq_univ_of_card (Finset.univ.filter fun q : Fin G.numRingCtas => ringRmwThresh G ch₀ ridPrev ≤ rs rPrev q (thr0 hT)) (by rw [hdoneP, Fintype.card_fin])]; exact Finset.mem_univ pid'
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hmem; exact hmem
      let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr0 hT then roundBase G ch₀ rid₀ + 2 else rs r pid thr
      let occ := Occurrence.issued (ringThr G r₀ pid₀ (thr0 hT)) (waitSigEm G r₀ pid₀ (thr0 hT) ch₀ rid₀)
      have hbarArr_eq : ∀ r pid thr, barArrOfStep G (rs' r pid thr) = barArrOfStep G (rs r pid thr) := fun r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h
          rw [hrs, barArrOfStep_round G ch₀ rid₀ 2 (by omega), barArrOfStep_round G ch₀ rid₀ 1 (by omega)]
          unfold barArrInRound; simp
        · rfl
      have hbarWP_eq : ∀ r pid thr, barWaitPassedOfStep G (rs' r pid thr) = barWaitPassedOfStep G (rs r pid thr) := fun r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h
          rw [hrs, barWaitPassedOfStep_round G ch₀ rid₀ 2 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 1 (by omega)]
          unfold barWaitPassedInRound; simp
        · rfl
      have hrs_ge_iff : ∀ {M : Nat}, roundBase G ch₀ rid₀ + 2 ≠ M →
          ∀ r pid thr, (M ≤ rs' r pid thr ↔ M ≤ rs r pid thr) := fun {M} hne r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs]; omega
        · rfl
      have hno_wf : ∀ ch : Fin G.nChunks, roundBase G ch₀ rid₀ + 2 ≠ ch.val * chunkStride G + 8 := fun ch => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
      have hno_wa : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 2 ≠ roundBase G ch rid + 6 := fun ch rid => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_c : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 2 ≠ roundBase G ch rid + 7 := fun ch rid => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_wb : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 2 ≠ roundBase G ch rid + 10 := fun ch rid => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_rmw : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 2 ≠ ringRmwThresh G ch rid := fun ch rid => by
        unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_sig : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 2 ≠ ringRmwThresh G ch rid + 4 := fun ch rid => by
        unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hext_cnt : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
        extendsRelease_issued_ne _ _ _ (fun k mo hacc hw => by simp [waitSigEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw)
      refine ⟨ps, rs', {
        noPending := inv.noPending
        otherNone := fun a' hnone => by
          have hne : a' ≠ ringThr G r₀ pid₀ (thr0 hT) := fun he => by
            subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ (thr0 hT)).agent = none at hnone
            rw [ptGeomWho?_agent] at hnone; cases hnone
          dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
        psBound := inv.psBound
        rsBound := fun r pid thr => by
          dsimp only [rs']; split_ifs
          · unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega
          · exact inv.rsBound r pid thr
        prodPC := fun r ch p => by
          dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ (thr0 hT))]; exact inv.prodPC r ch p
        ringPC := fun r pid thr => by
          dsimp only [rs']
          by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr0 hT
          · obtain ⟨rfl, rfl, rfl⟩ := h
            simp only [and_self, ↓reduceIte, Function.update_self]
            exact (ringCursorAt_round G T r pid (thr0 hT) ch₀ rid₀ 2 (by omega)).symm
          · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ (thr0 hT) := fun he => by
              obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
            simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
        ringNoWait0 := fun r pid thr ch => by
          dsimp only [rs']; split_ifs
          · unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
          · exact inv.ringNoWait0 r pid thr ch
        nonZeroSkip := fun r pid thr ch rid hne0 => by
          dsimp only [rs']; split_ifs with h
          · exact (hne0 (by rw [h.2.2])).elim
          · exact inv.nonZeroSkip r pid thr ch rid hne0
        barCount := fun r pid => by
          change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
          rw [counterValue_append_issued]; simp only [waitSigEm, Event.bump?]
          change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _
          rw [inv.barCount r pid]; exact Finset.sum_congr rfl fun thr _ => (hbarArr_eq r pid thr).symm
        barArrTrace := fun r pid thr => by
          rw [barArrivalsIn_append_len, hbarArr_eq, inv.barArrTrace r pid thr]
          simp [Occurrence.event?, waitSigEm, Event.bump?]
        barSync := fun r pid t₁ t₂ => by rw [hbarWP_eq, hbarArr_eq]; exact inv.barSync r pid t₁ t₂
        prodState := fun r ch => by
          rcases inv.prodState r ch with
            ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
          · exact .inl ⟨h1, h2, h3, h4, extendsRelease_all_append h5 (hext_cnt r ch),
              fun p => forall_ne_append (h6 p) (by intro he; simp [flagSetEm, waitSigEm] at he)⟩
          · exact .inr ⟨h1, pL, h2, h3, h4, h5,
              ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
               extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
               fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
              fun hne7 => extendsRelease_all_append (hrel7 hne7) (hext_cnt r ch),
              fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
                fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; simp [flagSetEm, waitSigEm] at h2'⟩,
              fun h47 p' => forall_ne_append (hflN h47 p') (by intro he; simp [flagSetEm, waitSigEm] at he)⟩
        prodMilestones := fun r ch p => by
          obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
          refine ⟨fun h => exists_append_old (m1 h),
            fun hne h0 => forall_ne_append (m2 hne h0) (fun he => Occurrence.noConfusion he),
            fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
            fun h => exists_append_old (m4 h),
            fun h => forall_ne_append (m5 h) (by intro he; simp [cntRmwEm, waitSigEm] at he),
            fun h => forall_ne_append (m6 h) (fun he => Occurrence.noConfusion he),
            uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
        ringState := fun r ch rid => by
          have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
              (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
            congr 1; ext pid; simp [hrs_ge_iff (hno_rmw ch rid)]
          dsimp only; rw [hcard]
          rcases inv.ringState r ch rid with
            ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
          · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (by intro he; simp [sigSetEm, waitSigEm] at he)⟩
            rcases h2 pid with hlt | hge
            · exact .inl (by have := hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT); omega)
            · exact .inr ((hrs_ge_iff (hno_sig ch rid) r pid (thr0 hT)).mpr hge)
          · refine .inr ⟨h1, pidL, fun pid hne => (hrs_ge_iff (hno_sig ch rid) r pid (thr0 hT)).mpr (h2 pid hne), h3,
              ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
               fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
            rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
            · exact .inl ⟨by have := hrs_ge_iff (hno_sig ch rid) r pidL (thr0 hT); omega, hm0,
                fun pid => forall_ne_append (hns pid) (by intro he; simp [sigSetEm, waitSigEm] at he)⟩
            · exact .inr ⟨(hrs_ge_iff (hno_sig ch rid) r pidL (thr0 hT)).mpr hge4, hm1, iS,
                by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
                fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; simp [sigSetEm, waitSigEm] at h2'⟩
        ringMilestones := fun r pid thr ch rid => by
          obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
          refine ⟨fun h => exists_append_old (m1 ((hrs_ge_iff (hno_wf ch) r pid thr).mp h)),
            fun hpos' h => ?_,
            fun hpos' h => exists_append_old (m3 hpos' ((hrs_ge_iff (hno_wa ch rid) r pid thr).mp h)),
            fun h => exists_append_old (m4 ((hrs_ge_iff (hno_c ch rid) r pid thr).mp h)),
            fun hne h => forall_ne_append (m5 hne (by have := hrs_ge_iff (hno_c ch rid) r pid thr; omega)) (fun he => Occurrence.noConfusion he),
            fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
            fun h => exists_append_old (m7 ((hrs_ge_iff (hno_wb ch rid) r pid thr).mp h)),
            fun h => exists_append_old (m8 ((hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT)).mp h)),
            fun h => forall_ne_append (m9 (by have := hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT); omega)) (by intro he; simp [rsCntRmwEm, waitSigEm] at he)⟩
          · by_cases h' : r = r₀ ∧ pid = pid₀
            · obtain ⟨rfl, rfl⟩ := h'
              dsimp only [rs'] at h; simp only [and_self, ↓reduceIte] at h
              by_cases hcr : ch = ch₀ ∧ rid = rid₀
              · obtain ⟨rfl, rfl⟩ := hcr; exact ⟨c.history.length, by simp⟩
              · have hne2 : roundBase G ch₀ rid₀ + 2 ≠ roundBase G ch rid + 2 := fun heq => by
                  unfold roundBase at heq
                  by_cases hch : ch.val = ch₀.val
                  · rw [hch] at heq; exact hcr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                  · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at heq hsep; omega
                exact exists_append_old (m2 hpos' (by rw [hrs]; omega))
            · dsimp only [rs'] at h; simp only [and_true, h', ↓reduceIte] at h
              exact exists_append_old (m2 hpos' h)
        flagImpliesProd := fun r pid thr ch h =>
          inv.flagImpliesProd r pid thr ch ((hrs_ge_iff (hno_wf ch) r pid thr).mp h)
        sigImpliesPrev := fun r pid ch rid hpos' h pid' => by
          apply (hrs_ge_iff (hno_rmw ch ⟨rid.val - 1, by have := rid.isLt; omega⟩) (G.ringPrev r) pid' (thr0 hT)).mpr
          by_cases h' : r = r₀ ∧ pid = pid₀
          · obtain ⟨rfl, rfl⟩ := h'
            dsimp only [rs'] at h; simp only [and_self, ↓reduceIte] at h
            by_cases hcr : ch = ch₀ ∧ rid = rid₀
            · obtain ⟨rfl, rfl⟩ := hcr; exact hall_prev pid'
            · have hne2 : roundBase G ch₀ rid₀ + 2 ≠ roundBase G ch rid + 2 := fun heq => by
                unfold roundBase at heq
                by_cases hch : ch.val = ch₀.val
                · rw [hch] at heq; exact hcr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at heq hsep; omega
              exact inv.sigImpliesPrev r pid ch rid hpos' (by rw [hrs]; omega) pid'
          · dsimp only [rs'] at h; simp only [and_true, h', ↓reduceIte] at h
            exact inv.sigImpliesPrev r pid ch rid hpos' h pid'
        histClass := fun i x hix => by
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x hi).append hlt
          · have hlt := (List.getElem?_eq_some_iff.mp hiSig0).1
            exact orR2 (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, ch₀, rid₀, hpos, rfl, pidL0, iSig0, hlt,
              by rw [List.getElem?_append_left hlt]; exact hiSig0⟩))))
        gemmVal := inv.gemmVal
        symmVal := fun r pid thr ch rid hlt t cl hp ht hge =>
          inv.symmVal r pid thr ch rid hlt t cl hp ht ((hrs_ge_iff (hno_c ch rid) r pid thr).mp hge)
        outVal := fun r pid thr ch t cl hp ht hge =>
          inv.outVal r pid thr ch t cl hp ht ((hrs_ge_iff (hno_c ch _) r pid thr).mp hge)
        frame := inv.frame }⟩
  -- Fire 3: barArrEm (Barrier A: base + 3 → +4, rid > 0)
  · obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | bump _ _ _ _ =>
      have hbar4 : barArrOfStep G (roundBase G ch₀ rid₀ + 4) = barRoundA G ch₀ rid₀ := by
        rw [barArrOfStep_round G ch₀ rid₀ 4 (by omega)]; unfold barArrInRound barRoundA
        have hne : rid₀.val ≠ 0 := Nat.ne_of_gt hpos
        simp [hne]; omega
      have hbar3 : barArrOfStep G (roundBase G ch₀ rid₀ + 3) = barRoundA G ch₀ rid₀ - 1 := by
        rw [barArrOfStep_round G ch₀ rid₀ 3 (by omega)]; unfold barArrInRound barRoundA
        have hne : rid₀.val ≠ 0 := Nat.ne_of_gt hpos
        simp [hne]; omega
      change PTGeomInv G T hT persist vals s₀ { mem := c.mem, history := c.history ++ [Occurrence.issued (ringThr G r₀ pid₀ thr₀) (barArrEm G r₀ pid₀ thr₀)], pending := c.pending, pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀) (some (.ready _)) }
      dsimp only
      apply ring_barArr_step inv r₀ pid₀ thr₀ _
        (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
        (by rw [hrs, show roundBase G ch₀ rid₀ + 3 + 1 = roundBase G ch₀ rid₀ + 4 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 4 (by omega))
        (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
        (fun _ ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (by rw [hrs, show roundBase G ch₀ rid₀ + 3 + 1 = roundBase G ch₀ rid₀ + 4 by omega, hbar4, hbar3]; have := barRoundA_pos G ch₀ rid₀ hpos; omega)
        (by rw [hrs, show roundBase G ch₀ rid₀ + 3 + 1 = roundBase G ch₀ rid₀ + 4 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 4 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 3 (by omega)]; unfold barWaitPassedInRound; simp)
        (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid hpos' ht0 heq => by
          rw [hrs, show roundBase G ch₀ rid₀ + 3 + 1 = roundBase G ch₀ rid₀ + 4 by omega, hbar4] at heq
          obtain ⟨rfl, rfl⟩ := barRoundA_inj hpos hpos' heq
          obtain ⟨iWS, hiWS⟩ := (inv.ringMilestones r₀ pid₀ thr₀ ch₀ rid₀).2.1 hpos (by rw [← ht0, hrs]; omega)
          exact ⟨iWS, (List.getElem?_eq_some_iff.mp hiWS).1, hiWS⟩)
        (fun ch rid heq => by
          rw [hrs, show roundBase G ch₀ rid₀ + 3 + 1 = roundBase G ch₀ rid₀ + 4 by omega, hbar4] at heq
          exact (barRoundA_ne_barRoundB G ch₀ ch rid₀ rid hpos heq).elim)
  -- Fire 4: barWaitEm (Barrier A: base + 5 → +6, rid > 0)
  · obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | wait _ _ _ _ _ n hcount hholds =>
      simp only [Cmp.holds] at hholds
      have hval_eq : n = ∑ thr : Fin T, barArrOfStep G (rs r₀ pid₀ thr) := by
        have hcv : Counter.value (fun _ => 0) c.trace (ctaBar G r₀ pid₀) = n := by
          simp only [Machine.count?, ringPTGeomLaunch] at hcount
          exact Option.some.inj hcount
        rw [← hcv, inv.barCount r₀ pid₀]
      rw [hval_eq] at hholds
      dsimp only
      apply ring_barWait_step inv r₀ pid₀ thr₀ (barRoundA G ch₀ rid₀) (barRoundA_pos G ch₀ rid₀ hpos)
        (roundBase G ch₀ rid₀ + 6) _ hholds
        (by unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
        (ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 6 (by omega))
        (fun ch => by unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
        (fun _ ch rid => by unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (by rw [hrs, barArrOfStep_round G ch₀ rid₀ 6 (by omega), barArrOfStep_round G ch₀ rid₀ 5 (by omega)]; unfold barArrInRound; simp)
        (by rw [barWaitPassedOfStep_round G ch₀ rid₀ 6 (by omega)]; unfold barWaitPassedInRound barRoundA; simp [show rid₀.val ≠ 0 by omega]; omega)
        (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
        (fun ch rid _ => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid _ hge hlt => by
          rw [hrs] at hlt
          have hcr : ch = ch₀ ∧ rid = rid₀ := by
            unfold roundBase at hge hlt
            by_cases hch : ch.val = ch₀.val
            · rw [hch] at hge hlt; exact ⟨Fin.ext hch, Fin.ext (by omega)⟩
            · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at hge hlt hsep; omega
          rw [hcr.1, hcr.2])
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid hge hlt => by rw [hrs] at hlt; unfold roundBase at hge hlt; by_cases hch : ch.val = ch₀.val; { rw [hch] at hge hlt; omega }; { have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at hge hlt hsep; omega })
        (fun ch rid _ => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid _ => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Fire 5: barArrEm (Barrier B: base + 7 → +8)
  · obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | bump _ _ _ _ =>
      have hbar8 : barArrOfStep G (roundBase G ch₀ rid₀ + 8) = barRoundB G ch₀ rid₀ := by
        rw [barArrOfStep_round G ch₀ rid₀ 8 (by omega)]; unfold barArrInRound barRoundB
        split_ifs <;> omega
      have hbar7 : barArrOfStep G (roundBase G ch₀ rid₀ + 7) = barRoundB G ch₀ rid₀ - 1 := by
        rw [barArrOfStep_round G ch₀ rid₀ 7 (by omega)]; unfold barArrInRound barRoundB
        split_ifs <;> omega
      change PTGeomInv G T hT persist vals s₀ { mem := c.mem, history := c.history ++ [Occurrence.issued (ringThr G r₀ pid₀ thr₀) (barArrEm G r₀ pid₀ thr₀)], pending := c.pending, pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀) (some (.ready _)) }
      dsimp only
      apply ring_barArr_step inv r₀ pid₀ thr₀ _
        (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
        (by rw [hrs, show roundBase G ch₀ rid₀ + 7 + 1 = roundBase G ch₀ rid₀ + 8 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 8 (by omega))
        (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
        (fun _ ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (by rw [hrs, show roundBase G ch₀ rid₀ + 7 + 1 = roundBase G ch₀ rid₀ + 8 by omega, hbar8, hbar7]; have := barRoundB_pos G ch₀ rid₀; omega)
        (by rw [hrs, show roundBase G ch₀ rid₀ + 7 + 1 = roundBase G ch₀ rid₀ + 8 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 8 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 7 (by omega)]; unfold barWaitPassedInRound; simp)
        (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid hpos' _ heq => by
          rw [hrs, show roundBase G ch₀ rid₀ + 7 + 1 = roundBase G ch₀ rid₀ + 8 by omega, hbar8] at heq
          exact (barRoundA_ne_barRoundB G ch ch₀ rid rid₀ hpos' heq.symm).elim)
        (fun ch rid heq => by
          rw [hrs, show roundBase G ch₀ rid₀ + 7 + 1 = roundBase G ch₀ rid₀ + 8 by omega, hbar8] at heq
          obtain ⟨rfl, rfl⟩ := barRoundB_inj heq
          obtain ⟨iC, hiC⟩ := (inv.ringMilestones r₀ pid₀ thr₀ ch₀ rid₀).2.2.2.1 (by rw [hrs])
          exact ⟨iC, (List.getElem?_eq_some_iff.mp hiC).1, hiC⟩)
  -- Fire 6: barWaitEm (Barrier B: base + 9 → +10 if thr 0, else +16)
  · obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | wait _ _ _ _ _ n hcount hholds =>
      simp only [Cmp.holds] at hholds
      have hval_eq : n = ∑ thr : Fin T, barArrOfStep G (rs r₀ pid₀ thr) := by
        have hcv : Counter.value (fun _ => 0) c.trace (ctaBar G r₀ pid₀) = n := by
          simp only [Machine.count?, ringPTGeomLaunch] at hcount
          exact Option.some.inj hcount
        rw [← hcv, inv.barCount r₀ pid₀]
      rw [hval_eq] at hholds
      let vNew := if thr₀.val == 0 then roundBase G ch₀ rid₀ + 10 else roundBase G ch₀ rid₀ + 16
      dsimp only
      apply ring_barWait_step inv r₀ pid₀ thr₀ (barRoundB G ch₀ rid₀) (barRoundB_pos G ch₀ rid₀)
        vNew _ hholds
        (by dsimp only [vNew]; split_ifs <;> (unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega))
        (by dsimp only [vNew]; cases h0 : (thr₀.val == 0)
            · simp only [Bool.false_eq_true, ↓reduceIte]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 16 (by omega)
            · simp only [↓reduceIte]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 10 (by omega))
        (fun ch => by dsimp only [vNew]; split_ifs <;> (unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }))
        (fun hne0 ch rid => by
          have hbf : (thr₀.val == 0) = false := beq_false_of_ne hne0
          dsimp only [vNew]; rw [hbf]; simp only [Bool.false_eq_true, ↓reduceIte]
          unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (by dsimp only [vNew]; rw [hrs]; split_ifs <;>
            (try rw [barArrOfStep_round G ch₀ rid₀ 10 (by omega)]) <;>
            (try rw [barArrOfStep_round G ch₀ rid₀ 16 (by omega)]) <;>
            (rw [barArrOfStep_round G ch₀ rid₀ 9 (by omega)]; unfold barArrInRound; simp))
        (by dsimp only [vNew]; split_ifs <;>
            (try rw [barWaitPassedOfStep_round G ch₀ rid₀ 10 (by omega)]) <;>
            (try rw [barWaitPassedOfStep_round G ch₀ rid₀ 16 (by omega)]) <;>
            (unfold barWaitPassedInRound barRoundB; split_ifs <;> omega))
        (fun ch => by dsimp only [vNew]; rw [hrs]; split_ifs <;> (unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }))
        (fun ch rid ht0 => by
          have hbt : (thr₀.val == 0) = true := beq_iff_eq.mpr (by rw [ht0])
          dsimp only [vNew]; rw [hbt, hrs]; simp only [↓reduceIte]
          unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid _ hge hlt => by
          dsimp only [vNew] at hge; rw [hrs] at hlt; split_ifs at hge <;>
            (unfold roundBase at hge hlt; by_cases hch : ch.val = ch₀.val; { rw [hch] at hge hlt; omega }; { have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at hge hlt hsep; omega }))
        (fun ch rid => by dsimp only [vNew]; rw [hrs]; split_ifs <;> (unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }))
        (fun ch rid hge hlt => by
          dsimp only [vNew] at hge; rw [hrs] at hlt
          have hcr : ch = ch₀ ∧ rid = rid₀ := by
            split_ifs at hge <;>
              (unfold roundBase at hge hlt; by_cases hch : ch.val = ch₀.val;
               · rw [hch] at hge hlt; exact ⟨Fin.ext hch, Fin.ext (by omega)⟩
               · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at hge hlt hsep; omega)
          rw [hcr.1, hcr.2])
        (fun ch rid ht0 => by
          have hbt : (thr₀.val == 0) = true := beq_iff_eq.mpr (by rw [ht0])
          dsimp only [vNew]; rw [hbt, hrs]; simp only [↓reduceIte]
          unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid ht0 => by
          have hbt : (thr₀.val == 0) = true := beq_iff_eq.mpr (by rw [ht0])
          dsimp only [vNew]; rw [hbt, hrs]; simp only [↓reduceIte]
          unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
  -- Fire 7: rsCntRmwEm (base + 11 → +12 if last CTA, else +16, thr 0)
  · have hthr0 : thr₀ = thr0 hT := Fin.ext ht0
    subst hthr0
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | bump _ _ old hread =>
      let seg₀ := G.ringSegment r₀ rid₀
      let th₀ := ringRmwThresh G ch₀ rid₀
      rcases inv.ringState r₀ ch₀ rid₀ with
        ⟨hdone0, hvals0, hmc0, hsig0, hns0⟩ | ⟨hdone0, pidL0, hoth0, _⟩
      · have hold_eq : old = (Finset.univ.filter fun pid : Fin G.numRingCtas => th₀ ≤ rs r₀ pid (thr0 hT)).card := by
          have hr := hread rfl; simp [Machine.count?, hmc0] at hr; exact hr.symm
        have hcell_ne : ∀ addr, addr ≠ G.rsCntAddr r₀ ch₀ (G.ringSegment r₀ rid₀) →
            (w.put c.mem (G.rsCntAddr r₀ ch₀ (G.ringSegment r₀ rid₀)) (.of .nat (old + 1))).cell addr = c.mem.cell addr :=
          fun addr hne => w.read_other c.mem (G.rsCntAddr r₀ ch₀ (G.ringSegment r₀ rid₀)) addr _ hne
        have hcell_self : (w.put c.mem (G.rsCntAddr r₀ ch₀ (G.ringSegment r₀ rid₀)) (.of .nat (old + 1))).cell (G.rsCntAddr r₀ ch₀ (G.ringSegment r₀ rid₀)) = .of .nat (old + 1) := w.read_same _ _ _
        let isLast := old + 1 == G.numRingCtas
        let vNew := if isLast then th₀ else th₀ + 4
        let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr0 hT then vNew else rs r pid thr
        let occ := Occurrence.issued (ringThr G r₀ pid₀ (thr0 hT)) (rsCntRmwEm G r₀ pid₀ (thr0 hT) ch₀ rid₀)
        have hbarArr_eq : ∀ r pid thr, barArrOfStep G (rs' r pid thr) = barArrOfStep G (rs r pid thr) := fun r pid thr => by
          dsimp only [rs', vNew, th₀, ringRmwThresh]; split_ifs with h h2
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs, barArrOfStep_round G ch₀ rid₀ 12 (by omega), barArrOfStep_round G ch₀ rid₀ 11 (by omega)]; unfold barArrInRound; simp
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs, show roundBase G ch₀ rid₀ + 12 + 4 = roundBase G ch₀ rid₀ + 16 by omega,
              barArrOfStep_round G ch₀ rid₀ 16 (by omega), barArrOfStep_round G ch₀ rid₀ 11 (by omega)]; unfold barArrInRound; simp
          · rfl
        have hbarWP_eq : ∀ r pid thr, barWaitPassedOfStep G (rs' r pid thr) = barWaitPassedOfStep G (rs r pid thr) := fun r pid thr => by
          dsimp only [rs', vNew, th₀, ringRmwThresh]; split_ifs with h h2
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs, barWaitPassedOfStep_round G ch₀ rid₀ 12 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 11 (by omega)]; unfold barWaitPassedInRound; simp
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs, show roundBase G ch₀ rid₀ + 12 + 4 = roundBase G ch₀ rid₀ + 16 by omega,
              barWaitPassedOfStep_round G ch₀ rid₀ 16 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 11 (by omega)]; unfold barWaitPassedInRound; simp
          · rfl
        have hcard_inc : (Finset.univ.filter fun pid : Fin G.numRingCtas => th₀ ≤ rs' r₀ pid (thr0 hT)).card = old + 1 := by
          rw [hold_eq]
          have := card_filter_update_inc (fun pid => rs r₀ pid (thr0 hT)) pid₀ vNew th₀
            (by dsimp only; rw [hrs]; unfold th₀ ringRmwThresh; omega) (by dsimp only [vNew]; split_ifs <;> omega)
          convert this using 2; ext pid; by_cases hp : pid = pid₀ <;> simp [rs', hp]
        have hrs_iff_out : ∀ {M : Nat}, (∀ k, roundBase G ch₀ rid₀ + 11 < k → k ≤ roundBase G ch₀ rid₀ + 16 → k ≠ M) →
            ∀ r pid thr, (M ≤ rs' r pid thr ↔ M ≤ rs r pid thr) := fun {M} hno r pid thr => by
          dsimp only [rs', vNew, th₀, ringRmwThresh]; split_ifs with h h2
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs]
            exact ⟨fun hle => by by_contra hlt; exact hno M (by omega) (by omega) rfl, fun hle => by omega⟩
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs]
            exact ⟨fun hle => by by_contra hlt; exact hno M (by omega) (by omega) rfl, fun hle => by omega⟩
          · rfl
        have hno_wf : ∀ ch : Fin G.nChunks, ∀ k, roundBase G ch₀ rid₀ + 11 < k → k ≤ roundBase G ch₀ rid₀ + 16 → k ≠ ch.val * chunkStride G + 8 :=
          fun ch k h1 h2 => by unfold roundBase at *; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
        have hno_ws : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), ∀ k, roundBase G ch₀ rid₀ + 11 < k → k ≤ roundBase G ch₀ rid₀ + 16 → k ≠ roundBase G ch rid + 2 :=
          fun ch rid k h1 h2 => by unfold roundBase at *; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hno_wa : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), ∀ k, roundBase G ch₀ rid₀ + 11 < k → k ≤ roundBase G ch₀ rid₀ + 16 → k ≠ roundBase G ch rid + 6 :=
          fun ch rid k h1 h2 => by unfold roundBase at *; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hno_c : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), ∀ k, roundBase G ch₀ rid₀ + 11 < k → k ≤ roundBase G ch₀ rid₀ + 16 → k ≠ roundBase G ch rid + 7 :=
          fun ch rid k h1 h2 => by unfold roundBase at *; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hno_wb : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), ∀ k, roundBase G ch₀ rid₀ + 11 < k → k ≤ roundBase G ch₀ rid₀ + 16 → k ≠ roundBase G ch rid + 10 :=
          fun ch rid k h1 h2 => by unfold roundBase at *; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hext_cnt : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
          extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
            simp only [rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
            have := congrArg Addr.region hacc.2.1; simp [cntAddr, rsCntAddr] at this)
        change PTGeomInv G T hT persist vals s₀ { mem := w.put c.mem (G.rsCntAddr r₀ ch₀ (G.ringSegment r₀ rid₀)) (.of .nat (old + 1)), history := c.history ++ [occ], pending := c.pending, pc := Function.update c.pc (ringThr G r₀ pid₀ (thr0 hT)) (some (.ready (rsCntCont G ch₀ rid₀ [some (.of .nat old)]))) }
        refine ⟨ps, rs', {
          noPending := inv.noPending
          otherNone := fun a' hnone => by
            have hne : a' ≠ ringThr G r₀ pid₀ (thr0 hT) := fun he => by
              subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ (thr0 hT)).agent = none at hnone
              rw [ptGeomWho?_agent] at hnone; cases hnone
            dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
          psBound := inv.psBound
          rsBound := fun r pid thr => by
            dsimp only [rs', vNew, th₀, ringRmwThresh]; split_ifs <;>
              first | (unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega) | exact inv.rsBound r pid thr
          prodPC := fun r ch p => by
            dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ (thr0 hT))]; exact inv.prodPC r ch p
          ringPC := fun r pid thr => by
            dsimp only [rs']
            by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr0 hT
            · obtain ⟨rfl, rfl, rfl⟩ := h
              simp only [and_self, ↓reduceIte, Function.update_self, MemCell.of, rsCntCont]
              dsimp only [vNew, isLast, th₀, ringRmwThresh]
              by_cases hc : old + 1 = G.numRingCtas
              · simp only [hc, beq_self_eq_true, ↓reduceIte]
                exact (ringCursorAt_round G T r pid (thr0 hT) ch₀ rid₀ 12 (by omega)).symm
              · simp only [beq_false_of_ne hc, Bool.false_eq_true, ↓reduceIte]
                rw [show roundBase G ch₀ rid₀ + 12 + 4 = roundBase G ch₀ rid₀ + 16 by omega]
                exact (ringCursorAt_round G T r pid (thr0 hT) ch₀ rid₀ 16 (by omega)).symm
            · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ (thr0 hT) := fun he => by
                obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
              simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
          ringNoWait0 := fun r pid thr ch => by
            dsimp only [rs', vNew, th₀, ringRmwThresh]; split_ifs <;>
              first | (unfold roundBase; by_cases h' : ch.val = ch₀.val; { rw [h']; omega }; { have := chunk_sep G h'; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }) | exact inv.ringNoWait0 r pid thr ch
          nonZeroSkip := fun r pid thr ch rid hne0 => by
            dsimp only [rs']; split_ifs with h
            · exact (hne0 (by rw [h.2.2])).elim
            · exact inv.nonZeroSkip r pid thr ch rid hne0
          barCount := fun r pid => by
            change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
            rw [counterValue_append_issued]; simp only [rsCntRmwEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
            change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _
            rw [inv.barCount r pid]; exact Finset.sum_congr rfl fun thr _ => (hbarArr_eq r pid thr).symm
          barArrTrace := fun r pid thr => by
            rw [barArrivalsIn_append_len, hbarArr_eq, inv.barArrTrace r pid thr]
            simp [occ, Occurrence.event?, rsCntRmwEm, Event.bump?, ctaBar]
          barSync := fun r pid t₁ t₂ => by rw [hbarWP_eq, hbarArr_eq]; exact inv.barSync r pid t₁ t₂
          prodState := fun r ch => by
            dsimp only
            rw [hcell_ne (G.cntAddr r ch) (by intro h; have := congrArg Addr.region h; simp [cntAddr, rsCntAddr] at this),
                hcell_ne (G.flagAddr r ch) (by intro h; have := congrArg Addr.region h; simp [flagAddr, rsCntAddr] at this)]
            rcases inv.prodState r ch with
              ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
            · exact .inl ⟨h1, h2, h3, h4, extendsRelease_all_append h5 (hext_cnt r ch),
                fun p => forall_ne_append (h6 p) (by intro he; simp [occ, flagSetEm, rsCntRmwEm] at he)⟩
            · exact .inr ⟨h1, pL, h2, h3, h4, h5,
                ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
                 extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
                 fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
                fun hne7 => extendsRelease_all_append (hrel7 hne7) (hext_cnt r ch),
                fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
                  fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; simp [occ, flagSetEm, rsCntRmwEm] at h2'⟩,
                fun h47 p' => forall_ne_append (hflN h47 p') (by intro he; simp [occ, flagSetEm, rsCntRmwEm] at he)⟩
          prodMilestones := fun r ch p => by
            obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
            refine ⟨fun h => exists_append_old (m1 h),
              fun hne h0 => forall_ne_append (m2 hne h0) (fun he => Occurrence.noConfusion he),
              fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
              fun h => exists_append_old (m4 h),
              fun h => forall_ne_append (m5 h) (by intro he; simp [occ, cntRmwEm, rsCntRmwEm] at he),
              fun h => forall_ne_append (m6 h) (fun he => Occurrence.noConfusion he),
              uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
          ringState := fun r ch rid => by
            by_cases hrc : r = r₀ ∧ ch = ch₀ ∧ rid = rid₀
            · obtain ⟨rfl, rfl, rfl⟩ := hrc
              dsimp only; rw [hcard_inc]
              have hsig_eq : (w.put c.mem (G.rsCntAddr r ch (G.ringSegment r rid)) (.of .nat (old + 1))).cell (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) = .of .nat 0 := by
                rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [symmSigAddr, rsCntAddr] at this)]; exact hsig0
              by_cases hlast : old + 1 = G.numRingCtas
              · refine .inr ⟨hlast, pid₀, fun pid hne => ?_, by rw [hcell_self, hlast],
                  ⟨c.history.length, by simp [occ], fun pid' => ?_⟩,
                  .inl ⟨by simp [rs', vNew, isLast, hlast, th₀], hsig_eq,
                    fun pid => forall_ne_append (hns0 pid) (by intro he; simp [occ, sigSetEm, rsCntRmwEm] at he)⟩⟩
                · have hmem : pid ∈ Finset.univ.filter fun q : Fin G.numRingCtas => th₀ ≤ rs' r q (thr0 hT) := by
                    rw [Finset.eq_univ_of_card (Finset.univ.filter fun q : Fin G.numRingCtas => th₀ ≤ rs' r q (thr0 hT)) (by rw [hcard_inc, hlast, Fintype.card_fin])]; exact Finset.mem_univ pid
                  simp only [Finset.mem_filter, Finset.mem_univ, true_and, rs', hne, false_and, ↓reduceIte] at hmem
                  rcases hvals0 pid with hlt | hge
                  · omega
                  · simp [rs', hne]; exact hge
                · by_cases hp' : pid' = pid₀
                  · subst hp'; exact ⟨c.history.length, le_refl _, by simp [occ]⟩
                  · have hmem : pid' ∈ Finset.univ.filter fun q : Fin G.numRingCtas => th₀ ≤ rs' r q (thr0 hT) := by
                      rw [Finset.eq_univ_of_card (Finset.univ.filter fun q : Fin G.numRingCtas => th₀ ≤ rs' r q (thr0 hT)) (by rw [hcard_inc, hlast, Fintype.card_fin])]; exact Finset.mem_univ pid'
                    simp only [Finset.mem_filter, Finset.mem_univ, true_and, rs', hp', false_and, ↓reduceIte] at hmem
                    obtain ⟨j, hj⟩ := (inv.ringMilestones r pid' (thr0 hT) ch rid).2.2.2.2.2.2.2.1 hmem
                    have hjlt := (List.getElem?_eq_some_iff.mp hj).1
                    exact ⟨j, Nat.le_of_lt hjlt, by rw [List.getElem?_append_left hjlt]; exact hj⟩
              · have hlt_new : old + 1 < G.numRingCtas := by dsimp only [th₀] at hold_eq; omega
                have hneB : (old + 1 == G.numRingCtas) = false := beq_false_of_ne hlast
                exact .inl ⟨hlt_new, fun pid => by
                    dsimp only [rs', vNew, isLast]; simp only [hneB, Bool.false_eq_true, ↓reduceIte]
                    split_ifs
                    · exact .inr (le_refl _)
                    · exact hvals0 pid,
                  hcell_self, hsig_eq, fun pid => forall_ne_append (hns0 pid) (by intro he; simp [occ, sigSetEm, rsCntRmwEm] at he)⟩
            · have hne_addr : G.rsCntAddr r ch (G.ringSegment r rid) ≠ G.rsCntAddr r₀ ch₀ seg₀ := fun he => by
                obtain ⟨rfl, rfl, hseg⟩ := G.rsCntAddr_inj he
                exact hrc ⟨rfl, rfl, G.ringSegment_inj_right hseg⟩
              have hrs_eq_rmw : ∀ pid, ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT) ↔ ringRmwThresh G ch rid ≤ rs r pid (thr0 hT) := fun pid => by
                by_cases hr : r = r₀
                · subst hr
                  have hne_cr : ¬ (ch = ch₀ ∧ rid = rid₀) := fun ⟨hc, hr'⟩ => hrc ⟨rfl, hc, hr'⟩
                  apply hrs_iff_out (fun k h1 h2 heq => by
                    unfold ringRmwThresh at heq; unfold roundBase at h1 h2 heq
                    by_cases hch : ch.val = ch₀.val
                    · rw [hch] at heq; exact hne_cr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                    · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at h1 h2 heq hsep; omega)
                · dsimp only [rs']; simp [hr]
              have hrs_eq_sig : ∀ pid, ringRmwThresh G ch rid + 4 ≤ rs' r pid (thr0 hT) ↔ ringRmwThresh G ch rid + 4 ≤ rs r pid (thr0 hT) := fun pid => by
                by_cases hr : r = r₀
                · subst hr
                  have hne_cr : ¬ (ch = ch₀ ∧ rid = rid₀) := fun ⟨hc, hr'⟩ => hrc ⟨rfl, hc, hr'⟩
                  apply hrs_iff_out (fun k h1 h2 heq => by
                    unfold ringRmwThresh at heq; unfold roundBase at h1 h2 heq
                    by_cases hch : ch.val = ch₀.val
                    · rw [hch] at heq; exact hne_cr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                    · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at h1 h2 heq hsep; omega)
                · dsimp only [rs']; simp [hr]
              have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
                  (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
                congr 1; ext pid; simp [hrs_eq_rmw]
              dsimp only; rw [hcard, hcell_ne _ hne_addr,
                hcell_ne (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (by intro h; have := congrArg Addr.region h; simp [symmSigAddr, rsCntAddr] at this)]
              rcases inv.ringState r ch rid with
                ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
              · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (by intro he; simp [occ, sigSetEm, rsCntRmwEm] at he)⟩
                rcases h2 pid with hlt | hge
                · exact .inl (by have := hrs_eq_rmw pid; omega)
                · exact .inr ((hrs_eq_sig pid).mpr hge)
              · refine .inr ⟨h1, pidL, fun pid hne => (hrs_eq_sig pid).mpr (h2 pid hne), h3,
                  ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
                   fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
                rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
                · exact .inl ⟨by have := hrs_eq_sig pidL; omega, hm0,
                    fun pid => forall_ne_append (hns pid) (by intro he; simp [occ, sigSetEm, rsCntRmwEm] at he)⟩
                · exact .inr ⟨(hrs_eq_sig pidL).mpr hge4, hm1, iS,
                    by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
                    fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; simp [occ, sigSetEm, rsCntRmwEm] at h2'⟩
          ringMilestones := fun r pid thr ch rid => by
            obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
            refine ⟨fun h => exists_append_old (m1 ((hrs_iff_out (hno_wf ch) r pid thr).mp h)),
              fun hpos' h => exists_append_old (m2 hpos' ((hrs_iff_out (hno_ws ch rid) r pid (thr0 hT)).mp h)),
              fun hpos' h => exists_append_old (m3 hpos' ((hrs_iff_out (hno_wa ch rid) r pid thr).mp h)),
              fun h => exists_append_old (m4 ((hrs_iff_out (hno_c ch rid) r pid thr).mp h)),
              fun hne h => forall_ne_append (m5 hne (by have := hrs_iff_out (hno_c ch rid) r pid thr; omega)) (fun he => Occurrence.noConfusion he),
              fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
              fun h => exists_append_old (m7 ((hrs_iff_out (hno_wb ch rid) r pid thr).mp h)),
              fun h => ?_, fun h => ?_⟩
            · by_cases h' : r = r₀ ∧ pid = pid₀ ∧ ch = ch₀ ∧ rid = rid₀
              · obtain ⟨rfl, rfl, rfl, rfl⟩ := h'; exact ⟨c.history.length, by simp [occ]⟩
              · have hge_old : ringRmwThresh G ch rid ≤ rs r pid (thr0 hT) := by
                  by_cases ha : r = r₀ ∧ pid = pid₀
                  · obtain ⟨rfl, rfl⟩ := ha
                    have hne_cr : ¬ (ch = ch₀ ∧ rid = rid₀) := fun ⟨hc, hr'⟩ => h' ⟨rfl, rfl, hc, hr'⟩
                    exact (hrs_iff_out (fun k h1 h2 heq => by
                      unfold ringRmwThresh at heq; unfold roundBase at h1 h2 heq
                      by_cases hch : ch.val = ch₀.val
                      · rw [hch] at heq; exact hne_cr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                      · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at h1 h2 heq hsep; omega) r pid (thr0 hT)).mp h
                  · dsimp only [rs'] at h; simp only [and_true, ha, ↓reduceIte] at h; exact h
                exact exists_append_old (m8 hge_old)
            · by_cases h' : r = r₀ ∧ pid = pid₀ ∧ ch = ch₀ ∧ rid = rid₀
              · obtain ⟨rfl, rfl, rfl, rfl⟩ := h'
                dsimp only [rs', vNew] at h; split_ifs at h <;> omega
              · have hlt_old : rs r pid (thr0 hT) < ringRmwThresh G ch rid := by
                  by_cases ha : r = r₀ ∧ pid = pid₀
                  · obtain ⟨rfl, rfl⟩ := ha
                    have hne_cr : ¬ (ch = ch₀ ∧ rid = rid₀) := fun ⟨hc, hr'⟩ => h' ⟨rfl, rfl, hc, hr'⟩
                    have := hrs_iff_out (M := ringRmwThresh G ch rid) (fun k h1 h2 heq => by
                      unfold ringRmwThresh at heq; unfold roundBase at h1 h2 heq
                      by_cases hch : ch.val = ch₀.val
                      · rw [hch] at heq; exact hne_cr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                      · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at h1 h2 heq hsep; omega) r pid (thr0 hT)
                    omega
                  · dsimp only [rs'] at h; simp only [and_true, ha, ↓reduceIte] at h; exact h
                exact forall_ne_append (m9 hlt_old) (fun he => by
                  obtain ⟨ha, hev⟩ := Occurrence.issued.inj he
                  obtain ⟨rfl, rfl, _⟩ := ringThr_inj ha
                  have hb := congrArg Emission.event hev
                  simp only [rsCntRmwEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hb
                  obtain ⟨_, rfl, hseg⟩ := G.rsCntAddr_inj hb.1
                  exact h' ⟨rfl, rfl, rfl, G.ringSegment_inj_right hseg⟩)
          flagImpliesProd := fun r pid thr ch h =>
            inv.flagImpliesProd r pid thr ch ((hrs_iff_out (hno_wf ch) r pid thr).mp h)
          sigImpliesPrev := fun r pid ch rid hpos' h pid' => by
            have hge_old := inv.sigImpliesPrev r pid ch rid hpos' ((hrs_iff_out (hno_ws ch rid) r pid (thr0 hT)).mp h) pid'
            dsimp only [rs', vNew, th₀]; split_ifs with ha h2
            · obtain ⟨hr, hp, _⟩ := ha; rw [← hr, ← hp] at hrs; have : ringRmwThresh G ch₀ rid₀ = roundBase G ch₀ rid₀ + 12 := rfl; omega
            · obtain ⟨hr, hp, _⟩ := ha; rw [← hr, ← hp] at hrs; have : ringRmwThresh G ch₀ rid₀ = roundBase G ch₀ rid₀ + 12 := rfl; omega
            · exact hge_old
          histClass := fun i x hix => by
            rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
            · exact (inv.histClass i x hi).append hlt
            · obtain ⟨iWB, hiWB⟩ := (inv.ringMilestones r₀ pid₀ (thr0 hT) ch₀ rid₀).2.2.2.2.2.2.1 (by rw [hrs]; omega)
              have hlt := (List.getElem?_eq_some_iff.mp hiWB).1
              exact orR2 (orR2 (orR2 (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, ch₀, rid₀, rfl, iWB, hlt,
                by rw [List.getElem?_append_left hlt]; exact hiWB⟩))))))
          gemmVal := fun r seg t slot ch cl hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [gemmAddr, rsCntAddr] at this)]
            exact inv.gemmVal r seg t slot ch cl hge
          symmVal := fun r pid thr ch rid hlt t cl hp ht hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [symmBufAddr, rsCntAddr] at this)]
            exact inv.symmVal r pid thr ch rid hlt t cl hp ht ((hrs_iff_out (hno_c ch rid) r pid thr).mp hge)
          outVal := fun r pid thr ch t cl hp ht hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [outAddr, rsCntAddr] at this)]
            exact inv.outVal r pid thr ch t cl hp ht ((hrs_iff_out (hno_c ch _) r pid thr).mp hge)
          frame := fun p hnot => by
            rw [hcell_ne p (fun h => hnot (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, seg₀, h⟩)))))]
            exact inv.frame p hnot }⟩
      · have hmem : pid₀ ∈ Finset.univ.filter fun q : Fin G.numRingCtas => th₀ ≤ rs r₀ q (thr0 hT) := by
          rw [Finset.eq_univ_of_card (Finset.univ.filter fun q : Fin G.numRingCtas => th₀ ≤ rs r₀ q (thr0 hT)) (by rw [hdone0, Fintype.card_fin])]; exact Finset.mem_univ pid₀
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hmem
        rw [hrs] at hmem; unfold th₀ ringRmwThresh at hmem; omega
  -- Fire 8: fenceEm (base + 13 → +14, thr 0)
  · have hthr0 : thr₀ = thr0 hT := Fin.ext ht0
    subst hthr0
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | fence _ _ =>
      let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr0 hT then roundBase G ch₀ rid₀ + 14 else rs r pid thr
      let occ := Occurrence.issued (ringThr G r₀ pid₀ (thr0 hT)) (fenceEm G r₀ pid₀ (thr0 hT))
      have hrs_ge_iff : ∀ {M : Nat}, roundBase G ch₀ rid₀ + 14 ≠ M →
          ∀ r pid thr, (M ≤ rs' r pid thr ↔ M ≤ rs r pid thr) := fun {M} hne r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs]; omega
        · rfl
      have hno_wf : ∀ ch : Fin G.nChunks, roundBase G ch₀ rid₀ + 14 ≠ ch.val * chunkStride G + 8 := fun ch => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
      have hno_ws : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 14 ≠ roundBase G ch rid + 2 := fun ch rid => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_wa : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 14 ≠ roundBase G ch rid + 6 := fun ch rid => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_c : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 14 ≠ roundBase G ch rid + 7 := fun ch rid => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_wb : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 14 ≠ roundBase G ch rid + 10 := fun ch rid => by
        unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_rmw : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 14 ≠ ringRmwThresh G ch rid := fun ch rid => by
        unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hno_sig : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 14 ≠ ringRmwThresh G ch rid + 4 := fun ch rid => by
        unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
      have hbarArr_eq : ∀ r pid thr, barArrOfStep G (rs' r pid thr) = barArrOfStep G (rs r pid thr) := fun r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs, barArrOfStep_round G ch₀ rid₀ 14 (by omega), barArrOfStep_round G ch₀ rid₀ 13 (by omega)]; unfold barArrInRound; simp
        · rfl
      have hbarWP_eq : ∀ r pid thr, barWaitPassedOfStep G (rs' r pid thr) = barWaitPassedOfStep G (rs r pid thr) := fun r pid thr => by
        dsimp only [rs']; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs, barWaitPassedOfStep_round G ch₀ rid₀ 14 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 13 (by omega)]; unfold barWaitPassedInRound; simp
        · rfl
      have hext_cnt : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
        extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by simp [fenceEm, Event.accesses] at hacc)
      refine ⟨ps, rs', {
        noPending := inv.noPending
        otherNone := fun a' hnone => by
          have hne : a' ≠ ringThr G r₀ pid₀ (thr0 hT) := fun he => by
            subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ (thr0 hT)).agent = none at hnone
            rw [ptGeomWho?_agent] at hnone; cases hnone
          dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
        psBound := inv.psBound
        rsBound := fun r pid thr => by
          dsimp only [rs']; split_ifs
          · unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega
          · exact inv.rsBound r pid thr
        prodPC := fun r ch p => by
          dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ (thr0 hT))]; exact inv.prodPC r ch p
        ringPC := fun r pid thr => by
          dsimp only [rs']
          by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr0 hT
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp only [and_self, ↓reduceIte, Function.update_self]
            exact (ringCursorAt_round G T r pid (thr0 hT) ch₀ rid₀ 14 (by omega)).symm
          · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ (thr0 hT) := fun he => by
              obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
            simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
        ringNoWait0 := fun r pid thr ch => by
          dsimp only [rs']; split_ifs
          · unfold roundBase; by_cases h' : ch.val = ch₀.val; { rw [h']; omega }; { have := chunk_sep G h'; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
          · exact inv.ringNoWait0 r pid thr ch
        nonZeroSkip := fun r pid thr ch rid hne0 => by
          dsimp only [rs']; split_ifs with h
          · exact (hne0 (by rw [h.2.2])).elim
          · exact inv.nonZeroSkip r pid thr ch rid hne0
        barCount := fun r pid => by
          change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
          rw [counterValue_append_issued]; simp only [fenceEm, Event.bump?]
          change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _
          rw [inv.barCount r pid]; exact Finset.sum_congr rfl fun thr _ => (hbarArr_eq r pid thr).symm
        barArrTrace := fun r pid thr => by
          rw [barArrivalsIn_append_len, hbarArr_eq, inv.barArrTrace r pid thr]
          simp [Occurrence.event?, fenceEm, Event.bump?]
        barSync := fun r pid t₁ t₂ => by rw [hbarWP_eq, hbarArr_eq]; exact inv.barSync r pid t₁ t₂
        prodState := fun r ch => by
          rcases inv.prodState r ch with
            ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
          · exact .inl ⟨h1, h2, h3, h4, extendsRelease_all_append h5 (hext_cnt r ch),
              fun p => forall_ne_append (h6 p) (by intro he; simp [flagSetEm, fenceEm] at he)⟩
          · exact .inr ⟨h1, pL, h2, h3, h4, h5,
              ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
               extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
               fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
              fun hne7 => extendsRelease_all_append (hrel7 hne7) (hext_cnt r ch),
              fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
                fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; simp [flagSetEm, fenceEm] at h2'⟩,
              fun h47 p' => forall_ne_append (hflN h47 p') (by intro he; simp [flagSetEm, fenceEm] at he)⟩
        prodMilestones := fun r ch p => by
          obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
          refine ⟨fun h => exists_append_old (m1 h),
            fun hne h0 => forall_ne_append (m2 hne h0) (fun he => Occurrence.noConfusion he),
            fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
            fun h => exists_append_old (m4 h),
            fun h => forall_ne_append (m5 h) (by intro he; simp [cntRmwEm, fenceEm] at he),
            fun h => forall_ne_append (m6 h) (fun he => Occurrence.noConfusion he),
            uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
        ringState := fun r ch rid => by
          have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
              (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
            congr 1; ext pid; simp [hrs_ge_iff (hno_rmw ch rid)]
          dsimp only; rw [hcard]
          rcases inv.ringState r ch rid with
            ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
          · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (by intro he; simp [sigSetEm, fenceEm] at he)⟩
            rcases h2 pid with hlt | hge
            · exact .inl (by have := hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT); omega)
            · exact .inr ((hrs_ge_iff (hno_sig ch rid) r pid (thr0 hT)).mpr hge)
          · refine .inr ⟨h1, pidL, fun pid hne => (hrs_ge_iff (hno_sig ch rid) r pid (thr0 hT)).mpr (h2 pid hne), h3,
              ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
               fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
            rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
            · exact .inl ⟨by have := hrs_ge_iff (hno_sig ch rid) r pidL (thr0 hT); omega, hm0,
                fun pid => forall_ne_append (hns pid) (by intro he; simp [sigSetEm, fenceEm] at he)⟩
            · exact .inr ⟨(hrs_ge_iff (hno_sig ch rid) r pidL (thr0 hT)).mpr hge4, hm1, iS,
                by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
                fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; simp [sigSetEm, fenceEm] at h2'⟩
        ringMilestones := fun r pid thr ch rid => by
          obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
          refine ⟨fun h => exists_append_old (m1 ((hrs_ge_iff (hno_wf ch) r pid thr).mp h)),
            fun hpos' h => exists_append_old (m2 hpos' ((hrs_ge_iff (hno_ws ch rid) r pid (thr0 hT)).mp h)),
            fun hpos' h => exists_append_old (m3 hpos' ((hrs_ge_iff (hno_wa ch rid) r pid thr).mp h)),
            fun h => exists_append_old (m4 ((hrs_ge_iff (hno_c ch rid) r pid thr).mp h)),
            fun hne h => forall_ne_append (m5 hne (by have := hrs_ge_iff (hno_c ch rid) r pid thr; omega)) (fun he => Occurrence.noConfusion he),
            fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
            fun h => exists_append_old (m7 ((hrs_ge_iff (hno_wb ch rid) r pid thr).mp h)),
            fun h => exists_append_old (m8 ((hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT)).mp h)),
            fun h => forall_ne_append (m9 (by have := hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT); omega)) (by intro he; simp [rsCntRmwEm, fenceEm] at he)⟩
        flagImpliesProd := fun r pid thr ch h =>
          inv.flagImpliesProd r pid thr ch ((hrs_ge_iff (hno_wf ch) r pid thr).mp h)
        sigImpliesPrev := fun r pid ch rid hpos' h pid' =>
          (hrs_ge_iff (hno_rmw ch ⟨rid.val - 1, by have := rid.isLt; omega⟩) (G.ringPrev r) pid' (thr0 hT)).mpr
            (inv.sigImpliesPrev r pid ch rid hpos' ((hrs_ge_iff (hno_ws ch rid) r pid (thr0 hT)).mp h) pid')
        histClass := fun i x hix => by
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x hi).append hlt
          · exact orR2 (orR2 (orR2 (orR2 (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, rfl⟩))))))
        gemmVal := inv.gemmVal
        symmVal := fun r pid thr ch rid hlt t cl hp ht hge =>
          inv.symmVal r pid thr ch rid hlt t cl hp ht ((hrs_ge_iff (hno_c ch rid) r pid thr).mp hge)
        outVal := fun r pid thr ch t cl hp ht hge =>
          inv.outVal r pid thr ch t cl hp ht ((hrs_ge_iff (hno_c ch _) r pid thr).mp hge)
        frame := inv.frame }⟩
  -- Fire 9: sigSetEm (base + 15 → +16, thr 0)
  · have hthr0 : thr₀ = thr0 hT := Fin.ext ht0
    subst hthr0
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | bump _ _ old _ =>
      let seg₀ := G.ringSegment r₀ rid₀
      let th₀ := ringRmwThresh G ch₀ rid₀
      rcases inv.ringState r₀ ch₀ rid₀ with
        ⟨_, hvals, _⟩ | ⟨hdone0, pidL0, hoth0, hrc0, ⟨iL0, hiL0, hallL0⟩, hsig0⟩
      · rcases hvals pid₀ with hlt | hge <;> (rw [hrs] at *; dsimp only [th₀] at *; unfold ringRmwThresh at *; omega)
      have hpid_eq : pid₀ = pidL0 := by
        by_contra hne; have := hoth0 pid₀ hne; rw [hrs] at this; unfold ringRmwThresh at this; omega
      subst hpid_eq
      rcases hsig0 with ⟨_, _, hns0⟩ | ⟨hge4, _⟩
      · have hcell_ne : ∀ addr, addr ≠ G.symmSigAddr (G.ringPeer r₀) ch₀ (G.ringSegment r₀ rid₀) →
            (w.put c.mem (G.symmSigAddr (G.ringPeer r₀) ch₀ (G.ringSegment r₀ rid₀)) (.of .nat 1)).cell addr = c.mem.cell addr :=
          fun addr hne => w.read_other c.mem (G.symmSigAddr (G.ringPeer r₀) ch₀ (G.ringSegment r₀ rid₀)) addr _ hne
        have hcell_self : (w.put c.mem (G.symmSigAddr (G.ringPeer r₀) ch₀ (G.ringSegment r₀ rid₀)) (.of .nat 1)).cell (G.symmSigAddr (G.ringPeer r₀) ch₀ (G.ringSegment r₀ rid₀)) = .of .nat 1 := w.read_same _ _ _
        let rs' := fun r pid thr => if r = r₀ ∧ pid = pid₀ ∧ thr = thr0 hT then roundBase G ch₀ rid₀ + 16 else rs r pid thr
        let occ := Occurrence.issued (ringThr G r₀ pid₀ (thr0 hT)) (sigSetEm G r₀ pid₀ (thr0 hT) ch₀ rid₀)
        have hrs_ge_iff : ∀ {M : Nat}, roundBase G ch₀ rid₀ + 16 ≠ M →
            ∀ r pid thr, (M ≤ rs' r pid thr ↔ M ≤ rs r pid thr) := fun {M} hne r pid thr => by
          dsimp only [rs']; split_ifs with h
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs]; omega
          · rfl
        have hno_wf : ∀ ch : Fin G.nChunks, roundBase G ch₀ rid₀ + 16 ≠ ch.val * chunkStride G + 8 := fun ch => by
          unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
        have hno_ws : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 16 ≠ roundBase G ch rid + 2 := fun ch rid => by
          unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hno_wa : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 16 ≠ roundBase G ch rid + 6 := fun ch rid => by
          unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hno_c : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 16 ≠ roundBase G ch rid + 7 := fun ch rid => by
          unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hno_wb : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 16 ≠ roundBase G ch rid + 10 := fun ch rid => by
          unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hno_rmw : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), roundBase G ch₀ rid₀ + 16 ≠ ringRmwThresh G ch rid := fun ch rid => by
          unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega }
        have hbarArr_eq : ∀ r pid thr, barArrOfStep G (rs' r pid thr) = barArrOfStep G (rs r pid thr) := fun r pid thr => by
          dsimp only [rs']; split_ifs with h
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs, barArrOfStep_round G ch₀ rid₀ 16 (by omega), barArrOfStep_round G ch₀ rid₀ 15 (by omega)]; unfold barArrInRound; simp
          · rfl
        have hbarWP_eq : ∀ r pid thr, barWaitPassedOfStep G (rs' r pid thr) = barWaitPassedOfStep G (rs r pid thr) := fun r pid thr => by
          dsimp only [rs']; split_ifs with h
          · obtain ⟨rfl, rfl, rfl⟩ := h; rw [hrs, barWaitPassedOfStep_round G ch₀ rid₀ 16 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 15 (by omega)]; unfold barWaitPassedInRound; simp
          · rfl
        have hext_cnt : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
          extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
            simp only [sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
            have := congrArg Addr.region hacc.2.1; simp [cntAddr, symmSigAddr] at this)
        change PTGeomInv G T hT persist vals s₀ { mem := w.put c.mem (G.symmSigAddr (G.ringPeer r₀) ch₀ (G.ringSegment r₀ rid₀)) (.of .nat 1), history := c.history ++ [occ], pending := c.pending, pc := Function.update c.pc (ringThr G r₀ pid₀ (thr0 hT)) (some (.ready (.rBarCArr ch₀ rid₀))) }
        refine ⟨ps, rs', {
          noPending := inv.noPending
          otherNone := fun a' hnone => by
            have hne : a' ≠ ringThr G r₀ pid₀ (thr0 hT) := fun he => by
              subst he; change ptGeomWho? G T (PTGeomWho.ring r₀ pid₀ (thr0 hT)).agent = none at hnone
              rw [ptGeomWho?_agent] at hnone; cases hnone
            dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a' hnone
          psBound := inv.psBound
          rsBound := fun r pid thr => by
            dsimp only [rs']; split_ifs
            · unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega
            · exact inv.rsBound r pid thr
          prodPC := fun r ch p => by
            dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r ch p r₀ pid₀ (thr0 hT))]; exact inv.prodPC r ch p
          ringPC := fun r pid thr => by
            dsimp only [rs']
            by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr0 hT
            · obtain ⟨rfl, rfl, rfl⟩ := h; simp only [and_self, ↓reduceIte, Function.update_self]
              exact (ringCursorAt_round G T r pid (thr0 hT) ch₀ rid₀ 16 (by omega)).symm
            · have hne : ringThr G r pid thr ≠ ringThr G r₀ pid₀ (thr0 hT) := fun he => by
                obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj he; exact h ⟨rfl, rfl, rfl⟩
              simp only [h, ↓reduceIte, Function.update_of_ne hne]; exact inv.ringPC r pid thr
          ringNoWait0 := fun r pid thr ch => by
            dsimp only [rs']; split_ifs
            · unfold roundBase; by_cases h' : ch.val = ch₀.val; { rw [h']; omega }; { have := chunk_sep G h'; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega }
            · exact inv.ringNoWait0 r pid thr ch
          nonZeroSkip := fun r pid thr ch rid hne0 => by
            dsimp only [rs']; split_ifs with h
            · exact (hne0 (by rw [h.2.2])).elim
            · exact inv.nonZeroSkip r pid thr ch rid hne0
          barCount := fun r pid => by
            change Counter.value (fun _ => 0) ((c.history ++ [occ]).filterMap Occurrence.event?) (ctaBar G r pid) = _
            rw [counterValue_append_issued]; simp only [sigSetEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
            change Counter.value (fun _ => 0) c.trace (ctaBar G r pid) = _
            rw [inv.barCount r pid]; exact Finset.sum_congr rfl fun thr _ => (hbarArr_eq r pid thr).symm
          barArrTrace := fun r pid thr => by
            rw [barArrivalsIn_append_len, hbarArr_eq, inv.barArrTrace r pid thr]
            simp [occ, Occurrence.event?, sigSetEm, Event.bump?, ctaBar]
          barSync := fun r pid t₁ t₂ => by rw [hbarWP_eq, hbarArr_eq]; exact inv.barSync r pid t₁ t₂
          prodState := fun r ch => by
            dsimp only
            rw [hcell_ne (G.cntAddr r ch) (by intro h; have := congrArg Addr.region h; simp [cntAddr, symmSigAddr] at this),
                hcell_ne (G.flagAddr r ch) (by intro h; have := congrArg Addr.region h; simp [flagAddr, symmSigAddr] at this)]
            rcases inv.prodState r ch with
              ⟨h1, h2, h3, h4, h5, h6⟩ | ⟨h1, pL, h2, h3, h4, h5, ⟨iL, hiL, hrelL, hallL⟩, hrel7, hflY, hflN⟩
            · exact .inl ⟨h1, h2, h3, h4, extendsRelease_all_append h5 (hext_cnt r ch),
                fun p => forall_ne_append (h6 p) (by intro he; simp [occ, flagSetEm, sigSetEm] at he)⟩
            · exact .inr ⟨h1, pL, h2, h3, h4, h5,
                ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
                 extendsRelease_le_append (List.getElem?_eq_some_iff.mp hiL).1 hrelL,
                 fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
                fun hne7 => extendsRelease_all_append (hrel7 hne7) (hext_cnt r ch),
                fun h47 => let ⟨iF, hiF, huF⟩ := hflY h47; ⟨iF, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF,
                  fun p' k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huF p' k h1'; simp [occ, flagSetEm, sigSetEm] at h2'⟩,
                fun h47 p' => forall_ne_append (hflN h47 p') (by intro he; simp [occ, flagSetEm, sigSetEm] at he)⟩
          prodMilestones := fun r ch p => by
            obtain ⟨m1, m2, m3, m4, m5, m6, m7⟩ := inv.prodMilestones r ch p
            refine ⟨fun h => exists_append_old (m1 h),
              fun hne h0 => forall_ne_append (m2 hne h0) (fun he => Occurrence.noConfusion he),
              fun hne => uniq_append_ne (m3 hne) (fun he => Occurrence.noConfusion he),
              fun h => exists_append_old (m4 h),
              fun h => forall_ne_append (m5 h) (by intro he; simp [occ, cntRmwEm, sigSetEm] at he),
              fun h => forall_ne_append (m6 h) (fun he => Occurrence.noConfusion he),
              uniq_append_ne m7 (fun he => Occurrence.noConfusion he)⟩
          ringState := fun r ch rid => by
            have hcard : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid (thr0 hT)).card =
                (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid (thr0 hT)).card := by
              congr 1; ext pid; simp [hrs_ge_iff (hno_rmw ch rid)]
            dsimp only; rw [hcard,
              hcell_ne (G.rsCntAddr r ch (G.ringSegment r rid)) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, symmSigAddr] at this)]
            by_cases hrc : r = r₀ ∧ ch = ch₀ ∧ rid = rid₀
            · obtain ⟨rfl, rfl, rfl⟩ := hrc
              refine .inr ⟨hdone0, pid₀, fun pid hne => by simp [rs', hne]; exact hoth0 pid hne, hrc0,
                ⟨iL0, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL0).1]; exact hiL0,
                 fun pid' => let ⟨j, hjle, hj⟩ := hallL0 pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩,
                .inr ⟨by simp [rs', ringRmwThresh], hcell_self, c.history.length, by simp [occ], fun pid k hk => by
                  rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨rfl, _⟩
                  · exact (hns0 pid k h1').elim
                  · rfl⟩⟩
            · have hne_addr : G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid) ≠ G.symmSigAddr (G.ringPeer r₀) ch₀ seg₀ := fun he => by
                obtain ⟨hpeer, rfl, hseg⟩ := G.symmSigAddr_inj he
                have hr := G.ringPeer_inj hpeer; subst hr
                exact hrc ⟨rfl, rfl, G.ringSegment_inj_right hseg⟩
              have hne_occ : ∀ pid, Occurrence.issued (ringThr G r pid (thr0 hT)) (sigSetEm G r pid (thr0 hT) ch rid) ≠ occ := fun pid he => by
                obtain ⟨ha, hev⟩ := Occurrence.issued.inj he
                obtain ⟨rfl, _, _⟩ := ringThr_inj ha
                have hb := congrArg Emission.event hev
                simp only [sigSetEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hb
                exact hne_addr hb.1
              have hrs_eq_sig : ∀ pid, ringRmwThresh G ch rid + 4 ≤ rs' r pid (thr0 hT) ↔ ringRmwThresh G ch rid + 4 ≤ rs r pid (thr0 hT) := fun pid => by
                by_cases hr : r = r₀
                · subst hr
                  have hne_cr : ¬ (ch = ch₀ ∧ rid = rid₀) := fun ⟨hc, hr'⟩ => hrc ⟨rfl, hc, hr'⟩
                  apply hrs_ge_iff (fun heq => by
                    unfold ringRmwThresh roundBase at heq
                    by_cases hch : ch.val = ch₀.val
                    · rw [hch] at heq; exact hne_cr ⟨Fin.ext hch, Fin.ext (by omega)⟩
                    · have hsep := chunk_sep G hch; have := rid₀.isLt; have := rid.isLt; unfold chunkStride at heq hsep; omega)
                · dsimp only [rs']; simp [hr]
              rw [hcell_ne _ hne_addr]
              rcases inv.ringState r ch rid with
                ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, pidL, h2, h3, ⟨iL, hiL, hallL⟩, hsig⟩
              · refine .inl ⟨h1, fun pid => ?_, h3, h4, fun pid => forall_ne_append (h5 pid) (hne_occ pid)⟩
                rcases h2 pid with hlt | hge
                · exact .inl (by have := hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT); omega)
                · exact .inr ((hrs_eq_sig pid).mpr hge)
              · refine .inr ⟨h1, pidL, fun pid hne => (hrs_eq_sig pid).mpr (h2 pid hne), h3,
                  ⟨iL, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiL).1]; exact hiL,
                   fun pid' => let ⟨j, hjle, hj⟩ := hallL pid'; ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩⟩, ?_⟩
                rcases hsig with ⟨hlt4, hm0, hns⟩ | ⟨hge4, hm1, iS, hiS, huS⟩
                · exact .inl ⟨by have := hrs_eq_sig pidL; omega, hm0, fun pid => forall_ne_append (hns pid) (hne_occ pid)⟩
                · exact .inr ⟨(hrs_eq_sig pidL).mpr hge4, hm1, iS,
                    by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiS).1]; exact hiS,
                    fun pid k hk => by rcases getElem?_append_some_iff.mp hk with ⟨_, h1'⟩ | ⟨_, h2'⟩; exact huS pid k h1'; exact (hne_occ pid h2').elim⟩
          ringMilestones := fun r pid thr ch rid => by
            obtain ⟨m1, m2, m3, m4, m5, m6, m7, m8, m9⟩ := inv.ringMilestones r pid thr ch rid
            refine ⟨fun h => exists_append_old (m1 ((hrs_ge_iff (hno_wf ch) r pid thr).mp h)),
              fun hpos' h => exists_append_old (m2 hpos' ((hrs_ge_iff (hno_ws ch rid) r pid (thr0 hT)).mp h)),
              fun hpos' h => exists_append_old (m3 hpos' ((hrs_ge_iff (hno_wa ch rid) r pid thr).mp h)),
              fun h => exists_append_old (m4 ((hrs_ge_iff (hno_c ch rid) r pid thr).mp h)),
              fun hne h => forall_ne_append (m5 hne (by have := hrs_ge_iff (hno_c ch rid) r pid thr; omega)) (fun he => Occurrence.noConfusion he),
              fun hne => uniq_append_ne (m6 hne) (fun he => Occurrence.noConfusion he),
              fun h => exists_append_old (m7 ((hrs_ge_iff (hno_wb ch rid) r pid thr).mp h)),
              fun h => exists_append_old (m8 ((hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT)).mp h)),
              fun h => forall_ne_append (m9 (by have := hrs_ge_iff (hno_rmw ch rid) r pid (thr0 hT); omega)) (by intro he; simp [occ, rsCntRmwEm, sigSetEm] at he)⟩
          flagImpliesProd := fun r pid thr ch h =>
            inv.flagImpliesProd r pid thr ch ((hrs_ge_iff (hno_wf ch) r pid thr).mp h)
          sigImpliesPrev := fun r pid ch rid hpos' h pid' =>
            (hrs_ge_iff (hno_rmw ch ⟨rid.val - 1, by have := rid.isLt; omega⟩) (G.ringPrev r) pid' (thr0 hT)).mpr
              (inv.sigImpliesPrev r pid ch rid hpos' ((hrs_ge_iff (hno_ws ch rid) r pid (thr0 hT)).mp h) pid')
          histClass := fun i x hix => by
            rcases getElem?_append_some_iff.mp hix with ⟨hlt, hi⟩ | ⟨rfl, rfl⟩
            · exact (inv.histClass i x hi).append hlt
            · have hlt := (List.getElem?_eq_some_iff.mp hiL0).1
              refine orR2 (orR2 (orR2 (orR2 (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, ch₀, rid₀, rfl, iL0, hlt,
                by rw [List.getElem?_append_left hlt]; exact hiL0, fun pid' => ?_⟩)))))))
              obtain ⟨j, hjle, hj⟩ := hallL0 pid'
              exact ⟨j, hjle, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj⟩
          gemmVal := fun r seg t slot ch cl hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [gemmAddr, symmSigAddr] at this)]
            exact inv.gemmVal r seg t slot ch cl hge
          symmVal := fun r pid thr ch rid hlt t cl hp ht hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [symmBufAddr, symmSigAddr] at this)]
            exact inv.symmVal r pid thr ch rid hlt t cl hp ht ((hrs_ge_iff (hno_c ch rid) r pid thr).mp hge)
          outVal := fun r pid thr ch t cl hp ht hge => by
            rw [hcell_ne _ (by intro h; have := congrArg Addr.region h; simp [outAddr, symmSigAddr] at this)]
            exact inv.outVal r pid thr ch t cl hp ht ((hrs_ge_iff (hno_c ch _) r pid thr).mp hge)
          frame := fun p hnot => by
            rw [hcell_ne p (fun h => hnot (orR2 (Or.inr (Or.inr (Or.inl ⟨G.ringPeer r₀, ch₀, seg₀, h⟩)))))]
            exact inv.frame p hnot }⟩
      · rw [hrs] at hge4; unfold ringRmwThresh at hge4; omega
  -- Fire 10: barArrEm (Barrier C: base + 17 → +18)
  · obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    subst hfin; subst hvs
    cases fstep with
    | bump _ _ _ _ =>
      have hbar18 : barArrOfStep G (roundBase G ch₀ rid₀ + 18) = barRoundC G ch₀ rid₀ := by
        rw [barArrOfStep_round G ch₀ rid₀ 18 (by omega)]; unfold barArrInRound barRoundC
        split_ifs <;> omega
      have hbar17 : barArrOfStep G (roundBase G ch₀ rid₀ + 17) = barRoundC G ch₀ rid₀ - 1 := by
        rw [barArrOfStep_round G ch₀ rid₀ 17 (by omega)]; unfold barArrInRound barRoundC
        split_ifs <;> omega
      change PTGeomInv G T hT persist vals s₀ { mem := c.mem, history := c.history ++ [Occurrence.issued (ringThr G r₀ pid₀ thr₀) (barArrEm G r₀ pid₀ thr₀)], pending := c.pending, pc := Function.update c.pc (ringThr G r₀ pid₀ thr₀) (some (.ready _)) }
      dsimp only
      apply ring_barArr_step inv r₀ pid₀ thr₀ _
        (by rw [hrs]; unfold roundBase; have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right (chunkStride G) ch₀.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; have := rid₀.isLt; unfold chunkStride at hle ⊢; omega)
        (by rw [hrs, show roundBase G ch₀ rid₀ + 17 + 1 = roundBase G ch₀ rid₀ + 18 by omega]; exact ringCursorAt_round G T r₀ pid₀ thr₀ ch₀ rid₀ 18 (by omega))
        (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
        (fun _ ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (by rw [hrs, show roundBase G ch₀ rid₀ + 17 + 1 = roundBase G ch₀ rid₀ + 18 by omega, hbar18, hbar17]; have := barRoundC_pos G ch₀ rid₀; omega)
        (by rw [hrs, show roundBase G ch₀ rid₀ + 17 + 1 = roundBase G ch₀ rid₀ + 18 by omega, barWaitPassedOfStep_round G ch₀ rid₀ 18 (by omega), barWaitPassedOfStep_round G ch₀ rid₀ 17 (by omega)]; unfold barWaitPassedInRound; simp)
        (fun ch => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid => by rw [hrs]; unfold ringRmwThresh roundBase; by_cases h : ch.val = ch₀.val; { rw [h]; omega }; { have := chunk_sep G h; unfold chunkStride at *; have := G.hRanks; have := rid₀.isLt; have := rid.isLt; omega })
        (fun ch rid hpos' _ heq => by
          rw [hrs, show roundBase G ch₀ rid₀ + 17 + 1 = roundBase G ch₀ rid₀ + 18 by omega, hbar18] at heq
          exact (barRoundA_ne_barRoundC G ch ch₀ rid rid₀ hpos' heq.symm).elim)
        (fun ch rid heq => by
          rw [hrs, show roundBase G ch₀ rid₀ + 17 + 1 = roundBase G ch₀ rid₀ + 18 by omega, hbar18] at heq
          exact (barRoundB_ne_barRoundC G ch ch₀ rid rid₀ heq.symm).elim)
  -- Fire 11: barWaitEm (Barrier C: base + 19 → ringNextStep)
  · exact ptGeomInv_step_ring_barCWait inv r₀ pid₀ thr₀ ch₀ rid₀ hrs events

theorem ptGeomInv_step {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c c' : Config (RingPTPC G)} {chStep : Choice}
    (hinv : PTGeomInv G T hT persist vals s₀ c)
    (stp : step (ringPTGeomLaunch G T hT persist reach w vals) c chStep c') :
    PTGeomInv G T hT persist vals s₀ c' := by
  obtain ⟨ps, rs, inv⟩ := hinv
  cases stp with
  | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← hout, inv.noPending] at this; cases this
  | @segment a pc seg mem' atPC code _ _ success =>
    cases hw : ptGeomWho? G T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptGeomWho? hw; subst ha
      cases who with
      | prod r₀ ch₀ p₀ => exact ptGeomInv_step_prod_seg inv r₀ ch₀ p₀ atPC code success
      | ring r₀ pid₀ thr₀ => exact ptGeomInv_step_ring_seg inv r₀ pid₀ thr₀ atPC code success
  | @fire a e es cont final vals' atPC _ events =>
    cases hw : ptGeomWho? G T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptGeomWho? hw; subst ha
      cases who with
      | prod r₀ ch₀ p₀ => exact ptGeomInv_step_prod_fire inv r₀ ch₀ p₀ atPC events
      | ring r₀ pid₀ thr₀ => exact ptGeomInv_step_ring_fire inv r₀ pid₀ thr₀ atPC events

/-- Inductive preservation of `PTGeomInv` along any reachable run of `ringPTGeomLaunch`. -/
theorem ptGeomInv_run {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {sched : Schedule} {final : Config (RingPTPC G)}
    (hclr : ClearedPTGeomFlags G s₀)
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals)
      ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) sched final) :
    PTGeomInv G T hT persist vals s₀ final := by
  have go : ∀ {c₁ c₂ cs}, PTGeomInv G T hT persist vals s₀ c₁ →
      Run (ringPTGeomLaunch G T hT persist reach w vals) c₁ cs c₂ →
      PTGeomInv G T hT persist vals s₀ c₂ := by
    intro c₁ c₂ cs h r
    induction r with
    | nil => exact h
    | cons stp _ ih => exact ih (ptGeomInv_step h stp)
  exact go (ptGeomInv_init G T hT persist reach w vals s₀ hclr) hrun

end
end VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread
