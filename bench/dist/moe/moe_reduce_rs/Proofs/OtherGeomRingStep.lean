import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRing

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: Ring Invariant Preservation (`ringInv_step`, `ringInv_run`)

Proves that `RingInv` is preserved by every signed `Dist.step` of `ringLaunch` for arbitrary
`G : D4Geom`, establishing `ringInv_run` on all reachable states of all interleavings.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRing

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

/-! ## Generic List / Finset / History Helpers -/

private theorem mul_add_div_eq {a b B : Nat} (hb : b < B) : (a * B + b) / B = a := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt hb, Nat.add_zero]

private theorem mul_add_mod_eq {a b B : Nat} (hb : b < B) : (a * B + b) % B = b := by
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]

private theorem ringWho?_prod {G : D4Geom} (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    ringWho? G (prodAgent G r ch p) = some (.prod r ch p) :=
  ringWho?_agent (RingWho.prod r ch p)

private theorem ringWho?_ring {G : D4Geom} (r : Fin G.numRanks) (pid : Fin G.numRingCtas) :
    ringWho? G (ringAgent G r pid) = some (.ring r pid) :=
  ringWho?_agent (RingWho.ring r pid)

private theorem idleSeg_reads (c : Cta) (σ : DistState) : (idleSeg c).reads σ = ∅ := rfl

private theorem idleSeg_writes (c : Cta) (σ : DistState) : (idleSeg c).writes σ = ∅ := by
  ext a; simp [idleSeg, mkGlobalSeg]

private theorem memCell_eq_of_readAs_nat {mc : MemCell} {n : Nat}
    (h : mc.readAs .nat = some n) : mc = .of .nat n := by
  rcases mc with ⟨dt, val⟩
  unfold MemCell.readAs at h
  by_cases hdt : dt = .nat
  · subst hdt; simp at h; rw [h]; rfl
  · simp [hdt] at h


private theorem getElem?_append_old {α : Type} {l : List α} {x : α} {i : Nat}
    (h : i < l.length) : (l ++ [x])[i]? = l[i]? :=
  List.getElem?_append_left h

private theorem getElem?_append_new {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by
  simp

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

private theorem card_filter_lt_of_not {α : Type} [Fintype α] [DecidableEq α]
    (P : α → Prop) [DecidablePred P] {a₀ : α} (h : ¬ P a₀) :
    (Finset.univ.filter P).card < Fintype.card α := by
  have hsub : Finset.univ.filter P ⊂ Finset.univ := by
    rw [Finset.ssubset_iff_subset_ne]
    refine ⟨Finset.filter_subset _ _, fun heq => ?_⟩
    have hmem : a₀ ∈ Finset.univ.filter P := by rw [heq]; exact Finset.mem_univ a₀
    exact h (Finset.mem_filter.mp hmem).2
  exact Finset.card_lt_card hsub

private theorem forall_of_card_filter_eq {α : Type} [Fintype α] [DecidableEq α]
    (P : α → Prop) [DecidablePred P]
    (h : (Finset.univ.filter P).card = Fintype.card α) : ∀ a, P a := by
  intro a
  by_contra hna
  have := card_filter_lt_of_not P hna
  omega

private theorem extendsRelease_seg_of_not_mem (a : Agent) (R W : Set Addr) (p : Addr) (hp : p ∉ W) :
    (Occurrence.segment a R W).extendsRelease (.word p) := by
  intro k m hacc hw
  cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
  exact (hp hacc).elim

private theorem extendsRelease_empty_seg (a : Agent) (p : Addr) :
    (Occurrence.segment a ∅ ∅).extendsRelease (.word p) :=
  extendsRelease_seg_of_not_mem a ∅ ∅ p (fun h => h)

private theorem extendsRelease_issued_ne (a : Agent) (e : Emission) (p : Addr)
    (hno : ∀ k m, (k, p, m) ∈ e.event.accesses → k.writes = true →
      k = .update ∧ ∃ s o, m = .atomic s o) :
    (Occurrence.issued a e).extendsRelease (.word p) := hno

private theorem cntAddr_not_in_prodWriteSet (G : D4Geom) (r r' : Fin G.numRanks)
    (ch ch' : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    G.cntAddr r' ch' ∉ prodWriteSet G r ch p := by
  intro hm
  change (decodeGemm G r ch p (G.cntAddr r' ch')).isSome = true at hm
  simp [decodeGemm, cntAddr] at hm

private theorem cntAddr_not_in_ringWriteSet (G : D4Geom) (r r' : Fin G.numRanks)
    (pid : Fin G.numRingCtas) (ch ch' : Fin G.nChunks) (rid : Fin G.numRanks) :
    G.cntAddr r' ch' ∉ ringWriteSet G r pid ch rid := by
  intro hm
  change (if (rid.val + 1 == G.numRanks) then (decodeOut G r ch pid (G.cntAddr r' ch')).isSome
          else (decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid (G.cntAddr r' ch')).isSome) = true at hm
  split at hm <;> simp [decodeOut, decodeSymmBuf, cntAddr] at hm

private theorem singleton_fireGroup_inv {P : Type} {l : Launch P} {a : Agent} {m m' : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e] m' vs) :
    ∃ s' p' v, Fire l m e s' p' v ∧
      m' = ⟨s', m.history ++ [.issued a e], p'⟩ ∧ vs = [v] := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil _ => exact ⟨_, _, _, f, rfl, rfl⟩

/-- Every valid ring stage index `k` decomposes uniquely into its cursor phase (ready). -/
theorem ringCursorAt_ready_cases {G : D4Geom} {r : Fin G.numRanks} {pid : Fin G.numRingCtas}
    {k : Nat} (_hk : k ≤ G.nChunks * chunkStride G + 1)
    (hno0 : ∀ ch : Fin G.nChunks, k ≠ ch.val * chunkStride G + 2 ∧ k ≠ ch.val * chunkStride G + 3)
    {pc : RingPC G} (hcur : ringCursorAt G r pid k = some (.ready pc)) :
    (∃ ch : Fin G.nChunks, k = ch.val * chunkStride G ∧ pc = .ringWaitFlag ch) ∨
    (∃ ch : Fin G.nChunks, ∃ rid : Fin G.numRanks,
      (0 < rid.val ∧ k = ch.val * chunkStride G + 2 + rid.val * 8 + 0 ∧ pc = .ringWaitSig ch rid) ∨
      (k = ch.val * chunkStride G + 2 + rid.val * 8 + 2 ∧ pc = .ringCompute ch rid) ∨
      (k = ch.val * chunkStride G + 2 + rid.val * 8 + 4 ∧ pc = .ringFence ch rid) ∨
      (k = ch.val * chunkStride G + 2 + rid.val * 8 + 6 ∧ pc = .ringSignal ch rid)) ∨
    (k = G.nChunks * chunkStride G ∧ pc = .ringDone) := by
  unfold ringCursorAt at hcur
  by_cases hlt : k < G.nChunks * chunkStride G
  · simp only [hlt, ↓reduceDIte] at hcur
    set ch : Fin G.nChunks := ⟨k / chunkStride G, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)⟩
    set rem := k % chunkStride G
    have hk_eq : k = ch.val * chunkStride G + rem := by
      change k = (k / chunkStride G) * chunkStride G + k % chunkStride G
      rw [Nat.mul_comm]; exact (Nat.div_add_mod k (chunkStride G)).symm
    have hrem_lt : rem < chunkStride G := Nat.mod_lt k (chunkStride_pos G)
    by_cases h0 : rem = 0
    · simp only [h0, ↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hcur
      exact Or.inl ⟨ch, by omega, hcur.symm⟩
    · simp only [h0, ↓reduceIte] at hcur
      by_cases h1 : rem = 1
      · simp [h1] at hcur
      · simp only [h1, ↓reduceIte] at hcur
        have hrid_lt : (rem - 2) / 8 < G.numRanks := by unfold chunkStride at hrem_lt; omega
        set rid : Fin G.numRanks := ⟨(rem - 2) / 8, hrid_lt⟩
        set sub := (rem - 2) % 8
        have hrem_eq : rem = 2 + rid.val * 8 + sub := by
          have : (rem - 2) / 8 * 8 + (rem - 2) % 8 = rem - 2 := by
            rw [Nat.mul_comm]; exact Nat.div_add_mod (rem - 2) 8
          change rem = 2 + (rem - 2) / 8 * 8 + (rem - 2) % 8
          omega
        simp only [hrid_lt, ↓reduceDIte] at hcur
        have hsub_lt : sub < 8 := Nat.mod_lt _ (by omega)
        rcases hsub : sub with _ | _ | _ | _ | _ | _ | _ | _
        · rw [hsub] at hcur; simp only [Option.some.injEq, Cursor.ready.injEq] at hcur
          have hpos : 0 < rid.val := by
            by_contra hz
            have hrz : rid.val = 0 := by omega
            exact (hno0 ch).1 (by omega)
          exact Or.inr (Or.inl ⟨ch, rid, Or.inl ⟨hpos, by omega, hcur.symm⟩⟩)
        · rw [hsub] at hcur; simp at hcur
        · rw [hsub] at hcur; simp only [Option.some.injEq, Cursor.ready.injEq] at hcur
          exact Or.inr (Or.inl ⟨ch, rid, Or.inr (Or.inl ⟨by omega, hcur.symm⟩)⟩)
        · rw [hsub] at hcur; simp at hcur
        · rw [hsub] at hcur; simp only [Option.some.injEq, Cursor.ready.injEq] at hcur
          exact Or.inr (Or.inl ⟨ch, rid, Or.inr (Or.inr (Or.inl ⟨by omega, hcur.symm⟩))⟩)
        · rw [hsub] at hcur; simp at hcur
        · rw [hsub] at hcur; simp only [Option.some.injEq, Cursor.ready.injEq] at hcur
          exact Or.inr (Or.inl ⟨ch, rid, Or.inr (Or.inr (Or.inr ⟨by omega, hcur.symm⟩))⟩)
        · rw [hsub] at hcur; simp at hcur
  · simp only [hlt, ↓reduceDIte] at hcur
    by_cases heq : k = G.nChunks * chunkStride G
    · simp only [heq, ↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hcur
      exact Or.inr (Or.inr ⟨heq, hcur.symm⟩)
    · simp [heq] at hcur

/-- Every valid ring stage index `k` decomposes uniquely into its cursor phase (waiting). -/
theorem ringCursorAt_waiting_cases {G : D4Geom} {r : Fin G.numRanks} {pid : Fin G.numRingCtas}
    {k : Nat} (_hk : k ≤ G.nChunks * chunkStride G + 1)
    (hno0 : ∀ ch : Fin G.nChunks, k ≠ ch.val * chunkStride G + 2 ∧ k ≠ ch.val * chunkStride G + 3)
    {e : Emission} {es : List Emission} {cont : List (Option MemCell) → RingPC G}
    (hcur : ringCursorAt G r pid k = some (.waiting e es cont)) :
    (∃ ch : Fin G.nChunks, k = ch.val * chunkStride G + 1 ∧
      e = waitFlagEm G r pid ch ∧ es = [] ∧ cont = fun _ => .ringCompute ch ⟨0, G.numRanks_pos⟩) ∨
    (∃ ch : Fin G.nChunks, ∃ rid : Fin G.numRanks,
      (0 < rid.val ∧ k = ch.val * chunkStride G + 2 + rid.val * 8 + 1 ∧
        e = waitSigEm G r pid ch rid ∧ es = [] ∧ cont = fun _ => .ringCompute ch rid) ∨
      (k = ch.val * chunkStride G + 2 + rid.val * 8 + 3 ∧
        e = rsCntRmwEm G r pid ch rid ∧ es = [] ∧ cont = rsCntCont G ch rid) ∨
      (k = ch.val * chunkStride G + 2 + rid.val * 8 + 5 ∧
        e = fenceEm G r pid ∧ es = [] ∧ cont = fun _ => .ringSignal ch rid) ∨
      (k = ch.val * chunkStride G + 2 + rid.val * 8 + 7 ∧
        e = sigSetEm G r pid ch rid ∧ es = [] ∧ cont = fun _ => ringNextPC G ch rid)) := by
  unfold ringCursorAt at hcur
  by_cases hlt : k < G.nChunks * chunkStride G
  · simp only [hlt, ↓reduceDIte] at hcur
    set ch : Fin G.nChunks := ⟨k / chunkStride G, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)⟩
    set rem := k % chunkStride G
    have hk_eq : k = ch.val * chunkStride G + rem := by
      change k = (k / chunkStride G) * chunkStride G + k % chunkStride G
      rw [Nat.mul_comm]; exact (Nat.div_add_mod k (chunkStride G)).symm
    have hrem_lt : rem < chunkStride G := Nat.mod_lt k (chunkStride_pos G)
    by_cases h0 : rem = 0
    · simp [h0] at hcur
    · simp only [h0, ↓reduceIte] at hcur
      by_cases h1 : rem = 1
      · simp only [h1, ↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hcur
        exact Or.inl ⟨ch, by omega, hcur.1.symm, hcur.2.1.symm, hcur.2.2.symm⟩
      · simp only [h1, ↓reduceIte] at hcur
        have hrid_lt : (rem - 2) / 8 < G.numRanks := by unfold chunkStride at hrem_lt; omega
        set rid : Fin G.numRanks := ⟨(rem - 2) / 8, hrid_lt⟩
        set sub := (rem - 2) % 8
        have hrem_eq : rem = 2 + rid.val * 8 + sub := by
          have : (rem - 2) / 8 * 8 + (rem - 2) % 8 = rem - 2 := by
            rw [Nat.mul_comm]; exact Nat.div_add_mod (rem - 2) 8
          change rem = 2 + (rem - 2) / 8 * 8 + (rem - 2) % 8
          omega
        simp only [hrid_lt, ↓reduceDIte] at hcur
        have hsub_lt : sub < 8 := Nat.mod_lt _ (by omega)
        rcases hsub : sub with _ | _ | _ | _ | _ | _ | _ | n7
        · rw [hsub] at hcur; simp at hcur
        · rw [hsub] at hcur; simp only [Option.some.injEq, Cursor.waiting.injEq] at hcur
          have hpos : 0 < rid.val := by
            by_contra hz
            have hrz : rid.val = 0 := by omega
            exact (hno0 ch).2 (by omega)
          exact Or.inr ⟨ch, rid, Or.inl ⟨hpos, by omega, hcur.1.symm, hcur.2.1.symm, hcur.2.2.symm⟩⟩
        · rw [hsub] at hcur; simp at hcur
        · rw [hsub] at hcur; simp only [Option.some.injEq, Cursor.waiting.injEq] at hcur
          exact Or.inr ⟨ch, rid, Or.inr (Or.inl ⟨by omega, hcur.1.symm, hcur.2.1.symm, hcur.2.2.symm⟩)⟩
        · rw [hsub] at hcur; simp at hcur
        · rw [hsub] at hcur; simp only [Option.some.injEq, Cursor.waiting.injEq] at hcur
          exact Or.inr ⟨ch, rid, Or.inr (Or.inr (Or.inl ⟨by omega, hcur.1.symm, hcur.2.1.symm, hcur.2.2.symm⟩))⟩
        · rw [hsub] at hcur; simp at hcur
        · have hn7 : n7 = 0 := by omega
          subst hn7
          rw [hsub] at hcur; simp only [Option.some.injEq, Cursor.waiting.injEq] at hcur
          exact Or.inr ⟨ch, rid, Or.inr (Or.inr (Or.inr ⟨by omega, hcur.1.symm, hcur.2.1.symm, hcur.2.2.symm⟩))⟩
  · simp only [hlt, ↓reduceDIte] at hcur
    by_cases heq : k = G.nChunks * chunkStride G <;> simp [heq] at hcur

/-! ## Helper Lemmas for State & History Preservation -/

private theorem prodState_other_unchanged {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs)
    {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {ps' : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {mem' : DistState} {occ : Occurrence}
    (hps : ∀ p, ps' r ch p = ps r ch p)
    (hcnt : mem'.cell (G.cntAddr r ch) = c.mem.cell (G.cntAddr r ch))
    (hflg : mem'.cell (G.flagAddr r ch) = c.mem.cell (G.flagAddr r ch))
    (hext : occ.extendsRelease (.word (G.cntAddr r ch)))
    (hnoflag : ∀ p, occ ≠ Occurrence.issued (prodAgent G r ch p) (flagSetEm G persist r ch p)) :
    let h' := c.history ++ [occ]
    let doneCount := (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p).card
    (doneCount < G.numProdPerChunk ∧
      (∀ p, ps' r ch p = 0 ∨ ps' r ch p = 1 ∨ ps' r ch p = 5 ∨ ps' r ch p = 6) ∧
      mem'.cell (G.cntAddr r ch) = .of .nat doneCount ∧
      mem'.cell (G.flagAddr r ch) = .of .nat 0 ∧
      (∀ (k : Nat) (y : Occurrence), h'[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
      (∀ p (k : Nat), h'[k]? ≠ some (Occurrence.issued (prodAgent G r ch p) (flagSetEm G persist r ch p)))) ∨
    (doneCount = G.numProdPerChunk ∧
      ∃ pLast : Fin G.numProdPerChunk,
        (ps' r ch pLast = 2 ∨ ps' r ch pLast = 3 ∨ ps' r ch pLast = 4 ∨ ps' r ch pLast = 7) ∧
        (∀ p, p ≠ pLast → ps' r ch p = 5 ∨ ps' r ch p = 6) ∧
        mem'.cell (G.cntAddr r ch) = .of .nat (if ps' r ch pLast = 7 then 0 else G.numProdPerChunk) ∧
        mem'.cell (G.flagAddr r ch) = .of .nat (if ps' r ch pLast = 4 ∨ ps' r ch pLast = 7 then 1 else 0) ∧
        (∃ iLast : Nat, h'[iLast]? = some (Occurrence.issued (prodAgent G r ch pLast) (cntRmwEm G r ch pLast)) ∧
          (∀ (k : Nat) (y : Occurrence), k ≤ iLast → h'[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
          (∀ p', ∃ j : Nat, j ≤ iLast ∧ h'[j]? = some (Occurrence.issued (prodAgent G r ch p') (cntRmwEm G r ch p')))) ∧
        (ps' r ch pLast ≠ 7 → ∀ (k : Nat) (y : Occurrence), h'[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
        ((ps' r ch pLast = 4 ∨ ps' r ch pLast = 7) →
          ∃ iFlag : Nat, h'[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (flagSetEm G persist r ch pLast)) ∧
            ∀ p' (k : Nat), h'[k]? = some (Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p')) → k = iFlag) ∧
        (¬ (ps' r ch pLast = 4 ∨ ps' r ch pLast = 7) →
          ∀ p' (k : Nat), h'[k]? ≠ some (Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p')))) := by
  have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
      Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
    congr 1; funext p; simp [hps p]
  dsimp only
  simp only [hps, hcnt, hflg]
  rcases inv.prodState r ch with
    ⟨hdone, hvals, hmc, hmf, hrel, hnf⟩ |
    ⟨hdone, pLast, hpl, hoth, hmc, hmf, ⟨iLast, hiL, hrelL, hallL⟩, hrel7, hflYes, hflNo⟩
  · refine Or.inl ⟨hdone, hvals, hmc, hmf, ?_, fun p => forall_ne_append (hnf p) (Ne.symm (hnoflag p))⟩
    intro k y hky
    rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
    · exact hrel k y h1
    · exact hext
  · refine Or.inr ⟨hdone, pLast, hpl, hoth, hmc, hmf, ?_, ?_, ?_, ?_⟩
    · have hiL_lt : iLast < c.history.length := (List.getElem?_eq_some_iff.mp hiL).1
      refine ⟨iLast, by rw [getElem?_append_old hiL_lt]; exact hiL, ?_, fun p' => ?_⟩
      · intro k y hkle hky
        have hklt : k < c.history.length := Nat.lt_of_le_of_lt hkle hiL_lt
        rw [getElem?_append_old hklt] at hky
        exact hrelL k y hkle hky
      · obtain ⟨j, hjle, hj⟩ := hallL p'
        exact ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩
    · intro hne7 k y hky
      rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact hrel7 hne7 k y h1
      · exact hext
    · intro h47
      obtain ⟨iFlag, hiF, huniq⟩ := hflYes h47
      have hiF_lt : iFlag < c.history.length := (List.getElem?_eq_some_iff.mp hiF).1
      refine ⟨iFlag, by rw [getElem?_append_old hiF_lt]; exact hiF, fun p' k hk => ?_⟩
      rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨_, h2⟩
      · exact huniq p' k h1
      · exact (hnoflag p' h2.symm).elim
    · intro hn47 p'
      exact forall_ne_append (hflNo hn47 p') (Ne.symm (hnoflag p'))

private theorem ringState_unchanged {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs)
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {rid : Fin G.numRanks}
    {rs' : Fin G.numRanks → Fin G.numRingCtas → Nat}
    {mem' : DistState} {occ : Occurrence}
    (hrs_th : ∀ pid, (ringRmwThresh G ch rid ≤ rs' r pid) ↔ (ringRmwThresh G ch rid ≤ rs r pid))
    (hrs_th4 : ∀ pid, (ringRmwThresh G ch rid + 4 ≤ rs' r pid) ↔ (ringRmwThresh G ch rid + 4 ≤ rs r pid))
    (hrsc : mem'.cell (G.rsCntAddr r ch (G.ringSegment r rid)) =
      c.mem.cell (G.rsCntAddr r ch (G.ringSegment r rid)))
    (hsig : mem'.cell (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) =
      c.mem.cell (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)))
    (hnosig : ∀ pid, occ ≠ Occurrence.issued (ringAgent G r pid) (sigSetEm G r pid ch rid)) :
    let seg := G.ringSegment r rid
    let th := ringRmwThresh G ch rid
    let h' := c.history ++ [occ]
    let doneCount := (Finset.univ.filter fun pid : Fin G.numRingCtas => th ≤ rs' r pid).card
    (doneCount < G.numRingCtas ∧
      (∀ pid, rs' r pid < th ∨ th + 4 ≤ rs' r pid) ∧
      mem'.cell (G.rsCntAddr r ch seg) = .of .nat doneCount ∧
      mem'.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 0 ∧
      (∀ pid (k : Nat), h'[k]? ≠ some (Occurrence.issued (ringAgent G r pid) (sigSetEm G r pid ch rid)))) ∨
    (doneCount = G.numRingCtas ∧
      ∃ pidLast : Fin G.numRingCtas,
        (∀ pid, pid ≠ pidLast → th + 4 ≤ rs' r pid) ∧
        mem'.cell (G.rsCntAddr r ch seg) = .of .nat G.numRingCtas ∧
        (∃ iLast : Nat, h'[iLast]? = some (Occurrence.issued (ringAgent G r pidLast) (rsCntRmwEm G r pidLast ch rid)) ∧
          ∀ pid', ∃ j : Nat, j ≤ iLast ∧ h'[j]? = some (Occurrence.issued (ringAgent G r pid') (rsCntRmwEm G r pid' ch rid))) ∧
        ((rs' r pidLast < th + 4 ∧
          mem'.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 0 ∧
          ∀ pid (k : Nat), h'[k]? ≠ some (Occurrence.issued (ringAgent G r pid) (sigSetEm G r pid ch rid))) ∨
         (th + 4 ≤ rs' r pidLast ∧
          mem'.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 1 ∧
          ∃ iSig : Nat, h'[iSig]? = some (Occurrence.issued (ringAgent G r pidLast) (sigSetEm G r pidLast ch rid)) ∧
            ∀ pid (k : Nat), h'[k]? = some (Occurrence.issued (ringAgent G r pid) (sigSetEm G r pid ch rid)) → k = iSig))) := by
  have hfilt : (Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs' r pid) =
      Finset.univ.filter fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs r pid := by
    congr 1; funext pid; exact propext (hrs_th pid)
  dsimp only
  rw [hfilt, hrsc, hsig]
  rcases inv.ringState r ch rid with
    ⟨hdone, hgap, hmc, hms, hns⟩ |
    ⟨hdone, pidLast, hoth, hmc, ⟨iLast, hiL, hallL⟩, hsigState⟩
  · refine Or.inl ⟨hdone, fun pid => ?_, hmc, hms, fun pid => forall_ne_append (hns pid) (Ne.symm (hnosig pid))⟩
    rcases hgap pid with h1 | h2
    · exact Or.inl (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h1 ((hrs_th pid).mp hle)))
    · exact Or.inr ((hrs_th4 pid).mpr h2)
  · refine Or.inr ⟨hdone, pidLast, fun pid hne => (hrs_th4 pid).mpr (hoth pid hne), hmc, ?_, ?_⟩
    · have hiL_lt : iLast < c.history.length := (List.getElem?_eq_some_iff.mp hiL).1
      refine ⟨iLast, by rw [getElem?_append_old hiL_lt]; exact hiL, fun pid' => ?_⟩
      obtain ⟨j, hjle, hj⟩ := hallL pid'
      exact ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩
    · rcases hsigState with ⟨hlt, hms, hns⟩ | ⟨hle, hms, iSig, hiS, huniq⟩
      · refine Or.inl ⟨Nat.lt_of_not_le (fun h => Nat.not_le.mpr hlt ((hrs_th4 pidLast).mp h)), hms,
          fun pid => forall_ne_append (hns pid) (Ne.symm (hnosig pid))⟩
      · have hiS_lt : iSig < c.history.length := (List.getElem?_eq_some_iff.mp hiS).1
        refine Or.inr ⟨(hrs_th4 pidLast).mpr hle, hms, iSig, by rw [getElem?_append_old hiS_lt]; exact hiS,
          fun pid k hk => ?_⟩
        rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨_, h2⟩
        · exact huniq pid k h1
        · exact (hnosig pid h2.symm).elim

private theorem prodMilestones_unchanged {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs) {r ch p} {occ : Occurrence}
    (hneSt : (prodWriteSet G r ch p).Nonempty → occ ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))
    (hneRmw : occ ≠ Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p))
    (hneRst : occ ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) :
    let h' := c.history ++ [occ]
    (1 ≤ ps r ch p → ∃ i : Nat, h'[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ps r ch p = 0 → ∀ i : Nat, h'[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ∀ i j : Nat, h'[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) →
      h'[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) → i = j) ∧
    (2 ≤ ps r ch p → ∃ i : Nat, h'[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p))) ∧
    (ps r ch p < 2 → ∀ i : Nat, h'[i]? ≠ some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p))) ∧
    (ps r ch p ≠ 7 → ∀ i : Nat, h'[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch))) ∧
    (∀ i j : Nat, h'[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) →
      h'[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) → i = j) := by
  have hm := inv.prodMilestones r ch p
  exact ⟨fun h => exists_append_old (hm.1 h),
    fun hne h0 => forall_ne_append (hm.2.1 hne h0) (Ne.symm (hneSt hne)),
    fun hne => uniq_append_ne (hm.2.2.1 hne) (Ne.symm (hneSt hne)),
    fun h => exists_append_old (hm.2.2.2.1 h),
    fun h => forall_ne_append (hm.2.2.2.2.1 h) (Ne.symm hneRmw),
    fun h => forall_ne_append (hm.2.2.2.2.2.1 h) (Ne.symm hneRst),
    uniq_append_ne hm.2.2.2.2.2.2 (Ne.symm hneRst)⟩

private theorem ringMilestones_unchanged {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs) {r pid ch rid} {occ : Occurrence}
    (hneC : (ringWriteSet G r pid ch rid).Nonempty →
      occ ≠ Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid) (ringWriteSet G r pid ch rid))
    (hneRmw : occ ≠ Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)) :
    let h' := c.history ++ [occ]
    (ch.val * chunkStride G + 2 ≤ rs r pid →
      ∃ i : Nat, h'[i]? = some (Occurrence.issued (ringAgent G r pid) (waitFlagEm G r pid ch))) ∧
    (0 < rid.val → ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≤ rs r pid →
      ∃ i : Nat, h'[i]? = some (Occurrence.issued (ringAgent G r pid) (waitSigEm G r pid ch rid))) ∧
    (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r pid →
      ∃ i : Nat, h'[i]? = some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid) (ringWriteSet G r pid ch rid))) ∧
    ((ringWriteSet G r pid ch rid).Nonempty → rs r pid < ch.val * chunkStride G + 2 + rid.val * 8 + 3 →
      ∀ i : Nat, h'[i]? ≠ some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid) (ringWriteSet G r pid ch rid))) ∧
    ((ringWriteSet G r pid ch rid).Nonempty → ∀ i j : Nat,
      h'[i]? = some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid) (ringWriteSet G r pid ch rid)) →
      h'[j]? = some (Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid) (ringWriteSet G r pid ch rid)) → i = j) ∧
    (ringRmwThresh G ch rid ≤ rs r pid →
      ∃ i : Nat, h'[i]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid))) ∧
    (rs r pid < ringRmwThresh G ch rid →
      ∀ i : Nat, h'[i]? ≠ some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid))) := by
  have hm := inv.ringMilestones r pid ch rid
  exact ⟨fun h => exists_append_old (hm.1 h),
    fun h1 h2 => exists_append_old (hm.2.1 h1 h2),
    fun h => exists_append_old (hm.2.2.1 h),
    fun hne h => forall_ne_append (hm.2.2.2.1 hne h) (Ne.symm (hneC hne)),
    fun hne => uniq_append_ne (hm.2.2.2.2.1 hne) (Ne.symm (hneC hne)),
    fun h => exists_append_old (hm.2.2.2.2.2.1 h),
    fun h => forall_ne_append (hm.2.2.2.2.2.2 h) (Ne.symm hneRmw)⟩

private theorem empty_ne_nonempty {α : Type} {S : Set α} (h : S.Nonempty) : (∅ : Set α) ≠ S := by
  intro heq; obtain ⟨x, hx⟩ := h; rw [← heq] at hx; exact hx

/-- Reading `flagAddr r ch = 1` implies every producer of `(r, ch)` has `2 ≤ ps` and a `flagSetEm` exists. -/
theorem all_prod_done_of_flag_one {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs) {r : Fin G.numRanks} {ch : Fin G.nChunks}
    (hflg : c.mem.cell (G.flagAddr r ch) = .of .nat 1) :
    (∀ p, 2 ≤ ps r ch p) ∧
    ∃ (pLast : Fin G.numProdPerChunk) (iFlag : Nat),
      c.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (flagSetEm G persist r ch pLast)) := by
  rcases inv.prodState r ch with
    ⟨_, _, _, hf0, _, _⟩ | ⟨hdone, pLast, _, _, _, hmf, _, _, hflYes, _⟩
  · rw [hf0] at hflg; cases hflg
  · have h47 : ps r ch pLast = 4 ∨ ps r ch pLast = 7 := by
      by_contra hno
      simp [hno] at hmf
      rw [hmf] at hflg; cases hflg
    obtain ⟨iFlag, hiF, _⟩ := hflYes h47
    have hall : ∀ p, 2 ≤ ps r ch p :=
      forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p)
        (by simpa [Fintype.card_fin] using hdone)
    exact ⟨hall, pLast, iFlag, hiF⟩

/-- Reading `symmSigAddr dst ch seg = 1` implies every CTA on `ringPrev dst` has completed round `rid - 1`. -/
theorem all_ring_done_of_sig_one {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs) {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {rid : Fin G.numRanks} (hpos : 0 < rid.val)
    (hsig : c.mem.cell (G.symmSigAddr r ch (G.ringSegment r rid)) = .of .nat 1) :
    let src := G.ringPrev r
    let ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
    (∀ pid, ringRmwThresh G ch ridPrev ≤ rs src pid) ∧
    ∃ (pidLast : Fin G.numRingCtas) (iSig : Nat),
      c.history[iSig]? = some (Occurrence.issued (ringAgent G src pidLast) (sigSetEm G src pidLast ch ridPrev)) := by
  intro src ridPrev
  have hseg : G.ringSegment src ridPrev = G.ringSegment r rid := G.ringSegment_prev_pred r rid hpos
  have hpeer : G.ringPeer src = r := G.ringPeer_ringPrev r
  rcases inv.ringState src ch ridPrev with
    ⟨_, _, _, hs0, _⟩ | ⟨hdone, pidLast, _, _, _, hsigSt⟩
  · rw [hpeer, hseg] at hs0; rw [hs0] at hsig; cases hsig
  · rcases hsigSt with ⟨_, hs0, _⟩ | ⟨_, _, iSig, hiS, _⟩
    · rw [hpeer, hseg] at hs0; rw [hs0] at hsig; cases hsig
    · have hall : ∀ pid, ringRmwThresh G ch ridPrev ≤ rs src pid :=
        forall_of_card_filter_eq (fun pid : Fin G.numRingCtas => ringRmwThresh G ch ridPrev ≤ rs src pid)
          (by simpa [Fintype.card_fin] using hdone)
      exact ⟨hall, pidLast, iSig, hiS⟩

/-- If ring CTA `(r, pid)` passed `waitFlag ch`, all producers of `(r, ch)` have `2 ≤ ps`. -/
theorem all_prod_done_of_ring_passed_flag {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs) {r : Fin G.numRanks} {pid : Fin G.numRingCtas}
    {ch : Fin G.nChunks} (hge : ch.val * chunkStride G + 2 ≤ rs r pid) :
    ∀ p, 2 ≤ ps r ch p := by
  obtain ⟨iWF, hiWF⟩ := (inv.ringMilestones r pid ch ⟨0, G.numRanks_pos⟩).1 hge
  have hcls := inv.histClass iWF _ hiWF
  rcases hcls with
    ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
    ⟨r', pid', ch', h, p, iF, _, hiF⟩ | ⟨_, _, _, _, _, h, _⟩ |
    ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
  all_goals try cases h
  · simp [Occurrence.issued.injEq, waitFlagEm, cntRmwEm, prodAgent, ringAgent, prodCta, ringCta] at h
  · simp [Occurrence.issued.injEq, waitFlagEm, flagSetEm, prodAgent, ringAgent, prodCta, ringCta] at h
  · simp only [Occurrence.issued.injEq] at h
    obtain ⟨h1, h2⟩ := h
    obtain ⟨rfl, rfl⟩ := ringAgent_inj h1
    have hch : ch' = ch := by
      have := congrArg (fun e : Emission => e.event) h2
      simp only [waitFlagEm, Event.wait.injEq, Counter.word.injEq] at this
      exact (G.flagAddr_inj this.1).2.symm
    subst ch'
    rcases inv.prodState r ch with ⟨_, _, _, _, _, hnf⟩ | ⟨hdone, _⟩
    · exact (hnf p iF hiF).elim
    · exact forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p)
        (by simpa [Fintype.card_fin] using hdone)
  · simp [Occurrence.issued.injEq, waitFlagEm, waitSigEm, flagAddr, symmSigAddr] at h
  · simp [Occurrence.issued.injEq, waitFlagEm, rsCntRmwEm] at h
  · simp [Occurrence.issued.injEq, waitFlagEm, fenceEm] at h
  · simp [Occurrence.issued.injEq, waitFlagEm, sigSetEm] at h

/-- If ring CTA `(r, pid)` passed `waitSig ch rid` (`rid > 0`), all CTAs on `ringPrev r` fired
their `rsCntRmwEm` for `(ch, rid - 1)`. -/
theorem all_prev_done_of_ring_passed_sig {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs) {r : Fin G.numRanks} {pid : Fin G.numRingCtas}
    {ch : Fin G.nChunks} {rid : Fin G.numRanks} (hpos : 0 < rid.val)
    (hge : ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≤ rs r pid) :
    ∀ pid', ringRmwThresh G ch ⟨rid.val - 1, by have := rid.isLt; omega⟩ ≤ rs (G.ringPrev r) pid' := by
  obtain ⟨iWS, hiWS⟩ := (inv.ringMilestones r pid ch rid).2.1 hpos hge
  have hcls := inv.histClass iWS _ hiWS
  rcases hcls with
    ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
    ⟨_, _, _, h, _⟩ | ⟨r', pid', ch', rid', _, h, pidL, iS, _, hiS⟩ |
    ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
  all_goals try cases h
  · simp [Occurrence.issued.injEq, waitSigEm, cntRmwEm, prodAgent, ringAgent, prodCta, ringCta] at h
  · simp [Occurrence.issued.injEq, waitSigEm, flagSetEm, prodAgent, ringAgent, prodCta, ringCta] at h
  · simp [Occurrence.issued.injEq, waitSigEm, waitFlagEm, symmSigAddr, flagAddr] at h
  · simp only [Occurrence.issued.injEq] at h
    obtain ⟨h1, h2⟩ := h
    obtain ⟨rfl, rfl⟩ := ringAgent_inj h1
    have hchrid : ch' = ch ∧ rid' = rid := by
      have := congrArg (fun e : Emission => e.event) h2
      simp only [waitSigEm, Event.wait.injEq, Counter.word.injEq] at this
      have ⟨_, hch, hseg⟩ := G.symmSigAddr_inj this.1
      exact ⟨hch.symm, (G.ringSegment_inj_right hseg).symm⟩
    rcases hchrid with ⟨hch, hrid⟩
    subst ch'; subst rid'
    rcases inv.ringState (G.ringPrev r) ch ⟨rid.val - 1, by have := rid.isLt; omega⟩ with
      ⟨_, _, _, _, hns⟩ | ⟨hdone, _⟩
    · exact (hns pidL iS hiS).elim
    · exact forall_of_card_filter_eq
        (fun pid' : Fin G.numRingCtas => ringRmwThresh G ch ⟨rid.val - 1, by have := rid.isLt; omega⟩ ≤ rs (G.ringPrev r) pid')
        (by simpa [Fintype.card_fin] using hdone)
  · simp [Occurrence.issued.injEq, waitSigEm, rsCntRmwEm] at h
  · simp [Occurrence.issued.injEq, waitSigEm, fenceEm] at h
  · simp [Occurrence.issued.injEq, waitSigEm, sigSetEm] at h

/-! ## Shared Helpers for Idle Segments -/

/-- Preserves `RingInv` across a producer idle segment (`2 → 3` or `5 → 6`). -/
private theorem ringInv_idle_prod {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs)
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk}
    {v : Nat} (hv : (ps r₀ ch₀ p₀ = 2 ∧ v = 3) ∨ (ps r₀ ch₀ p₀ = 5 ∧ v = 6))
    {pc' : Agent → Option (Cursor (RingPC G))}
    (hpc_self : pc' (prodAgent G r₀ ch₀ p₀) = prodCursorAt G persist r₀ ch₀ p₀ v)
    (hpc_other : ∀ a, a ≠ prodAgent G r₀ ch₀ p₀ → pc' a = c.pc a) :
    RingInv G persist vals s₀
      { c with history := c.history ++ [Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ ∅], pc := pc' } := by
  let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then v else ps r ch p
  let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ ∅
  have hv_bd : v ≤ 7 := by rcases hv with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> omega
  refine ⟨ps', rs, {
    noPending := inv.noPending
    otherNone := fun a hnone => by
      have hne : a ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
        subst h
        have hwa : ringWho? G (prodAgent G r₀ ch₀ p₀) = some (.prod r₀ ch₀ p₀) :=
          ringWho?_agent (RingWho.prod r₀ ch₀ p₀)
        rw [hwa] at hnone; cases hnone
      dsimp only; rw [hpc_other a hne]; exact inv.otherNone a hnone
    psBound := fun r ch p => by dsimp only [ps']; split <;> [exact hv_bd; exact inv.psBound r ch p]
    rsBound := inv.rsBound
    prodPC := fun r ch p => by
      dsimp only
      by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
      · obtain ⟨rfl, rfl, rfl⟩ := heq; simp [ps', hpc_self]
      · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
          obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
        simp [ps', heq, hpc_other _ hne, inv.prodPC r ch p]
    ringPC := fun r pid => by
      dsimp only; rw [hpc_other _ (prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid).symm]; exact inv.ringPC r pid
    ringNoWait0 := inv.ringNoWait0
    prodState := fun r ch => by
      by_cases hrc : r = r₀ ∧ ch = ch₀
      · obtain ⟨rfl, rfl⟩ := hrc
        have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
            Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
          congr 1; funext p; dsimp only [ps']
          by_cases hp : p = p₀
          · subst hp; rcases hv with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;> simp [h1]
          · simp [hp]
        dsimp only; rw [hfilt]
        rcases inv.prodState r ch with
          ⟨hdone, hvals, hmc, hmf, hrel, hnf⟩ |
          ⟨hdone, pLast, hpl, hoth, hmc, hmf, ⟨iLast, hiL, hrelL, hallL⟩, hrel7, hflYes, hflNo⟩
        · refine Or.inl ⟨hdone, fun p => ?_, hmc, hmf, ?_, fun p => forall_ne_append (hnf p) (by intro h; cases h)⟩
          · dsimp only [ps']; by_cases hp : p = p₀
            · subst hp; simp only [and_self, ↓reduceIte]
              rcases hv with ⟨h1, rfl⟩ | ⟨_, rfl⟩
              · have := hvals p; omega
              · exact Or.inr (Or.inr (Or.inr rfl))
            · simp [hp]; exact hvals p
          · intro k y hky
            rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
            · exact hrel k y h1
            · exact extendsRelease_empty_seg _ _
        · have hpl_same : (ps' r ch pLast = 7 ↔ ps r ch pLast = 7) ∧
              ((ps' r ch pLast = 4 ∨ ps' r ch pLast = 7) ↔ (ps r ch pLast = 4 ∨ ps r ch pLast = 7)) := by
            dsimp only [ps']; by_cases hp : pLast = p₀
            · subst hp; rcases hv with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;> simp [h1]
            · simp [hp]
          have hiL_lt : iLast < c.history.length := (List.getElem?_eq_some_iff.mp hiL).1
          refine Or.inr ⟨hdone, pLast, ?_, ?_, by simp [hpl_same.1, hmc], by simp [hpl_same.2, hmf],
            ⟨iLast, by rw [getElem?_append_old hiL_lt]; exact hiL, fun k y hkle hky => by
                rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL k y hkle hky,
             fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩,
            fun hne7 k y hky => by
              rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
              · exact hrel7 (fun h => hne7 (hpl_same.1.mpr h)) k y h1
              · exact extendsRelease_empty_seg _ _,
            fun h47 => let ⟨iF, hiF, huniq⟩ := hflYes (hpl_same.2.mp h47)
              ⟨iF, by rw [getElem?_append_old (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF, fun p' k hk => by
                rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨_, h2⟩
                · exact huniq p' k h1
                · cases h2⟩,
            fun hn47 p' => forall_ne_append (hflNo (fun h => hn47 (hpl_same.2.mpr h)) p') (by intro h; cases h)⟩
          · dsimp only [ps']; by_cases hp : pLast = p₀
            · subst hp; simp only [and_self, ↓reduceIte]
              rcases hv with ⟨_, rfl⟩ | ⟨h1, rfl⟩
              · exact Or.inr (Or.inl rfl)
              · omega
            · simp [hp]; exact hpl
          · intro p hne; dsimp only [ps']; by_cases hp : p = p₀
            · subst hp; simp only [and_self, ↓reduceIte]
              rcases hv with ⟨h1, rfl⟩ | ⟨_, rfl⟩
              · have := hoth p hne; omega
              · exact Or.inr rfl
            · simp [hp]; exact hoth p hne
      · exact prodState_other_unchanged inv (ps' := ps') (occ := occ)
          (fun p => by
            dsimp only [ps']
            have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩
            simp [hnot])
          rfl rfl (extendsRelease_empty_seg _ _) (fun _ h => by dsimp only [occ] at h; cases h)
    prodMilestones := fun r ch p => by
      have hne_st : (prodWriteSet G r ch p).Nonempty → occ ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p) :=
        fun hne h => empty_ne_nonempty hne (Occurrence.segment.inj h).2.2
      have hne_rst : occ ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch) :=
        fun h => empty_ne_nonempty ⟨G.cntAddr r ch, by simp [prodResetSet]⟩ (Occurrence.segment.inj h).2.2
      have hbase := prodMilestones_unchanged inv (occ := occ) hne_st (by intro h; dsimp only [occ] at h; cases h) hne_rst
      by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
      · obtain ⟨rfl, rfl, rfl⟩ := heq
        simp only [ps', and_self, ↓reduceIte]
        rcases hv with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;>
          exact ⟨fun _ => hbase.1 (by omega), fun _ h => by omega, hbase.2.2.1,
            fun _ => hbase.2.2.2.1 (by omega), fun h => by omega,
            fun _ => hbase.2.2.2.2.2.1 (by omega), hbase.2.2.2.2.2.2⟩
      · simp only [ps', heq, ↓reduceIte]; exact hbase
    ringState := fun r ch rid =>
      ringState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl) rfl rfl (fun _ h => by cases h)
    ringMilestones := fun r pid ch rid =>
      ringMilestones_unchanged inv
        (fun hne h => empty_ne_nonempty hne (Occurrence.segment.inj h).2.2) (by intro h; cases h)
    histClass := fun i x hix => by
      rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact (inv.histClass i x h1).append
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨_, rfl⟩)))))))))
    gemmVal := fun r seg t slot ch cl h1 => by
      apply inv.gemmVal r seg t slot ch cl
      dsimp only [ps'] at h1; split at h1
      · rename_i heq; obtain ⟨rfl, rfl, hown⟩ := heq; rw [hown]
        rcases hv with ⟨h2, _⟩ | ⟨h2, _⟩ <;> omega
      · exact h1
    symmVal := inv.symmVal
    outVal := inv.outVal
    frame := inv.frame }⟩

/-- Preserves `RingInv` across any ring CTA idle segment (`ringWaitFlag`, `ringWaitSig`,
`ringFence`, `ringSignal`, `ringDone`) advancing `rs r₀ pid₀` by `+1` without crossing
any compute, RMW, or signal threshold. -/
private theorem ringInv_idle_ring {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs)
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numRingCtas}
    (hbd' : rs r₀ pid₀ + 1 ≤ G.nChunks * chunkStride G + 1)
    (hno0' : ∀ ch : Fin G.nChunks,
      rs r₀ pid₀ + 1 ≠ ch.val * chunkStride G + 2 ∧ rs r₀ pid₀ + 1 ≠ ch.val * chunkStride G + 3)
    (hth_iff : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), (ringRmwThresh G ch rid ≤ rs r₀ pid₀ + 1) ↔ (ringRmwThresh G ch rid ≤ rs r₀ pid₀))
    (hth4_iff : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), (ringRmwThresh G ch rid + 4 ≤ rs r₀ pid₀ + 1) ↔ (ringRmwThresh G ch rid + 4 ≤ rs r₀ pid₀))
    (hfl_iff : ∀ (ch : Fin G.nChunks), (ch.val * chunkStride G + 2 ≤ rs r₀ pid₀ + 1) ↔ (ch.val * chunkStride G + 2 ≤ rs r₀ pid₀))
    (hsig_iff : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), 0 < rid.val →
      ((ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≤ rs r₀ pid₀ + 1) ↔
       (ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≤ rs r₀ pid₀)))
    (hcomp_iff : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r₀ pid₀ + 1) ↔
      (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r₀ pid₀))
    {pc' : Agent → Option (Cursor (RingPC G))}
    (hpc_self : pc' (ringAgent G r₀ pid₀) = ringCursorAt G r₀ pid₀ (rs r₀ pid₀ + 1))
    (hpc_other : ∀ a, a ≠ ringAgent G r₀ pid₀ → pc' a = c.pc a) :
    RingInv G persist vals s₀
      { c with history := c.history ++ [Occurrence.segment (ringAgent G r₀ pid₀) ∅ ∅], pc := pc' } := by
  let rs' := fun r pid => if r = r₀ ∧ pid = pid₀ then rs r₀ pid₀ + 1 else rs r pid
  let occ := Occurrence.segment (ringAgent G r₀ pid₀) ∅ ∅
  refine ⟨ps, rs', {
    noPending := inv.noPending
    otherNone := fun a hnone => by
      have hne : a ≠ ringAgent G r₀ pid₀ := fun h => by
        subst h
        have hwa : ringWho? G (ringAgent G r₀ pid₀) = some (.ring r₀ pid₀) :=
          ringWho?_agent (RingWho.ring r₀ pid₀)
        rw [hwa] at hnone; cases hnone
      dsimp only; rw [hpc_other a hne]; exact inv.otherNone a hnone
    psBound := inv.psBound
    rsBound := fun r pid => by dsimp only [rs']; split <;> [exact hbd'; exact inv.rsBound r pid]
    prodPC := fun r ch p => by
      dsimp only; rw [hpc_other _ (prodAgent_ne_ringAgent r ch p r₀ pid₀)]; exact inv.prodPC r ch p
    ringPC := fun r pid => by
      dsimp only
      by_cases heq : r = r₀ ∧ pid = pid₀
      · obtain ⟨rfl, rfl⟩ := heq; simp [rs', hpc_self]
      · have hne : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
          obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
        simp [rs', heq, hpc_other _ hne, inv.ringPC r pid]
    ringNoWait0 := fun r pid ch => by
      dsimp only [rs']; split
      · exact hno0' ch
      · exact inv.ringNoWait0 r pid ch
    prodState := fun r ch =>
      prodState_other_unchanged inv (fun _ => rfl) rfl rfl (extendsRelease_empty_seg _ _) (fun _ h => by cases h)
    prodMilestones := fun r ch p =>
      prodMilestones_unchanged inv
        (fun hne h => empty_ne_nonempty hne (Occurrence.segment.inj h).2.2)
        (by intro h; cases h)
        (fun h => empty_ne_nonempty ⟨G.cntAddr r ch, by simp [prodResetSet]⟩ (Occurrence.segment.inj h).2.2)
    ringState := fun r ch rid => by
      apply ringState_unchanged inv (rs' := rs') _ _ rfl rfl (fun _ h => by cases h)
      · intro pid; dsimp only [rs']; split
        · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact hth_iff ch rid
        · exact Iff.rfl
      · intro pid; dsimp only [rs']; split
        · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact hth4_iff ch rid
        · exact Iff.rfl
    ringMilestones := fun r pid ch rid => by
      have hbase := ringMilestones_unchanged inv (r := r) (pid := pid) (ch := ch) (rid := rid) (occ := occ)
        (fun hne h => empty_ne_nonempty hne (Occurrence.segment.inj h).2.2) (by intro h; dsimp only [occ] at h; cases h)
      by_cases heq : r = r₀ ∧ pid = pid₀
      · obtain ⟨rfl, rfl⟩ := heq
        simp only [rs', and_self, ↓reduceIte]
        exact ⟨fun h => hbase.1 ((hfl_iff ch).mp h),
          fun hpos h => hbase.2.1 hpos ((hsig_iff ch rid hpos).mp h),
          fun h => hbase.2.2.1 ((hcomp_iff ch rid).mp h),
          fun hne h => hbase.2.2.2.1 hne (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hcomp_iff ch rid).mpr hle))),
          hbase.2.2.2.2.1,
          fun h => hbase.2.2.2.2.2.1 ((hth_iff ch rid).mp h),
          fun h => hbase.2.2.2.2.2.2 (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hth_iff ch rid).mpr hle)))⟩
      · simp only [rs', heq, ↓reduceIte]; exact hbase
    histClass := fun i x hix => by
      rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨_, rfl⟩
      · exact (inv.histClass i x h1).append
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨_, rfl⟩)))))))))
    gemmVal := inv.gemmVal
    symmVal := fun r pid ch rid hlt t cl hown hge => by
      apply inv.symmVal r pid ch rid hlt t cl hown
      dsimp only [rs'] at hge; split at hge
      · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact (hcomp_iff ch rid).mp hge
      · exact hge
    outVal := fun r pid ch t cl hown hge => by
      apply inv.outVal r pid ch t cl hown
      dsimp only [rs'] at hge; split at hge
      · rename_i heq; obtain ⟨rfl, rfl⟩ := heq
        exact (hcomp_iff ch ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩).mp hge
      · exact hge
    frame := inv.frame }⟩

/-! ## Main Inductive Step Theorem (`ringInv_step` & `ringInv_run`) -/

set_option maxHeartbeats 800000 in
/-- One-step preservation of `RingInv` under any `Dist.step` of `ringLaunch`. -/
theorem ringInv_step {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c c' : Config (RingPC G)} {choice : Choice}
    (hinv : RingInv G persist vals s₀ c)
    (stp : step (ringLaunch G persist reach w vals) c choice c') :
    RingInv G persist vals s₀ c' := by
  obtain ⟨ps, rs, inv⟩ := hinv
  cases stp with
  | @deliver pre post o b old hout _ _ _ _ _ _ =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← hout, inv.noPending] at this; cases this
  | @segment a pc seg mem' atPC hseg_eq _ _ hrun =>
    cases hw : ringWho? G a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ringWho? hw
      subst ha
      cases who with
      | prod r₀ ch₀ p₀ =>
        dsimp only [RingWho.agent] at *
        have hpc := inv.prodPC r₀ ch₀ p₀
        rw [atPC] at hpc
        have hps_cases : (ps r₀ ch₀ p₀ = 0 ∧ pc = .prodStore) ∨
            (ps r₀ ch₀ p₀ = 2 ∧ pc = .prodSetFlag) ∨
            (ps r₀ ch₀ p₀ = 4 ∧ pc = .prodResetCnt) ∨
            (ps r₀ ch₀ p₀ = 5 ∧ pc = .prodDone) := by
          rcases hval : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ | _
          · rw [hval] at hpc; simp [prodCursorAt] at hpc; exact Or.inl ⟨rfl, hpc⟩
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
          · rw [hval] at hpc; simp [prodCursorAt] at hpc; exact Or.inr (Or.inl ⟨rfl, hpc⟩)
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
          · rw [hval] at hpc; simp [prodCursorAt] at hpc; exact Or.inr (Or.inr (Or.inl ⟨rfl, hpc⟩))
          · rw [hval] at hpc; simp [prodCursorAt] at hpc; exact Or.inr (Or.inr (Or.inr ⟨rfl, hpc⟩))
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
        rcases hps_cases with ⟨hps0, rfl⟩ | ⟨hps2, rfl⟩ | ⟨hps4, rfl⟩ | ⟨hps5, rfl⟩
        · -- Producer P-Seg 0: prodStore (0 → 1)
          have hseg' : seg = prodStoreSeg G vals r₀ ch₀ p₀ := by
            rw [hseg_eq, ringLaunch_prog_prod]; rfl
          subst hseg'
          let cell' : Addr → MemCell := fun a =>
            Option.elim (decodeGemm G r₀ ch₀ p₀ a) (c.mem.cell a)
              (fun u => .of .fp16 (some (vals r₀ u.1 u.2.1 u.2.2.1 ch₀ u.2.2.2)))
          have hmem' : mem' = { c.mem with cell := cell' } := by
            simp [prodStoreSeg, mkGlobalSeg] at hrun
            rw [← hrun]; congr 1; funext a; dsimp only [cell']
            cases decodeGemm G r₀ ch₀ p₀ a <;> rfl
          have hcell_other : ∀ a, a.region ≠ ("gemm_out" : RegionName) → mem'.cell a = c.mem.cell a := by
            intro a hreg; rw [hmem']; dsimp only [cell']
            have hnone : decodeGemm G r₀ ch₀ p₀ a = none := by unfold decodeGemm; simp [hreg]
            simp [hnone]
          let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 1 else ps r ch p
          let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ (prodWriteSet G r₀ ch₀ p₀)
          have hocc_eq : Occurrence.segment (prodAgent G r₀ ch₀ p₀)
              ((prodStoreSeg G vals r₀ ch₀ p₀).reads c.mem)
              ((prodStoreSeg G vals r₀ ch₀ p₀).writes c.mem) = occ := rfl
          refine ⟨ps', rs, {
            noPending := inv.noPending
            otherNone := fun a' hnone => by
              have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                subst h; rw [ringWho?_prod] at hnone; cases hnone
              simp [Function.update_of_ne hne, inv.otherNone a' hnone]
            psBound := fun r ch p => by dsimp only [ps']; split <;> [omega; exact inv.psBound r ch p]
            rsBound := inv.rsBound
            prodPC := fun r ch p => by
              by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
              · obtain ⟨rfl, rfl, rfl⟩ := heq
                simp [ps', Function.update_self, ringLaunch_prog_prod, prodProg, Next.cursor, prodCursorAt]
              · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                  obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
                simp [ps', heq, Function.update_of_ne hne, inv.prodPC r ch p]
            ringPC := fun r pid => by
              simp [Function.update_of_ne (prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid).symm, inv.ringPC r pid]
            ringNoWait0 := inv.ringNoWait0
            prodState := fun r ch => by
              rw [hocc_eq]
              by_cases hrc : r = r₀ ∧ ch = ch₀
              · obtain ⟨rfl, rfl⟩ := hrc
                have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
                    Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
                  congr 1; funext p; dsimp only [ps']
                  by_cases hp : p = p₀
                  · subst hp; simp [hps0]
                  · simp [hp]
                dsimp only
                rw [hfilt, hcell_other _ (by simp [cntAddr]), hcell_other _ (by simp [flagAddr])]
                rcases inv.prodState r ch with
                  ⟨hdone, hvals, hmc, hmf, hrel, hnf⟩ | ⟨hdone, _⟩
                · refine Or.inl ⟨hdone, fun p => ?_, hmc, hmf, ?_, fun p => forall_ne_append (hnf p) (by intro h; (try dsimp only [occ] at h); cases h)⟩
                  · dsimp only [ps']; split
                    · exact Or.inr (Or.inl rfl)
                    · exact hvals p
                  · intro k y hky
                    rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
                    · exact hrel k y h1
                    · exact extendsRelease_seg_of_not_mem _ _ _ _ (cntAddr_not_in_prodWriteSet G r r ch ch p₀)
                · have hall := forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p)
                    (by simpa using hdone) p₀
                  omega
              · exact prodState_other_unchanged inv
                  (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := (by tauto); simp [hnot])
                  (hcell_other _ (by simp [cntAddr])) (hcell_other _ (by simp [flagAddr]))
                  (extendsRelease_seg_of_not_mem _ _ _ _ (cntAddr_not_in_prodWriteSet G r₀ r ch₀ ch p₀))
                  (fun _ h => by (try dsimp only [occ] at h); cases h)
            prodMilestones := fun r ch p => by
              rw [hocc_eq]
              have hm := inv.prodMilestones r ch p
              by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
              · obtain ⟨rfl, rfl, rfl⟩ := heq
                simp only [ps', and_self, ↓reduceIte]
                have hne_rst : occ ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch) := fun h => by
                  have hws := (Occurrence.segment.inj h).2.2
                  have : G.cntAddr r ch ∈ prodWriteSet G r ch p := by rw [hws]; simp [prodResetSet]
                  exact cntAddr_not_in_prodWriteSet G r r ch ch p this
                exact ⟨fun _ => ⟨c.history.length, getElem?_append_new _ _⟩,
                  fun _ h => by omega,
                  fun hne => uniq_append_fresh (hm.2.1 hne hps0),
                  fun h => by omega,
                  fun _ => forall_ne_append (hm.2.2.2.2.1 (by omega)) (by intro h; (try dsimp only [occ] at h); cases h),
                  fun _ => forall_ne_append (hm.2.2.2.2.2.1 (by omega)) (Ne.symm hne_rst),
                  uniq_append_ne hm.2.2.2.2.2.2 (Ne.symm hne_rst)⟩
              · have hne_ag : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                  obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
                simp only [ps', heq, ↓reduceIte]
                exact prodMilestones_unchanged inv
                  (fun _ h => hne_ag (Occurrence.segment.inj h).1.symm)
                  (by intro h; (try dsimp only [occ] at h); cases h)
                  (fun h => hne_ag (Occurrence.segment.inj h).1.symm)
            ringState := fun r ch rid => by
              rw [hocc_eq]
              exact ringState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl)
                (hcell_other _ (by simp [rsCntAddr])) (hcell_other _ (by simp [symmSigAddr]))
                (fun _ h => by (try dsimp only [occ] at h); cases h)
            ringMilestones := fun r pid ch rid => by
              rw [hocc_eq]
              exact ringMilestones_unchanged inv
                (fun _ h => prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid (Occurrence.segment.inj h).1)
                (by intro h; (try dsimp only [occ] at h); cases h)
            histClass := fun i x hix => by
              rw [hocc_eq] at hix ⊢
              rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨_, rfl⟩
              · exact (inv.histClass i x h1).append
              · exact Or.inl ⟨r₀, ch₀, p₀, rfl⟩
            gemmVal := fun r seg t slot ch cl h1 => by
              rw [hmem']; dsimp only
              by_cases heq : r = r₀ ∧ ch = ch₀ ∧ G.prodOwnerCta seg t slot cl = p₀
              · obtain ⟨rfl, rfl, hown⟩ := heq
                have hd : decodeGemm G r ch p₀ (G.gemmAddr r seg t slot ch cl) = some (seg, t, slot, cl) := decodeGemm_eq_some_iff.mpr ⟨rfl, hown⟩
                simp [cell', hd]
              · have hnone : decodeGemm G r₀ ch₀ p₀ (G.gemmAddr r seg t slot ch cl) = none := by
                  cases hd : decodeGemm G r₀ ch₀ p₀ (G.gemmAddr r seg t slot ch cl) with
                  | none => rfl
                  | some u =>
                    rcases u with ⟨s', t', sl', cl'⟩
                    obtain ⟨haddr, hown⟩ := decodeGemm_eq_some_iff.mp hd
                    obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ := G.gemmAddr_inj haddr
                    exact (heq ⟨rfl, rfl, hown⟩).elim
                simp only [cell', hnone, Option.elim_none]
                have h1' : 1 ≤ ps r ch (G.prodOwnerCta seg t slot cl) := by
                  dsimp only [ps'] at h1; simp [heq] at h1; exact h1
                exact inv.gemmVal r seg t slot ch cl h1'
            symmVal := fun r pid ch rid hlt t cl hown hge => by
              rw [hcell_other _ (by simp [symmBufAddr])]
              exact inv.symmVal r pid ch rid hlt t cl hown hge
            outVal := fun r pid ch t cl hown hge => by
              rw [hcell_other _ (by simp [outAddr])]
              exact inv.outVal r pid ch t cl hown hge
            frame := fun p hnd4 => by
              rw [hmem']; dsimp only [cell']
              have hnone : decodeGemm G r₀ ch₀ p₀ p = none := by
                cases hd : decodeGemm G r₀ ch₀ p₀ p with
                | none => rfl
                | some u =>
                  rcases u with ⟨seg, t, slot, cl⟩
                  exact (hnd4 (Or.inl ⟨r₀, seg, t, slot, ch₀, cl, (decodeGemm_eq_some_iff.mp hd).1⟩)).elim
              simp only [hnone, Option.elim_none]
              exact inv.frame p hnd4 }⟩
        · -- Producer P-Seg 2: prodSetFlag (2 → 3, idle)
          have hseg' : seg = idleSeg (prodCta G r₀ ch₀ p₀) := by
            rw [hseg_eq, ringLaunch_prog_prod]; rfl
          subst hseg'
          have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
          subst hmem'
          rw [idleSeg_reads, idleSeg_writes]; apply ringInv_idle_prod (r₀ := r₀) (ch₀ := ch₀) (p₀ := p₀) inv (Or.inl ⟨hps2, rfl⟩)
            (by simp [Function.update_self, ringLaunch_prog_prod, prodProg, Next.cursor, prodCursorAt])
            (fun a hne => by simp [Function.update_of_ne hne])
        · -- Producer P-Seg 4: prodResetCnt (4 → 7, writes cntAddr r₀ ch₀ := 0)
          have hseg' : seg = prodResetSeg G r₀ ch₀ p₀ := by
            rw [hseg_eq, ringLaunch_prog_prod]; rfl
          subst hseg'
          have hmem' : mem' = { c.mem with cell := fun a =>
              if (a == G.cntAddr r₀ ch₀) = true then .of .nat 0 else c.mem.cell a } := by
            simp only [prodResetSeg, mkGlobalSeg, Option.some.injEq] at hrun; exact hrun.symm
          have hcell_ne : ∀ a, a ≠ G.cntAddr r₀ ch₀ → mem'.cell a = c.mem.cell a := by
            intro a hne; rw [hmem']; simp [hne]
          have hcell_self : mem'.cell (G.cntAddr r₀ ch₀) = .of .nat 0 := by rw [hmem']; simp
          let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 7 else ps r ch p
          let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ (prodResetSet G r₀ ch₀)
          have hocc_eq : Occurrence.segment (prodAgent G r₀ ch₀ p₀)
              ((prodResetSeg G r₀ ch₀ p₀).reads c.mem)
              ((prodResetSeg G r₀ ch₀ p₀).writes c.mem) = occ := rfl
          -- Extract that p₀ = pLast in inv.prodState r₀ ch₀
          have hst0 := inv.prodState r₀ ch₀
          rcases hst0 with ⟨_, hvals, _⟩ | ⟨hdone0, pLast0, hpl0, hoth0, _, hmf0, ⟨iLast0, hiL0, hrelL0, hallL0⟩, _, hflYes0, _⟩
          · have := hvals p₀; omega
          have hp0_eq : p₀ = pLast0 := by
            by_contra hne
            have := hoth0 p₀ hne; omega
          subst hp0_eq
          refine ⟨ps', rs, {
            noPending := inv.noPending
            otherNone := fun a' hnone => by
              have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                subst h; rw [ringWho?_prod] at hnone; cases hnone
              simp [Function.update_of_ne hne, inv.otherNone a' hnone]
            psBound := fun r ch p => by dsimp only [ps']; split <;> [omega; exact inv.psBound r ch p]
            rsBound := inv.rsBound
            prodPC := fun r ch p => by
              by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
              · obtain ⟨rfl, rfl, rfl⟩ := heq
                simp [ps', Function.update_self, ringLaunch_prog_prod, prodProg, Next.cursor, prodCursorAt]
              · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                  obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
                simp [ps', heq, Function.update_of_ne hne, inv.prodPC r ch p]
            ringPC := fun r pid => by
              simp [Function.update_of_ne (prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid).symm, inv.ringPC r pid]
            ringNoWait0 := inv.ringNoWait0
            prodState := fun r ch => by
              rw [hocc_eq]
              by_cases hrc : r = r₀ ∧ ch = ch₀
              · obtain ⟨rfl, rfl⟩ := hrc
                have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
                    Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
                  congr 1; funext p; dsimp only [ps']
                  by_cases hp : p = p₀
                  · subst hp; simp [hps4]
                  · simp [hp]
                dsimp only
                rw [hfilt, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)]
                have hiL_lt : iLast0 < c.history.length := (List.getElem?_eq_some_iff.mp hiL0).1
                obtain ⟨iFlag, hiF, huniq⟩ := hflYes0 (Or.inl hps4)
                have hiF_lt : iFlag < c.history.length := (List.getElem?_eq_some_iff.mp hiF).1
                refine Or.inr ⟨hdone0, p₀, by simp [ps'], fun p hne => by simp [ps', hne]; exact hoth0 p hne,
                  by simp [ps'], by simp [ps', hps4] at hmf0 ⊢; exact hmf0,
                  ⟨iLast0, by rw [getElem?_append_old hiL_lt]; exact hiL0, fun k y hkle hky => by
                      rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL0 k y hkle hky,
                   fun p' => let ⟨j, hjle, hj⟩ := hallL0 p'; ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩,
                  fun hne7 => by simp [ps'] at hne7,
                  fun _ => ⟨iFlag, by rw [getElem?_append_old hiF_lt]; exact hiF, fun p' k hk => by
                    rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨_, h2⟩
                    · exact huniq p' k h1
                    · (try dsimp only [occ] at h2); cases h2⟩,
                  fun hn47 => by simp [ps'] at hn47⟩
              · have hne_cnt : G.cntAddr r ch ≠ G.cntAddr r₀ ch₀ := fun h => by
                  obtain ⟨rfl, rfl⟩ := G.cntAddr_inj h; exact hrc ⟨rfl, rfl⟩
                exact prodState_other_unchanged inv
                  (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := (by tauto); simp [hnot])
                  (hcell_ne _ hne_cnt)
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this))
                  (extendsRelease_seg_of_not_mem _ _ _ _ (by simp [prodResetSet, hne_cnt]))
                  (fun _ h => by (try dsimp only [occ] at h); cases h)
            prodMilestones := fun r ch p => by
              rw [hocc_eq]
              have hm := inv.prodMilestones r ch p
              by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
              · obtain ⟨rfl, rfl, rfl⟩ := heq
                simp only [ps', and_self, ↓reduceIte]
                have hne_st : occ ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p) := fun h => by
                  have hws := (Occurrence.segment.inj h).2.2
                  have : G.cntAddr r ch ∈ prodWriteSet G r ch p := by rw [← hws]; simp [prodResetSet]
                  exact cntAddr_not_in_prodWriteSet G r r ch ch p this
                exact ⟨fun _ => exists_append_old (hm.1 (by omega)),
                  fun _ h => by omega,
                  fun hne => uniq_append_ne (hm.2.2.1 hne) (Ne.symm hne_st),
                  fun _ => exists_append_old (hm.2.2.2.1 (by omega)),
                  fun h => by omega,
                  fun h => (h rfl).elim,
                  uniq_append_fresh (hm.2.2.2.2.2.1 (by omega))⟩
              · have hne_ag : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                  obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
                simp only [ps', heq, ↓reduceIte]
                exact prodMilestones_unchanged inv
                  (fun _ h => hne_ag (Occurrence.segment.inj h).1.symm)
                  (by intro h; (try dsimp only [occ] at h); cases h)
                  (fun h => hne_ag (Occurrence.segment.inj h).1.symm)
            ringState := fun r ch rid => by
              rw [hocc_eq]
              exact ringState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl)
                (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this))
                (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmSigAddr, cntAddr] at this))
                (fun _ h => by (try dsimp only [occ] at h); cases h)
            ringMilestones := fun r pid ch rid => by
              rw [hocc_eq]
              exact ringMilestones_unchanged inv
                (fun _ h => prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid (Occurrence.segment.inj h).1)
                (by intro h; (try dsimp only [occ] at h); cases h)
            histClass := fun i x hix => by
              rw [hocc_eq] at hix ⊢
              rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
              · exact (inv.histClass i x h1).append
              · have hiL_lt : iLast0 < c.history.length := (List.getElem?_eq_some_iff.mp hiL0).1
                refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iLast0, hiL_lt,
                  by rw [getElem?_append_old hiL_lt]; exact hiL0, ?_, fun p' => ?_⟩)))
                · intro k y hkle hky
                  rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky
                  exact hrelL0 k y hkle hky
                · obtain ⟨j, hjle, hj⟩ := hallL0 p'
                  exact ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩
            gemmVal := fun r seg t slot ch cl h1 => by
              rw [hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, cntAddr] at this)]
              apply inv.gemmVal r seg t slot ch cl
              dsimp only [ps'] at h1
              split at h1
              · rename_i heq; obtain ⟨rfl, rfl, hown⟩ := heq; rw [hown]; omega
              · exact h1
            symmVal := fun r pid ch rid hlt t cl hown hge => by
              rw [hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, cntAddr] at this)]
              exact inv.symmVal r pid ch rid hlt t cl hown hge
            outVal := fun r pid ch t cl hown hge => by
              rw [hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, cntAddr] at this)]
              exact inv.outVal r pid ch t cl hown hge
            frame := fun p hnd4 => by
              rw [hcell_ne _ (fun h => hnd4 (Or.inr (Or.inl ⟨r₀, ch₀, h⟩)))]
              exact inv.frame p hnd4 }⟩
        · -- Producer P-Seg 5: prodDone (5 → 6, idle)
          have hseg' : seg = idleSeg (prodCta G r₀ ch₀ p₀) := by
            rw [hseg_eq, ringLaunch_prog_prod]; rfl
          subst hseg'
          have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
          subst hmem'
          rw [idleSeg_reads, idleSeg_writes]; apply ringInv_idle_prod (r₀ := r₀) (ch₀ := ch₀) (p₀ := p₀) inv (Or.inr ⟨hps5, rfl⟩)
            (by simp [Function.update_self, ringLaunch_prog_prod, prodProg, Next.cursor, prodCursorAt])
            (fun a hne => by simp [Function.update_of_ne hne])
      | ring r₀ pid₀ =>
        -- Ring CTA segment step
        dsimp only [RingWho.agent] at *
        have hpc := inv.ringPC r₀ pid₀
        rw [atPC] at hpc
        have hcases := ringCursorAt_ready_cases (inv.rsBound r₀ pid₀) (inv.ringNoWait0 r₀ pid₀) hpc.symm
        rcases hcases with
          ⟨ch₀, hrs0, rfl⟩ |
          ⟨ch₀, rid₀, ⟨hpos0, hrs0, rfl⟩ | ⟨hrs0, rfl⟩ | ⟨hrs0, rfl⟩ | ⟨hrs0, rfl⟩⟩ |
          ⟨hrs0, rfl⟩
        · -- R-Seg WaitFlag (idle): ch*stride + 0 → +1
          have hseg' : seg = idleSeg (ringCta G r₀ pid₀) := by rw [hseg_eq, ringLaunch_prog_ring]; rfl
          subst hseg'
          have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
          subst hmem'
          have h1lt : 1 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          have hbd' : rs r₀ pid₀ + 1 ≤ G.nChunks * chunkStride G + 1 := by
            have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
            rw [Nat.add_mul, Nat.one_mul] at hle; omega
          rw [idleSeg_reads, idleSeg_writes]; apply ringInv_idle_ring (r₀ := r₀) (pid₀ := pid₀) inv hbd'
            (fun ch => by
              have hne : ch₀.val * chunkStride G + 1 ≠ ch.val * chunkStride G + 2 ∧
                         ch₀.val * chunkStride G + 1 ≠ ch.val * chunkStride G + 3 := by
                have hdiv : (ch₀.val * chunkStride G + 1) % chunkStride G = 1 := mul_add_mod_eq h1lt
                constructor <;> intro heq
                · have := congrArg (· % chunkStride G) heq; simp only at this
                  rw [hdiv, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
                · have := congrArg (· % chunkStride G) heq; simp only at this
                  rw [hdiv, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 1 ≠ ringRmwThresh G ch rid := by
                intro heq
                have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                have h1 : ringRmwThresh G ch rid % chunkStride G = 2 + rid.val * 8 + 4 := by
                  unfold ringRmwThresh; rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega]
                  exact mul_add_mod_eq hlt
                rw [mul_add_mod_eq h1lt, h1] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 1 ≠ ringRmwThresh G ch rid + 4 := by
                intro heq
                by_cases hlast : rid.val + 1 = G.numRanks
                · have h1 : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
                    unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                  rw [h1] at heq
                  have := congrArg (· % chunkStride G) heq; simp only at this
                  rw [mul_add_mod_eq h1lt, Nat.mul_mod_left] at this; omega
                · have hlt : 2 + (rid.val + 1) * 8 < chunkStride G := by
                    unfold chunkStride; have := rid.isLt; omega
                  have h1 : (ringRmwThresh G ch rid + 4) % chunkStride G = 2 + (rid.val + 1) * 8 := by
                    unfold ringRmwThresh; rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = ch.val * chunkStride G + (2 + (rid.val + 1) * 8) by omega]
                    exact mul_add_mod_eq hlt
                  have := congrArg (· % chunkStride G) heq; simp only at this
                  rw [mul_add_mod_eq h1lt, h1] at this; omega
              omega)
            (fun ch => by
              have hne : ch₀.val * chunkStride G + 1 ≠ ch.val * chunkStride G + 2 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                rw [mul_add_mod_eq h1lt, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
              omega)
            (fun ch rid _ => by
              have hne : ch₀.val * chunkStride G + 1 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = ch.val * chunkStride G + (2 + rid.val * 8 + 2) by omega,
                    mul_add_mod_eq h1lt, mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 1 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                    mul_add_mod_eq h1lt, mul_add_mod_eq hlt] at this; omega
              omega)
            (by rw [hrs0, ringCursorAt_waitFlagW]; simp [Function.update_self, ringLaunch_prog_ring, ringProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
        · -- R-Seg WaitSig (idle): +0 → +1 (rid₀ > 0)
          have hseg' : seg = idleSeg (ringCta G r₀ pid₀) := by rw [hseg_eq, ringLaunch_prog_ring]; rfl
          subst hseg'
          have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
          subst hmem'
          have hrem_lt : 2 + rid₀.val * 8 + 1 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
          have hmod_new : (ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1) % chunkStride G = 2 + rid₀.val * 8 + 1 := by
            rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 1) by omega]
            exact mul_add_mod_eq hrem_lt
          have hbd' : rs r₀ pid₀ + 1 ≤ G.nChunks * chunkStride G + 1 := by
            have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
            rw [Nat.add_mul, Nat.one_mul] at hle; omega
          rw [idleSeg_reads, idleSeg_writes]; apply ringInv_idle_ring (r₀ := r₀) (pid₀ := pid₀) inv hbd'
            (fun ch => by
              constructor <;> intro heq <;>
                (have h1 := congrArg (· % chunkStride G) heq; simp only at h1
                 rw [show rs r₀ pid₀ + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1 by omega,
                     hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at h1; omega))
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1 ≠ ringRmwThresh G ch rid := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                unfold ringRmwThresh at this
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1 ≠ ringRmwThresh G ch rid + 4 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                by_cases hlast : rid.val + 1 = G.numRanks
                · have h1 : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
                    unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                  rw [h1, hmod_new, Nat.mul_mod_left] at this; omega
                · have hlt : 2 + (rid.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                  unfold ringRmwThresh at this
                  rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = ch.val * chunkStride G + (2 + (rid.val + 1) * 8) by omega,
                      mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1 ≠ ch.val * chunkStride G + 2 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
              omega)
            (fun ch rid _ => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = ch.val * chunkStride G + (2 + rid.val * 8 + 2) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (by rw [show rs r₀ pid₀ + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 1 by omega,
                    ringCursorAt_round G r₀ pid₀ ch₀ rid₀ 1 (by omega)]
                simp [Function.update_self, ringLaunch_prog_ring, ringProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
        · -- R-Seg Compute: +2 → +3 (writes symmBufAddr or outAddr!)
          have hseg' : seg = ringComputeSeg G r₀ pid₀ ch₀ rid₀ := by
            rw [hseg_eq, ringLaunch_prog_ring]; rfl
          subst hseg'
          set seg₀ := G.ringSegment r₀ rid₀
          let isLast0 := rid₀.val + 1 == G.numRanks
          let cell' : Addr → MemCell := fun a =>
            Option.elim (if isLast0 then decodeOut G r₀ ch₀ pid₀ a
                         else decodeSymmBuf G (G.ringPeer r₀) seg₀ ch₀ pid₀ a) (c.mem.cell a)
              (fun u =>
                let localSum : ℝ := ∑ slot : Fin G.topk, fp16Real (c.mem.cell (G.gemmAddr r₀ seg₀ u.1 slot ch₀ u.2))
                let total : ℝ := if rid₀.val = 0 then localSum
                                 else fp16Real (c.mem.cell (G.symmBufAddr r₀ seg₀ u.1 ch₀ u.2)) + localSum
                .of .fp16 (some total))
          have hmem' : mem' = { c.mem with cell := cell' } := by
            simp only [ringComputeSeg, mkGlobalSeg, Option.some.injEq] at hrun
            rw [← hrun]; congr 1; funext a; dsimp only [cell', isLast0, seg₀]
            by_cases hl : (rid₀.val + 1 == G.numRanks) = true
            · simp only [hl, ↓reduceIte]; cases decodeOut G r₀ ch₀ pid₀ a <;> simp
            · simp only [hl, Bool.false_eq_true, ↓reduceIte]
              cases decodeSymmBuf G (G.ringPeer r₀) (G.ringSegment r₀ rid₀) ch₀ pid₀ a <;> simp
          have hcell_other_reg : ∀ a, a.region ≠ ("moe_out" : RegionName) → a.region ≠ ("symm_reduced_topk" : RegionName) →
              mem'.cell a = c.mem.cell a := by
            intro a hr1 hr2; rw [hmem']; dsimp only [cell']
            have hn1 : decodeOut G r₀ ch₀ pid₀ a = none := by unfold decodeOut; simp [hr1]
            have hn2 : decodeSymmBuf G (G.ringPeer r₀) seg₀ ch₀ pid₀ a = none := by unfold decodeSymmBuf; simp [hr2]
            split <;> simp [hn1, hn2]
          -- Compute exact written value at any owned (t, cl)
          have hprod_all := all_prod_done_of_ring_passed_flag inv (r := r₀) (pid := pid₀) (ch := ch₀) (by omega)
          have hlocal_eq : ∀ t cl, (∑ slot : Fin G.topk, fp16Real (c.mem.cell (G.gemmAddr r₀ seg₀ t slot ch₀ cl))) =
              ∑ slot : Fin G.topk, vals r₀ seg₀ t slot ch₀ cl := by
            intro t cl
            refine Finset.sum_congr rfl fun slot _ => ?_
            have h1 : 1 ≤ ps r₀ ch₀ (G.prodOwnerCta seg₀ t slot cl) := by
              have := hprod_all (G.prodOwnerCta seg₀ t slot cl); omega
            rw [inv.gemmVal r₀ seg₀ t slot ch₀ cl h1, fp16Real_of]
          have htotal_eq : ∀ t cl, G.ringOwnerCta t cl = pid₀ →
              (let localSum : ℝ := ∑ slot : Fin G.topk, fp16Real (c.mem.cell (G.gemmAddr r₀ seg₀ t slot ch₀ cl))
               if rid₀.val = 0 then localSum
               else fp16Real (c.mem.cell (G.symmBufAddr r₀ seg₀ t ch₀ cl)) + localSum) =
              G.ringPartialSum (fun q => ∑ slot : Fin G.topk, vals q seg₀ t slot ch₀ cl) seg₀ rid₀.val := by
            intro t cl hown
            dsimp only
            rw [hlocal_eq t cl]
            by_cases hz : rid₀.val = 0
            · simp only [hz, ↓reduceIte]
              rw [G.ringPartialSum_zero]
              have hr0 : G.ringRankAt seg₀ ⟨0, G.numRanks_pos⟩ = r₀ := by
                have hrid0 : rid₀ = ⟨0, G.numRanks_pos⟩ := Fin.ext hz
                rw [← hrid0]; exact G.ringRankAt_ringSegment r₀ rid₀
              rw [hr0]
            · simp only [hz, ↓reduceIte]
              have hpos : 0 < rid₀.val := by omega
              have hprev_all := all_prev_done_of_ring_passed_sig inv hpos (r := r₀) (pid := pid₀) (ch := ch₀) (rid := rid₀) (by omega)
              set ridPrev : Fin G.numRanks := ⟨rid₀.val - 1, by have := rid₀.isLt; omega⟩
              have hprev_rs : ch₀.val * chunkStride G + 2 + ridPrev.val * 8 + 3 ≤ rs (G.ringPrev r₀) pid₀ := by
                have := hprev_all pid₀; unfold ringRmwThresh at this; omega
              have hsym := inv.symmVal (G.ringPrev r₀) pid₀ ch₀ ridPrev (by show rid₀.val - 1 + 1 < G.numRanks; have := rid₀.isLt; omega) t cl hown hprev_rs
              rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r₀ rid₀ hpos] at hsym
              rw [hsym, fp16Real_of]
              have hsucc := G.ringPartialSum_succ (fun q => ∑ slot : Fin G.topk, vals q seg₀ t slot ch₀ cl) seg₀ (k := rid₀.val - 1) (by have := rid₀.isLt; omega)
              have hr_at : G.ringRankAt seg₀ ⟨rid₀.val - 1 + 1, by have := rid₀.isLt; omega⟩ = r₀ := by
                have hreq : (⟨rid₀.val - 1 + 1, by have := rid₀.isLt; omega⟩ : Fin G.numRanks) = rid₀ := Fin.ext (by dsimp; omega)
                rw [hreq]; exact G.ringRankAt_ringSegment r₀ rid₀
              rw [hr_at] at hsucc
              have hrid_eq : rid₀.val - 1 + 1 = rid₀.val := by omega
              rw [← hrid_eq, hsucc]
          let rs' := fun r pid => if r = r₀ ∧ pid = pid₀ then rs r₀ pid₀ + 1 else rs r pid
          let occ := Occurrence.segment (ringAgent G r₀ pid₀) (ringReadSet G r₀ pid₀ ch₀ rid₀)
            (ringWriteSet G r₀ pid₀ ch₀ rid₀)
          have hocc_eq : Occurrence.segment (ringAgent G r₀ pid₀)
              ((ringComputeSeg G r₀ pid₀ ch₀ rid₀).reads c.mem)
              ((ringComputeSeg G r₀ pid₀ ch₀ rid₀).writes c.mem) = occ := rfl
          have hrem_lt : 2 + rid₀.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
          have hmod_new : (ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3) % chunkStride G = 2 + rid₀.val * 8 + 3 := by
            rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 3) by omega]
            exact mul_add_mod_eq hrem_lt
          have hbd' : rs r₀ pid₀ + 1 ≤ G.nChunks * chunkStride G + 1 := by
            have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
            rw [Nat.add_mul, Nat.one_mul] at hle; omega
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a' hnone => by
              have hne : a' ≠ ringAgent G r₀ pid₀ := fun h => by
                subst h; rw [ringWho?_ring] at hnone; cases hnone
              simp [Function.update_of_ne hne, inv.otherNone a' hnone]
            psBound := inv.psBound
            rsBound := fun r pid => by dsimp only [rs']; split <;> [exact hbd'; exact inv.rsBound r pid]
            prodPC := fun r ch p => by
              simp [Function.update_of_ne (prodAgent_ne_ringAgent r ch p r₀ pid₀), inv.prodPC r ch p]
            ringPC := fun r pid => by
              by_cases heq : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := heq
                simp only [rs', and_self, ↓reduceIte, Function.update_self, ringLaunch_prog_ring, ringProg, Next.cursor]
                rw [show rs r pid + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 by omega,
                    ringCursorAt_round G r pid ch₀ rid₀ 3 (by omega)]
              · have hne : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
                  obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
                simp [rs', heq, Function.update_of_ne hne, inv.ringPC r pid]
            ringNoWait0 := fun r pid ch => by
              dsimp only [rs']; split
              · constructor <;> intro heq <;>
                  (have h1 := congrArg (· % chunkStride G) heq; simp only at h1
                   rw [show rs r₀ pid₀ + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 by omega,
                       hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at h1; omega)
              · exact inv.ringNoWait0 r pid ch
            prodState := fun r ch => by
              rw [hocc_eq]
              exact prodState_other_unchanged inv (fun _ => rfl)
                (hcell_other_reg _ (by simp [cntAddr]) (by simp [cntAddr]))
                (hcell_other_reg _ (by simp [flagAddr]) (by simp [flagAddr]))
                (extendsRelease_seg_of_not_mem _ _ _ _ (cntAddr_not_in_ringWriteSet G r₀ r pid₀ ch₀ ch rid₀))
                (fun _ h => by (try dsimp only [occ] at h); cases h)
            prodMilestones := fun r ch p => by
              rw [hocc_eq]
              exact prodMilestones_unchanged inv
                (fun _ h => prodAgent_ne_ringAgent r ch p r₀ pid₀ (Occurrence.segment.inj h).1.symm)
                (by intro h; (try dsimp only [occ] at h); cases h)
                (fun h => prodAgent_ne_ringAgent r ch p r₀ pid₀ (Occurrence.segment.inj h).1.symm)
            ringState := fun r ch rid => by
              rw [hocc_eq]
              apply ringState_unchanged inv (rs' := rs') _ _
                (hcell_other_reg _ (by simp [rsCntAddr]) (by simp [rsCntAddr]))
                (hcell_other_reg _ (by simp [symmSigAddr]) (by simp [symmSigAddr]))
                (fun _ h => by (try dsimp only [occ] at h); cases h)
              · intro pid; dsimp only [rs']; split
                · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                  have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 ≠ ringRmwThresh G ch rid := by
                    intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                    have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                    unfold ringRmwThresh at this
                    rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                        mul_add_mod_eq hlt] at this; omega
                  omega
                · exact Iff.rfl
              · intro pid; dsimp only [rs']; split
                · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                  have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 ≠ ringRmwThresh G ch rid + 4 := by
                    intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                    by_cases hlast : rid.val + 1 = G.numRanks
                    · have h1 : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
                        unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                      rw [h1, hmod_new, Nat.mul_mod_left] at this; omega
                    · have hlt : 2 + (rid.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                      unfold ringRmwThresh at this
                      rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = ch.val * chunkStride G + (2 + (rid.val + 1) * 8) by omega,
                          mul_add_mod_eq hlt] at this; omega
                  omega
                · exact Iff.rfl
            ringMilestones := fun r pid ch rid => by
              rw [hocc_eq]
              have hm := inv.ringMilestones r pid ch rid
              by_cases heq : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := heq
                simp only [rs', and_self, ↓reduceIte]
                by_cases hcr : ch = ch₀ ∧ rid = rid₀
                · obtain ⟨rfl, rfl⟩ := hcr
                  exact ⟨fun _ => exists_append_old (hm.1 (by omega)),
                    fun hpos _ => exists_append_old (hm.2.1 hpos (by omega)),
                    fun _ => ⟨c.history.length, getElem?_append_new _ _⟩,
                    fun _ h => by omega,
                    fun hne => uniq_append_fresh (hm.2.2.2.1 hne (by omega)),
                    fun h => by unfold ringRmwThresh at h; omega,
                    fun _ => forall_ne_append (hm.2.2.2.2.2.2 (by unfold ringRmwThresh; omega)) (by intro h; (try dsimp only [occ] at h); cases h)⟩
                · have hne_occ : (ringWriteSet G r pid ch rid).Nonempty →
                      occ ≠ Occurrence.segment (ringAgent G r pid) (ringReadSet G r pid ch rid) (ringWriteSet G r pid ch rid) := by
                    intro ⟨a, ha⟩ h
                    have hws := (Occurrence.segment.inj h).2.2
                    have ha0 : a ∈ ringWriteSet G r pid ch₀ rid₀ := by rw [hws]; exact ha
                    change (if (rid.val + 1 == G.numRanks) then (decodeOut G r ch pid a).isSome
                            else (decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid a).isSome) = true at ha
                    change (if (rid₀.val + 1 == G.numRanks) then (decodeOut G r ch₀ pid a).isSome
                            else (decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid₀) ch₀ pid a).isSome) = true at ha0
                    by_cases hl1 : (rid.val + 1 == G.numRanks) = true <;> by_cases hl0 : (rid₀.val + 1 == G.numRanks) = true
                    · simp only [hl1, ↓reduceIte] at ha; simp only [hl0, ↓reduceIte] at ha0
                      cases h1 : decodeOut G r ch pid a with
                      | none => simp [h1] at ha
                      | some u1 => cases h0 : decodeOut G r ch₀ pid a with
                        | none => simp [h0] at ha0
                        | some u0 =>
                          have heqa := (decodeOut_eq_some_iff.mp h1).1.symm.trans (decodeOut_eq_some_iff.mp h0).1
                          have hcheq := (G.outAddr_inj heqa).2.2.1
                          have hrideq : rid = rid₀ := Fin.ext (by simp [beq_iff_eq] at hl1 hl0; omega)
                          exact hcr ⟨hcheq, hrideq⟩
                    · simp only [hl1, ↓reduceIte] at ha; simp only [hl0, Bool.false_eq_true, ↓reduceIte] at ha0
                      cases h1 : decodeOut G r ch pid a with
                      | none => simp [h1] at ha
                      | some u1 => cases h0 : decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid₀) ch₀ pid a with
                        | none => simp [h0] at ha0
                        | some u0 =>
                          have heqa := (decodeOut_eq_some_iff.mp h1).1.symm.trans (decodeSymmBuf_eq_some_iff.mp h0).1
                          have hreg := congrArg Addr.region heqa; simp [outAddr, symmBufAddr] at hreg
                    · simp only [hl1, Bool.false_eq_true, ↓reduceIte] at ha; simp only [hl0, ↓reduceIte] at ha0
                      cases h1 : decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid a with
                      | none => simp [h1] at ha
                      | some u1 => cases h0 : decodeOut G r ch₀ pid a with
                        | none => simp [h0] at ha0
                        | some u0 =>
                          have heqa := (decodeSymmBuf_eq_some_iff.mp h1).1.symm.trans (decodeOut_eq_some_iff.mp h0).1
                          have hreg := congrArg Addr.region heqa; simp [symmBufAddr, outAddr] at hreg
                    · simp only [hl1, Bool.false_eq_true, ↓reduceIte] at ha; simp only [hl0, Bool.false_eq_true, ↓reduceIte] at ha0
                      cases h1 : decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid a with
                      | none => simp [h1] at ha
                      | some u1 => cases h0 : decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid₀) ch₀ pid a with
                        | none => simp [h0] at ha0
                        | some u0 =>
                          have heqa := (decodeSymmBuf_eq_some_iff.mp h1).1.symm.trans (decodeSymmBuf_eq_some_iff.mp h0).1
                          have ⟨_, hseg, _, hcheq, _⟩ := G.symmBufAddr_inj heqa
                          exact hcr ⟨hcheq, G.ringSegment_inj_right hseg⟩
                  have hne_cmp : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                    intro heq
                    have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                    have hq := congrArg (· / chunkStride G) heq; simp only at hq
                    rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 3) by omega,
                        show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                        mul_add_div_eq hrem_lt, mul_add_div_eq hlt] at hq
                    have hch : ch = ch₀ := Fin.ext hq.symm
                    subst hch
                    exact hcr ⟨rfl, Fin.ext (by omega)⟩
                  have hne_fl : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 ≠ ch.val * chunkStride G + 2 := by
                    intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                    rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
                  have hne_sig : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
                    intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                    have hlt : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                    rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = ch.val * chunkStride G + (2 + rid.val * 8 + 2) by omega,
                        mul_add_mod_eq hlt] at this; omega
                  have hne_th : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 ≠ ringRmwThresh G ch rid := by
                    intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                    have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                    unfold ringRmwThresh at this
                    rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                        mul_add_mod_eq hlt] at this; omega
                  have hbase := ringMilestones_unchanged inv hne_occ (by intro h; (try dsimp only [occ] at h); cases h)
                  exact ⟨fun h => hbase.1 (by omega),
                    fun hpos h => hbase.2.1 hpos (by omega),
                    fun h => hbase.2.2.1 (by omega),
                    fun hne h => hbase.2.2.2.1 hne (by omega),
                    hbase.2.2.2.2.1,
                    fun h => hbase.2.2.2.2.2.1 (by omega),
                    fun h => hbase.2.2.2.2.2.2 (by omega)⟩
              · have hne_ag : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
                  obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
                simp only [rs', heq, ↓reduceIte]
                exact ringMilestones_unchanged inv
                  (fun _ h => hne_ag (Occurrence.segment.inj h).1.symm) (by intro h; (try dsimp only [occ] at h); cases h)
            histClass := fun i x hix => by
              rw [hocc_eq] at hix ⊢
              rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
              · exact (inv.histClass i x h1).append
              · obtain ⟨iWF, hiWF⟩ := (inv.ringMilestones r₀ pid₀ ch₀ rid₀).1 (by omega)
                have hiWF_lt : iWF < c.history.length := (List.getElem?_eq_some_iff.mp hiWF).1
                refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, ch₀, rid₀, rfl,
                  ⟨iWF, hiWF_lt, by rw [getElem?_append_old hiWF_lt]; exact hiWF⟩, ?_⟩))))))
                intro hpos
                obtain ⟨iWS, hiWS⟩ := (inv.ringMilestones r₀ pid₀ ch₀ rid₀).2.1 hpos (by omega)
                have hiWS_lt : iWS < c.history.length := (List.getElem?_eq_some_iff.mp hiWS).1
                exact ⟨iWS, hiWS_lt, by rw [getElem?_append_old hiWS_lt]; exact hiWS⟩
            gemmVal := fun r seg t slot ch cl h1 => by
              rw [hcell_other_reg _ (by simp [gemmAddr]) (by simp [gemmAddr])]
              exact inv.gemmVal r seg t slot ch cl h1
            symmVal := fun r pid ch rid hlt t cl hown hge => by
              rw [hmem']; dsimp only
              by_cases heq : r = r₀ ∧ pid = pid₀ ∧ ch = ch₀ ∧ rid = rid₀
              · obtain ⟨rfl, rfl, rfl, rfl⟩ := heq
                have hnl : isLast0 = false := by simp [isLast0]; omega
                have hd : decodeSymmBuf G (G.ringPeer r) seg₀ ch pid (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl) = some (t, cl) :=
                  decodeSymmBuf_eq_some_iff.mpr ⟨rfl, hown⟩
                simp only [cell', hnl, Bool.false_eq_true, ↓reduceIte, hd, Option.elim_some]
                exact congrArg (fun x => MemCell.of .fp16 (some x)) (htotal_eq t cl hown)
              · have hnotw : (if isLast0 then decodeOut G r₀ ch₀ pid₀ (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl)
                              else decodeSymmBuf G (G.ringPeer r₀) seg₀ ch₀ pid₀ (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl)) = none := by
                  split
                  · unfold decodeOut; simp [symmBufAddr]
                  · cases hd : decodeSymmBuf G (G.ringPeer r₀) seg₀ ch₀ pid₀ (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl) with
                    | none => rfl
                    | some u =>
                      rcases u with ⟨t', cl'⟩
                      obtain ⟨haddr, hown'⟩ := decodeSymmBuf_eq_some_iff.mp hd
                      obtain ⟨hpeer, hseg, rfl, rfl, rfl⟩ := G.symmBufAddr_inj haddr
                      have hr : r = r₀ := G.ringPeer_inj hpeer
                      subst hr
                      have hrid : rid = rid₀ := G.ringSegment_inj_right hseg
                      subst hrid
                      exact (heq ⟨rfl, hown.symm.trans hown', rfl, rfl⟩).elim
                simp only [cell', hnotw, Option.elim_none]
                apply inv.symmVal r pid ch rid hlt t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                  have hne_cr : ch ≠ ch₀ ∨ rid ≠ rid₀ := by tauto
                  have hne_cmp : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                    intro heq2
                    have hlt2 : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                    have hq := congrArg (· / chunkStride G) heq2; simp only at hq
                    rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 3) by omega,
                        show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                        mul_add_div_eq hrem_lt, mul_add_div_eq hlt2] at hq
                    have hch : ch = ch₀ := Fin.ext hq.symm
                    subst hch
                    rcases hne_cr with h1 | h2
                    · exact h1 rfl
                    · exact h2 (Fin.ext (by omega))
                  omega
                · exact hge
            outVal := fun r pid ch t cl hown hge => by
              rw [hmem']; dsimp only
              by_cases heq : r = r₀ ∧ pid = pid₀ ∧ ch = ch₀ ∧ rid₀.val + 1 = G.numRanks
              · obtain ⟨rfl, rfl, rfl, hlast⟩ := heq
                have hl : isLast0 = true := by simp [isLast0, hlast]
                have hd : decodeOut G r ch pid (G.outAddr r t ch cl) = some (t, cl) := decodeOut_eq_some_iff.mpr ⟨rfl, hown⟩
                simp only [cell', hl, ↓reduceIte, hd, Option.elim_some]
                have hrid_eq : rid₀ = ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩ := Fin.ext (by show rid₀.val = G.numRanks - 1; omega)
                have hseg_eq' : seg₀ = r := by dsimp only [seg₀]; rw [hrid_eq]; exact G.ringSegment_last r
                have hrid_val : rid₀.val = G.numRanks - 1 := by omega
                refine congrArg (fun x => MemCell.of .fp16 (some x)) ((htotal_eq t cl hown).trans ?_)
                rw [hseg_eq', hrid_val]
              · have hnotw : (if isLast0 then decodeOut G r₀ ch₀ pid₀ (G.outAddr r t ch cl)
                              else decodeSymmBuf G (G.ringPeer r₀) seg₀ ch₀ pid₀ (G.outAddr r t ch cl)) = none := by
                  split
                  · rename_i hl
                    cases hd : decodeOut G r₀ ch₀ pid₀ (G.outAddr r t ch cl) with
                    | none => rfl
                    | some u =>
                      rcases u with ⟨t', cl'⟩
                      obtain ⟨haddr, hown'⟩ := decodeOut_eq_some_iff.mp hd
                      obtain ⟨rfl, rfl, rfl, rfl⟩ := G.outAddr_inj haddr
                      simp only [isLast0, beq_iff_eq] at hl
                      exact (heq ⟨rfl, hown.symm.trans hown', rfl, hl⟩).elim
                  · unfold decodeSymmBuf; simp [outAddr]
                simp only [cell', hnotw, Option.elim_none]
                apply inv.outVal r pid ch t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                  have hne_cmp : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 ≠ ch.val * chunkStride G + 2 + (G.numRanks - 1) * 8 + 3 := by
                    intro heq2
                    have hlt2 : 2 + (G.numRanks - 1) * 8 + 3 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
                    have hq := congrArg (· / chunkStride G) heq2; simp only at hq
                    rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 3 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 3) by omega,
                        show ch.val * chunkStride G + 2 + (G.numRanks - 1) * 8 + 3 = ch.val * chunkStride G + (2 + (G.numRanks - 1) * 8 + 3) by omega,
                        mul_add_div_eq hrem_lt, mul_add_div_eq hlt2] at hq
                    have hch : ch = ch₀ := Fin.ext hq.symm
                    subst hch
                    exact heq ⟨rfl, rfl, rfl, by have := G.hRanks; omega⟩
                  omega
                · exact hge
            frame := fun p hnd4 => by
              rw [hmem']; dsimp only
              have hnotw : (if isLast0 then decodeOut G r₀ ch₀ pid₀ p
                            else decodeSymmBuf G (G.ringPeer r₀) seg₀ ch₀ pid₀ p) = none := by
                split
                · cases hd : decodeOut G r₀ ch₀ pid₀ p with
                  | none => rfl
                  | some u => exact (hnd4 (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r₀, u.1, ch₀, u.2, (decodeOut_eq_some_iff.mp hd).1⟩)))))))).elim
                · cases hd : decodeSymmBuf G (G.ringPeer r₀) seg₀ ch₀ pid₀ p with
                  | none => rfl
                  | some u => exact (hnd4 (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨G.ringPeer r₀, seg₀, u.1, ch₀, u.2, (decodeSymmBuf_eq_some_iff.mp hd).1⟩)))))))).elim
              simp only [cell', hnotw, Option.elim_none]
              exact inv.frame p hnd4 }⟩
        · -- R-Seg Fence (idle): +4 → +5
          have hseg' : seg = idleSeg (ringCta G r₀ pid₀) := by rw [hseg_eq, ringLaunch_prog_ring]; rfl
          subst hseg'
          have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
          subst hmem'
          have hrem_lt : 2 + rid₀.val * 8 + 5 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
          have hmod_new : (ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5) % chunkStride G = 2 + rid₀.val * 8 + 5 := by
            rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 5) by omega]
            exact mul_add_mod_eq hrem_lt
          have hbd' : rs r₀ pid₀ + 1 ≤ G.nChunks * chunkStride G + 1 := by
            have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
            rw [Nat.add_mul, Nat.one_mul] at hle; omega
          rw [idleSeg_reads, idleSeg_writes]; apply ringInv_idle_ring (r₀ := r₀) (pid₀ := pid₀) inv hbd'
            (fun ch => by
              constructor <;> intro heq <;>
                (have h1 := congrArg (· % chunkStride G) heq; simp only at h1
                 rw [show rs r₀ pid₀ + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5 by omega,
                     hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at h1; omega))
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5 ≠ ringRmwThresh G ch rid := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                unfold ringRmwThresh at this
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5 ≠ ringRmwThresh G ch rid + 4 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                by_cases hlast : rid.val + 1 = G.numRanks
                · have h1 : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
                    unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                  rw [h1, hmod_new, Nat.mul_mod_left] at this; omega
                · have hlt : 2 + (rid.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                  unfold ringRmwThresh at this
                  rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = ch.val * chunkStride G + (2 + (rid.val + 1) * 8) by omega,
                      mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5 ≠ ch.val * chunkStride G + 2 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
              omega)
            (fun ch rid _ => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = ch.val * chunkStride G + (2 + rid.val * 8 + 2) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (by rw [show rs r₀ pid₀ + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 5 by omega,
                    ringCursorAt_round G r₀ pid₀ ch₀ rid₀ 5 (by omega)]
                simp [Function.update_self, ringLaunch_prog_ring, ringProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
        · -- R-Seg Signal (idle): +6 → +7
          have hseg' : seg = idleSeg (ringCta G r₀ pid₀) := by rw [hseg_eq, ringLaunch_prog_ring]; rfl
          subst hseg'
          have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
          subst hmem'
          have hrem_lt : 2 + rid₀.val * 8 + 7 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
          have hmod_new : (ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7) % chunkStride G = 2 + rid₀.val * 8 + 7 := by
            rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 7) by omega]
            exact mul_add_mod_eq hrem_lt
          have hbd' : rs r₀ pid₀ + 1 ≤ G.nChunks * chunkStride G + 1 := by
            have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
            rw [Nat.add_mul, Nat.one_mul] at hle; omega
          rw [idleSeg_reads, idleSeg_writes]; apply ringInv_idle_ring (r₀ := r₀) (pid₀ := pid₀) inv hbd'
            (fun ch => by
              constructor <;> intro heq <;>
                (have h1 := congrArg (· % chunkStride G) heq; simp only at h1
                 rw [show rs r₀ pid₀ + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7 by omega,
                     hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at h1; omega))
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7 ≠ ringRmwThresh G ch rid := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                unfold ringRmwThresh at this
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7 ≠ ringRmwThresh G ch rid + 4 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                by_cases hlast : rid.val + 1 = G.numRanks
                · have h1 : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
                    unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                  rw [h1, hmod_new, Nat.mul_mod_left] at this; omega
                · have hlt : 2 + (rid.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                  unfold ringRmwThresh at this
                  rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = ch.val * chunkStride G + (2 + (rid.val + 1) * 8) by omega,
                      mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7 ≠ ch.val * chunkStride G + 2 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
              omega)
            (fun ch rid _ => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = ch.val * chunkStride G + (2 + rid.val * 8 + 2) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (fun ch rid => by
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega)
            (by rw [show rs r₀ pid₀ + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 7 by omega,
                    ringCursorAt_round G r₀ pid₀ ch₀ rid₀ 7 (by omega)]
                simp [Function.update_self, ringLaunch_prog_ring, ringProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
        · -- R-Seg Done (idle): N*stride → N*stride + 1
          have hseg' : seg = idleSeg (ringCta G r₀ pid₀) := by rw [hseg_eq, ringLaunch_prog_ring]; rfl
          subst hseg'
          have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
          subst hmem'
          rw [idleSeg_reads, idleSeg_writes]; apply ringInv_idle_ring (r₀ := r₀) (pid₀ := pid₀) inv (by omega)
            (fun ch => by
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; rw [hrs0]
              have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
              omega)
            (fun ch rid => by
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; rw [hrs0]
              have hlt : ringRmwThresh G ch rid < (ch.val + 1) * chunkStride G := by
                rw [Nat.add_mul, Nat.one_mul]; unfold ringRmwThresh chunkStride; have := rid.isLt; omega
              rw [Nat.add_mul, Nat.one_mul] at hlt; omega)
            (fun ch rid => by
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; rw [hrs0]
              have hlt : ringRmwThresh G ch rid + 4 ≤ (ch.val + 1) * chunkStride G := by
                rw [Nat.add_mul, Nat.one_mul]; unfold ringRmwThresh chunkStride; have := rid.isLt; omega
              rw [Nat.add_mul, Nat.one_mul] at hlt; omega)
            (fun ch => by
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; rw [hrs0]
              have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
              omega)
            (fun ch rid _ => by
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; rw [hrs0]
              have hlt : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
              omega)
            (fun ch rid => by
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; rw [hrs0]
              have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
              omega)
            (by rw [hrs0, ringCursorAt_none]; simp [Function.update_self, ringLaunch_prog_ring, ringProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
  | @fire a e es cont final vals' atPC _ events =>
    cases hw : ringWho? G a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ringWho? hw
      subst ha
      cases who with
      | prod r₀ ch₀ p₀ =>
        dsimp only [RingWho.agent] at *
        have hpc := inv.prodPC r₀ ch₀ p₀
        rw [atPC] at hpc
        have hps_cases : (ps r₀ ch₀ p₀ = 1 ∧ e = cntRmwEm G r₀ ch₀ p₀ ∧ es = [] ∧ cont = prodCntCont G) ∨
            (ps r₀ ch₀ p₀ = 3 ∧ e = flagSetEm G persist r₀ ch₀ p₀ ∧ es = [] ∧ cont = fun _ => .prodResetCnt) := by
          rcases hval : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ | _
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
          · rw [hval] at hpc; simp [prodCursorAt] at hpc; exact Or.inl ⟨rfl, hpc.1, hpc.2.1, hpc.2.2⟩
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
          · rw [hval] at hpc; simp [prodCursorAt] at hpc; exact Or.inr ⟨rfl, hpc.1, hpc.2.1, hpc.2.2⟩
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
          · rw [hval] at hpc; simp [prodCursorAt] at hpc
        rcases hps_cases with ⟨hps1, rfl, rfl, rfl⟩ | ⟨hps3, rfl, rfl, rfl⟩
        · -- Producer Fire 1: cntRmwEm (1 → 2 if last, else 1 → 5)
          obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | bump _ _ old hread =>
            -- Extract current count from inv.prodState r₀ ch₀
            rcases inv.prodState r₀ ch₀ with
              ⟨hdone, hvals, hmc, hmf, hrel, hnf⟩ | ⟨hdone, _⟩
            swap
            · have hall := forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ p)
                (by simpa using hdone) p₀
              omega
            have hold : old = (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ p).card := by
              have hr := hread rfl
              simp [Machine.count?, hmc] at hr
              exact hr.symm
            let mem' := w.put c.mem (G.cntAddr r₀ ch₀) (.of .nat (old + 1))
            have hmem'_eq : mem' = w.put c.mem (G.cntAddr r₀ ch₀) (.of .nat (old + 1)) := rfl
            have hcell_ne : ∀ a, a ≠ G.cntAddr r₀ ch₀ → mem'.cell a = c.mem.cell a := fun a hne => by
              rw [hmem'_eq]; exact w.read_other c.mem (G.cntAddr r₀ ch₀) a _ hne
            have hcell_self : mem'.cell (G.cntAddr r₀ ch₀) = .of .nat (old + 1) := by
              rw [hmem'_eq]; exact w.read_same _ _ _
            let isLast := old + 1 == G.numProdPerChunk
            let vNew := if isLast then 2 else 5
            let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then vNew else ps r ch p
            let occ := Occurrence.issued (prodAgent G r₀ ch₀ p₀) (cntRmwEm G r₀ ch₀ p₀)
            have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
              extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
                simp only [cntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                exact ⟨hacc.1, .gpu, .acqRel, hacc.2.2⟩)
            have hcard_inc : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r₀ ch₀ p).card = old + 1 := by
              rw [hold]
              have hvge : 2 ≤ vNew := by dsimp only [vNew]; split <;> omega
              have h := card_filter_update_inc (fun p => ps r₀ ch₀ p) p₀ vNew 2 (by dsimp only; omega) hvge
              convert h using 2; ext p; simp [ps']
            have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
            have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
            have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
            refine ⟨ps', rs, {
              noPending := hfin_pend
              otherNone := fun a' hnone => by
                have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                  subst h; rw [ringWho?_prod] at hnone; cases hnone
                simp [Function.update_of_ne hne, inv.otherNone a' hnone]
              psBound := fun r ch p => by dsimp only [ps', vNew]; split <;> [split <;> omega; exact inv.psBound r ch p]
              rsBound := inv.rsBound
              prodPC := fun r ch p => by
                by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
                · obtain ⟨rfl, rfl, rfl⟩ := heq
                  have hvs' : vals' = [some (.of .nat old)] := by simpa using hvs
                  by_cases hl : old + 1 = G.numProdPerChunk <;> simp [ps', Function.update_self, hvs', MemCell.of, prodCntCont, vNew, isLast, hl, prodCursorAt]
                · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                    obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
                  simp [ps', heq, Function.update_of_ne hne, inv.prodPC r ch p]
              ringPC := fun r pid => by
                simp [Function.update_of_ne (prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid).symm, inv.ringPC r pid]
              ringNoWait0 := inv.ringNoWait0
              prodState := fun r ch => by
                rw [hfin_hist, hfin_mem]
                by_cases hrc : r = r₀ ∧ ch = ch₀
                · obtain ⟨rfl, rfl⟩ := hrc
                  dsimp only
                  rw [hcard_inc, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)]
                  by_cases hl : old + 1 = G.numProdPerChunk
                  · have hisl : isLast = true := by simp [isLast, hl]
                    have hv2 : vNew = 2 := by simp [vNew, hisl]
                    have hall_ps' : ∀ p, 2 ≤ ps' r ch p :=
                      forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) (by simpa [hl] using hcard_inc)
                    refine Or.inr ⟨hl, p₀, by simp [ps', hv2], fun p hne => ?_,
                      by simp [ps', hv2, hl], by simp [ps', hv2, hmf],
                      ⟨c.history.length, getElem?_append_new _ _, fun k y _ hky => by
                          rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
                          · exact hrel k y h1
                          · exact hhext r ch,
                       fun p' => by
                         by_cases hp' : p' = p₀
                         · subst hp'; exact ⟨c.history.length, le_refl _, getElem?_append_new _ _⟩
                         · have hge2 : 2 ≤ ps r ch p' := by
                             have := hall_ps' p'; dsimp only [ps'] at this; simp [hp'] at this; exact this
                           obtain ⟨j, hj⟩ := (inv.prodMilestones r ch p').2.2.2.1 hge2
                           have hjlt := (List.getElem?_eq_some_iff.mp hj).1
                           exact ⟨j, Nat.le_of_lt hjlt, by rw [getElem?_append_old hjlt]; exact hj⟩⟩,
                      fun _ k y hky => by
                        rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
                        · exact hrel k y h1
                        · exact hhext r ch,
                      fun h47 => by simp [ps', hv2] at h47,
                      fun _ p' => forall_ne_append (hnf p') (by
                        intro h; (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, flagSetEm, cntRmwEm] at h)⟩
                    · have hge2 : 2 ≤ ps r ch p := by
                        have := hall_ps' p; dsimp only [ps'] at this; simp [hne] at this; exact this
                      have hvp := hvals p
                      simp only [ps', hne, and_false, ↓reduceIte]; omega
                  · have hnl : isLast = false := by simp [isLast, hl]
                    have hv5 : vNew = 5 := by simp [vNew, hnl]
                    refine Or.inl ⟨by omega, fun p => ?_, rfl, hmf, fun k y hky => by
                        rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
                        · exact hrel k y h1
                        · exact hhext r ch,
                      fun p => forall_ne_append (hnf p) (by intro h; (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, flagSetEm, cntRmwEm] at h)⟩
                    · dsimp only [ps']; by_cases hp : p = p₀
                      · subst hp; simp [hv5]
                      · simp [hp]; exact hvals p
                · exact prodState_other_unchanged inv
                    (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := (by tauto); simp [hnot])
                    (hcell_ne _ (fun h => by obtain ⟨rfl, rfl⟩ := G.cntAddr_inj h; exact hrc ⟨rfl, rfl⟩))
                    (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this))
                    (hhext r ch)
                    (fun _ h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, cntRmwEm, flagSetEm] at h)
              prodMilestones := fun r ch p => by
                rw [hfin_hist]
                have hm := inv.prodMilestones r ch p
                by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
                · obtain ⟨rfl, rfl, rfl⟩ := heq
                  simp only [ps', and_self, ↓reduceIte]
                  have hvge2 : 2 ≤ vNew := by dsimp only [vNew]; split <;> omega
                  have hvne7 : vNew ≠ 7 := by dsimp only [vNew]; split <;> omega
                  exact ⟨fun _ => exists_append_old (hm.1 (by omega)),
                    fun _ h => by omega,
                    fun hne => uniq_append_ne (hm.2.2.1 hne) (by intro h; (try dsimp only [occ] at h); cases h),
                    fun _ => ⟨c.history.length, getElem?_append_new _ _⟩,
                    fun h => by omega,
                    fun _ => forall_ne_append (hm.2.2.2.2.2.1 (by omega)) (by intro h; (try dsimp only [occ] at h); cases h),
                    uniq_append_ne hm.2.2.2.2.2.2 (by intro h; (try dsimp only [occ] at h); cases h)⟩
                · have hne_ag : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                    obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
                  simp only [ps', heq, ↓reduceIte]
                  exact prodMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                    (fun h => hne_ag (Occurrence.issued.inj h).1.symm) (by intro h; (try dsimp only [occ] at h); cases h)
              ringState := fun r ch rid => by
                rw [hfin_hist, hfin_mem]
                exact ringState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl)
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this))
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmSigAddr, cntAddr] at this))
                  (fun _ h => prodAgent_ne_ringAgent r₀ ch₀ p₀ r _ (Occurrence.issued.inj h).1)
              ringMilestones := fun r pid ch rid => by
                rw [hfin_hist]
                exact ringMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                  (fun h => prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid (Occurrence.issued.inj h).1)
              histClass := fun i x hix => by
                rw [hfin_hist] at hix ⊢
                rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
                · exact (inv.histClass i x h1).append
                · obtain ⟨iSt, hiSt⟩ := (inv.prodMilestones r₀ ch₀ p₀).1 (by omega)
                  have hiSt_lt := (List.getElem?_eq_some_iff.mp hiSt).1
                  exact Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iSt, hiSt_lt, by rw [getElem?_append_old hiSt_lt]; exact hiSt⟩)
              gemmVal := fun r seg t slot ch cl h1 => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, cntAddr] at this)]
                apply inv.gemmVal r seg t slot ch cl
                dsimp only [ps'] at h1; split at h1
                · rename_i heq; obtain ⟨rfl, rfl, hown⟩ := heq; rw [hown]; omega
                · exact h1
              symmVal := fun r pid ch rid hlt t cl hown hge => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, cntAddr] at this)]
                exact inv.symmVal r pid ch rid hlt t cl hown hge
              outVal := fun r pid ch t cl hown hge => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, cntAddr] at this)]
                exact inv.outVal r pid ch t cl hown hge
              frame := fun p hnd4 => by
                rw [hfin_mem, hcell_ne _ (fun h => hnd4 (Or.inr (Or.inl ⟨r₀, ch₀, h⟩)))]
                exact inv.frame p hnd4 }⟩
        · -- Producer Fire 3: flagSetEm (3 → 4)
          obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | bump _ _ old _ =>
            let mem' := w.put c.mem (G.flagAddr r₀ ch₀) (.of .nat 1)
            have hmem'_eq : mem' = w.put c.mem (G.flagAddr r₀ ch₀) (.of .nat 1) := rfl
            have hcell_ne : ∀ a, a ≠ G.flagAddr r₀ ch₀ → mem'.cell a = c.mem.cell a := fun a hne => by
              rw [hmem'_eq]; exact w.read_other c.mem (G.flagAddr r₀ ch₀) a _ hne
            have hcell_self : mem'.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := by
              rw [hmem'_eq]; exact w.read_same _ _ _
            rcases inv.prodState r₀ ch₀ with
              ⟨_, hvals, _⟩ | ⟨hdone0, pLast0, hpl0, hoth0, hmc0, _, ⟨iLast0, hiL0, hrelL0, hallL0⟩, hrel70, _, hflNo0⟩
            · have := hvals p₀; omega
            have hp0_eq : p₀ = pLast0 := by
              by_contra hne; have := hoth0 p₀ hne; omega
            subst hp0_eq
            let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 4 else ps r ch p
            let occ := Occurrence.issued (prodAgent G r₀ ch₀ p₀) (flagSetEm G persist r₀ ch₀ p₀)
            have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
              extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
                simp [flagSetEm, Event.accesses, Bump.accesses] at hacc
                have hreg := congrArg Addr.region hacc.2.1; simp [cntAddr, flagAddr] at hreg)
            have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
            have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
            have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
            refine ⟨ps', rs, {
              noPending := hfin_pend
              otherNone := fun a' hnone => by
                have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                  subst h; rw [ringWho?_prod] at hnone; cases hnone
                simp [Function.update_of_ne hne, inv.otherNone a' hnone]
              psBound := fun r ch p => by dsimp only [ps']; split <;> [omega; exact inv.psBound r ch p]
              rsBound := inv.rsBound
              prodPC := fun r ch p => by
                by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
                · obtain ⟨rfl, rfl, rfl⟩ := heq
                  simp [ps', Function.update_self, prodCursorAt]
                · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
                    obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
                  simp [ps', heq, Function.update_of_ne hne, inv.prodPC r ch p]
              ringPC := fun r pid => by
                simp [Function.update_of_ne (prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid).symm, inv.ringPC r pid]
              ringNoWait0 := inv.ringNoWait0
              prodState := fun r ch => by
                rw [hfin_hist, hfin_mem]
                by_cases hrc : r = r₀ ∧ ch = ch₀
                · obtain ⟨rfl, rfl⟩ := hrc
                  have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
                      Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
                    congr 1; funext p; dsimp only [ps']
                    by_cases hp : p = p₀
                    · subst hp; simp [hps3]
                    · simp [hp]
                  dsimp only
                  rw [hfilt, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this)]
                  have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
                  refine Or.inr ⟨hdone0, p₀, by simp [ps'], fun p hne => by simp [ps', hne]; exact hoth0 p hne,
                    by simp [ps', hps3] at hmc0 ⊢; exact hmc0, by simp [ps'],
                    ⟨iLast0, by rw [getElem?_append_old hiL_lt]; exact hiL0, fun k y hkle hky => by
                        rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL0 k y hkle hky,
                     fun p' => let ⟨j, hjle, hj⟩ := hallL0 p'; ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩,
                    fun _ k y hky => by
                      rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
                      · exact hrel70 (by omega) k y h1
                      · exact hhext r ch,
                    fun _ => ⟨c.history.length, getElem?_append_new _ _, fun p' k hk => by
                      rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨rfl, _⟩
                      · exact (hflNo0 (by omega) p' k h1).elim
                      · rfl⟩,
                    fun hn47 => by simp [ps'] at hn47⟩
                · exact prodState_other_unchanged inv
                    (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := (by tauto); simp [hnot])
                    (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this))
                    (hcell_ne _ (fun h => by obtain ⟨rfl, rfl⟩ := G.flagAddr_inj h; exact hrc ⟨rfl, rfl⟩))
                    (hhext r ch)
                    (fun p h => by
                      obtain ⟨rfl, rfl, _⟩ := prodAgent_inj (Occurrence.issued.inj h).1
                      exact hrc ⟨rfl, rfl⟩)
              prodMilestones := fun r ch p => by
                rw [hfin_hist]
                have hbase := prodMilestones_unchanged inv (r := r) (ch := ch) (p := p) (occ := occ)
                  (fun _ h => by dsimp only [occ] at h; cases h) (fun h => by dsimp only [occ] at h; simp [Occurrence.issued.injEq, flagSetEm, cntRmwEm] at h) (by intro h; dsimp only [occ] at h; cases h)
                by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
                · obtain ⟨rfl, rfl, rfl⟩ := heq
                  simp only [ps', and_self, ↓reduceIte]
                  exact ⟨fun _ => hbase.1 (by omega), fun _ h => by omega, hbase.2.2.1,
                    fun _ => hbase.2.2.2.1 (by omega), fun h => by omega,
                    fun _ => hbase.2.2.2.2.2.1 (by omega), hbase.2.2.2.2.2.2⟩
                · simp only [ps', heq, ↓reduceIte]; exact hbase
              ringState := fun r ch rid => by
                rw [hfin_hist, hfin_mem]
                exact ringState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl)
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [rsCntAddr, flagAddr] at this))
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmSigAddr, flagAddr] at this))
                  (fun _ h => prodAgent_ne_ringAgent r₀ ch₀ p₀ r _ (Occurrence.issued.inj h).1)
              ringMilestones := fun r pid ch rid => by
                rw [hfin_hist]
                exact ringMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                  (fun h => prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid (Occurrence.issued.inj h).1)
              histClass := fun i x hix => by
                rw [hfin_hist] at hix ⊢
                rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
                · exact (inv.histClass i x h1).append
                · have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
                  refine Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iLast0, hiL_lt,
                    by rw [getElem?_append_old hiL_lt]; exact hiL0, ?_, fun p' => ?_⟩))
                  · intro k y hkle hky
                    rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky
                    exact hrelL0 k y hkle hky
                  · obtain ⟨j, hjle, hj⟩ := hallL0 p'
                    exact ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩
              gemmVal := fun r seg t slot ch cl h1 => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, flagAddr] at this)]
                apply inv.gemmVal r seg t slot ch cl
                dsimp only [ps'] at h1; split at h1
                · rename_i heq; obtain ⟨rfl, rfl, hown⟩ := heq; rw [hown]; omega
                · exact h1
              symmVal := fun r pid ch rid hlt t cl hown hge => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, flagAddr] at this)]
                exact inv.symmVal r pid ch rid hlt t cl hown hge
              outVal := fun r pid ch t cl hown hge => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, flagAddr] at this)]
                exact inv.outVal r pid ch t cl hown hge
              frame := fun p hnd4 => by
                rw [hfin_mem, hcell_ne _ (fun h => hnd4 (Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, h⟩))))]
                exact inv.frame p hnd4 }⟩
      | ring r₀ pid₀ =>
        dsimp only [RingWho.agent] at *
        have hpc := inv.ringPC r₀ pid₀
        rw [atPC] at hpc
        have hcases := ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀) (inv.ringNoWait0 r₀ pid₀) hpc.symm
        rcases hcases with
          ⟨ch₀, hrs0, rfl, rfl, rfl⟩ |
          ⟨ch₀, rid₀,
            ⟨hpos0, hrs0, rfl, rfl, rfl⟩ |
            ⟨hrs0, rfl, rfl, rfl⟩ |
            ⟨hrs0, rfl, rfl, rfl⟩ |
            ⟨hrs0, rfl, rfl, rfl⟩⟩
        · -- R-Fire WaitFlag: ch₀*stride + 1 → ch₀*stride + 4
          obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | wait _ _ _ _ _ old hread hen =>
            have hold1 : old = 1 := by simp [Cmp.holds] at hen; exact hen
            have hflg1 : c.mem.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := by
              rw [hold1] at hread; exact memCell_eq_of_readAs_nat hread
            obtain ⟨_, pLast, iFlag, hiFlag⟩ := all_prod_done_of_flag_one inv hflg1
            let rs' := fun r pid => if r = r₀ ∧ pid = pid₀ then ch₀.val * chunkStride G + 4 else rs r pid
            let occ := Occurrence.issued (ringAgent G r₀ pid₀) (waitFlagEm G r₀ pid₀ ch₀)
            have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
            have hfin_mem : final.mem = c.mem := by rw [hfin]
            have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
            have h4lt : 4 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
            have hbd' : ch₀.val * chunkStride G + 4 ≤ G.nChunks * chunkStride G + 1 := by
              have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
              extendsRelease_issued_ne _ _ _ (fun k m hacc hw => by
                simp only [waitFlagEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                rw [hacc.1] at hw; cases hw)
            have hth_same : ∀ ch rid, (ringRmwThresh G ch rid ≤ ch₀.val * chunkStride G + 4) ↔
                (ringRmwThresh G ch rid ≤ ch₀.val * chunkStride G + 1) := fun ch rid => by
              have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
              have h1 : ringRmwThresh G ch rid = ch.val * chunkStride G + (2 + rid.val * 8 + 4) := by unfold ringRmwThresh; omega
              rw [h1]
              by_cases hltc : ch.val < ch₀.val
              · have hle : (ch.val + 1) * chunkStride G ≤ ch₀.val * chunkStride G := Nat.mul_le_mul_right _ hltc
                rw [Nat.add_mul, Nat.one_mul] at hle; omega
              · by_cases hgtc : ch₀.val < ch.val
                · have hle : (ch₀.val + 1) * chunkStride G ≤ ch.val * chunkStride G := Nat.mul_le_mul_right _ hgtc
                  rw [Nat.add_mul, Nat.one_mul] at hle; omega
                · have heqc : ch.val = ch₀.val := by omega
                  rw [heqc]; omega
            have hth4_same : ∀ ch rid, (ringRmwThresh G ch rid + 4 ≤ ch₀.val * chunkStride G + 4) ↔
                (ringRmwThresh G ch rid + 4 ≤ ch₀.val * chunkStride G + 1) := fun ch rid => by
              have hle_b : ch.val * chunkStride G + 10 ≤ ringRmwThresh G ch rid + 4 := by unfold ringRmwThresh; omega
              have hle_t : ringRmwThresh G ch rid + 4 ≤ (ch.val + 1) * chunkStride G := by
                unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; have := rid.isLt; omega
              by_cases hltc : ch.val < ch₀.val
              · have hle : (ch.val + 1) * chunkStride G ≤ ch₀.val * chunkStride G := Nat.mul_le_mul_right _ hltc
                omega
              · have hle : ch₀.val * chunkStride G ≤ ch.val * chunkStride G := Nat.mul_le_mul_right _ (by omega)
                omega
            have hcomp_same : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ ch₀.val * chunkStride G + 4) ↔
                (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ ch₀.val * chunkStride G + 1) := fun ch rid => by
              have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
              by_cases hltc : ch.val < ch₀.val
              · have hle : (ch.val + 1) * chunkStride G ≤ ch₀.val * chunkStride G := Nat.mul_le_mul_right _ hltc
                rw [Nat.add_mul, Nat.one_mul] at hle; omega
              · have hle : ch₀.val * chunkStride G ≤ ch.val * chunkStride G := Nat.mul_le_mul_right _ (by omega)
                omega
            refine ⟨ps, rs', {
              noPending := hfin_pend
              otherNone := fun a' hnone => by
                have hne : a' ≠ ringAgent G r₀ pid₀ := fun h => by
                  subst h; rw [ringWho?_ring] at hnone; cases hnone
                simp [Function.update_of_ne hne, inv.otherNone a' hnone]
              psBound := inv.psBound
              rsBound := fun r pid => by dsimp only [rs']; split <;> [exact hbd'; exact inv.rsBound r pid]
              prodPC := fun r ch p => by
                simp [Function.update_of_ne (prodAgent_ne_ringAgent r ch p r₀ pid₀), inv.prodPC r ch p]
              ringPC := fun r pid => by
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte, Function.update_self]
                  have h4 : ch₀.val * chunkStride G + 4 = ch₀.val * chunkStride G + 2 + 0 * 8 + 2 := by omega
                  rw [h4]
                  exact (ringCursorAt_round G r pid ch₀ ⟨0, G.numRanks_pos⟩ 2 (by omega)).symm
                · have hne : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
                    obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
                  simp [rs', heq, Function.update_of_ne hne, inv.ringPC r pid]
              ringNoWait0 := fun r pid ch => by
                dsimp only [rs']; split
                · constructor <;> intro heq <;>
                    (have := congrArg (· % chunkStride G) heq; simp only at this
                     rw [mul_add_mod_eq h4lt, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega)
                · exact inv.ringNoWait0 r pid ch
              prodState := fun r ch => by
                rw [hfin_hist, hfin_mem]
                exact prodState_other_unchanged inv (fun _ => rfl) rfl rfl (hhext r ch)
                  (fun _ h => prodAgent_ne_ringAgent r ch _ r₀ pid₀ (Occurrence.issued.inj h).1.symm)
              prodMilestones := fun r ch p => by
                rw [hfin_hist]
                exact prodMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                  (fun h => prodAgent_ne_ringAgent r ch p r₀ pid₀ (Occurrence.issued.inj h).1.symm)
                  (by intro h; (try dsimp only [occ] at h); cases h)
              ringState := fun r ch rid => by
                rw [hfin_hist, hfin_mem]
                apply ringState_unchanged inv (rs' := rs') _ _ rfl rfl (fun _ h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, waitFlagEm, sigSetEm] at h)
                · intro pid; dsimp only [rs']; split
                  · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; rw [hrs0]; exact hth_same ch rid
                  · exact Iff.rfl
                · intro pid; dsimp only [rs']; split
                  · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; rw [hrs0]; exact hth4_same ch rid
                  · exact Iff.rfl
              ringMilestones := fun r pid ch rid => by
                rw [hfin_hist]
                have hbase := ringMilestones_unchanged inv (r := r) (pid := pid) (ch := ch) (rid := rid) (occ := occ)
                  (fun _ h => by (try dsimp only [occ] at h); cases h) (fun h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, waitFlagEm, rsCntRmwEm] at h)
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte]
                  refine ⟨fun h => ?_, fun hpos h => ?_,
                    fun h => hbase.2.2.1 (by rw [hrs0]; exact (hcomp_same ch rid).mp h),
                    fun hne h => hbase.2.2.2.1 hne (by rw [hrs0]; exact Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hcomp_same ch rid).mpr hle))),
                    hbase.2.2.2.2.1,
                    fun h => hbase.2.2.2.2.2.1 (by rw [hrs0]; exact (hth_same ch rid).mp h),
                    fun h => hbase.2.2.2.2.2.2 (by rw [hrs0]; exact Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hth_same ch rid).mpr hle)))⟩
                  · by_cases hch : ch = ch₀
                    · subst hch; exact ⟨c.history.length, getElem?_append_new _ _⟩
                    · have hltc : ch.val < ch₀.val := by
                        by_contra hge
                        have hgtc : ch₀.val < ch.val := by have := Fin.val_ne_of_ne hch; omega
                        have hle : (ch₀.val + 1) * chunkStride G ≤ ch.val * chunkStride G := Nat.mul_le_mul_right _ hgtc
                        rw [Nat.add_mul, Nat.one_mul] at hle; omega
                      have hle : (ch.val + 1) * chunkStride G ≤ ch₀.val * chunkStride G := Nat.mul_le_mul_right _ hltc
                      rw [Nat.add_mul, Nat.one_mul] at hle
                      exact hbase.1 (by omega)
                  · have hltc : ch.val < ch₀.val := by
                      by_contra hge
                      have hle : ch₀.val * chunkStride G ≤ ch.val * chunkStride G := Nat.mul_le_mul_right _ (by omega)
                      omega
                    have hle : (ch.val + 1) * chunkStride G ≤ ch₀.val * chunkStride G := Nat.mul_le_mul_right _ hltc
                    rw [Nat.add_mul, Nat.one_mul] at hle
                    have hrem : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                    exact hbase.2.1 hpos (by omega)
                · simp only [rs', heq, ↓reduceIte]; exact hbase
              histClass := fun i x hix => by
                rw [hfin_hist] at hix ⊢
                rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
                · exact (inv.histClass i x h1).append
                · have hiF_lt := (List.getElem?_eq_some_iff.mp hiFlag).1
                  exact (fun h => Or.inr (Or.inr h)) (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, ch₀, rfl, pLast, iFlag, hiF_lt,
                    by rw [getElem?_append_old hiF_lt]; exact hiFlag⟩)))
              gemmVal := by rw [hfin_mem]; exact inv.gemmVal
              symmVal := fun r pid ch rid hlt t cl hown hge => by
                rw [hfin_mem]; apply inv.symmVal r pid ch rid hlt t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; rw [hrs0]; exact (hcomp_same ch rid).mp hge
                · exact hge
              outVal := fun r pid ch t cl hown hge => by
                rw [hfin_mem]; apply inv.outVal r pid ch t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; rw [hrs0]
                  exact (hcomp_same ch ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩).mp hge
                · exact hge
              frame := by rw [hfin_mem]; exact inv.frame }⟩
        · -- R-Fire WaitSig: +1 → +2 (rid₀ > 0)
          obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | wait _ _ _ _ _ old hread hen =>
            have hold1 : old = 1 := by simp [Cmp.holds] at hen; exact hen
            have hsig1 : c.mem.cell (G.symmSigAddr r₀ ch₀ (G.ringSegment r₀ rid₀)) = .of .nat 1 := by
              rw [hold1] at hread; exact memCell_eq_of_readAs_nat hread
            obtain ⟨_, pidLast, iSig, hiSig⟩ := all_ring_done_of_sig_one inv hpos0 hsig1
            let rs' := fun r pid => if r = r₀ ∧ pid = pid₀ then ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 else rs r pid
            let occ := Occurrence.issued (ringAgent G r₀ pid₀) (waitSigEm G r₀ pid₀ ch₀ rid₀)
            have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
            have hfin_mem : final.mem = c.mem := by rw [hfin]
            have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
            have hrem_lt : 2 + rid₀.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
            have hmod_new : (ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2) % chunkStride G = 2 + rid₀.val * 8 + 2 := by
              rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 2) by omega]
              exact mul_add_mod_eq hrem_lt
            have hbd' : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 ≤ G.nChunks * chunkStride G + 1 := by
              have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
              extendsRelease_issued_ne _ _ _ (fun k m hacc hw => by
                simp only [waitSigEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                rw [hacc.1] at hw; cases hw)
            have hth_same : ∀ ch rid, (ringRmwThresh G ch rid ≤ rs r₀ pid₀ + 1) ↔ (ringRmwThresh G ch rid ≤ rs r₀ pid₀) := by
              intro ch rid
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 ≠ ringRmwThresh G ch rid := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                unfold ringRmwThresh at this
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega
            have hth4_same : ∀ ch rid, (ringRmwThresh G ch rid + 4 ≤ rs r₀ pid₀ + 1) ↔ (ringRmwThresh G ch rid + 4 ≤ rs r₀ pid₀) := by
              intro ch rid
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 ≠ ringRmwThresh G ch rid + 4 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                by_cases hlast : rid.val + 1 = G.numRanks
                · have h1 : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
                    unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                  rw [h1, hmod_new, Nat.mul_mod_left] at this; omega
                · have hlt : 2 + (rid.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                  unfold ringRmwThresh at this
                  rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = ch.val * chunkStride G + (2 + (rid.val + 1) * 8) by omega,
                      mul_add_mod_eq hlt] at this; omega
              omega
            have hcomp_same : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r₀ pid₀ + 1) ↔
                (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r₀ pid₀) := by
              intro ch rid
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega
            have hstep1 : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 = rs r₀ pid₀ + 1 := by omega
            refine ⟨ps, rs', {
              noPending := hfin_pend
              otherNone := fun a' hnone => by
                have hne : a' ≠ ringAgent G r₀ pid₀ := fun h => by
                  subst h; rw [ringWho?_ring] at hnone; cases hnone
                simp [Function.update_of_ne hne, inv.otherNone a' hnone]
              psBound := inv.psBound
              rsBound := fun r pid => by dsimp only [rs']; split <;> [exact hbd'; exact inv.rsBound r pid]
              prodPC := fun r ch p => by
                simp [Function.update_of_ne (prodAgent_ne_ringAgent r ch p r₀ pid₀), inv.prodPC r ch p]
              ringPC := fun r pid => by
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte, Function.update_self]
                  exact (ringCursorAt_round G r pid ch₀ rid₀ 2 (by omega)).symm
                · have hne : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
                    obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
                  simp [rs', heq, Function.update_of_ne hne, inv.ringPC r pid]
              ringNoWait0 := fun r pid ch => by
                dsimp only [rs']; split
                · constructor <;> intro heq <;>
                    (have := congrArg (· % chunkStride G) heq; simp only at this
                     rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega)
                · exact inv.ringNoWait0 r pid ch
              prodState := fun r ch => by
                rw [hfin_hist, hfin_mem]
                exact prodState_other_unchanged inv (fun _ => rfl) rfl rfl (hhext r ch)
                  (fun _ h => prodAgent_ne_ringAgent r ch _ r₀ pid₀ (Occurrence.issued.inj h).1.symm)
              prodMilestones := fun r ch p => by
                rw [hfin_hist]
                exact prodMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                  (fun h => prodAgent_ne_ringAgent r ch p r₀ pid₀ (Occurrence.issued.inj h).1.symm)
                  (by intro h; (try dsimp only [occ] at h); cases h)
              ringState := fun r ch rid => by
                rw [hfin_hist, hfin_mem]
                apply ringState_unchanged inv (rs' := rs') _ _ rfl rfl (fun _ h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, waitSigEm, sigSetEm] at h)
                · intro pid; dsimp only [rs']; split
                  · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; rw [hstep1]; exact hth_same ch rid
                  · exact Iff.rfl
                · intro pid; dsimp only [rs']; split
                  · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; rw [hstep1]; exact hth4_same ch rid
                  · exact Iff.rfl
              ringMilestones := fun r pid ch rid => by
                rw [hfin_hist]
                have hbase := ringMilestones_unchanged inv (r := r) (pid := pid) (ch := ch) (rid := rid) (occ := occ)
                  (fun _ h => by (try dsimp only [occ] at h); cases h) (fun h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, waitSigEm, rsCntRmwEm] at h)
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte]
                  refine ⟨fun h => hbase.1 (by
                      have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 ≠ ch.val * chunkStride G + 2 := by
                        intro heq2; have := congrArg (· % chunkStride G) heq2; simp only at this
                        rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
                      omega),
                    fun hpos h => ?_,
                    fun h => hbase.2.2.1 (by rw [hstep1] at h; exact (hcomp_same ch rid).mp h),
                    fun hne h => hbase.2.2.2.1 hne (by rw [hstep1] at h; exact Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hcomp_same ch rid).mpr hle))),
                    hbase.2.2.2.2.1,
                    fun h => hbase.2.2.2.2.2.1 (by rw [hstep1] at h; exact (hth_same ch rid).mp h),
                    fun h => hbase.2.2.2.2.2.2 (by rw [hstep1] at h; exact Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hth_same ch rid).mpr hle)))⟩
                  · by_cases hcr : ch = ch₀ ∧ rid = rid₀
                    · obtain ⟨rfl, rfl⟩ := hcr; exact ⟨c.history.length, getElem?_append_new _ _⟩
                    · have hne_sig : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
                        intro heq2
                        have hlt2 : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                        have hq := congrArg (· / chunkStride G) heq2; simp only at hq
                        rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 2 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 2) by omega,
                            show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = ch.val * chunkStride G + (2 + rid.val * 8 + 2) by omega,
                            mul_add_div_eq hrem_lt, mul_add_div_eq hlt2] at hq
                        have hch : ch = ch₀ := Fin.ext hq.symm
                        subst hch; exact hcr ⟨rfl, Fin.ext (by omega)⟩
                      exact hbase.2.1 hpos (by omega)
                · simp only [rs', heq, ↓reduceIte]; exact hbase
              histClass := fun i x hix => by
                rw [hfin_hist] at hix ⊢
                rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
                · exact (inv.histClass i x h1).append
                · have hiS_lt := (List.getElem?_eq_some_iff.mp hiSig).1
                  exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, ch₀, rid₀, hpos0, rfl, pidLast, iSig, hiS_lt,
                    by rw [getElem?_append_old hiS_lt]; exact hiSig⟩)))))
              gemmVal := by rw [hfin_mem]; exact inv.gemmVal
              symmVal := fun r pid ch rid hlt t cl hown hge => by
                rw [hfin_mem]; apply inv.symmVal r pid ch rid hlt t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; rw [hstep1] at hge; exact (hcomp_same ch rid).mp hge
                · exact hge
              outVal := fun r pid ch t cl hown hge => by
                rw [hfin_mem]; apply inv.outVal r pid ch t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; rw [hstep1] at hge
                  exact (hcomp_same ch ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩).mp hge
                · exact hge
              frame := by rw [hfin_mem]; exact inv.frame }⟩
        · -- R-Fire rsCntRmwEm: +3 → +4 (if last) or +3 → +8 (if non-last)
          obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | bump _ _ old hread =>
            set seg₀ := G.ringSegment r₀ rid₀
            set th₀ := ringRmwThresh G ch₀ rid₀
            have hrs_lt_th : rs r₀ pid₀ < th₀ := by unfold th₀ ringRmwThresh; omega
            rcases inv.ringState r₀ ch₀ rid₀ with
              ⟨hdone, hgap, hmc, hms, hns⟩ | ⟨hdone, _⟩
            swap
            · have hall := forall_of_card_filter_eq (fun pid : Fin G.numRingCtas => th₀ ≤ rs r₀ pid)
                (by simpa using hdone) pid₀
              omega
            have hold : old = (Finset.univ.filter fun pid : Fin G.numRingCtas => th₀ ≤ rs r₀ pid).card := by
              have hr := hread rfl
              simp [Machine.count?, seg₀, hmc] at hr
              exact hr.symm
            let mem' := w.put c.mem (G.rsCntAddr r₀ ch₀ seg₀) (.of .nat (old + 1))
            have hmem'_eq : mem' = w.put c.mem (G.rsCntAddr r₀ ch₀ seg₀) (.of .nat (old + 1)) := rfl
            have hcell_ne : ∀ a, a ≠ G.rsCntAddr r₀ ch₀ seg₀ → mem'.cell a = c.mem.cell a := fun a hne => by
              rw [hmem'_eq]; exact w.read_other c.mem (G.rsCntAddr r₀ ch₀ seg₀) a _ hne
            have hcell_self : mem'.cell (G.rsCntAddr r₀ ch₀ seg₀) = .of .nat (old + 1) := by
              rw [hmem'_eq]; exact w.read_same _ _ _
            let isLast := old + 1 == G.numRingCtas
            let vNew := if isLast then th₀ else th₀ + 4
            let rs' := fun r pid => if r = r₀ ∧ pid = pid₀ then vNew else rs r pid
            let occ := Occurrence.issued (ringAgent G r₀ pid₀) (rsCntRmwEm G r₀ pid₀ ch₀ rid₀)
            have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
            have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
            have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
            have hv_range : th₀ ≤ vNew ∧ vNew ≤ th₀ + 4 := by dsimp only [vNew]; split <;> omega
            have hth4_le_max : th₀ + 4 ≤ G.nChunks * chunkStride G := by
              have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle
              unfold th₀ ringRmwThresh; unfold chunkStride at hle ⊢; have := rid₀.isLt; omega
            have hcard_inc : (Finset.univ.filter fun pid : Fin G.numRingCtas => th₀ ≤ rs' r₀ pid).card = old + 1 := by
              rw [hold]
              have h := card_filter_update_inc (fun pid => rs r₀ pid) pid₀ vNew th₀ hrs_lt_th hv_range.1
              convert h using 2; ext pid; simp [rs']
            have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
              extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
                simp only [rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                have hreg := congrArg Addr.region hacc.2.1; simp [cntAddr, rsCntAddr] at hreg)
            -- No OTHER (ch, rid) threshold lies in (th₀ - 1, th₀ + 4]
            have hother_no_th : ∀ ch rid, (ch ≠ ch₀ ∨ rid ≠ rid₀) →
                (ringRmwThresh G ch rid ≤ vNew ↔ ringRmwThresh G ch rid ≤ rs r₀ pid₀) ∧
                (ringRmwThresh G ch rid + 4 ≤ vNew ↔ ringRmwThresh G ch rid + 4 ≤ rs r₀ pid₀) ∧
                (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ vNew ↔ ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r₀ pid₀) := by
              intro ch rid hne
              have hlt1 : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
              have hlt0 : 2 + rid₀.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
              by_cases hch_lt : ch.val < ch₀.val
              · have hle : (ch.val + 1) * chunkStride G ≤ ch₀.val * chunkStride G := Nat.mul_le_mul_right _ hch_lt
                rw [Nat.add_mul, Nat.one_mul] at hle
                have hlt1_4 : 2 + rid.val * 8 + 8 ≤ chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                unfold th₀ ringRmwThresh at hv_range; unfold ringRmwThresh; omega
              · by_cases hch_gt : ch₀.val < ch.val
                · have hle : (ch₀.val + 1) * chunkStride G ≤ ch.val * chunkStride G := Nat.mul_le_mul_right _ hch_gt
                  rw [Nat.add_mul, Nat.one_mul] at hle
                  have hlt0_4 : 2 + rid₀.val * 8 + 8 ≤ chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
                  unfold th₀ ringRmwThresh at hv_range; unfold ringRmwThresh; omega
                · have hcheq : ch = ch₀ := Fin.ext (by omega)
                  subst hcheq
                  have hne_rid : rid.val ≠ rid₀.val := by
                    intro heq; rcases hne with h1 | h2; exact h1 rfl; exact h2 (Fin.ext heq)
                  unfold th₀ ringRmwThresh at hv_range; unfold ringRmwThresh; omega
            have hfl_same : ∀ (ch : Fin G.nChunks), ch.val * chunkStride G + 2 ≤ vNew ↔ ch.val * chunkStride G + 2 ≤ rs r₀ pid₀ := by
              intro ch
              by_cases hch_lt : ch.val ≤ ch₀.val
              · have hle : ch.val * chunkStride G ≤ ch₀.val * chunkStride G := Nat.mul_le_mul_right _ hch_lt
                unfold th₀ ringRmwThresh at hv_range; omega
              · have hle : (ch₀.val + 1) * chunkStride G ≤ ch.val * chunkStride G := Nat.mul_le_mul_right _ (by omega)
                rw [Nat.add_mul, Nat.one_mul] at hle
                have hlt0_4 : 2 + rid₀.val * 8 + 8 ≤ chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
                unfold th₀ ringRmwThresh at hv_range; omega
            have hsig_same : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), 0 < rid.val →
                (ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≤ vNew ↔ ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≤ rs r₀ pid₀) := by
              intro ch rid hpos
              by_cases hch_lt : ch.val < ch₀.val
              · have hle : (ch.val + 1) * chunkStride G ≤ ch₀.val * chunkStride G := Nat.mul_le_mul_right _ hch_lt
                rw [Nat.add_mul, Nat.one_mul] at hle
                have hlt1_2 : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                unfold th₀ ringRmwThresh at hv_range; omega
              · by_cases hch_gt : ch₀.val < ch.val
                · have hle : (ch₀.val + 1) * chunkStride G ≤ ch.val * chunkStride G := Nat.mul_le_mul_right _ hch_gt
                  rw [Nat.add_mul, Nat.one_mul] at hle
                  have hlt0_4 : 2 + rid₀.val * 8 + 8 ≤ chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
                  unfold th₀ ringRmwThresh at hv_range; omega
                · have hcheq : ch.val = ch₀.val := by omega
                  rw [hcheq]; unfold th₀ ringRmwThresh at hv_range; omega
            refine ⟨ps, rs', {
              noPending := hfin_pend
              otherNone := fun a' hnone => by
                have hne : a' ≠ ringAgent G r₀ pid₀ := fun h => by
                  subst h; rw [ringWho?_ring] at hnone; cases hnone
                simp [Function.update_of_ne hne, inv.otherNone a' hnone]
              psBound := inv.psBound
              rsBound := fun r pid => by dsimp only [rs']; split <;> [omega; exact inv.rsBound r pid]
              prodPC := fun r ch p => by
                simp [Function.update_of_ne (prodAgent_ne_ringAgent r ch p r₀ pid₀), inv.prodPC r ch p]
              ringPC := fun r pid => by
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  have hvs' : vals' = [some (.of .nat old)] := by simpa using hvs
                  by_cases hl : old + 1 = G.numRingCtas
                  · simp only [rs', and_self, ↓reduceIte, Function.update_self, hvs', MemCell.of, rsCntCont, vNew, isLast, beq_iff_eq, hl, ↓reduceIte]
                    unfold th₀ ringRmwThresh
                    exact (ringCursorAt_round G r pid ch₀ rid₀ 4 (by omega)).symm
                  · simp only [rs', and_self, ↓reduceIte, Function.update_self, hvs', MemCell.of, rsCntCont, vNew, isLast, beq_iff_eq, hl, ↓reduceIte]
                    exact (ringCursorAt_next G r pid ch₀ rid₀).symm
                · have hne : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
                    obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
                  simp [rs', heq, Function.update_of_ne hne, inv.ringPC r pid]
              ringNoWait0 := fun r pid ch => by
                dsimp only [rs']; split
                · dsimp only [vNew]
                  split
                  · have hlt0 : 2 + rid₀.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
                    constructor <;> intro heq <;>
                      (unfold th₀ ringRmwThresh at heq
                       have := congrArg (· % chunkStride G) heq; simp only at this
                       rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 4 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 4) by omega,
                           mul_add_mod_eq hlt0, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega)
                  · by_cases hlast : rid₀.val + 1 = G.numRanks
                    · have h1 : th₀ + 4 = (ch₀.val + 1) * chunkStride G := by
                        unfold th₀ ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                      constructor <;> intro heq <;>
                        (rw [h1] at heq; have := congrArg (· % chunkStride G) heq; simp only at this
                         rw [Nat.mul_mod_left, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega)
                    · have hlt0 : 2 + (rid₀.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
                      constructor <;> intro heq <;>
                        (unfold th₀ ringRmwThresh at heq
                         have := congrArg (· % chunkStride G) heq; simp only at this
                         rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 4 + 4 = ch₀.val * chunkStride G + (2 + (rid₀.val + 1) * 8) by omega,
                             mul_add_mod_eq hlt0, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega)
                · exact inv.ringNoWait0 r pid ch
              prodState := fun r ch => by
                rw [hfin_hist, hfin_mem]
                exact prodState_other_unchanged inv (fun _ => rfl)
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, rsCntAddr] at this))
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, rsCntAddr] at this))
                  (hhext r ch)
                  (fun _ h => prodAgent_ne_ringAgent r ch _ r₀ pid₀ (Occurrence.issued.inj h).1.symm)
              prodMilestones := fun r ch p => by
                rw [hfin_hist]
                exact prodMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                  (fun h => prodAgent_ne_ringAgent r ch p r₀ pid₀ (Occurrence.issued.inj h).1.symm)
                  (by intro h; (try dsimp only [occ] at h); cases h)
              ringState := fun r ch rid => by
                rw [hfin_hist, hfin_mem]
                by_cases hrc : r = r₀ ∧ ch = ch₀ ∧ rid = rid₀
                · obtain ⟨rfl, rfl, rfl⟩ := hrc
                  dsimp only
                  rw [hcard_inc, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmSigAddr, rsCntAddr] at this)]
                  by_cases hl : old + 1 = G.numRingCtas
                  · have hisl : isLast = true := by simp [isLast, hl]
                    have hvn : vNew = th₀ := by simp [vNew, hisl]
                    have hall_rs' : ∀ pid, th₀ ≤ rs' r pid :=
                      forall_of_card_filter_eq (fun pid : Fin G.numRingCtas => th₀ ≤ rs' r pid) (by simpa [hl] using hcard_inc)
                    refine Or.inr ⟨hl, pid₀, fun pid hne => ?_, by rw [hl],
                      ⟨c.history.length, getElem?_append_new _ _, fun pid' => by
                        by_cases hp' : pid' = pid₀
                        · subst hp'; exact ⟨c.history.length, le_refl _, getElem?_append_new _ _⟩
                        · have hge : th₀ ≤ rs r pid' := by
                            have := hall_rs' pid'; dsimp only [rs'] at this; simp [hp'] at this; exact this
                          obtain ⟨j, hj⟩ := (inv.ringMilestones r pid' ch rid).2.2.2.2.2.1 hge
                          have hjlt := (List.getElem?_eq_some_iff.mp hj).1
                          exact ⟨j, Nat.le_of_lt hjlt, by rw [getElem?_append_old hjlt]; exact hj⟩⟩,
                      Or.inl ⟨by simp [rs', hvn, th₀], hms, fun pid => forall_ne_append (hns pid) (by
                        intro h; (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, sigSetEm, rsCntRmwEm] at h)⟩⟩
                    · have hge : th₀ ≤ rs r pid := by
                        have := hall_rs' pid; dsimp only [rs'] at this; simp [hne] at this; exact this
                      have hg := hgap pid
                      simp only [rs', hne, and_false, ↓reduceIte]; omega
                  · have hnl : isLast = false := by simp [isLast, hl]
                    have hvn : vNew = th₀ + 4 := by simp [vNew, hnl]
                    refine Or.inl ⟨by have hlt_old : old < G.numRingCtas := hold ▸ hdone; omega, fun pid => ?_, rfl, hms,
                      fun pid => forall_ne_append (hns pid) (by intro h; (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, sigSetEm, rsCntRmwEm] at h)⟩
                    · dsimp only [rs']; by_cases hp : pid = pid₀
                      · subst hp; simp [hvn, th₀]
                      · simp [hp]; exact hgap pid
                · have hne_rsc : G.rsCntAddr r ch (G.ringSegment r rid) ≠ G.rsCntAddr r₀ ch₀ seg₀ := fun h => by
                    obtain ⟨rfl, rfl, hseg⟩ := G.rsCntAddr_inj h
                    exact hrc ⟨rfl, rfl, G.ringSegment_inj_right hseg⟩
                  apply ringState_unchanged inv (rs' := rs') _ _ (hcell_ne _ hne_rsc)
                    (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmSigAddr, rsCntAddr] at this))
                    (fun _ h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, rsCntRmwEm, sigSetEm] at h)
                  · intro pid; dsimp only [rs']; split
                    · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                      exact (hother_no_th ch rid (by tauto)).1
                    · exact Iff.rfl
                  · intro pid; dsimp only [rs']; split
                    · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                      exact (hother_no_th ch rid (by tauto)).2.1
                    · exact Iff.rfl
              ringMilestones := fun r pid ch rid => by
                rw [hfin_hist]
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte]
                  by_cases hcr : ch = ch₀ ∧ rid = rid₀
                  · obtain ⟨rfl, rfl⟩ := hcr
                    have hm := inv.ringMilestones r pid ch rid
                    exact ⟨fun _ => exists_append_old (hm.1 (by unfold th₀ ringRmwThresh at hv_range; omega)),
                      fun hpos _ => exists_append_old (hm.2.1 hpos (by omega)),
                      fun _ => exists_append_old (hm.2.2.1 (by omega)),
                      fun _ h => by unfold th₀ ringRmwThresh at hv_range; omega,
                      fun hne => uniq_append_ne (hm.2.2.2.2.1 hne) (by intro h; (try dsimp only [occ] at h); cases h),
                      fun _ => ⟨c.history.length, getElem?_append_new _ _⟩,
                      fun h => by exact (Nat.not_lt_of_ge hv_range.1 h).elim⟩
                  · have hne_em : occ ≠ Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid) := fun h => by
                      have hev := congrArg (fun e : Emission => e.event) (Occurrence.issued.inj h).2
                      simp only [rsCntRmwEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
                      obtain ⟨_, hch, hseg⟩ := G.rsCntAddr_inj hev.1
                      exact hcr ⟨hch.symm, (G.ringSegment_inj_right hseg).symm⟩
                    have hbase := ringMilestones_unchanged inv (r := r) (pid := pid) (ch := ch) (rid := rid) (occ := occ)
                      (fun _ h => by (try dsimp only [occ] at h); cases h) hne_em
                    have ho := hother_no_th ch rid (by tauto)
                    exact ⟨fun h => hbase.1 ((hfl_same ch).mp h),
                      fun hpos h => hbase.2.1 hpos ((hsig_same ch rid hpos).mp h),
                      fun h => hbase.2.2.1 (ho.2.2.mp h),
                      fun hne h => hbase.2.2.2.1 hne (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h (ho.2.2.mpr hle))),
                      hbase.2.2.2.2.1,
                      fun h => hbase.2.2.2.2.2.1 (ho.1.mp h),
                      fun h => hbase.2.2.2.2.2.2 (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h (ho.1.mpr hle)))⟩
                · have hne_ag : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
                    obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
                  simp only [rs', heq, ↓reduceIte]
                  exact ringMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                    (fun h => hne_ag (Occurrence.issued.inj h).1.symm)
              histClass := fun i x hix => by
                rw [hfin_hist] at hix ⊢
                rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
                · exact (inv.histClass i x h1).append
                · obtain ⟨iC, hiC⟩ := (inv.ringMilestones r₀ pid₀ ch₀ rid₀).2.2.1 (by omega)
                  have hiC_lt := (List.getElem?_eq_some_iff.mp hiC).1
                  exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                    ⟨r₀, pid₀, ch₀, rid₀, rfl, iC, hiC_lt, by rw [getElem?_append_old hiC_lt]; exact hiC⟩)))))))
              gemmVal := fun r seg t slot ch cl h1 => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, rsCntAddr] at this)]
                exact inv.gemmVal r seg t slot ch cl h1
              symmVal := fun r pid ch rid hlt t cl hown hge => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, rsCntAddr] at this)]
                apply inv.symmVal r pid ch rid hlt t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                  by_cases hcr : ch = ch₀ ∧ rid = rid₀
                  · obtain ⟨rfl, rfl⟩ := hcr; omega
                  · exact (hother_no_th ch rid (by tauto)).2.2.mp hge
                · exact hge
              outVal := fun r pid ch t cl hown hge => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, rsCntAddr] at this)]
                apply inv.outVal r pid ch t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                  by_cases hcr : ch = ch₀ ∧ rid₀.val + 1 = G.numRanks
                  · obtain ⟨rfl, hl⟩ := hcr; omega
                  · exact (hother_no_th ch ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩
                      (by by_cases hc : ch = ch₀
                          · exact Or.inr (fun h => hcr ⟨hc, by have := congrArg Fin.val h; dsimp at this; have := G.hRanks; omega⟩)
                          · exact Or.inl hc)).2.2.mp hge
                · exact hge
              frame := fun p hnd4 => by
                rw [hfin_mem, hcell_ne _ (fun h => hnd4 (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, seg₀, h⟩)))))]
                exact inv.frame p hnd4 }⟩
        · -- R-Fire Fence: +5 → +6
          obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | fence _ _ =>
            let rs' := fun r pid => if r = r₀ ∧ pid = pid₀ then rs r₀ pid₀ + 1 else rs r pid
            let occ := Occurrence.issued (ringAgent G r₀ pid₀) (fenceEm G r₀ pid₀)
            have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
            have hfin_mem : final.mem = c.mem := by rw [hfin]
            have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
            have hrem_lt : 2 + rid₀.val * 8 + 6 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
            have hmod_new : (ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6) % chunkStride G = 2 + rid₀.val * 8 + 6 := by
              rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 6) by omega]
              exact mul_add_mod_eq hrem_lt
            have hbd' : rs r₀ pid₀ + 1 ≤ G.nChunks * chunkStride G + 1 := by
              have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
              extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by simp [fenceEm, Event.accesses] at hacc)
            have hth_same : ∀ ch rid, (ringRmwThresh G ch rid ≤ rs r₀ pid₀ + 1) ↔ (ringRmwThresh G ch rid ≤ rs r₀ pid₀) := by
              intro ch rid
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6 ≠ ringRmwThresh G ch rid := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                unfold ringRmwThresh at this
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega
            have hth4_same : ∀ ch rid, (ringRmwThresh G ch rid + 4 ≤ rs r₀ pid₀ + 1) ↔ (ringRmwThresh G ch rid + 4 ≤ rs r₀ pid₀) := by
              intro ch rid
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6 ≠ ringRmwThresh G ch rid + 4 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                by_cases hlast : rid.val + 1 = G.numRanks
                · have h1 : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
                    unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                  rw [h1, hmod_new, Nat.mul_mod_left] at this; omega
                · have hlt : 2 + (rid.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                  unfold ringRmwThresh at this
                  rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = ch.val * chunkStride G + (2 + (rid.val + 1) * 8) by omega,
                      mul_add_mod_eq hlt] at this; omega
              omega
            have hcomp_same : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r₀ pid₀ + 1) ↔
                (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r₀ pid₀) := by
              intro ch rid
              have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                    mul_add_mod_eq hlt] at this; omega
              omega
            refine ⟨ps, rs', {
              noPending := hfin_pend
              otherNone := fun a' hnone => by
                have hne : a' ≠ ringAgent G r₀ pid₀ := fun h => by
                  subst h; rw [ringWho?_ring] at hnone; cases hnone
                simp [Function.update_of_ne hne, inv.otherNone a' hnone]
              psBound := inv.psBound
              rsBound := fun r pid => by dsimp only [rs']; split <;> [exact hbd'; exact inv.rsBound r pid]
              prodPC := fun r ch p => by
                simp [Function.update_of_ne (prodAgent_ne_ringAgent r ch p r₀ pid₀), inv.prodPC r ch p]
              ringPC := fun r pid => by
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte, Function.update_self]
                  rw [show rs r pid + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6 by omega]
                  exact (ringCursorAt_round G r pid ch₀ rid₀ 6 (by omega)).symm
                · have hne : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
                    obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
                  simp [rs', heq, Function.update_of_ne hne, inv.ringPC r pid]
              ringNoWait0 := fun r pid ch => by
                dsimp only [rs']; split
                · constructor <;> intro heq <;>
                    (have h1 := congrArg (· % chunkStride G) heq; simp only at h1
                     rw [show rs r₀ pid₀ + 1 = ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6 by omega,
                         hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at h1; omega)
                · exact inv.ringNoWait0 r pid ch
              prodState := fun r ch => by
                rw [hfin_hist, hfin_mem]
                exact prodState_other_unchanged inv (fun _ => rfl) rfl rfl (hhext r ch)
                  (fun _ h => prodAgent_ne_ringAgent r ch _ r₀ pid₀ (Occurrence.issued.inj h).1.symm)
              prodMilestones := fun r ch p => by
                rw [hfin_hist]
                exact prodMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                  (fun h => prodAgent_ne_ringAgent r ch p r₀ pid₀ (Occurrence.issued.inj h).1.symm)
                  (by intro h; (try dsimp only [occ] at h); cases h)
              ringState := fun r ch rid => by
                rw [hfin_hist, hfin_mem]
                apply ringState_unchanged inv (rs' := rs') _ _ rfl rfl (fun _ h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, fenceEm, sigSetEm] at h)
                · intro pid; dsimp only [rs']; split
                  · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact hth_same ch rid
                  · exact Iff.rfl
                · intro pid; dsimp only [rs']; split
                  · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact hth4_same ch rid
                  · exact Iff.rfl
              ringMilestones := fun r pid ch rid => by
                rw [hfin_hist]
                have hbase := ringMilestones_unchanged inv (r := r) (pid := pid) (ch := ch) (rid := rid) (occ := occ)
                  (fun _ h => by (try dsimp only [occ] at h); cases h) (fun h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, fenceEm, rsCntRmwEm] at h)
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte]
                  exact ⟨fun h => hbase.1 (by
                      have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6 ≠ ch.val * chunkStride G + 2 := by
                        intro heq2; have := congrArg (· % chunkStride G) heq2; simp only at this
                        rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this; omega
                      omega),
                    fun hpos h => hbase.2.1 hpos (by
                      have hne : ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 6 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
                        intro heq2; have := congrArg (· % chunkStride G) heq2; simp only at this
                        have hlt : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                        rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = ch.val * chunkStride G + (2 + rid.val * 8 + 2) by omega,
                            mul_add_mod_eq hlt] at this; omega
                      omega),
                    fun h => hbase.2.2.1 ((hcomp_same ch rid).mp h),
                    fun hne h => hbase.2.2.2.1 hne (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hcomp_same ch rid).mpr hle))),
                    hbase.2.2.2.2.1,
                    fun h => hbase.2.2.2.2.2.1 ((hth_same ch rid).mp h),
                    fun h => hbase.2.2.2.2.2.2 (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hth_same ch rid).mpr hle)))⟩
                · simp only [rs', heq, ↓reduceIte]; exact hbase
              histClass := fun i x hix => by
                rw [hfin_hist] at hix ⊢
                rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
                · exact (inv.histClass i x h1).append
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, rfl⟩))))))))
              gemmVal := by rw [hfin_mem]; exact inv.gemmVal
              symmVal := fun r pid ch rid hlt t cl hown hge => by
                rw [hfin_mem]; apply inv.symmVal r pid ch rid hlt t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact (hcomp_same ch rid).mp hge
                · exact hge
              outVal := fun r pid ch t cl hown hge => by
                rw [hfin_mem]; apply inv.outVal r pid ch t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i heq; obtain ⟨rfl, rfl⟩ := heq
                  exact (hcomp_same ch ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩).mp hge
                · exact hge
              frame := by rw [hfin_mem]; exact inv.frame }⟩
        · -- R-Fire Signal: +7 → +8 (sets symmSigAddr (peer r₀) ch₀ seg₀ := 1!)
          obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | bump _ _ old _ =>
            set seg₀ := G.ringSegment r₀ rid₀
            set th₀ := ringRmwThresh G ch₀ rid₀
            let mem' := w.put c.mem (G.symmSigAddr (G.ringPeer r₀) ch₀ seg₀) (.of .nat 1)
            have hmem'_eq : mem' = w.put c.mem (G.symmSigAddr (G.ringPeer r₀) ch₀ seg₀) (.of .nat 1) := rfl
            have hcell_ne : ∀ a, a ≠ G.symmSigAddr (G.ringPeer r₀) ch₀ seg₀ → mem'.cell a = c.mem.cell a := fun a hne => by
              rw [hmem'_eq]; exact w.read_other c.mem (G.symmSigAddr (G.ringPeer r₀) ch₀ seg₀) a _ hne
            have hcell_self : mem'.cell (G.symmSigAddr (G.ringPeer r₀) ch₀ seg₀) = .of .nat 1 := by
              rw [hmem'_eq]; exact w.read_same _ _ _
            rcases inv.ringState r₀ ch₀ rid₀ with
              ⟨_, hgap, _⟩ | ⟨hdone0, pidLast0, hoth0, hmc0, ⟨iLast0, hiL0, hallL0⟩, hsigSt0⟩
            · have := hgap pid₀; unfold th₀ ringRmwThresh at this; omega
            have hpid_eq : pid₀ = pidLast0 := by
              by_contra hne; have := hoth0 pid₀ hne; unfold th₀ ringRmwThresh at this; omega
            subst hpid_eq
            rcases hsigSt0 with ⟨_, _, hns0⟩ | ⟨hge4, _⟩
            swap
            · unfold ringRmwThresh at hge4; omega
            let rs' := fun r pid => if r = r₀ ∧ pid = pid₀ then th₀ + 4 else rs r pid
            let occ := Occurrence.issued (ringAgent G r₀ pid₀) (sigSetEm G r₀ pid₀ ch₀ rid₀)
            have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
            have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
            have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
            have hstep1 : th₀ + 4 = rs r₀ pid₀ + 1 := by unfold th₀ ringRmwThresh; omega
            have hbd' : th₀ + 4 ≤ G.nChunks * chunkStride G + 1 := by
              have hle : (ch₀.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch₀.isLt
              rw [Nat.add_mul, Nat.one_mul] at hle
              unfold th₀ ringRmwThresh; unfold chunkStride at hle ⊢; have := rid₀.isLt; omega
            have hhext : ∀ r ch, occ.extendsRelease (.word (G.cntAddr r ch)) := fun r ch =>
              extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
                simp only [sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                have hreg := congrArg Addr.region hacc.2.1; simp [cntAddr, symmSigAddr] at hreg)
            have hmod_new : (th₀ + 4) % chunkStride G =
                if rid₀.val + 1 = G.numRanks then 0 else 2 + (rid₀.val + 1) * 8 := by
              by_cases hlast : rid₀.val + 1 = G.numRanks
              · simp only [hlast, ↓reduceIte]
                have h1 : th₀ + 4 = (ch₀.val + 1) * chunkStride G := by
                  unfold th₀ ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
                rw [h1, Nat.mul_mod_left]
              · simp only [hlast, ↓reduceIte]
                have hlt : 2 + (rid₀.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
                unfold th₀ ringRmwThresh
                rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 4 + 4 = ch₀.val * chunkStride G + (2 + (rid₀.val + 1) * 8) by omega]
                exact mul_add_mod_eq hlt
            have hth_same : ∀ ch rid, (ringRmwThresh G ch rid ≤ th₀ + 4) ↔ (ringRmwThresh G ch rid ≤ rs r₀ pid₀) := by
              intro ch rid
              have hne : th₀ + 4 ≠ ringRmwThresh G ch rid := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                unfold ringRmwThresh at this
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                    mul_add_mod_eq hlt] at this
                split at this <;> omega
              omega
            have hcomp_same : ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks), (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ th₀ + 4) ↔
                (ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ rs r₀ pid₀) := by
              intro ch rid
              have hne : th₀ + 4 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
                intro heq; have := congrArg (· % chunkStride G) heq; simp only at this
                have hlt : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = ch.val * chunkStride G + (2 + rid.val * 8 + 3) by omega,
                    mul_add_mod_eq hlt] at this
                split at this <;> omega
              omega
            refine ⟨ps, rs', {
              noPending := hfin_pend
              otherNone := fun a' hnone => by
                have hne : a' ≠ ringAgent G r₀ pid₀ := fun h => by
                  subst h; rw [ringWho?_ring] at hnone; cases hnone
                simp [Function.update_of_ne hne, inv.otherNone a' hnone]
              psBound := inv.psBound
              rsBound := fun r pid => by dsimp only [rs']; split <;> [exact hbd'; exact inv.rsBound r pid]
              prodPC := fun r ch p => by
                simp [Function.update_of_ne (prodAgent_ne_ringAgent r ch p r₀ pid₀), inv.prodPC r ch p]
              ringPC := fun r pid => by
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte, Function.update_self]
                  exact (ringCursorAt_next G r pid ch₀ rid₀).symm
                · have hne : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
                    obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact heq ⟨rfl, rfl⟩
                  simp [rs', heq, Function.update_of_ne hne, inv.ringPC r pid]
              ringNoWait0 := fun r pid ch => by
                dsimp only [rs']; split
                · constructor <;> intro heq <;>
                    (have := congrArg (· % chunkStride G) heq; simp only at this
                     rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this
                     split at this <;> omega)
                · exact inv.ringNoWait0 r pid ch
              prodState := fun r ch => by
                rw [hfin_hist, hfin_mem]
                exact prodState_other_unchanged inv (fun _ => rfl)
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, symmSigAddr] at this))
                  (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, symmSigAddr] at this))
                  (hhext r ch)
                  (fun _ h => prodAgent_ne_ringAgent r ch _ r₀ pid₀ (Occurrence.issued.inj h).1.symm)
              prodMilestones := fun r ch p => by
                rw [hfin_hist]
                exact prodMilestones_unchanged inv (fun _ h => by (try dsimp only [occ] at h); cases h)
                  (fun h => prodAgent_ne_ringAgent r ch p r₀ pid₀ (Occurrence.issued.inj h).1.symm)
                  (by intro h; (try dsimp only [occ] at h); cases h)
              ringState := fun r ch rid => by
                rw [hfin_hist, hfin_mem]
                by_cases hrc : r = r₀ ∧ ch = ch₀ ∧ rid = rid₀
                · obtain ⟨rfl, rfl, rfl⟩ := hrc
                  have hfilt : (Finset.univ.filter fun pid : Fin G.numRingCtas => th₀ ≤ rs' r pid) =
                      Finset.univ.filter fun pid : Fin G.numRingCtas => th₀ ≤ rs r pid := by
                    congr 1; funext pid; dsimp only [rs']; by_cases hp : pid = pid₀
                    · subst hp; simp; unfold th₀ ringRmwThresh; omega
                    · simp [hp]
                  dsimp only
                  rw [hfilt, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [rsCntAddr, symmSigAddr] at this)]
                  have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
                  refine Or.inr ⟨hdone0, pid₀, fun pid hne => by simp [rs', hne]; exact hoth0 pid hne, hmc0,
                    ⟨iLast0, by rw [getElem?_append_old hiL_lt]; exact hiL0, fun pid' =>
                      let ⟨j, hjle, hj⟩ := hallL0 pid'
                      ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩,
                    Or.inr ⟨by simp [rs', th₀], rfl, c.history.length, getElem?_append_new _ _, fun pid k hk => by
                      rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨rfl, _⟩
                      · exact (hns0 pid k h1).elim
                      · rfl⟩⟩
                · have hne_sig : G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid) ≠ G.symmSigAddr (G.ringPeer r₀) ch₀ seg₀ := fun h => by
                    obtain ⟨hpeer, rfl, hseg⟩ := G.symmSigAddr_inj h
                    have hr : r = r₀ := G.ringPeer_inj hpeer
                    subst hr
                    exact hrc ⟨rfl, rfl, G.ringSegment_inj_right hseg⟩
                  apply ringState_unchanged inv (rs' := rs') _ _
                    (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [rsCntAddr, symmSigAddr] at this))
                    (hcell_ne _ hne_sig)
                    (fun pid h => by
                      have hev := congrArg (fun e : Emission => e.event) (Occurrence.issued.inj h).2
                      simp only [sigSetEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
                      exact hne_sig hev.1.symm)
                  · intro pid; dsimp only [rs']; split
                    · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp; exact hth_same ch rid
                    · exact Iff.rfl
                  · intro pid; dsimp only [rs']; split
                    · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
                      have hne_th4 : th₀ + 4 ≠ ringRmwThresh G ch rid + 4 := by
                        intro heq
                        have hth_eq : th₀ = ringRmwThresh G ch rid := by omega
                        have hlt0 : 2 + rid₀.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid₀.isLt; omega
                        have hlt1 : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                        have hq := congrArg (· / chunkStride G) hth_eq; simp only at hq
                        unfold th₀ ringRmwThresh at hq
                        rw [show ch₀.val * chunkStride G + 2 + rid₀.val * 8 + 4 = ch₀.val * chunkStride G + (2 + rid₀.val * 8 + 4) by omega,
                            show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = ch.val * chunkStride G + (2 + rid.val * 8 + 4) by omega,
                            mul_add_div_eq hlt0, mul_add_div_eq hlt1] at hq
                        have hch : ch = ch₀ := Fin.ext hq.symm
                        subst hch
                        unfold th₀ ringRmwThresh at hth_eq
                        exact hrc ⟨rfl, rfl, Fin.ext (by omega)⟩
                      omega
                    · exact Iff.rfl
              ringMilestones := fun r pid ch rid => by
                rw [hfin_hist]
                have hbase := ringMilestones_unchanged inv (r := r) (pid := pid) (ch := ch) (rid := rid) (occ := occ)
                  (fun _ h => by (try dsimp only [occ] at h); cases h) (fun h => by (try dsimp only [occ] at h); simp [Occurrence.issued.injEq, sigSetEm, rsCntRmwEm] at h)
                by_cases heq : r = r₀ ∧ pid = pid₀
                · obtain ⟨rfl, rfl⟩ := heq
                  simp only [rs', and_self, ↓reduceIte]
                  exact ⟨fun h => hbase.1 (by
                      have hne : th₀ + 4 ≠ ch.val * chunkStride G + 2 := by
                        intro heq2; have := congrArg (· % chunkStride G) heq2; simp only at this
                        rw [hmod_new, mul_add_mod_eq (by unfold chunkStride; have := G.hRanks; omega)] at this
                        split at this <;> omega
                      omega),
                    fun hpos h => hbase.2.1 hpos (by
                      have hne : th₀ + 4 ≠ ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
                        intro heq2; have := congrArg (· % chunkStride G) heq2; simp only at this
                        have hlt : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
                        rw [hmod_new, show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = ch.val * chunkStride G + (2 + rid.val * 8 + 2) by omega,
                            mul_add_mod_eq hlt] at this
                        split at this <;> omega
                      omega),
                    fun h => hbase.2.2.1 ((hcomp_same ch rid).mp h),
                    fun hne h => hbase.2.2.2.1 hne (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hcomp_same ch rid).mpr hle))),
                    hbase.2.2.2.2.1,
                    fun h => hbase.2.2.2.2.2.1 ((hth_same ch rid).mp h),
                    fun h => hbase.2.2.2.2.2.2 (Nat.lt_of_not_le (fun hle => Nat.not_le.mpr h ((hth_same ch rid).mpr hle)))⟩
                · simp only [rs', heq, ↓reduceIte]; exact hbase
              histClass := fun i x hix => by
                rw [hfin_hist] at hix ⊢
                rcases getElem?_append_some_iff.mp hix with ⟨_, h1⟩ | ⟨rfl, rfl⟩
                · exact (inv.histClass i x h1).append
                · have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
                  refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                    ⟨r₀, pid₀, ch₀, rid₀, rfl, iLast0, hiL_lt, by rw [getElem?_append_old hiL_lt]; exact hiL0, fun pid' => ?_⟩)))))))))
                  obtain ⟨j, hjle, hj⟩ := hallL0 pid'
                  exact ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩
              gemmVal := fun r seg t slot ch cl h1 => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, symmSigAddr] at this)]
                exact inv.gemmVal r seg t slot ch cl h1
              symmVal := fun r pid ch rid hlt t cl hown hge => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, symmSigAddr] at this)]
                apply inv.symmVal r pid ch rid hlt t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact (hcomp_same ch rid).mp hge
                · exact hge
              outVal := fun r pid ch t cl hown hge => by
                rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, symmSigAddr] at this)]
                apply inv.outVal r pid ch t cl hown
                dsimp only [rs'] at hge; split at hge
                · rename_i heq; obtain ⟨rfl, rfl⟩ := heq
                  exact (hcomp_same ch ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩).mp hge
                · exact hge
              frame := fun p hnd4 => by
                rw [hfin_mem, hcell_ne _ (fun h => hnd4 ((fun z => Or.inr (Or.inr z)) (Or.inr (Or.inr (Or.inl ⟨G.ringPeer r₀, ch₀, seg₀, h⟩)))))]
                exact inv.frame p hnd4 }⟩

/-- All-interleavings invariant preservation along any reachable `Run` of `ringLaunch`. -/
theorem ringInv_run {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {sched : Schedule} {f : Config (RingPC G)}
    (hclr : ClearedRingFlags G s₀)
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) sched f) :
    RingInv G persist vals s₀ f := by
  have go : ∀ {c₁ c₂ cs}, RingInv G persist vals s₀ c₁ →
      Run (ringLaunch G persist reach w vals) c₁ cs c₂ → RingInv G persist vals s₀ c₂ := by
    intro c₁ c₂ cs h r
    induction r with
    | nil => exact h
    | cons stp _ ih => exact ih (ringInv_step h stp)
  exact go (ringInv_init G persist reach w vals s₀ hclr) run

end
end VeriTile.Bench.MoeReduceRS.OtherGeomRing
